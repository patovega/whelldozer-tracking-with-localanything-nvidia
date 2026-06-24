"""
Sigue al cargador frontal en un video 360 (Insta360) combinando DOS metodos:

  1) nvidia/LocateAnything-3B  (VLM de grounding, corre LOCAL en la GPU):
     reconoce el cargador a partir de una descripcion ("construction vehicle")
     pero es lento (~1.5 s/frame). Lo usamos para ANCLAR la caja cada N frames.

  2) Tracker CSRT de OpenCV (rapido, clasico): sigue el cargador en VIVO en
     todos los frames intermedios, partiendo de la caja que dio el VLM.

Asi el VLM re-ancla/corrige periodicamente y el tracker da seguimiento fluido
y barato entre medio. Si el tracker pierde el objeto, se fuerza una nueva
deteccion con el VLM.

Requisitos (ya instalados en el venv):
    torch (CUDA), transformers==4.57.1, peft, decord, lmdb,
    opencv-contrib-python (trae CSRT)

Uso:
    python wheeldozer.py
"""

import re
import time
import warnings
from collections import deque
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer, AutoProcessor

warnings.filterwarnings("ignore")

# ----------------------------- CONFIG ---------------------------------
VIDEO_IN = r"C:\Users\Usuario\Documents\opencv\whelldozer\videos\whell_1_casa.mp4"

entrada = Path(VIDEO_IN)
out_dir = Path("output")
out_dir.mkdir(exist_ok=True)   # crea la carpeta output/ si no existe

VIDEO_OUT = str(out_dir / f"{entrada.stem}_procesado{entrada.suffix}")

MODEL_PATH = str(Path(__file__).parent / "models" / "LocateAnything-3B")

# Descripciones en lenguaje natural de lo que buscamos (el cargador).
# "construction vehicle" es la que mejor funciona aqui.
CATEGORIAS = ["construction vehicle", "wheel loader", "front loader", "excavator"]

ANCLA_CADA     = 15    # re-ancla con el VLM cada N frames (el tracker cubre el resto)
MAX_NEW_TOKENS = 256

# --- Huella / estela del recorrido del cargador ---
DIBUJAR_TRAZA  = True
TRAZA_MAX      = 0     # cuantos puntos de historia mantener (0 = ilimitado)
TRAZA_COLOR    = (0, 255, 255)   # amarillo (BGR)

# --- Deteccion de movimiento del balde (SUBIENDO / BAJANDO / QUIETO) ---
# Se localiza el balde con el VLM en cada ancla y se mira si su posicion
# vertical relativa al cuerpo del cargador sube o baja entre muestras.
DETECTAR_BALDE  = True
FRASE_BALDE     = "the front shovel of the loader"
SUAVIZADO_BALDE = 5      # muestras del VLM a promediar (anti-jitter)
# Estado binario por POSICION del balde (ARRIBA / ABAJO), con histeresis.
# El balde esta en la mitad superior del cargador -> ARRIBA; inferior -> ABAJO.
# UMBRAL_POS define la banda muerta alrededor del centro para evitar parpadeo.
UMBRAL_POS      = 0.05
# El balde solo es valido si se solapa con la caja del cargador (nunca aparte):
# fraccion minima del area del balde que debe caer dentro del cargador.
SOLAPE_MIN      = 0.10
# ----------------------------------------------------------------------


class LocateAnything:
    """Carga el modelo una vez y localiza cajas a partir de descripciones."""

    def __init__(self, model_path, device="cuda", dtype=torch.bfloat16):
        self.device = device
        self.dtype = dtype
        print("Cargando LocateAnything-3B (puede tardar)...")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_path, dtype=dtype, trust_remote_code=True
        ).to(device).eval()
        print(f"Modelo listo en {time.time() - t0:.1f}s  "
              f"(VRAM {torch.cuda.memory_allocated() / 1e9:.1f} GB)")

    @torch.no_grad()
    def detectar(self, img_pil, categorias):
        """Devuelve la caja (x1,y1,x2,y2) de mayor area, o None."""
        W, H = img_pil.size
        prompt = ("Locate all the instances that matches the following "
                  f"description: {'</c>'.join(categorias)}.")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img_pil},
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.py_apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=images, videos=videos, return_tensors="pt"
        ).to(self.device)

        resp = self.model.generate(
            pixel_values=inputs["pixel_values"].to(self.dtype),
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_grid_hws=inputs.get("image_grid_hws", None),
            tokenizer=self.tokenizer,
            max_new_tokens=MAX_NEW_TOKENS,
            use_cache=True,
            generation_mode="hybrid",
            temperature=0.3,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            verbose=False,
        )
        ans = str(resp[0] if isinstance(resp, tuple) else resp)

        mejor, mejor_area = None, -1.0
        for m in re.finditer(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>", ans):
            x1, y1, x2, y2 = [int(g) for g in m.groups()]
            x1, y1 = x1 / 1000 * W, y1 / 1000 * H
            x2, y2 = x2 / 1000 * W, y2 / 1000 * H
            area = (x2 - x1) * (y2 - y1)
            if area > mejor_area:
                mejor, mejor_area = (x1, y1, x2, y2), area
        return mejor


def xyxy_a_xywh(b, W, H):
    """(x1,y1,x2,y2) float -> (x,y,w,h) int recortado al frame, para el tracker."""
    x1, y1, x2, y2 = b
    x1 = max(0, min(int(x1), W - 1))
    y1 = max(0, min(int(y1), H - 1))
    x2 = max(0, min(int(x2), W))
    y2 = max(0, min(int(y2), H))
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def fraccion_solape(interior, exterior):
    """Fraccion del area de 'interior' que cae dentro de 'exterior'.
    1.0 = totalmente contenido, 0.0 = sin solape (aparte)."""
    ix1 = max(interior[0], exterior[0])
    iy1 = max(interior[1], exterior[1])
    ix2 = min(interior[2], exterior[2])
    iy2 = min(interior[3], exterior[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area = max((interior[2] - interior[0]) * (interior[3] - interior[1]), 1.0)
    return inter / area


def main(max_frames=None):
    if not torch.cuda.is_available():
        print("AVISO: CUDA no disponible, el modelo correria en CPU (inviable).")

    detector = LocateAnything(MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        print(f"No se pudo abrir el video: {VIDEO_IN}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    print(f"Video    : {entrada.name}  ({W}x{H} @ {fps:.1f} fps, "
          f"{total_frames or '?'} frames)")
    print(f"Deteccion: LocateAnything-3B (ancla cada {ANCLA_CADA} frames)")
    print(f"Tracker  : CSRT (seguimiento en vivo entre anclas)")
    print(f"Busca    : {', '.join(CATEGORIAS)}")
    print(f"Salida   : {VIDEO_OUT}")
    print("-" * 70)

    out = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"),
                          fps, (W, H))

    tracker = None          # tracker CSRT activo (None si no hay objeto)
    bbox = None             # ultima caja (x1,y1,x2,y2)
    traza = deque(maxlen=TRAZA_MAX if TRAZA_MAX > 0 else None)  # centros historicos
    n = 0
    n_inferencias = 0
    desde_ancla = 0         # frames desde la ultima deteccion con el VLM

    # --- estado del balde ---
    bbox_balde = None              # caja del balde en el frame actual (x1,y1,x2,y2)
    balde_rel = None               # posicion del balde RELATIVA a la caja del cargador
    metricas_balde = deque(maxlen=SUAVIZADO_BALDE)  # historial de la metrica
    estado_balde = "ABAJO"         # estado binario por posicion (ARRIBA / ABAJO)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames is not None and n >= max_frames:
            break
        n += 1

        origen = "tracker"
        dt_inf = None

        # Decidimos si toca re-anclar con el VLM:
        #  - al principio (sin tracker)
        #  - cada ANCLA_CADA frames
        #  - si el tracker se perdio
        toca_ancla = (tracker is None) or (desde_ancla >= ANCLA_CADA)

        if not toca_ancla and tracker is not None:
            ok_track, box = tracker.update(frame)
            if ok_track:
                x, y, w, h = box
                bbox = (x, y, x + w, y + h)
                desde_ancla += 1
            else:
                toca_ancla = True   # se perdio -> forzar deteccion

        if toca_ancla:
            img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t0 = time.time()
            det = detector.detectar(img_pil, CATEGORIAS)
            dt_inf = time.time() - t0
            n_inferencias += 1
            origen = "VLM"
            if det is not None:
                bbox = det
                tracker = cv2.TrackerCSRT_create()
                tracker.init(frame, xyxy_a_xywh(det, W, H))
                desde_ancla = 0

                # --- balde: localizar y medir movimiento vertical ---
                if DETECTAR_BALDE:
                    balde = detector.detectar(img_pil, [FRASE_BALDE])
                    n_inferencias += 1
                    # El balde nunca puede estar "aparte" del cargador: si no
                    # se solapa lo suficiente, lo descartamos (deteccion espuria).
                    if balde is not None and \
                            fraccion_solape(balde, bbox) < SOLAPE_MIN:
                        balde = None
                    if balde is not None:
                        cx1, cy1, cx2, cy2 = bbox
                        cw = max(cx2 - cx1, 1.0)
                        ch = max(cy2 - cy1, 1.0)
                        # guardamos el balde como posicion relativa al cargador,
                        # asi lo podemos mover solidario con el tracker (sin delay)
                        balde_rel = ((balde[0] - cx1) / cw, (balde[1] - cy1) / ch,
                                     (balde[2] - cx1) / cw, (balde[3] - cy1) / ch)

                        carg_cy = (cy1 + cy2) / 2
                        balde_cy = (balde[1] + balde[3]) / 2
                        # posicion del balde respecto al centro del cuerpo,
                        # escala-invariante (negativo = balde en la mitad
                        # superior del cargador -> ARRIBA; positivo -> ABAJO)
                        metrica = (balde_cy - carg_cy) / ch
                        metricas_balde.append(metrica)
                        m_suave = sum(metricas_balde) / len(metricas_balde)

                        # clasificacion binaria con histeresis (banda muerta)
                        if m_suave < -UMBRAL_POS:
                            estado_balde = "ARRIBA"
                        elif m_suave > UMBRAL_POS:
                            estado_balde = "ABAJO"
                        # dentro de la banda: mantiene el estado anterior
            else:
                tracker = None      # no se encontro; reintenta el proximo frame
                desde_ancla = 0
                bbox = None
                bbox_balde = None
                balde_rel = None

        # --- Balde solidario al cargador (se mueve con el tracker, sin delay) ---
        if DETECTAR_BALDE and bbox is not None and balde_rel is not None:
            cx1, cy1, cx2, cy2 = bbox
            cw, ch = cx2 - cx1, cy2 - cy1
            bbox_balde = (cx1 + balde_rel[0] * cw, cy1 + balde_rel[1] * ch,
                          cx1 + balde_rel[2] * cw, cy1 + balde_rel[3] * ch)
        else:
            bbox_balde = None

        # --- Registro del centro para la huella/estela ---
        if bbox is not None:
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)
            traza.append((cx, cy))

        # --- Dibujo de la huella (estela del recorrido) ---
        if DIBUJAR_TRAZA and len(traza) >= 2:
            pts = list(traza)
            m = len(pts)
            for i in range(1, m):
                # grosor creciente hacia el presente -> efecto de estela
                grosor = max(1, int(1 + 3 * i / m))
                cv2.line(frame, pts[i - 1], pts[i], TRAZA_COLOR, grosor,
                         cv2.LINE_AA)
            cv2.circle(frame, pts[-1], 4, TRAZA_COLOR, -1, cv2.LINE_AA)

        # --- Dibujo del bounding box del cargador ---
        if bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            color = (0, 200, 255) if origen == "VLM" else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            etiqueta = f"cargador ({origen})"
            (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX,
                                          0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, etiqueta, (x1 + 2, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # --- Dibujo del balde (caja magenta) ---
        if DETECTAR_BALDE and bbox_balde is not None:
            bx1, by1, bx2, by2 = map(int, bbox_balde)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 0, 255), 2)

        # --- Panel del estado de movimiento del balde ---
        if DETECTAR_BALDE:
            if estado_balde == "ARRIBA":
                col_b, flecha = (0, 255, 0), "^"
            else:
                col_b, flecha = (0, 165, 255), "v"
            cv2.rectangle(frame, (10, 10), (330, 70), (0, 0, 0), -1)
            cv2.putText(frame, f"Balde: {flecha} {estado_balde}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, col_b, 2)

        out.write(frame)

        # --- Progreso en vivo en consola ---
        det_txt = "siguiendo" if bbox is not None else "sin deteccion"
        inf_txt = f"VLM {dt_inf:.1f}s" if dt_inf is not None else "tracker  "
        if total_frames:
            pct = 100.0 * n / total_frames
            barra = f"[{n:>5}/{total_frames}] {pct:5.1f}%"
        else:
            barra = f"[{n:>5} frames]"
        balde_txt = f"balde={estado_balde:<8}" if DETECTAR_BALDE else ""
        print(f"\r{barra}  {inf_txt:<10} {det_txt:<11} {balde_txt} "
              f"(VLM x{n_inferencias})", end="", flush=True)

    print()  # salto de linea final tras el \r
    cap.release()
    out.release()
    print(f"Listo -> {VIDEO_OUT}  ({n_inferencias} inferencias del VLM)")


if __name__ == "__main__":
    main()
