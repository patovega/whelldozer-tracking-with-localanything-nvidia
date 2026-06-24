# wheeldozer 🚜

Seguimiento de maquinaria (un cargador frontal de juguete) en video **360°
(Insta360)** usando el modelo de *visual grounding* **[nvidia/LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B)**,
con tracker clásico de apoyo y análisis del balde.

El modelo localiza el equipo a partir de una **descripción en lenguaje
natural** (`"construction vehicle"`, `"the front shovel of the loader"`) —
*zero-shot*, sin entrenar nada.

## ¿Qué hace?

- **Detección + seguimiento** del cargador en todo el video.
- **Estado del balde**: `ARRIBA` / `ABAJO`.
- **Huella** del recorrido completo sobre el piso.

Arquitectura: el VLM (lento, ~1.5 s/frame en GPU) **ancla** la detección cada
N frames y un **tracker CSRT** (rápido) la sigue en los frames intermedios.

---

## Requisitos

- **GPU NVIDIA con CUDA** y ~8 GB de VRAM libres. Probado en **RTX 5060 Ti
  (Blackwell, sm_120)** → requiere ruedas de PyTorch **cu128**.
- **Python 3.10+** (probado en 3.14).
- **~8 GB de disco** para los pesos del modelo.
- `git` y `curl` (para descargar los pesos).

> Sin GPU el modelo correría en CPU, lo cual es **inviable** para video.

---

## Instalación

### 1. Clonar y crear el entorno virtual

```bash
git clone <este-repo> wheeldozer
cd wheeldozer

python -m venv venv
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# Linux/Mac:
# source venv/bin/activate
```

### 2. Instalar PyTorch con CUDA (cu128)

**Importante:** instalar torch *antes* que el resto, con el index de CUDA
correcto para tu GPU (cu128 para Blackwell):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 3. Instalar el resto de dependencias

```bash
pip install -r requirements.txt
```

### 4. Descargar los pesos del modelo (~8 GB)

Los pesos **no** están en el repo. Descargarlos a `models/LocateAnything-3B/`:

```bash
huggingface-cli download nvidia/LocateAnything-3B --local-dir models/LocateAnything-3B
```

<details>
<summary>¿La red corporativa rechaza el certificado SSL? (ver alternativa)</summary>

Si `huggingface-cli` falla con `SEC_E_UNTRUSTED_ROOT` / error de certificado,
descargar los archivos con `curl -k` (omite la verificación SSL). Por ejemplo,
en bash:

```bash
mkdir -p models/LocateAnything-3B
B="https://huggingface.co/nvidia/LocateAnything-3B/resolve/main"
D="models/LocateAnything-3B"
for f in config.json generation_config.json chat_template.json \
         configuration_locateanything.py configuration_qwen2.py \
         modeling_locateanything.py modeling_qwen2.py modeling_vit.py \
         processing_locateanything.py image_processing_locateanything.py \
         generate_utils.py mask_magi_utils.py mask_sdpa_utils.py \
         preprocessor_config.json processor_config.json \
         tokenizer_config.json special_tokens_map.json vocab.json merges.txt \
         model.safetensors.index.json \
         model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  curl -kL --retry 5 --create-dirs -o "$D/$f" "$B/$f"
done
```

(Lo mismo aplica a `pip`: agregar `--trusted-host pypi.org
--trusted-host files.pythonhosted.org --trusted-host download.pytorch.org`.)
</details>

---

## Uso

Editar la ruta del video en el bloque `CONFIG` de
[`wheeldozer.py`](wheeldozer.py) (`VIDEO_IN`) y ejecutar:

```bash
python wheeldozer.py
```

El video procesado se guarda en `output/<nombre>_procesado.mp4`.

### Configuración (bloque `CONFIG`)

| Parámetro | Qué controla |
|---|---|
| `VIDEO_IN` | Ruta del video de entrada |
| `CATEGORIAS` | Frases que describen el equipo a detectar (cambialas para otra máquina) |
| `ANCLA_CADA` | Cada cuántos frames re-ancla el VLM (más alto = más rápido) |
| `DIBUJAR_TRAZA` / `TRAZA_MAX` | Huella del recorrido (`0` = rastro completo) |
| `DETECTAR_BALDE` / `FRASE_BALDE` | Detección y descripción del balde |
| `UMBRAL_POS` / `SUAVIZADO_BALDE` | Sensibilidad e histéresis del estado ARRIBA/ABAJO |
| `SOLAPE_MIN` | Solape mínimo balde↔cargador (evita detecciones espurias) |

---

## Cómo funciona

```
Frame ──(OpenCV)──► ¿toca ancla cada N?
  │  NO ─► CSRT sigue la caja          (rápido, ~ms)
  │  SÍ ─► LocateAnything-3B en GPU ─► cajas cargador + balde  (~1.5 s)
  └─► Lógica: estado del balde (ARRIBA/ABAJO) + huella + validaciones
                          └─► OpenCV dibuja y escribe el frame
```

- **LocateAnything-3B** (transformers + PyTorch/CUDA): entiende la imagen y
  devuelve coordenadas a partir de texto.
- **CSRT** (opencv-contrib): seguimiento rápido entre inferencias.
- **Lógica propia**: convierte coordenadas en información útil.
