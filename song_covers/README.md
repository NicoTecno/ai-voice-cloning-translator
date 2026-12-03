# 🎤 Song Covers: AI Song Covers con RVC (100% local)

Pipeline de **Singing Voice Conversion** para hacer covers con tus modelos RVC, todo en tu GPU y sin depender de servicios online:

```
canción.mp3 ──► separar ──► 01 voz seca ──► RVC (rvc_engine, RMVPE) ──► 05 voz convertida ─┐
                   ├──► 02 coros                                                           ├──► mezclar ──► 06 COVER
                   ├──► 03 instrumental                                                    │
                   └──► 04 instrumental + coros ───────────────────────────────────────────┘
```

## Aislamiento (por qué tiene su propio venv)

| Entorno | Para qué | ¿Lo toca este módulo? |
|---------|----------|-----------------------|
| `chatter\` | App principal (traducción, TTS) | No |
| `rvc_env\` + `rvc_engine\` | Applio / RVC (tiempo real y entrenamiento) | **No.** Solo se ejecuta su CLI oficial `core.py infer` |
| `song_covers\venv\` | Separación de stems (`audio-separator`) | Sí, es el propio |

`audio-separator` necesita `onnx-weekly`, `beartype<0.19` y `rotary-embedding-torch<0.7`, y `onnx-weekly` choca con el `onnx 1.23.1` de `rvc_env`. Por eso el módulo usa un venv aparte con:

- Python 3.11.9 · PyTorch **2.11.0+cu128** (CUDA 12.8, con soporte `sm_120` para la RTX 5070)
- `audio-separator[gpu]==0.49.1` · `onnxruntime-gpu==1.23.2` (build CUDA 12, compatible con torch cu128)
- Versiones exactas en `requirements-lock.txt`

## Instalación (una sola vez)

```bat
song_covers\instalar.bat
```

La primera separación descarga unos 2 GB de modelos a `song_covers\models\`. Después, todo funciona **offline** (está probado con la red bloqueada).

> También podés usar el menú `start_song_covers.bat` de la raíz del proyecto (opciones 1 a 5).

---

## Paso 1: Separar la canción

Copiá tus canciones (`.mp3 .wav .flac .m4a .ogg ...`) a `song_covers\input\` y ejecutá:

```bat
cd C:\Users\nico\Documents\ProyectosAI\song_covers
separar.bat
```

Equivalente por línea de comandos, con opciones:

```bat
venv\Scripts\python.exe separar.py                      :: todas las canciones de input\
venv\Scripts\python.exe separar.py "Mi Tema.mp3"        :: solo una
venv\Scripts\python.exe separar.py "Mi Tema.mp3" --force :: rehacer aunque ya exista
venv\Scripts\python.exe separar.py --rapido             :: FP16 autocast (más rápido)
venv\Scripts\python.exe separar.py --keep-temp          :: conserva los intermedios en output\<tema>\_tmp
```

Resultado en `song_covers\output\<nombre_cancion>\` (WAV 44.1 kHz, 24 bit, estéreo):

| Archivo | Contenido |
|---------|-----------|
| `01_lead_vocals_dry.wav` | Voz principal sin reverb ni eco: **la entrada para RVC** |
| `02_backing_vocals.wav` | Coros y armonías originales |
| `03_instrumental.wav` | Instrumental puro |
| `04_VERSION_INST_Y_COROS.wav` | Instrumental + coros (karaoke con coros) |
| `separacion_info.json` | Modelos usados, duración y ganancia aplicada |

Cadena de modelos (todos Roformer sobre PyTorch, corren nativo en la RTX 5070):

1. `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (BS-Roformer Viperx 1297): voces / instrumental
2. `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`: voz principal / coros
3. `dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt`: voz principal seca / reverb + eco

Si un stem se pasa de 0 dBFS, se aplica **una misma ganancia a todos los stems**, así se evita el clipping sin cambiar el balance entre voz y pista. Para probar otros modelos: `--modelo-voz`, `--modelo-karaoke`, `--modelo-dereverb` (lista completa: `venv\Scripts\audio-separator.exe --list_models`).

Tiempos de referencia en la RTX 5070: unos 30 s por cada 30 s de audio con los 3 modelos (incluye la carga de los modelos). Al procesar varias canciones juntas, cada modelo se carga una sola vez.

---

## Paso 2: Convertir la voz con `rvc_engine`

### Opción A: script (recomendado)

```bat
convertir_voz.bat
```

Sin argumentos, lista los modelos y las canciones y te pregunta qué usar. Directo:

```bat
venv\Scripts\python.exe convertir_voz.py --listar
venv\Scripts\python.exe convertir_voz.py "Mi Tema" --modelo MariaBecerra --pitch 0
venv\Scripts\python.exe convertir_voz.py "Mi Tema" --modelo messi --pitch -12 --index-rate 0.6
```

- Los modelos se detectan solos en `rvc_models\<nombre>\` (prioridad) y en `rvc_engine\logs\<nombre>\` (se ignoran los checkpoints `G_*.pth` y `D_*.pth`). El `.index` también se detecta solo.
- Lee `01_lead_vocals_dry.wav` y escribe `05_voz_convertida.wav`, usando **RMVPE** por defecto.
- Por dentro ejecuta la CLI oficial de Applio con `rvc_env` (no modifica nada de `rvc_engine`).

| Parámetro | Default | Consejo para canto |
|-----------|---------|--------------------|
| `--pitch` | 0 | Si el cantante original es hombre y tu modelo es de mujer: `+12`. Al revés: `-12`. Mismo rango vocal: `0`. Probá también ±5 o ±7 si la tonalidad no te convence. |
| `--index-rate` | 0.5 | 0.4 a 0.75. Más alto = timbre más parecido al modelo, pero también más artefactos. |
| `--protect` | 0.33 | Protege consonantes y respiraciones. Bajalo (0.2) si se cuela la voz original. |
| `--f0-method` | rmvpe | `rmvpe` es lo mejor para canto. `crepe` es más suave pero más lento. |
| `--volume-envelope` | 1.0 | Mantiene la dinámica del cantante original. |
| `--autotune` | off | Autotune suave de Applio, útil con modelos entrenados con voz hablada. |

### Opción B: CLI de Applio a mano

```bat
cd C:\Users\nico\Documents\ProyectosAI\rvc_engine
..\rvc_env\Scripts\python.exe core.py infer ^
  --input-path "..\song_covers\output\Mi Tema\01_lead_vocals_dry.wav" ^
  --output-path "..\song_covers\output\Mi Tema\05_voz_convertida.wav" ^
  --pth-path "..\rvc_models\MariaBecerra\MariaBecerra.pth" ^
  --index-path "..\rvc_models\MariaBecerra\MariaBecerra.index" ^
  --pitch 0 --index-rate 0.5 --protect 0.33 --f0-method rmvpe --export-format WAV
```

### Opción C: interfaz de Applio

`start_rvc_trainer.bat` → pestaña **Inference** → cargá `01_lead_vocals_dry.wav`, elegí el modelo, Pitch extraction `rmvpe`, exportá WAV y guardalo como `output\<tema>\05_voz_convertida.wav`.

### Entrenar un modelo nuevo para canto

Los modelos entrenados con voz hablada (como `messi`) cantan, pero suenan mucho mejor si se entrenan con **voz cantada**. El propio módulo te arma el dataset:

1. Poné 5 a 15 canciones del cantante objetivo en `song_covers\input\` y ejecutá `separar.bat`.
2. Copiá cada `output\<tema>\01_lead_vocals_dry.wav` a `datasets\<nombre_voz>\` (renombrados como `tema1.wav`, `tema2.wav`...). Conviene tener entre 10 y 30 minutos de voz en total, y descartar los temas donde la separación haya quedado sucia.
3. Ejecutá `start_rvc_trainer.bat` → **Train**:
   - Model Name: `<nombre_voz>` · Dataset Path: `..\datasets\<nombre_voz>`
   - Sample rate: **40k** (o 48k si los audios fuente son de buena calidad)
   - F0: **rmvpe** · Embedder: contentvec · Epochs: 200–400 · Batch size: 8 (entra en los 12 GB)
4. Cuando termina, copiá el `.pth` y el `.index` de `rvc_engine\logs\<nombre_voz>\` a `rvc_models\<nombre_voz>\`. `convertir_voz.py` lo detecta igual en las dos ubicaciones.

---

## Paso 3: Mezcla final

```bat
mezclar_cover.bat "Mi Tema"
```

```bat
venv\Scripts\python.exe mezclar_cover.py "Mi Tema"
venv\Scripts\python.exe mezclar_cover.py "Mi Tema" --voz-db 2 --reverb 0.15
venv\Scripts\python.exe mezclar_cover.py "Mi Tema" --inst-db -1 --pico-db -0.5
venv\Scripts\python.exe mezclar_cover.py "Mi Tema" --voz "otra_toma.wav" --salida 06_toma2.wav
```

Combina `04_VERSION_INST_Y_COROS.wav` con `05_voz_convertida.wav` y genera **`06_VERSION_COVER_COMPLETO.wav`** (44.1 kHz, 24 bit, normalizado a un pico de −1 dBFS para que no haya clipping).

- **Nivel automático:** Applio devuelve la voz normalizada a casi 0 dBFS. Por eso el script iguala primero el nivel de la voz RVC al de la voz original (`01`): con `--voz-db 0` se respeta el balance de la mezcla original. Si no querés esa igualación, usá `--sin-igualar`.
- **Reverb:** como en el paso 1 se le quitó la reverb a la voz, una reverb de 0.1 a 0.25 la integra mejor con la pista.
- Los valores por defecto están en `song_covers\config.json`, y lo que pases por línea de comandos tiene prioridad:

```json
{
  "mezcla": {
    "voz_db": 0.0,
    "inst_db": 0.0,
    "reverb": 0.0,
    "reverb_seg": 1.8,
    "pico_objetivo_db": -1.0
  }
}
```

---

## Ejemplo completo

```bat
cd C:\Users\nico\Documents\ProyectosAI\song_covers
copy "%USERPROFILE%\Music\Mi Tema.mp3" input\
venv\Scripts\python.exe separar.py "Mi Tema.mp3"
venv\Scripts\python.exe convertir_voz.py "Mi Tema" --modelo MariaBecerra --pitch 0
venv\Scripts\python.exe mezclar_cover.py "Mi Tema" --voz-db 1 --reverb 0.15
start "" "output\Mi Tema\06_VERSION_COVER_COMPLETO.wav"
```

## Estructura

```
song_covers/
├── instalar.bat            ← crea venv\ (solo la primera vez)
├── separar.py / .bat       ← paso 1
├── convertir_voz.py / .bat ← paso 2 (usa rvc_env + rvc_engine sin modificarlos)
├── mezclar_cover.py / .bat ← paso 3
├── _audio_utils.py         ← utilidades comunes (ffmpeg, carga, guardado)
├── config.json             ← defaults de la mezcla
├── requirements-lock.txt   ← versiones exactas del venv
├── input/                  ← tus canciones (no se suben a git)
├── output/<tema>/          ← stems, voz convertida y cover (no se suben a git)
├── models/                 ← modelos de separación (no se suben a git)
└── venv/                   ← entorno aislado (no se sube a git)
```

## Solución de problemas

- **`ERROR: No se encontro el entorno "song_covers\venv"`**: ejecutá `instalar.bat`.
- **`CUDA no disponible`**: algún paquete reinstaló un torch solo-CPU. Volvé a fijar el build CUDA:
  `venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128`
- **La voz convertida "robotiza" en notas largas**: bajá `--index-rate` (0.3–0.4) o probá `--f0-method crepe`.
- **Se oye la voz original de fondo en el cover**: los coros (`02`) pueden traer algo de la voz principal en canciones con dobles de voz. Bajá la pista con `--inst-db -2` o mezclá vos `03` con `05` usando `--voz` y un DAW.
- **Falta de memoria en la GPU con temas muy largos**: usá `--rapido` (FP16).
- **ffmpeg**: se usa el del PATH y, si no hay, el `rvc_engine\ffmpeg.exe`.
