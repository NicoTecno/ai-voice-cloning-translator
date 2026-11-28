"""
AI Voice Cloning Translator — Interfaz Gráfica
Iniciá con: chatter\Scripts\python.exe app.py
Luego abrí http://localhost:7860 en el navegador
"""
import os, sys, queue, threading, time, glob, shutil
from collections import deque
import numpy as np
import torch
import sounddevice as sd
import torchaudio.functional as AF
import gradio as gr

# ──────────────────────────────────────────────
# Constantes
# ──────────────────────────────────────────────
NLLB_CODES = {
    "en": "eng_Latn", "it": "ita_Latn", "de": "deu_Latn",
    "pt": "por_Latn", "ru": "rus_Cyrl", "fr": "fra_Latn",
    "ja": "jpn_Jpan", "zh": "zho_Hans", "ar": "arb_Arab",
    "ko": "kor_Hang", "nl": "nld_Latn", "pl": "pol_Latn",
    "tr": "tur_Latn", "sv": "swe_Latn", "hi": "hin_Deva",
}
LANG_NAMES = {
    "en": "🇬🇧 Inglés",    "it": "🇮🇹 Italiano",  "de": "🇩🇪 Alemán",
    "pt": "🇧🇷 Portugués", "ru": "🇷🇺 Ruso",       "fr": "🇫🇷 Francés",
    "ja": "🇯🇵 Japonés",   "zh": "🇨🇳 Chino",      "ar": "🇸🇦 Árabe",
    "ko": "🇰🇷 Coreano",   "nl": "🇳🇱 Holandés",   "pl": "🇵🇱 Polaco",
    "tr": "🇹🇷 Turco",     "sv": "🇸🇪 Sueco",      "hi": "🇮🇳 Hindi",
}

VOICES_DIR = "voices"
os.makedirs(VOICES_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# Estado global
# ──────────────────────────────────────────────
models_loaded = False
vad_model = asr_model = translator_tok = translator_mt = tts_model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

stop_event   = threading.Event()
worker_thread  = None
mic_thread   = None
jobs_q       = queue.Queue()

log_lines    = []
log_lock     = threading.Lock()

# Parámetros ajustables en tiempo real (se leen por referencia en los bucles)
cfg = {
    "gain":          3.0,
    "vad_threshold": 0.5,
    "silence_end":   0.5,
    "min_speech":    0.4,
    "max_speech":    12.0,
    "mic_device":    None,
    "target_lang":   "en",
    "voice_file":    "ref.wav",
    "mode":          "translate",   # "translate" | "voice_change"
}

# ──────────────────────────────────────────────
# Utilidades de log
# ──────────────────────────────────────────────
def add_log(msg: str):
    ts = time.strftime("%H:%M:%S")
    with log_lock:
        log_lines.append(f"[{ts}] {msg}")
        if len(log_lines) > 200:
            log_lines.pop(0)

def get_log() -> str:
    with log_lock:
        return "\n".join(log_lines[-40:])

# ──────────────────────────────────────────────
# Audio helpers
# ──────────────────────────────────────────────
def get_output_device():
    for i, d in enumerate(sd.query_devices()):
        if "CABLE Input" in d["name"] and d["max_output_channels"] > 0:
            return i
    return None

def get_mic_devices():
    devs = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            devs.append(f"{i}: {d['name']}")
    return devs

def list_voice_files():
    files = []
    if os.path.exists("ref.wav"):
        files.append("ref.wav")
    files += sorted(glob.glob(os.path.join(VOICES_DIR, "*.wav")))
    return files if files else ["(sin voces — grabá una primero)"]

# ──────────────────────────────────────────────
# Carga de modelos
# ──────────────────────────────────────────────
def load_models():
    global models_loaded, vad_model, asr_model, translator_tok, translator_mt, tts_model
    if models_loaded:
        return
    try:
        from silero_vad import load_silero_vad
        from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        dtype = torch.float16 if device == "cuda" else torch.float32

        add_log(f"⏳ Cargando modelos en {device.upper()}...")
        vad_model = load_silero_vad()
        add_log("✅ Silero VAD listo")

        asr_model = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-large-v3-turbo",
            torch_dtype=dtype,
            device=device,
        )
        add_log("✅ Whisper listo")

        nllb = "facebook/nllb-200-distilled-600M"
        translator_tok = AutoTokenizer.from_pretrained(nllb, src_lang="spa_Latn")
        translator_mt  = AutoModelForSeq2SeqLM.from_pretrained(nllb, torch_dtype=dtype).to(device)
        add_log("✅ NLLB-200 listo")

        tts_model = ChatterboxMultilingualTTS.from_pretrained(device=device)
        add_log("✅ Chatterbox TTS listo")

        models_loaded = True
        add_log("🚀 ¡Todos los modelos cargados! Presioná Iniciar.")
    except Exception as e:
        add_log(f"❌ Error cargando modelos: {e}")
        raise

# ──────────────────────────────────────────────
# Preparar condicionales TTS para la voz activa
# ──────────────────────────────────────────────
_active_voice_file = None
_ref_arg = {}

def prepare_voice(voice_file: str):
    global _active_voice_file, _ref_arg
    if voice_file == _active_voice_file:
        return   # ya cargada
    if not os.path.exists(voice_file):
        add_log(f"⚠️  No existe {voice_file}")
        return
    try:
        tts_model.prepare_conditionals(voice_file)
        _ref_arg = {}
        _active_voice_file = voice_file
        add_log(f"🎤 Voz cargada: {os.path.basename(voice_file)}")
    except Exception as e:
        _ref_arg = {"audio_prompt_path": voice_file}
        _active_voice_file = voice_file
        add_log(f"🎤 Voz configurada (modo fallback): {os.path.basename(voice_file)}")

# ──────────────────────────────────────────────
# Worker — procesa segmentos de audio detectados
# ──────────────────────────────────────────────
def worker_loop():
    OUT = get_output_device()
    if OUT is None:
        add_log("❌ No encuentro CABLE Input. Revisá que VB-Audio Virtual Cable esté instalado.")
        return
    OUT_SR = int(sd.query_devices(OUT)["default_samplerate"])

    while not stop_event.is_set():
        try:
            audio = jobs_q.get(timeout=0.5)
        except queue.Empty:
            continue

        t0 = time.time()
        mode        = cfg["mode"]
        target_lang = cfg["target_lang"]
        voice_file  = cfg["voice_file"]

        prepare_voice(voice_file)

        try:
            # ── 1. Transcripción (Whisper) ──
            if mode == "translate":
                result = asr_model(
                    {"raw": audio, "sampling_rate": 16000},
                    generate_kwargs={"language": "spanish", "task": "transcribe"},
                )
            else:
                # voice_change: detectar idioma automáticamente
                result = asr_model(
                    {"raw": audio, "sampling_rate": 16000},
                    generate_kwargs={"task": "transcribe"},
                )
            texto = result["text"].strip()
            if len(texto) < 2:
                continue

            # ── 2. Traducción (solo en modo translate) ──
            if mode == "translate":
                if target_lang not in NLLB_CODES:
                    add_log(f"⚠️  Idioma {target_lang} no soportado por NLLB")
                    continue
                inp = translator_tok(texto, return_tensors="pt").to(device)
                out = translator_mt.generate(
                    **inp,
                    forced_bos_token_id=translator_tok.convert_tokens_to_ids(NLLB_CODES[target_lang]),
                    max_new_tokens=200,
                    num_beams=3,
                )
                trad      = translator_tok.batch_decode(out, skip_special_tokens=True)[0]
                synth_txt = trad
                synth_lng = target_lang
                add_log(f"🗣  ES: {texto}")
                add_log(f"🌐 {target_lang.upper()}: {trad}")
            else:
                # voice_change: re-sintetizar en el idioma original
                synth_txt = texto
                synth_lng = "es"   # Chatterbox soporta español
                add_log(f"🎭 VC: {texto}")

            # ── 3. TTS + clonación de voz (Chatterbox) ──
            wav = tts_model.generate(
                synth_txt,
                language_id=synth_lng,
                cfg_weight=0,
                **_ref_arg,
            )
            a = wav.squeeze().cpu().numpy()
            pico = np.max(np.abs(a))
            if pico > 0:
                a = a / pico * 0.9
            a = AF.resample(torch.from_numpy(a), tts_model.sr, OUT_SR).numpy()
            add_log(f"⏱  {time.time() - t0:.1f}s — reproduciendo...")

            sd.play(np.column_stack([a, a]), OUT_SR, device=OUT)
            sd.wait()

        except Exception as e:
            add_log(f"❌ Error en pipeline: {e}")

# ──────────────────────────────────────────────
# Captura de micrófono
# ──────────────────────────────────────────────
def mic_loop():
    mic_idx  = cfg["mic_device"]
    MIC_SR   = int(sd.query_devices(mic_idx, "input")["default_samplerate"])
    FR       = 512
    FR_SEC   = FR / 16000

    audio_q  = queue.Queue()
    buf      = np.zeros(0, dtype=np.float32)
    pre      = deque(maxlen=6)
    speech   = []
    in_speech = False
    silence  = 0.0

    def cb(indata, frames, t, status):
        audio_q.put(indata[:, 0].copy())

    with sd.InputStream(
        samplerate=MIC_SR, channels=1, dtype="float32",
        device=mic_idx, callback=cb, blocksize=int(MIC_SR * 0.032),
    ):
        add_log("🎙️  Escuchando... (hablá en español)")
        while not stop_event.is_set():
            try:
                block = audio_q.get(timeout=0.3)
            except queue.Empty:
                continue

            gain      = cfg["gain"]
            vad_thr   = cfg["vad_threshold"]
            sil_end   = cfg["silence_end"]
            min_sp    = cfg["min_speech"]
            max_sp    = cfg["max_speech"]

            if MIC_SR != 16000:
                block = AF.resample(torch.from_numpy(block), MIC_SR, 16000).numpy()
            buf = np.concatenate([buf, np.clip(block * gain, -1, 1)])

            while len(buf) >= FR:
                frame, buf = buf[:FR], buf[FR:]
                p = vad_model(torch.from_numpy(frame), 16000).item()
                if p > vad_thr:
                    if not in_speech:
                        speech    = list(pre)
                        in_speech = True
                    silence = 0.0
                elif in_speech:
                    silence += FR_SEC

                if in_speech:
                    speech.append(frame)
                    dur = len(speech) * FR_SEC
                    if silence >= sil_end or dur >= max_sp:
                        if dur - silence >= min_sp:
                            jobs_q.put(np.concatenate(speech))
                        speech, in_speech, silence = [], False, 0.0
                        vad_model.reset_states()
                else:
                    pre.append(frame)

# ──────────────────────────────────────────────
# Acciones de la UI
# ──────────────────────────────────────────────
def start_pipeline(mode, target_lang, voice_file, gain, vad_thr, silence_end, min_sp, max_sp, mic_sel):
    global worker_thread, mic_thread

    if worker_thread and worker_thread.is_alive():
        return "⚠️  El pipeline ya está corriendo.", gr.update(interactive=False), gr.update(interactive=True)

    # Parsear índice del mic
    mic_idx = None
    if mic_sel and mic_sel.startswith(tuple("0123456789")):
        try:
            mic_idx = int(mic_sel.split(":")[0])
        except Exception:
            mic_idx = None

    # Actualizar configuración
    cfg.update({
        "mode": mode,
        "target_lang": target_lang,
        "voice_file": voice_file,
        "gain": float(gain),
        "vad_threshold": float(vad_thr),
        "silence_end": float(silence_end),
        "min_speech": float(min_sp),
        "max_speech": float(max_sp),
        "mic_device": mic_idx,
    })

    stop_event.clear()
    while not jobs_q.empty():
        try:
            jobs_q.get_nowait()
        except queue.Empty:
            break

    # Cargar modelos si no están listos
    if not models_loaded:
        add_log("⏳ Primera vez: cargando modelos (puede tardar ~2 minutos)...")
        t = threading.Thread(target=_start_after_load, args=(mode, voice_file), daemon=True)
        t.start()
    else:
        prepare_voice(voice_file)
        _launch_threads()

    return "🟢 Iniciando...", gr.update(interactive=False), gr.update(interactive=True)

def _start_after_load(mode, voice_file):
    global worker_thread, mic_thread
    try:
        load_models()
        prepare_voice(voice_file)
        _launch_threads()
    except Exception as e:
        add_log(f"❌ No se pudo iniciar: {e}")

def _launch_threads():
    global worker_thread, mic_thread
    worker_thread = threading.Thread(target=worker_loop, daemon=True)
    mic_thread    = threading.Thread(target=mic_loop, daemon=True)
    worker_thread.start()
    mic_thread.start()

def stop_pipeline():
    stop_event.set()
    add_log("🔴 Pipeline detenido.")
    return "🔴 Detenido.", gr.update(interactive=True), gr.update(interactive=False)

def refresh_voices():
    files = list_voice_files()
    return gr.update(choices=files, value=files[0] if files else None)

def refresh_mics():
    devs = get_mic_devices()
    return gr.update(choices=devs, value=devs[0] if devs else None)

def save_uploaded_voice(audio_path, name):
    if not audio_path:
        return "⚠️  No se recibió audio.", gr.update()
    name = name.strip().replace(" ", "_") or "mi_voz"
    if not name.endswith(".wav"):
        name += ".wav"
    dest = os.path.join(VOICES_DIR, name)
    shutil.copy(audio_path, dest)
    add_log(f"💾 Voz guardada como: {dest}")
    files = list_voice_files()
    return f"✅ Guardado como {name}", gr.update(choices=files, value=dest)

def record_save_voice(audio_data, name):
    """Recibe (sample_rate, numpy_array) del componente de micrófono de Gradio."""
    if audio_data is None:
        return "⚠️  No se recibió audio.", gr.update()
    import soundfile as sf
    sr, data = audio_data
    name = name.strip().replace(" ", "_") or "grabacion"
    if not name.endswith(".wav"):
        name += ".wav"
    dest = os.path.join(VOICES_DIR, name)
    sf.write(dest, data, sr)
    add_log(f"💾 Grabación guardada como: {dest}")
    files = list_voice_files()
    return f"✅ Grabado como {name}", gr.update(choices=files, value=dest)

# ──────────────────────────────────────────────
# UI — Gradio
# ──────────────────────────────────────────────
CSS = """
#log-box textarea { font-family: monospace; font-size: 12px; }
.status-box { border-radius: 8px; padding: 6px 12px; font-weight: bold; }
footer { display: none !important; }
"""

def build_ui():
    voice_files  = list_voice_files()
    mic_devices  = get_mic_devices()
    lang_choices = [(v, k) for k, v in LANG_NAMES.items()]

    with gr.Blocks(title="AI Voice Cloning Translator", css=CSS, theme=gr.themes.Soft()) as demo:

        gr.Markdown("# 🎙️ AI Voice Cloning Translator\nTraduce o cambia tu voz en tiempo real con clonación de voz.")

        with gr.Tabs():

            # ═══════════════════════════════════════
            # TAB 1 — Traducción en Tiempo Real
            # ═══════════════════════════════════════
            with gr.Tab("🌐 Traducción en Tiempo Real"):
                with gr.Row():
                    with gr.Column(scale=2):
                        lang_dd   = gr.Dropdown(
                            choices=lang_choices,
                            value="en",
                            label="Idioma de salida",
                        )
                        voice_dd  = gr.Dropdown(
                            choices=voice_files,
                            value=voice_files[0] if voice_files else None,
                            label="Voz de referencia",
                        )
                        mic_dd    = gr.Dropdown(
                            choices=mic_devices,
                            value=mic_devices[0] if mic_devices else None,
                            label="Micrófono",
                        )
                        with gr.Row():
                            btn_refresh_v = gr.Button("🔄 Actualizar voces", size="sm")
                            btn_refresh_m = gr.Button("🔄 Actualizar mics",  size="sm")

                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ Parámetros de captura")
                        gain_sl     = gr.Slider(1.0, 6.0, value=3.0,  step=0.5, label="Ganancia del mic")
                        vad_sl      = gr.Slider(0.1, 0.9, value=0.5,  step=0.1, label="Sensibilidad VAD")
                        sil_sl      = gr.Slider(0.2, 2.0, value=0.5,  step=0.1, label="Silencio de corte (s)")
                        min_sp_sl   = gr.Slider(0.1, 2.0, value=0.4,  step=0.1, label="Mínimo de habla (s)")
                        max_sp_sl   = gr.Slider(3.0, 20.0, value=12.0, step=1.0, label="Máximo de frase (s)")

                with gr.Row():
                    btn_start_t = gr.Button("▶️  Iniciar Traducción", variant="primary",  size="lg")
                    btn_stop_t  = gr.Button("⏹  Detener",             variant="stop",     size="lg", interactive=False)

                status_t = gr.Textbox(label="Estado", value="🔴 Detenido.", interactive=False, elem_id="status-t")
                log_t    = gr.Textbox(label="Transcripciones y traducciones", lines=14,
                                      interactive=False, elem_id="log-box", every=1.5,
                                      value=get_log)

                btn_start_t.click(
                    fn=lambda lang, voice, gain, vad, sil, mn, mx, mic:
                        start_pipeline("translate", lang, voice, gain, vad, sil, mn, mx, mic),
                    inputs=[lang_dd, voice_dd, gain_sl, vad_sl, sil_sl, min_sp_sl, max_sp_sl, mic_dd],
                    outputs=[status_t, btn_start_t, btn_stop_t],
                )
                btn_stop_t.click(
                    fn=stop_pipeline,
                    outputs=[status_t, btn_start_t, btn_stop_t],
                )

            # ═══════════════════════════════════════
            # TAB 2 — Cambio de Voz
            # ═══════════════════════════════════════
            with gr.Tab("🎭 Cambio de Voz"):
                gr.Markdown(
                    "Tu voz entra por el micrófono, Whisper la transcribe, "
                    "y Chatterbox la re-sintetiza con la voz de referencia elegida. "
                    "**Ideal para sonar como Messi, Morgan Freeman, etc.**"
                )
                with gr.Row():
                    with gr.Column(scale=2):
                        voice_dd_vc = gr.Dropdown(
                            choices=voice_files,
                            value=voice_files[0] if voice_files else None,
                            label="Voz de referencia",
                        )
                        mic_dd_vc   = gr.Dropdown(
                            choices=mic_devices,
                            value=mic_devices[0] if mic_devices else None,
                            label="Micrófono",
                        )
                        with gr.Row():
                            btn_rv_vc = gr.Button("🔄 Actualizar voces", size="sm")
                            btn_rm_vc = gr.Button("🔄 Actualizar mics",  size="sm")
                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ Parámetros")
                        gain_vc   = gr.Slider(1.0, 6.0, value=3.0,  step=0.5, label="Ganancia del mic")
                        vad_vc    = gr.Slider(0.1, 0.9, value=0.5,  step=0.1, label="Sensibilidad VAD")
                        sil_vc    = gr.Slider(0.2, 2.0, value=0.5,  step=0.1, label="Silencio de corte (s)")
                        mn_vc     = gr.Slider(0.1, 2.0, value=0.4,  step=0.1, label="Mínimo de habla (s)")
                        mx_vc     = gr.Slider(3.0, 20.0, value=12.0, step=1.0, label="Máximo de frase (s)")

                with gr.Row():
                    btn_start_vc = gr.Button("▶️  Iniciar Voice Changer", variant="primary", size="lg")
                    btn_stop_vc  = gr.Button("⏹  Detener",                variant="stop",    size="lg", interactive=False)

                status_vc = gr.Textbox(label="Estado", value="🔴 Detenido.", interactive=False)
                log_vc    = gr.Textbox(label="Log", lines=14, interactive=False,
                                       elem_id="log-box", every=1.5, value=get_log)

                btn_start_vc.click(
                    fn=lambda voice, gain, vad, sil, mn, mx, mic:
                        start_pipeline("voice_change", "es", voice, gain, vad, sil, mn, mx, mic),
                    inputs=[voice_dd_vc, gain_vc, vad_vc, sil_vc, mn_vc, mx_vc, mic_dd_vc],
                    outputs=[status_vc, btn_start_vc, btn_stop_vc],
                )
                btn_stop_vc.click(
                    fn=stop_pipeline,
                    outputs=[status_vc, btn_start_vc, btn_stop_vc],
                )

            # ═══════════════════════════════════════
            # TAB 3 — Gestión de Voces
            # ═══════════════════════════════════════
            with gr.Tab("🗂️ Mis Voces"):
                gr.Markdown(
                    "Administrá tus voces de referencia. "
                    "Podés grabar directamente desde el navegador o subir un .wav ya grabado.\n\n"
                    "**Consejos para un buen audio:** 20-60 segundos, lugar silencioso, "
                    "sin música de fondo, volumen constante."
                )
                with gr.Row():
                    # ── Grabación desde el navegador ──
                    with gr.Column():
                        gr.Markdown("### 🎙️ Grabar desde el navegador")
                        mic_rec  = gr.Audio(sources=["microphone"], type="numpy", label="Grabá tu voz")
                        name_rec = gr.Textbox(value="mi_voz", label="Nombre del archivo (sin extensión)")
                        btn_save_rec = gr.Button("💾 Guardar grabación", variant="primary")
                        out_rec  = gr.Textbox(label="Resultado", interactive=False)

                    # ── Subir archivo ──
                    with gr.Column():
                        gr.Markdown("### 📁 Subir archivo .wav")
                        file_up  = gr.Audio(sources=["upload"], type="filepath", label="Subí tu .wav")
                        name_up  = gr.Textbox(value="voz_subida", label="Nombre del archivo (sin extensión)")
                        btn_save_up = gr.Button("💾 Guardar archivo", variant="primary")
                        out_up   = gr.Textbox(label="Resultado", interactive=False)

                gr.Markdown("---")
                gr.Markdown("### 📋 Voces disponibles")
                voice_list_md = gr.Textbox(
                    value=lambda: "\n".join(list_voice_files()),
                    label="Archivos en voices/ y ref.wav",
                    interactive=False,
                    every=3,
                )

                # Selector unificado para elegir la voz activa desde este tab
                voice_active = gr.Dropdown(
                    choices=voice_files,
                    value=voice_files[0] if voice_files else None,
                    label="Voz activa (se usará al iniciar)",
                )
                btn_set_active = gr.Button("✅ Establecer como voz activa", variant="secondary")
                active_out     = gr.Textbox(label="", interactive=False)

                btn_save_rec.click(
                    fn=record_save_voice,
                    inputs=[mic_rec, name_rec],
                    outputs=[out_rec, voice_dd],  # actualiza el dropdown del tab 1
                )
                btn_save_up.click(
                    fn=save_uploaded_voice,
                    inputs=[file_up, name_up],
                    outputs=[out_up, voice_dd],
                )
                btn_set_active.click(
                    fn=lambda v: (f"✅ Voz activa: {v}", gr.update(value=v), gr.update(value=v)),
                    inputs=[voice_active],
                    outputs=[active_out, voice_dd, voice_dd_vc],
                )

            # ═══════════════════════════════════════
            # TAB 4 — Ayuda y Configuración
            # ═══════════════════════════════════════
            with gr.Tab("ℹ️ Ayuda"):
                gr.Markdown("""
## Cómo usar la aplicación

### Configuración inicial (una sola vez)
1. **Grabá tu voz** en la pestaña "Mis Voces" (o subí un .wav de otra persona).
2. Para clonar la voz de alguien famoso (ej: Messi), buscá una entrevista en YouTube con buena calidad de audio, extraé el audio con un conversor online y subílo.

### Modo Traducción
1. Elegí el **idioma de salida** (inglés, italiano, etc.)
2. Seleccioná la **voz de referencia** (la voz que se escuchará traducida)
3. Elegí tu **micrófono**
4. Presioná **Iniciar Traducción**
5. Hablá en **español** — la app detecta automáticamente cuando hablás y cuando parás
6. En Discord/Meet, configurá **CABLE Output** como micrófono de entrada

### Modo Voice Changer
- Lo mismo, pero tu voz se re-sintetiza en español con la voz elegida.
- Útil para usar "la voz de Messi" hablando normalmente.

### Parámetros
| Parámetro | Qué hace |
|---|---|
| Ganancia del mic | Amplifica el micrófono. Bajar si hay distorsión. |
| Sensibilidad VAD | Qué tan "activo" tiene que ser el audio para detectarlo como voz. Subir si capta ruido. |
| Silencio de corte | Cuántos segundos de silencio para cortar una frase. |
| Mínimo de habla | Segmentos más cortos se descartan (evita ruidos). |
| Máximo de frase | Corte forzado si la frase es muy larga. |

### Latencia esperada
- Primera frase: ~10-15 segundos (calentamiento de la GPU)
- Frases siguientes: ~3-6 segundos (depende de la GPU y el largo de la frase)

### Requisitos
- GPU NVIDIA con CUDA
- VB-Audio Virtual Cable instalado
""")

        # ── Refresh handlers compartidos ──
        btn_refresh_v.click(fn=refresh_voices, outputs=[voice_dd])
        btn_refresh_m.click(fn=refresh_mics,   outputs=[mic_dd])
        btn_rv_vc.click(fn=refresh_voices,     outputs=[voice_dd_vc])
        btn_rm_vc.click(fn=refresh_mics,       outputs=[mic_dd_vc])

    return demo


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    add_log("🔧 Iniciando AI Voice Cloning Translator...")
    add_log(f"💻 GPU disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        add_log(f"🖥️  {torch.cuda.get_device_name(0)}")
    add_log("📂 Voces disponibles: " + ", ".join(list_voice_files()))

    demo = build_ui()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,       # abre el navegador automáticamente
        show_error=True,
    )
