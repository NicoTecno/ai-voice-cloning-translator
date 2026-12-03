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
    "es": "🇪🇸 Español",   "en": "🇬🇧 Inglés",    "it": "🇮🇹 Italiano",
    "de": "🇩🇪 Alemán",    "pt": "🇧🇷 Portugués", "ru": "🇷🇺 Ruso",
    "fr": "🇫🇷 Francés",   "ja": "🇯🇵 Japonés",   "zh": "🇨🇳 Chino",
    "ar": "🇸🇦 Árabe",     "ko": "🇰🇷 Coreano",   "nl": "🇳🇱 Holandés",
    "pl": "🇵🇱 Polaco",    "tr": "🇹🇷 Turco",     "sv": "🇸🇪 Sueco",
    "hi": "🇮🇳 Hindi",
}

VOICES_DIR = "voices"
os.makedirs(VOICES_DIR, exist_ok=True)

MOOD_PRESETS = {
    "😐 Neutro / Natural":               {"exaggeration": 0.50, "cfg_weight": 0.30, "temperature": 0.75},
    "😄 Alegre / Expresivo":             {"exaggeration": 0.85, "cfg_weight": 0.45, "temperature": 0.85},
    "🤩 Eufórico / Muy dramático":       {"exaggeration": 1.25, "cfg_weight": 0.50, "temperature": 0.95},
    "😔 Calmado / Triste / Serio":       {"exaggeration": 0.20, "cfg_weight": 0.25, "temperature": 0.60},
    "🌐 Traducción limpia (sin acento)": {"exaggeration": 0.50, "cfg_weight": 0.00, "temperature": 0.75},
}

# ──────────────────────────────────────────────
# Estado global
# ──────────────────────────────────────────────
models_loaded = False
vad_model = asr_model = translator_tok = translator_mt = tts_model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

stop_event   = threading.Event()
mic_paused   = threading.Event()   # cuando está set, el mic ignora audio
worker_thread  = None
mic_thread   = None
jobs_q       = queue.Queue()
tts_lock     = threading.Lock()    # evita que el worker y el TTS directo se pisen
last_audio_lock = threading.Lock()
last_audio   = {"data": None, "sr": None, "label": ""}  # último audio generado (solo en RAM)

log_lines    = []
log_lock     = threading.Lock()

# Parámetros ajustables en tiempo real (se leen por referencia en los bucles)
cfg = {
    "gain":            3.0,
    "vad_threshold":   0.5,
    "silence_end":     0.5,
    "min_speech":      0.4,
    "max_speech":      12.0,
    "mic_device":      None,
    "target_lang":     "en",
    "voice_file":      "ref.wav",
    "mode":            "translate",   # "translate" | "voice_change"
    "monitor_enabled": False,
    "monitor_device":  None,
    "exaggeration":    0.50,
    "cfg_weight":      0.00,
    "temperature":     0.75,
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

def get_monitor_devices():
    devs = ["Predeterminado de Windows"]
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] > 0 and "CABLE" not in d["name"]:
            devs.append(f"{i}: {d['name']}")
    return devs

def parse_device_idx(sel):
    if sel and sel.startswith(tuple("0123456789")):
        try:
            return int(sel.split(":")[0])
        except Exception:
            return None
    return None

def play_audio_to_device(audio_mono: np.ndarray, src_sr: int, device_idx):
    """Reproduce un array mono en el dispositivo indicado usando su propio OutputStream."""
    info = sd.query_devices(device_idx, "output")
    dev_sr = int(info["default_samplerate"])
    ch = min(2, int(info["max_output_channels"]))
    a = audio_mono
    if src_sr != dev_sr:
        a = AF.resample(torch.from_numpy(a), src_sr, dev_sr).numpy()
    if ch == 2:
        data = np.column_stack([a, a]).astype(np.float32)
    else:
        data = a.reshape(-1, 1).astype(np.float32)
    with sd.OutputStream(samplerate=dev_sr, device=device_idx, channels=ch, dtype="float32") as stream:
        stream.write(data)

def _play_mono(a: np.ndarray, sr: int, out_idx: int):
    """Reproduce un array mono por CABLE Input y, si está activo, por el monitor local."""
    with tts_lock:
        mon_thread = None
        if cfg["monitor_enabled"]:
            mon_dev = cfg["monitor_device"]
            mon_thread = threading.Thread(
                target=play_audio_to_device,
                args=(a, sr, mon_dev),
                daemon=True,
            )
            mon_thread.start()
        play_audio_to_device(a, sr, out_idx)
        if mon_thread is not None:
            mon_thread.join()

def play_generated_audio(wav_tensor, out_idx: int, label: str = "", play_now: bool = True):
    """Normaliza, guarda en RAM y reproduce por CABLE Input (y monitor local si está activo)."""
    a = wav_tensor.squeeze().cpu().numpy()
    pico = np.max(np.abs(a))
    if pico > 0:
        a = a / pico * 0.9

    with last_audio_lock:
        last_audio["data"]  = a.copy()
        last_audio["sr"]    = tts_model.sr
        last_audio["label"] = label

    if play_now:
        _play_mono(a, tts_model.sr, out_idx)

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
                exaggeration=float(cfg["exaggeration"]),
                cfg_weight=float(cfg["cfg_weight"]),
                temperature=float(cfg["temperature"]),
                **_ref_arg,
            )
            add_log(f"⏱  {time.time() - t0:.1f}s — reproduciendo...")
            play_generated_audio(wav, OUT, label=synth_txt[:50])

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

            # ── Pausa del micrófono ──
            if mic_paused.is_set():
                continue   # descarta el audio sin procesar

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
    mic_paused.clear()   # resetear pausa al detener
    add_log("🔴 Pipeline detenido.")
    return "🔴 Detenido.", gr.update(interactive=True), gr.update(interactive=False)

def refresh_voices():
    files = list_voice_files()
    return gr.update(choices=files, value=files[0] if files else None)

def refresh_mics():
    devs = get_mic_devices()
    return gr.update(choices=devs, value=devs[0] if devs else None)

def refresh_monitors():
    devs = get_monitor_devices()
    return gr.update(choices=devs, value=devs[0] if devs else None)

def update_monitor(enabled: bool, dev_sel: str):
    """Activa/desactiva el monitoreo local en tiempo real."""
    cfg["monitor_enabled"] = bool(enabled)
    cfg["monitor_device"]  = parse_device_idx(dev_sel)
    estado = "activado" if enabled else "desactivado"
    add_log(f"🎧 Monitoreo local {estado} ({dev_sel or 'Predeterminado'})")
    return gr.update(value=enabled), gr.update(value=dev_sel)

def apply_mood_preset(preset_name: str):
    """Aplica un preset de ánimo/estilo y sincroniza los controles entre tabs."""
    p = MOOD_PRESETS.get(preset_name)
    if not p:
        return (gr.update(),) * 7
    cfg["exaggeration"] = p["exaggeration"]
    cfg["cfg_weight"]   = p["cfg_weight"]
    cfg["temperature"]  = p["temperature"]
    add_log(f"🎨 Estilo aplicado: {preset_name} (exag={p['exaggeration']}, cfg={p['cfg_weight']}, temp={p['temperature']})")
    return (
        gr.update(value=preset_name),
        gr.update(value=p["exaggeration"]),
        gr.update(value=p["cfg_weight"]),
        gr.update(value=p["temperature"]),
        gr.update(value=p["exaggeration"]),
        gr.update(value=p["cfg_weight"]),
        gr.update(value=p["temperature"]),
    )

def update_tts_params(exag: float, cfg_w: float, temp: float):
    """Actualiza parámetros de clonación en tiempo real y sincroniza el otro tab."""
    cfg["exaggeration"] = float(exag)
    cfg["cfg_weight"]   = float(cfg_w)
    cfg["temperature"]  = float(temp)
    return gr.update(value=exag), gr.update(value=cfg_w), gr.update(value=temp)

def replay_last_audio():
    """Reproduce desde RAM el último audio generado por CABLE Input (sin volver a sintetizar)."""
    with last_audio_lock:
        data  = last_audio["data"]
        sr    = last_audio["sr"]
        label = last_audio["label"]
    if data is None:
        return "⚠️  Todavía no hay ningún audio en RAM."
    OUT = get_output_device()
    if OUT is None:
        return "❌ No encuentro CABLE Input."

    def _run():
        try:
            add_log(f"🔁 Reenviando desde RAM: {label or 'último audio'}")
            _play_mono(data, sr, OUT)
            add_log("✅ Reenvío finalizado.")
        except Exception as e:
            add_log(f"❌ Error reenviando audio: {e}")

    threading.Thread(target=_run, daemon=True).start()
    dur = len(data) / sr
    return f"🔊 Reproduciendo ({dur:.1f}s): {label or 'último audio'}"

def toggle_mic_pause():
    """Pausa o reanuda la captura del micrófono sin detener el pipeline."""
    if not (worker_thread and worker_thread.is_alive()):
        return "⚠️  Iniciá el pipeline primero.", gr.update()
    if mic_paused.is_set():
        mic_paused.clear()
        add_log("▶️  Micrófono reanudado.")
        return "🎙️  Micrófono activo", gr.update(value="⏸  Pausar micrófono", variant="secondary")
    else:
        mic_paused.set()
        add_log("⏸  Micrófono pausado (el pipeline sigue corriendo).")
        return "⏸  Micrófono pausado", gr.update(value="▶️  Reanudar micrófono", variant="primary")

def speak_text(text: str, voice_file: str, language: str, only_ram: bool = False):
    """Sintetiza texto directamente con la voz elegida, sin pasar por micrófono."""
    if not text or not text.strip():
        return "⚠️  Escribí algo primero."
    if not models_loaded:
        return "⚠️  Los modelos no están cargados. Iniciá el pipeline primero."
    OUT = get_output_device()
    if OUT is None:
        return "❌ No encuentro CABLE Input."

    def _run():
        try:
            txt = text.strip()
            add_log(f"💬 TTS directo [{language}]: {txt}")
            prepare_voice(voice_file)
            wav = tts_model.generate(
                txt,
                language_id=language,
                exaggeration=float(cfg["exaggeration"]),
                cfg_weight=float(cfg["cfg_weight"]),
                temperature=float(cfg["temperature"]),
                **_ref_arg,
            )
            play_generated_audio(wav, OUT, label=txt[:50], play_now=not only_ram)
            if only_ram:
                add_log("🧠 Audio listo en RAM (usá 'Reproducir último audio' cuando grabes).")
            else:
                add_log("✅ TTS directo finalizado.")
        except Exception as e:
            add_log(f"❌ Error en TTS directo: {e}")

    threading.Thread(target=_run, daemon=True).start()
    return "🧠 Generando en RAM..." if only_ram else "⏳ Sintetizando..."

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
# RVC en Tiempo Real — estado y funciones
# ──────────────────────────────────────────────
import subprocess as _subprocess

RVC_ENV_PYTHON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rvc_env", "Scripts", "python.exe")
RVC_RUNNER     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rvc_realtime_runner.py")

rvc_process    = None
rvc_log_lines  = []
rvc_log_lock   = threading.Lock()

def list_rvc_models():
    models = []
    for base in ["rvc_models", os.path.join("rvc_engine", "logs")]:
        models += glob.glob(os.path.join(base, "**", "*.pth"), recursive=True)
        for pth in glob.glob(os.path.join(base, "**", "*.pth"), recursive=True):
            fname = os.path.basename(pth)
            # Descartar archivos temporales del discriminador/generador crudos (no son modelos para inferencia)
            if fname.startswith(("D_", "G_")) and fname[2:3].isdigit():
                continue
            models.append(pth)
    return sorted(models) if models else ["(ningún modelo — entrenalo con start_rvc_trainer.bat)"]

def list_rvc_indexes():
    indexes = ["(ninguno)"]
    for base in ["rvc_models", os.path.join("rvc_engine", "logs")]:
        indexes += glob.glob(os.path.join(base, "**", "*.index"), recursive=True)
    return sorted(indexes)

def get_rvc_log() -> str:
    with rvc_log_lock:
        return "\n".join(rvc_log_lines[-40:])

def add_rvc_log(msg: str):
    ts = time.strftime("%H:%M:%S")
    with rvc_log_lock:
        rvc_log_lines.append(f"[{ts}] {msg}")
        if len(rvc_log_lines) > 200:
            rvc_log_lines.pop(0)

def _rvc_read_stdout(proc):
    for line in iter(proc.stdout.readline, ''):
        line = line.rstrip()
        if line:
            add_rvc_log(line)
    add_rvc_log("🔴 Proceso RVC terminó.")

def start_rvc(model, index, mic_sel, f0_method, pitch, index_rate, protect, block_time, input_gain, mon_enabled, mon_dev_sel):
    global rvc_process
    if rvc_process and rvc_process.poll() is None:
        return "⚠️ RVC ya está corriendo.", gr.update(interactive=False), gr.update(interactive=True)
    if not model or "(ningún modelo" in model:
        return "❌ Seleccioná un modelo .pth primero.", gr.update(interactive=True), gr.update(interactive=False)
    if not os.path.exists(RVC_ENV_PYTHON):
        return "❌ No se encontró rvc_env\\Scripts\\python.exe — instalalo primero.", gr.update(interactive=True), gr.update(interactive=False)
    if not os.path.exists(RVC_RUNNER):
        return "❌ No se encontró rvc_realtime_runner.py.", gr.update(interactive=True), gr.update(interactive=False)

    mic_idx = parse_device_idx(mic_sel)
    if mic_idx is None:
        mic_idx = -1

    mon_idx = parse_device_idx(mon_dev_sel)
    if mon_idx is None:
        mon_idx = -1

    cmd = [
        RVC_ENV_PYTHON, RVC_RUNNER,
        "--model",       model,
        "--mic",         str(mic_idx),
        "--pitch",       str(int(pitch)),
        "--index-rate",  str(index_rate),
        "--protect",     str(protect),
        "--block-time",  str(block_time),
        "--f0-method",   f0_method,
        "--input-gain",  str(input_gain),
    ]
    if index and index != "(ninguno)" and os.path.exists(index):
        cmd += ["--index", index]
    if mon_enabled:
        cmd += ["--monitor-enable"]
        if mon_idx >= 0:
            cmd += ["--monitor-dev", str(mon_idx)]

    add_rvc_log(f"🚀 Iniciando RVC: modelo={os.path.basename(model)}, pitch={int(pitch)}, f0={f0_method}")
    try:
        rvc_process = _subprocess.Popen(
            cmd,
            stdout=_subprocess.PIPE,
            stderr=_subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
    except Exception as e:
        add_rvc_log(f"❌ Error al lanzar proceso: {e}")
        return f"❌ {e}", gr.update(interactive=True), gr.update(interactive=False)

    threading.Thread(target=_rvc_read_stdout, args=(rvc_process,), daemon=True).start()
    return "🟢 RVC iniciando...", gr.update(interactive=False), gr.update(interactive=True)

def stop_rvc():
    global rvc_process
    if rvc_process and rvc_process.poll() is None:
        rvc_process.terminate()
        add_rvc_log("⏹ RVC detenido por el usuario.")
        return "🔴 Detenido.", gr.update(interactive=True), gr.update(interactive=False)
    return "🔴 Ya estaba detenido.", gr.update(interactive=True), gr.update(interactive=False)

def refresh_rvc_models():
    m = list_rvc_models()
    return gr.update(choices=m, value=m[0])

def refresh_rvc_indexes():
    i = list_rvc_indexes()
    return gr.update(choices=i, value=i[0])

# ──────────────────────────────────────────────
# UI — Gradio
# ──────────────────────────────────────────────
CSS = """
#log-box textarea { font-family: monospace; font-size: 12px; }
.status-box { border-radius: 8px; padding: 6px 12px; font-weight: bold; }
footer { display: none !important; }
"""

def build_ui():
    voice_files      = list_voice_files()
    mic_devices      = get_mic_devices()
    monitor_devices  = get_monitor_devices()
    lang_choices     = [(v, k) for k, v in LANG_NAMES.items() if k in NLLB_CODES]
    tts_lang_choices = [(v, k) for k, v in LANG_NAMES.items()]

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
                        with gr.Row():
                            mon_chk_t = gr.Checkbox(
                                value=False,
                                label="🎧 Escuchar monitoreo en vivo (como te escuchan en llamada)",
                            )
                            mon_dd_t = gr.Dropdown(
                                choices=monitor_devices,
                                value=monitor_devices[0] if monitor_devices else None,
                                label="Auriculares / Parlantes",
                            )

                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ Parámetros de captura")
                        gain_sl     = gr.Slider(1.0, 6.0, value=3.0,  step=0.5, label="Ganancia del mic")
                        vad_sl      = gr.Slider(0.1, 0.9, value=0.5,  step=0.1, label="Sensibilidad VAD")
                        sil_sl      = gr.Slider(0.2, 2.0, value=0.5,  step=0.1, label="Silencio de corte (s)")
                        min_sp_sl   = gr.Slider(0.1, 2.0, value=0.4,  step=0.1, label="Mínimo de habla (s)")
                        max_sp_sl   = gr.Slider(3.0, 20.0, value=12.0, step=1.0, label="Máximo de frase (s)")

                with gr.Accordion("🎨 Estilo, Ánimo y Clonación (en vivo)", open=False):
                    with gr.Row():
                        mood_dd_t = gr.Dropdown(
                            choices=list(MOOD_PRESETS.keys()),
                            value="🌐 Traducción limpia (sin acento)",
                            label="Preset de ánimo / estilo",
                        )
                        exag_sl_t = gr.Slider(0.0, 1.5, value=0.50, step=0.05, label="Expresividad (exaggeration)")
                        cfg_sl_t  = gr.Slider(0.0, 1.0, value=0.00, step=0.05, label="Fidelidad a voz (cfg_weight)")
                        temp_sl_t = gr.Slider(0.2, 1.2, value=0.75, step=0.05, label="Variabilidad (temperature)")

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
                        with gr.Row():
                            mon_chk_vc = gr.Checkbox(
                                value=False,
                                label="🎧 Escuchar monitoreo en vivo (como te escuchan en llamada)",
                            )
                            mon_dd_vc = gr.Dropdown(
                                choices=monitor_devices,
                                value=monitor_devices[0] if monitor_devices else None,
                                label="Auriculares / Parlantes",
                            )
                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ Parámetros")
                        gain_vc   = gr.Slider(1.0, 6.0, value=3.0,  step=0.5, label="Ganancia del mic")
                        vad_vc    = gr.Slider(0.1, 0.9, value=0.5,  step=0.1, label="Sensibilidad VAD")
                        sil_vc    = gr.Slider(0.2, 2.0, value=0.5,  step=0.1, label="Silencio de corte (s)")
                        mn_vc     = gr.Slider(0.1, 2.0, value=0.4,  step=0.1, label="Mínimo de habla (s)")
                        mx_vc     = gr.Slider(3.0, 20.0, value=12.0, step=1.0, label="Máximo de frase (s)")

                with gr.Accordion("🎨 Estilo, Ánimo y Clonación (en vivo)", open=True):
                    with gr.Row():
                        mood_dd_vc = gr.Dropdown(
                            choices=list(MOOD_PRESETS.keys()),
                            value="😐 Neutro / Natural",
                            label="Preset de ánimo / estilo",
                        )
                        exag_sl_vc = gr.Slider(0.0, 1.5, value=0.50, step=0.05, label="Expresividad (exaggeration)")
                        cfg_sl_vc  = gr.Slider(0.0, 1.0, value=0.00, step=0.05, label="Fidelidad a voz (cfg_weight)")
                        temp_sl_vc = gr.Slider(0.2, 1.2, value=0.75, step=0.05, label="Variabilidad (temperature)")

                with gr.Row():
                    btn_start_vc = gr.Button("▶️  Iniciar Voice Changer", variant="primary", size="lg")
                    btn_stop_vc  = gr.Button("⏹  Detener",                variant="stop",    size="lg", interactive=False)

                # ── Pausa del micrófono ──
                with gr.Row():
                    btn_pause_vc = gr.Button("⏸  Pausar micrófono", variant="secondary", size="sm")
                    pause_status = gr.Textbox(value="", label="", interactive=False, scale=3,
                                              placeholder="Estado del micrófono...")

                status_vc = gr.Textbox(label="Estado", value="🔴 Detenido.", interactive=False)
                log_vc    = gr.Textbox(label="Log", lines=8, interactive=False,
                                       elem_id="log-box", every=1.5, value=get_log)

                gr.Markdown("---")
                gr.Markdown("### 💬 Hablar texto directamente con la voz elegida")
                gr.Markdown(
                    "Escribí lo que querés que diga la voz seleccionada. "
                    "Funciona aunque el micrófono esté pausado — los modelos deben estar cargados."
                )
                with gr.Row():
                    tts_lang_vc = gr.Dropdown(
                        choices=tts_lang_choices,
                        value="es",
                        label="Idioma del texto",
                        scale=1,
                    )
                    tts_text_vc = gr.Textbox(
                        placeholder='Ej: "Gracias amigos, es un placer estar acá."',
                        label="Texto a sintetizar",
                        lines=2,
                        scale=4,
                    )
                with gr.Row():
                    btn_speak_vc     = gr.Button("🔊 Hablar ahora", variant="primary")
                    btn_cache_vc     = gr.Button("🧠 Preparar en RAM (sin reproducir)", variant="secondary")
                    btn_replay_vc    = gr.Button("🔁 Enviar último audio al mic virtual", variant="secondary")
                speak_out_vc = gr.Textbox(label="Estado TTS / RAM", interactive=False)

                # ── Handlers Tab 2 ──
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
                btn_pause_vc.click(
                    fn=toggle_mic_pause,
                    outputs=[pause_status, btn_pause_vc],
                )
                btn_speak_vc.click(
                    fn=lambda t, v, l: speak_text(t, v, l, only_ram=False),
                    inputs=[tts_text_vc, voice_dd_vc, tts_lang_vc],
                    outputs=[speak_out_vc],
                )
                btn_cache_vc.click(
                    fn=lambda t, v, l: speak_text(t, v, l, only_ram=True),
                    inputs=[tts_text_vc, voice_dd_vc, tts_lang_vc],
                    outputs=[speak_out_vc],
                )
                btn_replay_vc.click(
                    fn=replay_last_audio,
                    outputs=[speak_out_vc],
                )

            # ═══════════════════════════════════════
            # TAB 3 — RVC en Tiempo Real
            # ═══════════════════════════════════════
            with gr.Tab("🎙️ RVC en Tiempo Real"):
                gr.Markdown(
                    "## 🎙️ RVC v2 — Conversión de voz ultra-realista\n\n"
                    "Audio→Audio en tiempo real con modelos **RVC v2 entrenados** (Messi, Goku, etc.).\n\n"
                    "**Latencia real: ~150–400 ms** | Preserva risas, gritos y entonación natural.\n\n"
                    "> ⚠️ Requiere un modelo `.pth` entrenado. Si no tenés uno, seguí las instrucciones al final."
                )
                with gr.Row():
                    with gr.Column(scale=2):
                        rvc_model_dd = gr.Dropdown(
                            choices=list_rvc_models(),
                            label="🧠 Modelo RVC (.pth)",
                            info="Seleccioná el modelo de la voz a aplicar",
                        )
                        rvc_index_dd = gr.Dropdown(
                            choices=list_rvc_indexes(),
                            value="(ninguno)",
                            label="📂 Index FAISS (.index) — mejora fidelidad del timbre",
                            info="Opcional pero muy recomendado si existe junto al .pth",
                        )
                        rvc_mic_dd = gr.Dropdown(
                            choices=mic_devices,
                            value=mic_devices[0] if mic_devices else None,
                            label="🎤 Micrófono de entrada",
                        )
                        with gr.Row():
                            btn_refresh_rvc_m   = gr.Button("🔄 Modelos",  size="sm")
                            btn_refresh_rvc_i   = gr.Button("🔄 Indexes",  size="sm")
                            btn_refresh_rvc_mic = gr.Button("🔄 Mics",     size="sm")
                        with gr.Row():
                            rvc_mon_chk = gr.Checkbox(
                                value=False,
                                label="🎧 Monitoreo local (escucharte a vos mismo con la voz aplicada)",
                            )
                            rvc_mon_dd = gr.Dropdown(
                                choices=monitor_devices,
                                value=monitor_devices[0] if monitor_devices else None,
                                label="Auriculares / Parlantes para monitoreo",
                            )

                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ Parámetros RVC")
                        rvc_f0 = gr.Radio(
                            ["fcpe", "rmvpe"],
                            value="fcpe",
                            label="F0 method",
                            info="fcpe = rápido (~150 ms) | rmvpe = más preciso (~250 ms)",
                        )
                        rvc_pitch = gr.Slider(
                            -12, 12, value=0, step=1,
                            label="🎵 Tono (semitonos)",
                            info="-12 voz grave, 0 sin cambio, +12 voz aguda",
                        )
                        rvc_idxrate = gr.Slider(
                            0.0, 1.0, value=0.75, step=0.05,
                            label="📊 Index rate (fidelidad al timbre del modelo)",
                            info="Más alto = más parecido al modelo, menos a tu voz",
                        )
                        rvc_protect = gr.Slider(
                            0.0, 0.5, value=0.33, step=0.01,
                            label="🛡️ Protect (preservar consonantes y sibilantes)",
                            info="0.33 es un buen balance. Bajar si suena robótico.",
                        )
                        rvc_block = gr.Slider(
                            0.10, 1.0, value=0.35, step=0.05,
                            label="⏱️ Block time en segundos (latencia vs estabilidad)",
                            info="Menor = menos latencia pero más inestable",
                        )
                        rvc_ingain = gr.Slider(
                            0.5, 4.0, value=1.0, step=0.1,
                            label="🔊 Ganancia de entrada del micrófono",
                        )

                with gr.Row():
                    btn_start_rvc = gr.Button("▶️  Iniciar RVC", variant="primary", size="lg")
                    btn_stop_rvc  = gr.Button("⏹  Detener",      variant="stop",    size="lg", interactive=False)

                rvc_status = gr.Textbox(label="Estado", value="🔴 Detenido.", interactive=False)
                rvc_log    = gr.Textbox(
                    label="📋 Log RVC en tiempo real",
                    lines=12,
                    interactive=False,
                    every=1.5,
                    value=get_rvc_log,
                )

                gr.Markdown("""---
### 📋 Cómo entrenar tu primer modelo (Messi, Goku, etc.)

| Paso | Acción |
|------|--------|
| 1 | Conseguí audios **limpios** (sin música de fondo) de la persona — 10 a 30 min en total |
| 2 | Ponelos en `datasets/nombre_voz/` (ej: `datasets/messi/clip1.wav`, `clip2.wav`...) |
| 3 | Ejecutá **`start_rvc_trainer.bat`** → se abre Applio en el navegador |
| 4 | En Applio → pestaña **Train**: `Model Name = messi`, `Dataset = ../datasets/messi`, epochs = 150–300 |
| 5 | Cuando termine, el modelo queda en `rvc_engine/logs/messi/`. Copialo a `rvc_models/messi/` |
| 6 | Volvé acá, hacé clic en **🔄 Modelos** y seleccionalo |

> 💡 **Tip:** Con solo 5–10 minutos de audio limpio ya obtenés resultados muy buenos. 30 minutos es ideal para voz ultra-realista.

> 🎯 **Calidad de audio:** La clave no es la cantidad sino la **limpieza**. Sin música, sin ruido de fondo, micrófono cerca. Una entrevista en estudio vale más que horas de audio de baja calidad.
""")

                # ── Handlers Tab 3 RVC ──
                btn_start_rvc.click(
                    fn=start_rvc,
                    inputs=[rvc_model_dd, rvc_index_dd, rvc_mic_dd, rvc_f0,
                            rvc_pitch, rvc_idxrate, rvc_protect, rvc_block,
                            rvc_ingain, rvc_mon_chk, rvc_mon_dd],
                    outputs=[rvc_status, btn_start_rvc, btn_stop_rvc],
                )
                btn_stop_rvc.click(
                    fn=stop_rvc,
                    outputs=[rvc_status, btn_start_rvc, btn_stop_rvc],
                )
                btn_refresh_rvc_m.click(fn=refresh_rvc_models, outputs=[rvc_model_dd])
                btn_refresh_rvc_i.click(fn=refresh_rvc_indexes, outputs=[rvc_index_dd])
                btn_refresh_rvc_mic.click(fn=refresh_mics, outputs=[rvc_mic_dd])

            # ═══════════════════════════════════════
            # TAB 4 — Gestión de Voces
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
            # TAB 5 — Ayuda y Configuración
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

        # ── Monitoreo en tiempo real (sincronizado entre tabs) ──
        mon_chk_t.input(
            fn=update_monitor,
            inputs=[mon_chk_t, mon_dd_t],
            outputs=[mon_chk_vc, mon_dd_vc],
        )
        mon_dd_t.input(
            fn=update_monitor,
            inputs=[mon_chk_t, mon_dd_t],
            outputs=[mon_chk_vc, mon_dd_vc],
        )
        mon_chk_vc.input(
            fn=update_monitor,
            inputs=[mon_chk_vc, mon_dd_vc],
            outputs=[mon_chk_t, mon_dd_t],
        )
        mon_dd_vc.input(
            fn=update_monitor,
            inputs=[mon_chk_vc, mon_dd_vc],
            outputs=[mon_chk_t, mon_dd_t],
        )

        # ── Estilo / Ánimo / Parámetros TTS (sincronizado entre tabs) ──
        mood_dd_t.input(
            fn=apply_mood_preset,
            inputs=[mood_dd_t],
            outputs=[mood_dd_vc, exag_sl_t, cfg_sl_t, temp_sl_t, exag_sl_vc, cfg_sl_vc, temp_sl_vc],
        )
        mood_dd_vc.input(
            fn=apply_mood_preset,
            inputs=[mood_dd_vc],
            outputs=[mood_dd_t, exag_sl_t, cfg_sl_t, temp_sl_t, exag_sl_vc, cfg_sl_vc, temp_sl_vc],
        )
        for sl in (exag_sl_t, cfg_sl_t, temp_sl_t):
            sl.input(
                fn=update_tts_params,
                inputs=[exag_sl_t, cfg_sl_t, temp_sl_t],
                outputs=[exag_sl_vc, cfg_sl_vc, temp_sl_vc],
            )
        for sl in (exag_sl_vc, cfg_sl_vc, temp_sl_vc):
            sl.input(
                fn=update_tts_params,
                inputs=[exag_sl_vc, cfg_sl_vc, temp_sl_vc],
                outputs=[exag_sl_t, cfg_sl_t, temp_sl_t],
            )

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
        inbrowser=True,       # abre el navegador automáticamente
        show_error=True,
    )
