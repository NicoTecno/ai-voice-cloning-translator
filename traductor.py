import sys, queue, threading, time
from collections import deque
import numpy as np
import torch
import sounddevice as sd
import torchaudio.functional as AF
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from silero_vad import load_silero_vad
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

TARGET = sys.argv[1] if len(sys.argv) > 1 else "en"
GAIN = 3.0            # sube el volumen de tu mic (baja a 2.0 si distorsiona)
MIC_DEVICE = None     # None = micro predeterminado de Windows
VAD_THRESHOLD = 0.5
SILENCE_END = 0.5     # segundos de silencio para cortar la frase
MIN_SPEECH = 0.4
MAX_SPEECH = 12.0

NLLB_CODES = {"en": "eng_Latn", "it": "ita_Latn", "de": "deu_Latn",
              "pt": "por_Latn", "ru": "rus_Cyrl"}
dev = "cuda"

print("Cargando modelos (la primera vez descarga unos 4 GB)...")
vad = load_silero_vad()
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
               torch_dtype=torch.float16, device=dev)
nllb = "facebook/nllb-200-distilled-600M"
tok = AutoTokenizer.from_pretrained(nllb, src_lang="spa_Latn")
mt = AutoModelForSeq2SeqLM.from_pretrained(nllb, torch_dtype=torch.float16).to(dev)
tts = ChatterboxMultilingualTTS.from_pretrained(device=dev)
try:
    tts.prepare_conditionals("ref.wav")
    ref_arg = {}
except Exception as e:
    print("Aviso: usando ref.wav en cada frase (mas lento):", e)
    ref_arg = {"audio_prompt_path": "ref.wav"}

OUT = None
for i, d in enumerate(sd.query_devices()):
    if "CABLE Input" in d["name"] and d["max_output_channels"] > 0:
        OUT = i
        break
if OUT is None:
    raise SystemExit("No encuentro CABLE Input. Revisa que VB-Cable este instalado.")
OUT_SR = int(sd.query_devices(OUT)["default_samplerate"])
MIC_SR = int(sd.query_devices(MIC_DEVICE, "input")["default_samplerate"])
print("Salida:", sd.query_devices(OUT)["name"], "| Idioma destino:", TARGET)

jobs = queue.Queue()

def worker():
    while True:
        audio = jobs.get()
        t0 = time.time()
        try:
            texto = asr({"raw": audio, "sampling_rate": 16000},
                        generate_kwargs={"language": "spanish", "task": "transcribe"})["text"].strip()
            if len(texto) < 2:
                continue
            inp = tok(texto, return_tensors="pt").to(dev)
            out = mt.generate(**inp, forced_bos_token_id=tok.convert_tokens_to_ids(NLLB_CODES[TARGET]),
                              max_new_tokens=200, num_beams=3)
            trad = tok.batch_decode(out, skip_special_tokens=True)[0]
            print(f"ES: {texto}\n{TARGET.upper()}: {trad}")
            wav = tts.generate(trad, language_id=TARGET, cfg_weight=0, **ref_arg)
            a = wav.squeeze().cpu().numpy()
            pico = np.max(np.abs(a))
            if pico > 0:
                a = a / pico * 0.9
            a = AF.resample(torch.from_numpy(a), tts.sr, OUT_SR).numpy()
            print(f"({time.time() - t0:.1f} s hasta el audio)")
            sd.play(np.column_stack([a, a]), OUT_SR, device=OUT)
            sd.wait()
        except Exception as e:
            print("Error en el pipeline:", e)

threading.Thread(target=worker, daemon=True).start()

audio_q = queue.Queue()
def cb(indata, frames, t, status):
    audio_q.put(indata[:, 0].copy())

FR = 512
FR_SEC = FR / 16000
buf = np.zeros(0, dtype=np.float32)
pre = deque(maxlen=6)
speech = []
in_speech = False
silence = 0.0

with sd.InputStream(samplerate=MIC_SR, channels=1, dtype="float32", device=MIC_DEVICE,
                    callback=cb, blocksize=int(MIC_SR * 0.032)):
    print("Listo. Habla en espanol. Ctrl+C para salir.")
    while True:
        block = audio_q.get()
        if MIC_SR != 16000:
            block = AF.resample(torch.from_numpy(block), MIC_SR, 16000).numpy()
        buf = np.concatenate([buf, np.clip(block * GAIN, -1, 1)])
        while len(buf) >= FR:
            frame, buf = buf[:FR], buf[FR:]
            p = vad(torch.from_numpy(frame), 16000).item()
            if p > VAD_THRESHOLD:
                if not in_speech:
                    speech = list(pre)
                    in_speech = True
                silence = 0.0
            elif in_speech:
                silence += FR_SEC
            if in_speech:
                speech.append(frame)
                dur = len(speech) * FR_SEC
                if silence >= SILENCE_END or dur >= MAX_SPEECH:
                    if dur - silence >= MIN_SPEECH:
                        jobs.put(np.concatenate(speech))
                    speech, in_speech, silence = [], False, 0.0
                    vad.reset_states()
            else:
                pre.append(frame)