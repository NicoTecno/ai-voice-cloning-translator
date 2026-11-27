import soundfile as sf
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")

frases = {
    "en": "Hello, this is my voice speaking English.",
    "it": "Ciao, questa è la mia voce.",
    "de": "Hallo, das ist meine Stimme.",
    "pt": "Olá, esta é a minha voz.",
    "ru": "Привет, это мой голос.",
}

for lang, texto in frases.items():
    wav = model.generate(texto, language_id=lang, audio_prompt_path="ref.wav", cfg_weight=0)
    sf.write(f"out_{lang}.wav", wav.squeeze().cpu().numpy(), model.sr)
    print("listo", lang)