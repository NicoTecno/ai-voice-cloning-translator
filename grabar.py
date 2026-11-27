import sounddevice as sd
import soundfile as sf

sr = 24000
print("Grabando 30 segundos... lee el texto ahora")
audio = sd.rec(int(30 * sr), samplerate=sr, channels=1)
sd.wait()
sf.write("ref.wav", audio, sr)
print("Listo, guardado como ref.wav")