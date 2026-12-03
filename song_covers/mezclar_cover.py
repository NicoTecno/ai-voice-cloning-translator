"""
Song Covers - Paso 3: mezcla final.

    output/<cancion>/04_VERSION_INST_Y_COROS.wav
  + output/<cancion>/05_voz_convertida.wav   (salida de RVC, cualquier sample rate)
  = output/<cancion>/06_VERSION_COVER_COMPLETO.wav  (44.1 kHz, 24 bit, normalizado al pico objetivo)

Los valores por defecto salen de song_covers/config.json (seccion "mezcla") y
cualquier parametro por linea de comandos los pisa.

Uso:
    venv\\Scripts\\python.exe mezclar_cover.py "<cancion>"
    venv\\Scripts\\python.exe mezclar_cover.py "<cancion>" --voz-db 2 --reverb 0.15
"""
import argparse
import json
import os
import sys

import numpy as np

import _audio_utils as au

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")

DEFAULTS = {
    "voz_db": 0.0,          # ganancia de la voz convertida
    "inst_db": 0.0,         # ganancia de instrumental + coros
    "reverb": 0.0,          # 0 = seca, 0.1-0.25 = devuelve "aire" a la voz (separar.py le quito la reverb)
    "reverb_seg": 1.8,      # largo de la cola de reverb (segundos)
    "pico_objetivo_db": -1.0,
}


def load_config():
    cfg = dict(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f).get("mezcla", {}))
    return cfg


def active_rms(x, sr=au.SR, win=0.05):
    """RMS solo de los tramos con voz (ignora silencios), para comparar niveles de voz."""
    mono = x.mean(axis=1)
    n = int(win * sr)
    frames = mono[: len(mono) // n * n].reshape(-1, n)
    if frames.size == 0:
        return 0.0
    rms = np.sqrt((frames ** 2).mean(axis=1))
    loud = rms[rms > rms.max() * 10 ** (-40 / 20)]  # tramos dentro de 40 dB del maximo
    return float(np.sqrt((loud ** 2).mean())) if loud.size else 0.0


def simple_reverb(x, wet, seconds, sr=au.SR, seed=7):
    """Reverb liviana por convolucion con una respuesta al impulso sintetica (ruido con decaimiento)."""
    if wet <= 0:
        return x
    from scipy.signal import fftconvolve, butter, sosfilt

    n = int(seconds * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    decay = np.exp(-6.9 * t / seconds)  # -60 dB al final de la cola
    ir = rng.standard_normal((n, 2)).astype(np.float32) * decay[:, None]
    ir = np.vstack([np.zeros((int(0.02 * sr), 2), np.float32), ir])  # pre-delay 20 ms
    sos = butter(2, [200, 7000], btype="band", fs=sr, output="sos")
    ir = sosfilt(sos, ir, axis=0)
    ir /= np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True)) + 1e-12  # energia unitaria por canal
    mono = x.mean(axis=1)
    tail = np.stack([fftconvolve(mono, ir[:, c])[: len(x)] for c in range(2)], axis=1)
    return (x + wet * tail).astype(np.float32)


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Mezcla instrumental+coros con la voz convertida por RVC.")
    ap.add_argument("cancion", help="Nombre de la carpeta dentro de output/")
    ap.add_argument("--voz-db", type=float, default=cfg["voz_db"], help=f"Ganancia voz en dB (def {cfg['voz_db']})")
    ap.add_argument("--inst-db", type=float, default=cfg["inst_db"], help=f"Ganancia pista en dB (def {cfg['inst_db']})")
    ap.add_argument("--reverb", type=float, default=cfg["reverb"], help=f"Reverb en la voz 0-1 (def {cfg['reverb']})")
    ap.add_argument("--reverb-seg", type=float, default=cfg["reverb_seg"])
    ap.add_argument("--pico-db", type=float, default=cfg["pico_objetivo_db"],
                    help=f"Pico final en dBFS (def {cfg['pico_objetivo_db']})")
    ap.add_argument("--sin-igualar", action="store_true",
                    help="No igualar el nivel de la voz RVC al de la voz original (01)")
    ap.add_argument("--voz", default=None, help="Otro archivo de voz (por defecto 05_voz_convertida.wav)")
    ap.add_argument("--salida", default="06_VERSION_COVER_COMPLETO.wav")
    args = ap.parse_args()

    song_dir = os.path.join(OUTPUT_DIR, args.cancion)
    back_path = os.path.join(song_dir, "04_VERSION_INST_Y_COROS.wav")
    voz_path = args.voz or os.path.join(song_dir, "05_voz_convertida.wav")
    for p in (back_path, voz_path):
        if not os.path.exists(p):
            sys.exit(f"ERROR: falta {p}")

    backing = au.load(back_path)
    voz = au.match_length(au.load(voz_path), backing.shape[0])

    # Applio normaliza su salida a ~0 dBFS: se devuelve la voz al nivel que tenia la voz
    # original en la cancion, asi --voz-db 0 respeta el balance de la mezcla original.
    match_db = 0.0
    orig_path = os.path.join(song_dir, "01_lead_vocals_dry.wav")
    if not args.sin_igualar and os.path.exists(orig_path):
        ref_rms, voz_rms = active_rms(au.load(orig_path)), active_rms(voz)
        if ref_rms > 0 and voz_rms > 0:
            match_db = 20 * np.log10(ref_rms / voz_rms)
            voz *= au.db_to_lin(match_db)

    voz = simple_reverb(voz, args.reverb, args.reverb_seg)

    mix = backing * au.db_to_lin(args.inst_db) + voz * au.db_to_lin(args.voz_db)
    pk = au.peak(mix)
    if pk == 0:
        sys.exit("ERROR: la mezcla esta en silencio.")
    norm = au.db_to_lin(args.pico_db) / pk
    mix *= norm

    out = os.path.join(song_dir, args.salida)
    au.save(out, mix)
    if not args.sin_igualar:
        print(f"Nivel voz RVC igualado a la voz original: {match_db:+.1f} dB")
    print(f"Voz {args.voz_db:+.1f} dB | Pista {args.inst_db:+.1f} dB | Reverb {args.reverb:.2f}")
    print(f"Pico antes de normalizar: {20 * np.log10(pk):+.2f} dBFS -> ajuste {20 * np.log10(norm):+.2f} dB "
          f"(pico final {args.pico_db:.1f} dBFS)")
    print(f"OK -> {out}")


if __name__ == "__main__":
    main()
