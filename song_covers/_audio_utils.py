"""
Utilidades de audio compartidas por separar.py y mezclar_cover.py.
Solo dependen de numpy / soundfile / soxr (incluidos en song_covers\\venv).
"""
import os
import subprocess

import numpy as np
import soundfile as sf

SR = 44100
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma", ".aiff", ".aif"}


def find_ffmpeg():
    """Busca ffmpeg en PATH; si no, usa el ffmpeg.exe que trae rvc_engine (sin tocarlo)."""
    from shutil import which

    exe = which("ffmpeg")
    if exe:
        return exe
    here = os.path.dirname(os.path.abspath(__file__))
    bundled = os.path.join(os.path.dirname(here), "rvc_engine", "ffmpeg.exe")
    if os.path.exists(bundled):
        return bundled
    raise RuntimeError("No se encontro ffmpeg. Instalalo (winget install Gyan.FFmpeg) o agregalo al PATH.")


def decode_to_wav(src, dst, sr=SR):
    """Decodifica cualquier formato a WAV estereo float32 a `sr` Hz (sin clipping)."""
    cmd = [find_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", src,
           "-vn", "-ac", "2", "-ar", str(sr), "-c:a", "pcm_f32le", dst]
    subprocess.run(cmd, check=True)
    return dst


def load(path, sr=SR):
    """Carga audio como float32 (frames, 2) a `sr` Hz. Remuestrea y pasa a estereo si hace falta."""
    data, file_sr = sf.read(path, dtype="float32", always_2d=True)
    if file_sr != sr:
        import soxr

        data = soxr.resample(data, file_sr, sr, quality="VHQ").astype(np.float32)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return data


def match_length(a, n):
    """Recorta o rellena con silencio hasta n frames."""
    if a.shape[0] >= n:
        return a[:n]
    return np.pad(a, ((0, n - a.shape[0]), (0, 0)))


def db_to_lin(db):
    return float(10.0 ** (db / 20.0))


def peak(x):
    return float(np.max(np.abs(x))) if x.size else 0.0


def save(path, data, sr=SR, subtype="PCM_24"):
    sf.write(path, data, sr, subtype=subtype)
    return path
