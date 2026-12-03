"""
Song Covers - Paso 1: separacion de stems (100% local, GPU).

Toma cada cancion de song_covers/input y genera en song_covers/output/<cancion>/:
    01_lead_vocals_dry.wav       voz principal sin reverb/eco (entrada para RVC, extractor RMVPE)
    02_backing_vocals.wav        coros y armonias originales
    03_instrumental.wav          instrumental puro
    04_VERSION_INST_Y_COROS.wav  instrumental + coros (karaoke con coros)

Cadena de modelos (todos Roformer sobre PyTorch, corren nativo en la RTX 5070):
    1) BS-Roformer Viperx 1297         -> voces / instrumental
    2) Mel-Roformer Karaoke aufr33     -> voces: principal / coros
    3) Mel-Roformer De-Reverb-Echo V2  -> voz principal: seca / reverb+eco

Uso (con el venv aislado de song_covers):
    venv\\Scripts\\python.exe separar.py                     # procesa todo input/
    venv\\Scripts\\python.exe separar.py "mi tema.mp3"       # solo una cancion
    venv\\Scripts\\python.exe separar.py --force             # rehace aunque ya exista
"""
import argparse
import json
import logging
import os
import shutil
import sys
import time

import numpy as np

import _audio_utils as au

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODELS_DIR = os.path.join(BASE_DIR, "models")

DEFAULT_MODELS = {
    "voz": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "karaoke": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
    "dereverb": "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt",
}

# Nombres de stem (en minusculas) que identifican la salida "buscada" de cada paso.
# El otro stem del modelo se toma como el complemento.
TARGET_STEMS = {
    "voz": {"vocals", "vocal"},
    "karaoke": {"vocals", "vocal", "lead", "lead vocals", "karaoke"},
    "dereverb": {"dry", "noreverb", "no reverb", "no echo", "no_reverb", "no-reverb"},
}

FINAL_FILES = {
    "lead": "01_lead_vocals_dry.wav",
    "backing": "02_backing_vocals.wav",
    "inst": "03_instrumental.wav",
    "karaoke": "04_VERSION_INST_Y_COROS.wav",
}


def list_songs(names):
    if names:
        songs = []
        for n in names:
            p = n if os.path.isabs(n) else os.path.join(INPUT_DIR, n)
            if not os.path.exists(p) and os.path.exists(n):
                p = os.path.abspath(n)
            if not os.path.exists(p):
                sys.exit(f"ERROR: no existe {n} (buscado en {INPUT_DIR})")
            songs.append(p)
        return songs
    return sorted(
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if os.path.splitext(f)[1].lower() in au.AUDIO_EXTS
    )


def run_step(separator, model_name, step, jobs):
    """Corre un modelo sobre varias entradas. jobs = [(in_wav, work_dir, prefix)].
    Devuelve [(target_path, other_path)] en el mismo orden."""
    print(f"\n>> Cargando modelo [{step}]: {model_name}", flush=True)
    separator.load_model(model_filename=model_name)
    mi = separator.model_instance
    primary, secondary = mi.primary_stem_name, mi.secondary_stem_name
    wanted = TARGET_STEMS[step]
    if primary.lower() in wanted:
        target_stem, other_stem = primary, secondary
    elif secondary.lower() in wanted:
        target_stem, other_stem = secondary, primary
    else:
        sys.exit(f"ERROR: el modelo {model_name} devuelve stems '{primary}'/'{secondary}', "
                 f"no reconozco cual es el buscado para el paso '{step}'.")

    results = []
    for in_wav, work_dir, prefix in jobs:
        separator.output_dir = work_dir
        mi.output_dir = work_dir
        t0 = time.time()
        names = {target_stem: f"{prefix}_target", other_stem: f"{prefix}_other"}
        separator.separate(in_wav, custom_output_names=names)
        tgt = os.path.join(work_dir, f"{prefix}_target.wav")
        oth = os.path.join(work_dir, f"{prefix}_other.wav")
        if not (os.path.exists(tgt) and os.path.exists(oth)):
            sys.exit(f"ERROR: el paso '{step}' no genero los archivos esperados en {work_dir}")
        print(f"   {os.path.basename(os.path.dirname(work_dir))}: {target_stem} / {other_stem} "
              f"({time.time() - t0:.1f}s)", flush=True)
        results.append((tgt, oth))
    return results


def finalize(song_name, out_dir, inst_path, backing_path, lead_dry_path, models):
    inst = au.load(inst_path)
    backing = au.load(backing_path)
    lead = au.load(lead_dry_path)
    n = max(inst.shape[0], backing.shape[0], lead.shape[0])
    inst, backing, lead = (au.match_length(x, n) for x in (inst, backing, lead))
    karaoke = inst + backing

    # Una sola ganancia comun para todos los stems: evita clipping sin alterar
    # el balance relativo entre voz e instrumental (clave para mezclar_cover.py).
    max_peak = max(au.peak(x) for x in (inst, backing, lead, karaoke))
    gain = min(1.0, 0.98 / max_peak) if max_peak > 0 else 1.0

    au.save(os.path.join(out_dir, FINAL_FILES["lead"]), lead * gain)
    au.save(os.path.join(out_dir, FINAL_FILES["backing"]), backing * gain)
    au.save(os.path.join(out_dir, FINAL_FILES["inst"]), inst * gain)
    au.save(os.path.join(out_dir, FINAL_FILES["karaoke"]), karaoke * gain)

    with open(os.path.join(out_dir, "separacion_info.json"), "w", encoding="utf-8") as f:
        json.dump({
            "cancion": song_name,
            "sample_rate": au.SR,
            "duracion_seg": round(n / au.SR, 2),
            "ganancia_comun_aplicada_db": round(20 * np.log10(gain), 2),
            "modelos": models,
        }, f, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description="Separa canciones en voz seca / coros / instrumental.")
    ap.add_argument("canciones", nargs="*", help="Archivos dentro de input/ (por defecto: todos)")
    ap.add_argument("--force", action="store_true", help="Reprocesar aunque ya existan los stems")
    ap.add_argument("--rapido", action="store_true", help="Usar autocast FP16 (mas rapido, apenas menos calidad)")
    ap.add_argument("--keep-temp", action="store_true", help="No borrar los archivos intermedios (_tmp)")
    ap.add_argument("--modelo-voz", default=DEFAULT_MODELS["voz"])
    ap.add_argument("--modelo-karaoke", default=DEFAULT_MODELS["karaoke"])
    ap.add_argument("--modelo-dereverb", default=DEFAULT_MODELS["dereverb"])
    args = ap.parse_args()

    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    import torch
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | CUDA {torch.version.cuda}")
    else:
        print("ADVERTENCIA: CUDA no disponible, se usara CPU (muy lento).")

    songs = list_songs(args.canciones)
    if not songs:
        print(f"No hay canciones en {INPUT_DIR}. Copia ahi tus .mp3/.wav/.flac y volve a correr.")
        return

    pending = []
    for src in songs:
        name = os.path.splitext(os.path.basename(src))[0].strip()
        out_dir = os.path.join(OUTPUT_DIR, name)
        if not args.force and all(os.path.exists(os.path.join(out_dir, f)) for f in FINAL_FILES.values()):
            print(f"Ya separada (usa --force para rehacer): {name}")
            continue
        work = os.path.join(out_dir, "_tmp")
        os.makedirs(work, exist_ok=True)
        print(f"Decodificando a 44.1 kHz: {os.path.basename(src)}")
        mix_wav = au.decode_to_wav(src, os.path.join(work, "00_mix.wav"))
        pending.append({"name": name, "out": out_dir, "work": work, "mix": mix_wav})

    if not pending:
        return

    from audio_separator.separator import Separator

    separator = Separator(
        log_level=logging.ERROR,
        model_file_dir=MODELS_DIR,
        output_dir=pending[0]["work"],
        output_format="WAV",
        sample_rate=au.SR,
        normalization_threshold=1.0,
        use_soundfile=True,
        use_autocast=args.rapido,
    )
    models = {"voz": args.modelo_voz, "karaoke": args.modelo_karaoke, "dereverb": args.modelo_dereverb}
    t_start = time.time()

    # Se procesa paso por paso (y no cancion por cancion) para cargar cada modelo una sola vez.
    r1 = run_step(separator, models["voz"], "voz", [(p["mix"], p["work"], "s1") for p in pending])
    r2 = run_step(separator, models["karaoke"], "karaoke",
                  [(voc, p["work"], "s2") for p, (voc, _) in zip(pending, r1)])
    r3 = run_step(separator, models["dereverb"], "dereverb",
                  [(lead, p["work"], "s3") for p, (lead, _) in zip(pending, r2)])

    print("\n>> Exportando stems finales")
    for p, (_, inst), (_, backing), (lead_dry, _) in zip(pending, r1, r2, r3):
        finalize(p["name"], p["out"], inst, backing, lead_dry, models)
        if not args.keep_temp:
            shutil.rmtree(p["work"], ignore_errors=True)
        print(f"   OK -> {p['out']}")

    print(f"\nListo en {time.time() - t_start:.0f}s. Siguiente paso: convertir "
          f"01_lead_vocals_dry.wav con RVC (ver song_covers\\README.md).")


if __name__ == "__main__":
    main()
