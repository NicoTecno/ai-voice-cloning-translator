"""
Song Covers - Paso 2: convertir la voz principal seca con RVC (Applio / rvc_engine).

No toca rvc_engine: solo invoca su CLI oficial (`core.py infer`) con el entorno `rvc_env`,
igual que lo hace start_rvc_trainer.bat. Entrada y salida:
    output/<cancion>/01_lead_vocals_dry.wav  ->  output/<cancion>/05_voz_convertida.wav

Uso:
    venv\\Scripts\\python.exe convertir_voz.py --listar
    venv\\Scripts\\python.exe convertir_voz.py "<cancion>" --modelo MariaBecerra --pitch 0
    venv\\Scripts\\python.exe convertir_voz.py "<cancion>" --modelo messi --pitch -12
"""
import argparse
import glob
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RVC_ENGINE_DIR = os.path.join(ROOT_DIR, "rvc_engine")
RVC_PYTHON = os.path.join(ROOT_DIR, "rvc_env", "Scripts", "python.exe")
MODEL_DIRS = [os.path.join(ROOT_DIR, "rvc_models"), os.path.join(RVC_ENGINE_DIR, "logs")]

IN_NAME = "01_lead_vocals_dry.wav"
OUT_NAME = "05_voz_convertida.wav"


def _is_checkpoint(path):
    # G_*.pth / D_*.pth de Applio son checkpoints de entrenamiento, no modelos de inferencia
    return os.path.basename(path)[:2] in ("G_", "D_")


def find_models():
    """{nombre: (pth, index|'')} buscando en rvc_models/ y rvc_engine/logs/ (rvc_models tiene prioridad)."""
    found = {}
    for base in MODEL_DIRS:
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            d = os.path.join(base, name)
            if not os.path.isdir(d) or name in found:
                continue
            pths = [p for p in glob.glob(os.path.join(d, "*.pth")) if not _is_checkpoint(p)]
            if not pths:
                continue
            pth = max(pths, key=os.path.getmtime)
            idx = glob.glob(os.path.join(d, "*.index"))
            idx = sorted(idx, key=lambda p: ("added" not in os.path.basename(p), -os.path.getmtime(p)))
            found[name] = (pth, idx[0] if idx else "")
    return found


def main():
    ap = argparse.ArgumentParser(description="Convierte 01_lead_vocals_dry.wav con un modelo RVC.")
    ap.add_argument("cancion", nargs="?", help="Nombre de la carpeta dentro de output/")
    ap.add_argument("--modelo", help="Nombre de modelo (carpeta en rvc_models/ o rvc_engine/logs/) o ruta a .pth")
    ap.add_argument("--index", default=None, help="Ruta a .index (por defecto se detecta solo)")
    ap.add_argument("--pitch", type=int, default=0,
                    help="Semitonos. Hombre->mujer: +12 aprox. Mujer->hombre: -12 aprox.")
    ap.add_argument("--index-rate", type=float, default=0.5, help="0-1. Mas alto = timbre mas parecido al modelo")
    ap.add_argument("--protect", type=float, default=0.33, help="0-0.5. Protege consonantes/respiraciones")
    ap.add_argument("--volume-envelope", type=float, default=1.0,
                    help="1.0 = conserva la dinamica de la voz original (recomendado para mezclar)")
    ap.add_argument("--f0-method", default="rmvpe", help="rmvpe (recomendado para canto), fcpe, crepe...")
    ap.add_argument("--autotune", action="store_true", help="Aplicar autotune suave de Applio")
    ap.add_argument("--listar", action="store_true", help="Listar modelos y canciones disponibles")
    args = ap.parse_args()

    models = find_models()
    songs = sorted(d for d in os.listdir(OUTPUT_DIR)
                   if os.path.exists(os.path.join(OUTPUT_DIR, d, IN_NAME))) if os.path.isdir(OUTPUT_DIR) else []

    if args.listar or not args.cancion or not args.modelo:
        print("Modelos RVC disponibles:")
        for n, (pth, idx) in models.items():
            print(f"  - {n:20s} {os.path.relpath(pth, ROOT_DIR)}" + (" (+index)" if idx else ""))
        print("\nCanciones separadas (con 01_lead_vocals_dry.wav):")
        for s in songs:
            print(f"  - {s}")
        if not args.listar:
            print("\nFaltan argumentos. Ej: convertir_voz.py \"<cancion>\" --modelo <modelo> --pitch 0")
            sys.exit(1)
        return

    song_dir = os.path.join(OUTPUT_DIR, args.cancion)
    src = os.path.join(song_dir, IN_NAME)
    if not os.path.exists(src):
        sys.exit(f"ERROR: no existe {src}. Corre primero separar.bat")

    if os.path.isfile(args.modelo):
        pth, idx = os.path.abspath(args.modelo), ""
    elif args.modelo in models:
        pth, idx = models[args.modelo]
    else:
        sys.exit(f"ERROR: modelo '{args.modelo}' no encontrado. Disponibles: {', '.join(models) or '(ninguno)'}")
    if args.index is not None:
        idx = os.path.abspath(args.index) if args.index else ""

    if not os.path.exists(RVC_PYTHON):
        sys.exit(f"ERROR: no existe {RVC_PYTHON} (entorno rvc_env)")

    dst = os.path.join(song_dir, OUT_NAME)
    cmd = [
        RVC_PYTHON, "core.py", "infer",
        "--input-path", src,
        "--output-path", dst,
        "--pth-path", pth,
        "--index-path", idx,
        "--pitch", str(args.pitch),
        "--index-rate", str(args.index_rate),
        "--protect", str(args.protect),
        "--volume-envelope", str(args.volume_envelope),
        "--f0-method", args.f0_method,
        "--export-format", "WAV",
        "--embedder-model", "contentvec",
    ]
    if args.autotune:
        cmd += ["--f0-autotune"]

    print(f"Modelo : {os.path.relpath(pth, ROOT_DIR)}")
    print(f"Index  : {os.path.relpath(idx, ROOT_DIR) if idx else '(sin index)'}")
    print(f"Pitch  : {args.pitch:+d} st | F0: {args.f0_method} | index-rate {args.index_rate} | protect {args.protect}")
    print("Convirtiendo con rvc_engine (Applio)...", flush=True)
    # Applio necesita cwd = rvc_engine para resolver assets/ y rvc/models/
    res = subprocess.run(cmd, cwd=RVC_ENGINE_DIR)
    if res.returncode != 0 or not os.path.exists(dst):
        sys.exit("ERROR: fallo la conversion RVC (ver mensajes de Applio arriba).")
    print(f"\nOK -> {dst}\nSiguiente paso: mezclar_cover.bat \"{args.cancion}\"")


if __name__ == "__main__":
    main()
