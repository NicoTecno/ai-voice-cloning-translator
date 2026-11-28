"""
Runner standalone para RVC v2 en tiempo real usando el motor Applio (rvc_engine).
Se ejecuta dentro del entorno aislado `rvc_env`:
    rvc_env\Scripts\python.exe rvc_realtime_runner.py --model rvc_models/messi/messi.pth ...
"""
import argparse
import os
import signal
import sys
import time
import sounddevice as sd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RVC_ENGINE_DIR = os.path.join(BASE_DIR, "rvc_engine")


def find_cable_input():
    for i, d in enumerate(sd.query_devices()):
        if "CABLE Input" in d["name"] and d["max_output_channels"] > 0:
            return i
    return None


def find_default_mic():
    idx = sd.default.device[0]
    if idx is not None and idx >= 0:
        return int(idx)
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            return i
    return None


def find_default_output():
    idx = sd.default.device[1]
    if idx is not None and idx >= 0:
        d = sd.query_devices(int(idx))
        if "CABLE" not in d["name"] and d["max_output_channels"] > 0:
            return int(idx)
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] > 0 and "CABLE" not in d["name"]:
            return i
    return None


def main():
    parser = argparse.ArgumentParser(description="RVC Real-Time Runner")
    parser.add_argument("--model", required=True, help="Ruta al archivo .pth")
    parser.add_argument("--index", default="", help="Ruta al archivo .index (opcional)")
    parser.add_argument("--mic", type=int, default=-1, help="Indice de microfono (-1 = predeterminado)")
    parser.add_argument("--monitor-enable", action="store_true", help="Activar monitoreo local")
    parser.add_argument("--monitor-dev", type=int, default=-1, help="Indice de salida monitor (-1 = predeterminado)")
    parser.add_argument("--pitch", type=int, default=0, help="Cambio de tono en semitonos")
    parser.add_argument("--index-rate", type=float, default=0.75, help="Index rate (0.0 - 1.0)")
    parser.add_argument("--protect", type=float, default=0.33, help="Protect (0.0 - 0.5)")
    parser.add_argument("--block-time", type=float, default=0.35, help="Duracion del bloque en segundos")
    parser.add_argument("--f0-method", default="fcpe", choices=["fcpe", "rmvpe"], help="Metodo de extraccion F0")
    parser.add_argument("--input-gain", type=float, default=1.0, help="Ganancia del microfono")
    args = parser.parse_args()

    model_path = os.path.abspath(args.model)
    index_path = os.path.abspath(args.index) if args.index else ""
    if not os.path.exists(model_path):
        print(f"ERROR: No existe el modelo {model_path}", flush=True)
        sys.exit(1)

    out_id = find_cable_input()
    if out_id is None:
        print("ERROR: No encuentro CABLE Input. Revisa VB-Audio Virtual Cable.", flush=True)
        sys.exit(1)

    mic_id = args.mic if args.mic >= 0 else find_default_mic()
    if mic_id is None:
        print("ERROR: No encuentro ningun microfono.", flush=True)
        sys.exit(1)

    mon_id = None
    if args.monitor_enable:
        mon_id = args.monitor_dev if args.monitor_dev >= 0 else find_default_output()

    # Applio requiere cwd = rvc_engine para resolver assets/ y logs/
    os.chdir(RVC_ENGINE_DIR)
    if RVC_ENGINE_DIR not in sys.path:
        sys.path.insert(0, RVC_ENGINE_DIR)

    print(f"Cargando motor RVC ({args.f0_method})...", flush=True)
    print(f"Modelo: {os.path.basename(model_path)}", flush=True)
    if index_path and os.path.exists(index_path):
        print(f"Index:  {os.path.basename(index_path)}", flush=True)

    from rvc.realtime.callbacks import AudioCallbacks
    from rvc.realtime.core import AUDIO_SAMPLE_RATE

    block_frame = int(args.block_time * AUDIO_SAMPLE_RATE)
    # Redondear al multiplo de 128 mas cercano para evitar desalineacion
    block_frame = max(4096, (block_frame // 128) * 128)

    callbacks = AudioCallbacks(
        model_path=model_path,
        index_path=index_path if (index_path and os.path.exists(index_path)) else "",
        embedder_model="contentvec",
        f0_method=args.f0_method,
        f0_up_key=args.pitch,
        index_rate=args.index_rate,
        protect=args.protect,
        input_audio_gain=args.input_gain,
        output_audio_gain=1.0,
        monitor_audio_gain=1.0,
        monitor=bool(args.monitor_enable and mon_id is not None),
        vad_enabled=True,
        vad_sensitivity=3,
        cross_fade_overlap_size=0.1,
        extra_convert_size=0.5,
        block_frame=block_frame,
    )

    running = True

    def _stop_handler(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    try:
        callbacks.audio.start(
            input_device_id=mic_id,
            output_device_id=out_id,
            output_monitor_id=mon_id,
            block_frame=block_frame,
            audio_sample_rate=AUDIO_SAMPLE_RATE,
        )
        print(
            f"LISTO | Mic #{mic_id} -> CABLE Input #{out_id}"
            + (f" | Monitor #{mon_id}" if mon_id is not None else ""),
            flush=True,
        )
        last_report = 0.0
        while running:
            time.sleep(0.25)
            now = time.time()
            if now - last_report >= 3.0 and getattr(callbacks.audio, "latency", 0) > 0:
                print(f"Latencia RVC: {callbacks.audio.latency:.0f} ms", flush=True)
                last_report = now
    finally:
        print("Deteniendo RVC...", flush=True)
        try:
            callbacks.audio.stop()
        except Exception:
            pass
        try:
            callbacks.vc.stop()
        except Exception:
            pass
        print("RVC detenido.", flush=True)


if __name__ == "__main__":
    main()
