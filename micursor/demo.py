"""One-command live demo: LSL replay -> decoder node -> cursor UI (three processes).

    python -m micursor.demo --subject 3 --pipeline ts_lr
    python -m micursor.demo --subject 3 --headless --duration 90 --record results/demo.mp4
    python -m micursor.demo --subject 3 --os-cursor          # also move the real mouse pointer
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from . import config as C
from .models import PIPELINES


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", type=int, default=3)
    ap.add_argument("--pipeline", default="ts_lr", choices=list(PIPELINES))
    ap.add_argument("--model", default=None, help="explicit model path (default models/A0{s}_{pipeline}_rest.pkl)")
    ap.add_argument("--start-trial", type=int, default=0)
    ap.add_argument("--duration", type=float, default=None, help="seconds of data to stream")
    ap.add_argument("--chunk", type=int, default=10)
    cp = C.control_params()
    ap.add_argument("--tau", type=float, default=cp["tau"])
    ap.add_argument("--gamma", type=float, default=cp["gamma"])
    ap.add_argument("--speed", type=float, default=cp["speed"])
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--record", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--os-cursor", action="store_true", help="also drive the OS mouse pointer (needs pynput)")
    args = ap.parse_args(argv)

    model = args.model or str(C.MODEL_DIR / f"A0{args.subject}_{args.pipeline}_rest.pkl")
    if not os.path.exists(model):
        raise SystemExit(f"{model} missing - run: python -m micursor.train --subjects {args.subject} --pipelines {args.pipeline}")
    py = [sys.executable, "-m"]
    name = f"MI-EEG-A0{args.subject}E"
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")

    stream_cmd = py + ["micursor.stream", "--subject", str(args.subject), "--session", "E",
                       "--chunk", str(args.chunk), "--start-trial", str(args.start_trial)]
    if args.duration:
        stream_cmd += ["--duration", str(args.duration)]
    procs = [subprocess.Popen(stream_cmd, env=env)]
    time.sleep(0.5)
    procs.append(subprocess.Popen(py + ["micursor.decoder_node", "--model", model, "--stream", name,
                                        "--tau", str(args.tau), "--gamma", str(args.gamma)], env=env))
    if args.os_cursor:
        procs.append(subprocess.Popen(py + ["micursor.os_cursor", "--speed", str(args.speed)], env=env))
    ui_cmd = py + ["micursor.cursor_app", "--speed", str(args.speed), "--eeg-stream", name,
                   "--title", f"Subject A0{args.subject} · session E · {PIPELINES[args.pipeline]['label']}"]
    for flag in ("headless",):
        if getattr(args, flag):
            ui_cmd.append(f"--{flag}")
    for opt in ("record", "log", "duration"):
        if getattr(args, opt):
            ui_cmd += [f"--{opt}", str(getattr(args, opt))]
    ui = subprocess.Popen(ui_cmd, env=env)
    try:
        ui.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs + [ui]:
            if p.poll() is None:
                p.terminate()
        for p in procs + [ui]:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
