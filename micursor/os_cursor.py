"""Drive the real operating-system mouse pointer from the decoder's control stream.

    python -m micursor.os_cursor --speed 250

Each control sample moves the pointer by velocity * speed * dt, where dt is the data-time
step between decoder updates (sub-pixel remainders are carried over). Stop with Ctrl+C.
Requires `pip install pynput` (on Linux it needs an X server).
"""
from __future__ import annotations

import argparse

import numpy as np

from . import config as C


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", type=float, default=C.control_params()["speed"], help="pixels/s at full confidence")
    ap.add_argument("--deadzone", type=float, default=0.05)
    ap.add_argument("--duration", type=float, default=None)
    args = ap.parse_args(argv)

    from pylsl import StreamInlet, local_clock, proc_clocksync, resolve_byprop

    from . import quiet_lsl

    quiet_lsl()
    from pynput.mouse import Controller

    found = resolve_byprop("type", "Control", timeout=30)
    if not found:
        raise SystemExit("no MI-Control stream found - start micursor.decoder_node first")
    inlet = StreamInlet(found[0], processing_flags=proc_clocksync)
    mouse = Controller()
    print(f"[os-cursor] driving the system pointer from {found[0].name()} (Ctrl+C to stop); start at {mouse.position}")

    last_ts, rem = None, np.zeros(2)
    lat, t0 = [], local_clock()
    try:
        while args.duration is None or local_clock() - t0 < args.duration:
            samples, _ = inlet.pull_chunk(timeout=0.5, min_samples=1)
            for s in samples:
                v, src_ts = np.array(s[0:2]), s[7]
                if last_ts is not None:
                    if np.hypot(*v) < args.deadzone:
                        v = np.zeros(2)
                    d = v * args.speed * (src_ts - last_ts) + rem
                    step = np.round(d)
                    rem = d - step
                    if step.any():
                        mouse.move(int(step[0]), int(step[1]))
                last_ts = src_ts
                lat.append(local_clock() - src_ts)
    except KeyboardInterrupt:
        pass
    if lat:
        L = np.array(lat) * 1e3
        print(f"[os-cursor] EEG sample -> pointer move: median {np.median(L):.1f} ms, p95 {np.percentile(L, 95):.1f} ms;"
              f" final position {mouse.position}")


if __name__ == "__main__":
    main()
