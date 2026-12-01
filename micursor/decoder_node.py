"""LSL decoder node: EEG stream in -> intent/velocity control stream out.

    python -m micursor.decoder_node --model models/A03_ts_lr_rest.pkl

Publishes "MI-Control" (irregular rate, float64) with one sample per decoded window:
    vx, vy, p_rest, p_left_hand, p_right_hand, p_feet, p_tongue,
    src_ts   - LSL timestamp of the newest EEG sample in the decoded window
    t_recv   - local_clock() when that EEG chunk was pulled from the inlet
    t_out    - local_clock() just before this sample was pushed
so every downstream consumer can decompose end-to-end latency per stage.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from pylsl import IRREGULAR_RATE, StreamInfo, StreamInlet, StreamOutlet, local_clock, proc_clocksync, resolve_byprop  # noqa: E402

from . import quiet_lsl  # noqa: E402

quiet_lsl()

from . import config as C  # noqa: E402
from .models import MIDecoder  # noqa: E402
from .online import OnlineDecoder  # noqa: E402

CONTROL_CHANNELS = ["vx", "vy"] + [f"p_{c}" for c in C.CLASSES] + ["src_ts", "t_recv", "t_out"]


def control_info() -> StreamInfo:
    info = StreamInfo("MI-Control", "Control", len(CONTROL_CHANNELS), IRREGULAR_RATE, "double64", "micursor-control")
    chans = info.desc().append_child("channels")
    for ch in CONTROL_CHANNELS:
        chans.append_child("channel").append_child_value("label", ch)
    return info


def resolve_eeg(name: str | None, timeout: float = 30.0):
    prop, val = ("name", name) if name else ("type", "EEG")
    found = resolve_byprop(prop, val, timeout=timeout)
    if not found:
        raise SystemExit(f"no LSL stream with {prop}={val!r} found")
    return found[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stream", default=None, help="EEG stream name (default: first stream of type EEG)")
    cp = C.control_params()
    ap.add_argument("--tau", type=float, default=cp["tau"], help="posterior smoothing time constant (s)")
    ap.add_argument("--gamma", type=float, default=cp["gamma"], help="posterior sharpening exponent")
    args = ap.parse_args(argv)

    dec = MIDecoder.load(args.model)
    online = OnlineDecoder(dec, tau_s=args.tau, gamma=args.gamma)
    if dec.pipeline == "eegnet":
        import torch
        torch.set_num_threads(1)
    # Warm-up so the first live update doesn't pay for lazy initialisation.
    rng = np.random.default_rng(0)
    for _ in range(5):
        dec.predict_proba(rng.standard_normal((1, C.N_EEG, dec.window)))

    info = resolve_eeg(args.stream)
    if info.channel_count() != C.N_EEG or abs(info.nominal_srate() - C.FS) > 1e-6:
        raise SystemExit(f"stream has {info.channel_count()} ch @ {info.nominal_srate()} Hz; model expects {C.N_EEG} @ {C.FS}")
    inlet = StreamInlet(info, max_buflen=10, processing_flags=proc_clocksync)
    inlet.open_stream(timeout=10)
    inlet.time_correction(timeout=5)  # prime clock sync so the first live pull doesn't block
    outlet = StreamOutlet(control_info())
    print(f"[decoder] {dec.pipeline} (A0{dec.subject}, classes={dec.classes}, band={dec.band}, tau={args.tau}, gamma={args.gamma}) <- {info.name()}", flush=True)

    buf = np.empty((1024, C.N_EEG), dtype=np.float32)
    transport, compute, n_out, t_report = [], [], 0, local_clock() + 5
    while True:
        _, ts = inlet.pull_chunk(timeout=1.0, max_samples=1024, dest_obj=buf, min_samples=1)
        t_recv = local_clock()
        if len(ts) == 0:
            continue
        ts = np.asarray(ts)
        out = online.push(buf[: len(ts)], ts)
        if out is None:
            continue
        t_out = local_clock()
        outlet.push_sample([*out.velocity, *out.smoothed, out.src_ts, t_recv, t_out], t_out)
        transport.append(t_recv - out.src_ts)
        compute.append(t_out - t_recv)
        n_out += 1
        if t_out > t_report:
            tr, cp = np.array(transport) * 1e3, np.array(compute) * 1e3
            top = C.CLASSES[int(np.argmax(out.smoothed))]
            print(f"[decoder] {n_out / 5:.1f} Hz | EEG->decoder p50 {np.median(tr):.2f} ms p95 {np.percentile(tr, 95):.2f} | "
                  f"compute p50 {np.median(cp):.2f} ms p95 {np.percentile(cp, 95):.2f} | now: {top} ({out.smoothed.max():.2f})",
                  flush=True)
            transport, compute, n_out, t_report = [], [], 0, t_out + 5


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
