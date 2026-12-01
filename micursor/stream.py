"""Replay a recorded session over LabStreamingLayer as if it were a live 22-channel headset.

    python -m micursor.stream --subject 3 --session E

Publishes two LSL streams:
  * EEG     "MI-EEG-A03E"          22 x float32 @ 250 Hz, microvolts, pushed in chunks
  * Markers "MI-EEG-A03E-Markers"  "trial_start" / "cue/<class>" strings, stamped with
                                   the exact timestamp of the sample they belong to

Chunks are released on a hard real-time schedule (sleep + short spin for the last
millisecond). Each chunk is stamped with the local_clock() time at which it is pushed,
i.e. the newest sample is "acquired" at the push instant, exactly like an amplifier
driver; downstream latency is measured against that stamp.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from pylsl import IRREGULAR_RATE, StreamInfo, StreamOutlet, local_clock

from . import quiet_lsl  # noqa: E402

quiet_lsl()

from . import config as C
from . import data
from .simulate import session_markers


def sleep_until(t_target: float) -> None:
    while True:
        dt = t_target - local_clock()
        if dt <= 0:
            return
        if dt > 0.002:
            time.sleep(dt - 0.0015)
        # else spin: time.sleep granularity is too coarse for sub-ms deadlines


def make_eeg_info(name: str, source_id: str, chunk: int) -> StreamInfo:
    info = StreamInfo(name, "EEG", C.N_EEG, C.FS, "float32", source_id)
    desc = info.desc()
    desc.append_child_value("manufacturer", "BCI Competition IV 2a (replayed)")
    chans = desc.append_child("channels")
    for ch in C.EEG_CHANNELS:
        c = chans.append_child("channel")
        c.append_child_value("label", ch)
        c.append_child_value("unit", "microvolts")
        c.append_child_value("type", "EEG")
    desc.append_child_value("chunk_size", str(chunk))
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", type=int, default=3)
    ap.add_argument("--session", default="E", choices=["T", "E"])
    ap.add_argument("--chunk", type=int, default=10, help="samples per push (10 = 40 ms @ 250 Hz)")
    ap.add_argument("--start-trial", type=int, default=0, help="begin streaming 3 s before this trial")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--loop", action="store_true", help="restart from --start-trial at the end")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds to wait for a consumer")
    args = ap.parse_args(argv)

    sess = data.load_session(args.subject, args.session)
    eeg, cues, labels = sess.concatenated()
    eeg = eeg.astype(np.float32)
    markers = session_markers(cues, labels)
    first = max(0, int(cues[args.start_trial] - (C.CUE_OFFSET_S + 3.0) * C.FS))
    stop = len(eeg) if args.duration is None else min(len(eeg), first + int(args.duration * C.FS))

    name = f"MI-EEG-A0{args.subject}{args.session}"
    outlet = StreamOutlet(make_eeg_info(name, f"micursor-{name}", args.chunk), chunk_size=args.chunk, max_buffered=30)
    m_outlet = StreamOutlet(StreamInfo(f"{name}-Markers", "Markers", 1, IRREGULAR_RATE, "string",
                                       f"micursor-{name}-markers"))
    print(f"[stream] {name}: {C.N_EEG} ch @ {C.FS} Hz, {args.chunk}-sample chunks "
          f"({1000 * args.chunk / C.FS:.0f} ms), samples {first}..{stop} ({(stop - first) / C.FS / 60:.1f} min)", flush=True)
    if not outlet.wait_for_consumers(args.wait):
        print("[stream] no consumer connected; streaming anyway", flush=True)

    period = args.chunk / C.FS
    late = []
    while True:
        m_iter = iter([m for m in markers if m[0] >= first])
        nxt = next(m_iter, None)
        t0 = local_clock() + 0.05
        for i, start in enumerate(range(first, stop, args.chunk)):
            end = min(start + args.chunk, stop)
            deadline = t0 + (i + 1) * period
            sleep_until(deadline)
            now = local_clock()
            late.append(now - deadline)
            outlet.push_chunk(eeg[start:end], timestamp=now)
            # Markers carry the timestamp of their own sample (newest sample = `now`).
            while nxt is not None and nxt[0] < end:
                idx, kind, cls = nxt
                label = kind if cls is None else f"{kind}/{cls}"
                m_outlet.push_sample([label], now - (end - 1 - idx) / C.FS)
                nxt = next(m_iter, None)
            if i % int(10 / period) == 0 and i:
                lt = np.array(late[-int(10 / period):]) * 1e3
                print(f"[stream] t={(start - first) / C.FS:6.1f}s  push jitter p50 {np.median(lt):.2f} ms "
                      f"p99 {np.percentile(lt, 99):.2f} ms", flush=True)
        if not args.loop:
            break
    m_outlet.push_sample(["session_end"])
    time.sleep(0.5)
    print("[stream] done", flush=True)


if __name__ == "__main__":
    main()
