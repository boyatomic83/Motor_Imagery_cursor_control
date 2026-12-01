"""Export real decoder output for the browser demo in web/.

    python -m micursor.export_web --subjects 7,3,1,2 --seconds 300

For each subject, the first `--seconds` of session E are pushed through the exact online
path (OnlineDecoder, 10-sample chunks, raw posteriors with tau=0) using the TS+LR + rest
model trained on session T. The browser re-applies smoothing, sharpening and the
center-out task, so viewers can change the controller settings. Also writes summary data
(benchmark, time-resolved curves, latency) as web/summary.json.
"""
from __future__ import annotations

import argparse
import base64
import json

import numpy as np

from . import config as C
from . import data
from .filters import causal_filter, design_bandpass
from .models import MIDecoder
from .online import OnlineDecoder
from .simulate import session_markers

WEB = C.ROOT / "web"


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def export_subject(s: int, seconds: float, pipeline: str = "ts_lr") -> dict:
    dec = MIDecoder.load(C.MODEL_DIR / f"A0{s}_{pipeline}_rest.pkl")
    eeg, cues, labels = data.load_session(s, "E").concatenated()
    n = int(seconds * C.FS)
    eeg = eeg[:n]
    ts = np.arange(n) / C.FS
    online = OnlineDecoder(dec, tau_s=0.0)
    src, P = [], []
    for i in range(0, n, 10):
        out = online.push(eeg[i:i + 10], ts[i:i + 10])
        if out is not None:
            src.append(out.src_ts)
            P.append(out.probs)
    P = np.clip(np.round(np.array(P) * 65535), 0, 65535).astype("<u2")
    # Display EEG: C3, Cz, C4 band-passed 8-30 Hz, every 2nd sample (125 Hz), 0.5 uV steps.
    show = [C.EEG_CHANNELS.index(c) for c in ("C3", "Cz", "C4")]
    xf = causal_filter(eeg, design_bandpass(8, 30, C.FS))[::2, show]
    q = np.clip(np.round(xf / 0.5), -127, 127).astype("i1")
    mk = [(idx / C.FS, kind, cls) for idx, kind, cls in session_markers(cues, labels) if idx < n]
    sim = json.loads((C.RESULTS_DIR / f"online_sim_{pipeline}.json").read_text())
    full = next(r for r in sim["subjects"] if r["subject"] == s)
    return dict(
        subject=s, pipeline=pipeline, seconds=seconds, t0=float(src[0]), dt=0.04, n=len(src),
        probs=b64(P), eeg_fs=125, eeg_scale=0.5, eeg=b64(q),
        markers=[[round(t, 3), k, c] for t, k, c in mk],
        full_session=dict(hit=full["hit_rate"], wrong=full["wrong_rate"], timeout=full["timeout_rate"],
                          bits_per_min=full["bits_per_min"], trials=full["n"]),
        offline_acc=float(dec.meta.get("acc", np.nan)),
    )


def summary() -> dict:
    B = {}
    for line in open(C.RESULTS_DIR / "benchmark.jsonl"):
        r = json.loads(line)
        B[(r["subject"], r["pipeline"], r["rest"])] = r
    subjects = list(range(1, 10))
    pipes = ["ts_lr", "eegnet", "csp_lda", "mdm"]
    acc = {p: [round(B[(s, p, False)]["acc"], 4) for s in subjects] for p in pipes}
    kappa = {p: round(float(np.mean([B[(s, p, False)]["kappa"] for s in subjects])), 3) for p in pipes}
    t = B[(1, "ts_lr", True)]["time_s"]
    curves = {
        "time_s": t,
        "acc_ts_lr": np.mean([B[(s, "ts_lr", False)]["time_acc"] for s in subjects], 0).round(4).tolist(),
        "acc_eegnet": np.mean([B[(s, "eegnet", False)]["time_acc"] for s in subjects], 0).round(4).tolist(),
        "prest_ts_lr": np.mean([B[(s, "ts_lr", True)]["time_prest"] for s in subjects], 0).round(4).tolist(),
        "prest_eegnet": np.mean([B[(s, "eegnet", True)]["time_prest"] for s in subjects], 0).round(4).tolist(),
        "ptrue_ts_lr": np.mean([B[(s, "ts_lr", True)]["time_ptrue"] for s in subjects], 0).round(4).tolist(),
    }
    lat = {}
    for p in ("ts_lr", "eegnet"):
        d = np.genfromtxt(C.RESULTS_DIR / f"latency_{p}.csv", delimiter=",", names=True)
        e = d["end_to_end_ms"]
        hist, _ = np.histogram(e, bins=np.arange(0, 100.5, 0.5))
        lat[p] = dict(n=int(len(e)), median=float(np.median(e)), p95=float(np.percentile(e, 95)),
                      p99=float(np.percentile(e, 99)), max=float(e.max()), hist=hist.tolist(),
                      stages={k: round(float(np.median(d[k])), 3) for k in
                              ("eeg_to_decoder_ms", "compute_ms", "control_to_ui_ms", "ui_to_flip_ms")})
    sims = {}
    for p in ("ts_lr", "eegnet"):
        rows = json.loads((C.RESULTS_DIR / f"online_sim_{p}.json").read_text())["subjects"]
        sims[p] = {k: round(float(np.mean([r[k] for r in rows])), 4)
                   for k in ("hit_rate", "wrong_rate", "timeout_rate", "bits_per_min")}
    return dict(acc=acc, kappa=kappa, curves=curves, latency=lat, sim=sims, control=C.control_params())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", default="7,3,1,2")
    ap.add_argument("--seconds", type=float, default=300.0)
    args = ap.parse_args(argv)
    WEB.mkdir(exist_ok=True)
    for s in [int(x) for x in args.subjects.split(",")]:
        d = export_subject(s, args.seconds)
        (WEB / f"replay_A0{s}.json").write_text(json.dumps(d))
        print(f"A0{s}: {d['n']} decoder outputs, {len(d['markers']) // 2} trials")
    (WEB / "summary.json").write_text(json.dumps(summary()))


if __name__ == "__main__":
    main()
