"""Choose cursor-control dynamics on the calibration session only (leave-one-run-out on T).

    python -m micursor.tune --pipeline ts_lr

For every subject and every held-out run of session T, a decoder is trained on the other
five runs and the held-out run is replayed through OnlineDecoder. The raw posterior stream
is computed once per fold; smoothing (tau), sharpening (gamma) and cursor speed are then
swept cheaply. The parameter set with the best mean bit rate is written to
results/control_params.json and used for every session-E result. Session E is never read.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as C

TAUS = (0.1, 0.2, 0.3, 0.5, 0.8)
GAMMAS = (1.0, 1.5, 2.0, 3.0)
SPEEDS = (150.0, 200.0, 250.0, 300.0, 400.0)


def _fold(subject: int, held_out: int, pipeline: str):
    os.environ["OMP_NUM_THREADS"] = "1"
    from . import data
    from .models import new_decoder
    from .online import OnlineDecoder
    from .simulate import session_markers

    sess = data.load_session(subject, "T")
    train = data.Session(subject, "T", [r for i, r in enumerate(sess.runs) if i != held_out])
    test = data.Session(subject, "T", [sess.runs[held_out]])
    dec = new_decoder(pipeline, subject, include_rest=True)
    X, y, g = data.make_crops(train, dec.band, include_rest=True)
    dec.fit(X, y, g)
    eeg, cues, labels = test.concatenated()
    ts = np.arange(len(eeg)) / C.FS
    online = OnlineDecoder(dec, tau_s=0.0)
    src, P = [], []
    for i in range(0, len(eeg), 10):
        out = online.push(eeg[i:i + 10], ts[i:i + 10])
        if out is not None:
            src.append(out.src_ts)
            P.append(out.probs)
    return subject, held_out, np.array(src), np.array(P), session_markers(cues, labels)


def replay_control(src, P, markers, tau, gamma, speed):
    from .online import control_velocity
    from .task import CenterOutTask

    task = CenterOutTask(speed=speed)
    for idx, kind, cls in markers:
        task.add_marker(idx / C.FS, kind, cls)
    sm = P[0].copy()
    prev = src[0]
    for t, p in zip(src, P):
        a = 1 - np.exp(-(t - prev) / tau) if t > prev else 1.0
        sm = (1 - a) * sm + a * p
        prev = t
        task.step(t, control_velocity(sm, gamma))
    task.step(src[-1] + 10, np.zeros(2))
    return task.summary()


_FOLDS = None


def _eval_params(params):
    tau, gamma, speed = params
    return [replay_control(src, P, mk, tau, gamma, speed) for _, _, src, P, mk in _FOLDS]


def main(argv=None):
    from .train import _parse_subjects

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--pipeline", default="ts_lr")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)
    subjects = _parse_subjects(args.subjects)

    with ProcessPoolExecutor(args.workers) as ex:
        folds = list(ex.map(_fold, *zip(*[(s, r, args.pipeline) for s in subjects for r in range(6)])))
    print(f"decoded {len(folds)} held-out runs", flush=True)

    global _FOLDS
    _FOLDS = folds
    grid = list(itertools.product(TAUS, GAMMAS, SPEEDS))
    import multiprocessing as mp
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as ex:
        all_summ = list(ex.map(_eval_params, grid, chunksize=4))
    rows = []
    for (tau, gamma, speed), summ in zip(grid, all_summ):
        # average per subject first so every subject weighs the same
        per_subj = {s: [x for (fs, _, *_), x in zip(folds, summ) if fs == s] for s in subjects}
        agg = {k: float(np.mean([np.mean([x[k] for x in v]) for v in per_subj.values()]))
               for k in ("hit_rate", "wrong_rate", "timeout_rate", "bits_per_min")}
        rows.append(dict(tau=tau, gamma=gamma, speed=speed, **agg))
    rows.sort(key=lambda r: -r["bits_per_min"])
    for r in rows[:8]:
        print(f"tau={r['tau']:.1f} gamma={r['gamma']:.1f} speed={r['speed']:.0f}: hit {r['hit_rate']:.1%} "
              f"wrong {r['wrong_rate']:.1%} timeout {r['timeout_rate']:.1%} {r['bits_per_min']:.2f} bits/min")
    default = next(r for r in rows if r["tau"] == 0.3 and r["gamma"] == 1.0 and r["speed"] == 250.0)
    print(f"(untuned default tau=0.3 gamma=1 speed=250: hit {default['hit_rate']:.1%} {default['bits_per_min']:.2f} bits/min)")
    best = rows[0]
    out = dict(pipeline=args.pipeline, selected_on="session T, leave-one-run-out", best=best, grid=rows)
    (C.RESULTS_DIR / "control_params.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
