"""Train decoders on session T and evaluate on the unseen session E (cross-session).

    python -m micursor.train --subjects 1-9 --pipelines csp_lda,mdm,ts_lr,eegnet --rest both

Writes models/A0{s}_{pipeline}[_rest].pkl and one JSON line per job to
results/benchmark.jsonl. Session E is never touched during training.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import config as C

TIME_ENDS_S = np.round(np.arange(0.0, 5.51, 0.25), 2)  # window end relative to cue


def _parse_subjects(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def run_job(subject: int, pipeline: str, include_rest: bool, eegnet_kw: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix

    from . import data
    from .models import new_decoder

    t0 = time.time()
    kw = eegnet_kw if pipeline == "eegnet" else {}
    dec = new_decoder(pipeline, subject, include_rest, **kw)
    train = data.load_session(subject, "T")
    test = data.load_session(subject, "E")

    X, y, g = data.make_crops(train, dec.band, include_rest)
    dec.fit(X, y, g)
    fit_s = time.time() - t0
    del X

    col = {c: i for i, c in enumerate(dec.classes)}
    mi_cols = [col[c] for c in C.MI_CLASSES]

    # Standard benchmark: one window [cue+0.5, cue+2.5] per trial, 4-class argmax.
    Xe, ye = data.make_eval_windows(test, dec.band)
    P = dec.predict_proba(Xe)
    pred4 = np.argmax(P[:, mi_cols], 1) + 1
    res = dict(
        subject=subject, pipeline=pipeline, rest=include_rest,
        acc=float(np.mean(pred4 == ye)), kappa=float(cohen_kappa_score(ye, pred4)),
        confusion=confusion_matrix(ye, pred4, labels=[1, 2, 3, 4]).tolist(),
        fit_s=round(fit_s, 1),
    )

    if include_rest:
        # 5-class: the same MI windows plus a pre-cue window per trial labelled rest.
        Xr, _ = data.make_eval_windows(test, dec.band, end_s=0.0)
        P5 = np.concatenate([P, dec.predict_proba(Xr)])
        y5 = np.concatenate([ye, np.zeros(len(Xr), int)])
        idx = np.array([C.CLASSES.index(c) for c in dec.classes])
        pred5 = idx[P5.argmax(1)]
        res["bacc5"] = float(balanced_accuracy_score(y5, pred5))
        # Idle-state detection: is the user intending anything at all?
        from sklearn.metrics import roc_auc_score
        res["rest_auc"] = float(roc_auc_score(y5 > 0, 1 - P5[:, col["rest"]]))

    # Time-resolved accuracy as the 2 s window slides through the trial (what the
    # online decoder sees). Window end at t covers [t-2, t] relative to the cue.
    curve_acc, curve_ptrue, curve_prest = [], [], []
    for t, Xt in data.iter_time_resolved(test, dec.band, TIME_ENDS_S):
        Pt = dec.predict_proba(Xt)
        curve_acc.append(float(np.mean(np.argmax(Pt[:, mi_cols], 1) + 1 == ye)))
        curve_ptrue.append(float(np.mean(Pt[np.arange(len(ye)), [col[C.CLASSES[k]] for k in ye]])))
        if include_rest:
            curve_prest.append(float(np.mean(Pt[:, col["rest"]])))
    res["time_s"] = TIME_ENDS_S.tolist()
    res["time_acc"] = curve_acc
    res["time_ptrue"] = curve_ptrue
    if include_rest:
        res["time_prest"] = curve_prest

    # Single-window inference cost (the per-update compute in the online loop).
    x1 = Xe[:1]
    for _ in range(10):
        dec.predict_proba(x1)
    ts = []
    for i in range(200):
        t1 = time.perf_counter()
        dec.predict_proba(Xe[i % len(Xe): i % len(Xe) + 1])
        ts.append(time.perf_counter() - t1)
    res["infer_ms_median"] = float(np.median(ts) * 1e3)
    res["infer_ms_p99"] = float(np.percentile(ts, 99) * 1e3)
    if pipeline == "eegnet":
        res["best_epoch"] = int(dec.estimator.best_epoch_)

    dec.meta.update(acc=res["acc"], kappa=res["kappa"], trained_on=f"A0{subject}T")
    dec.save(C.MODEL_DIR / f"A0{subject}_{pipeline}{'_rest' if include_rest else ''}.pkl")
    res["total_s"] = round(time.time() - t0, 1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--pipelines", default="csp_lda,mdm,ts_lr,eegnet")
    ap.add_argument("--rest", choices=["no", "yes", "both"], default="both",
                    help="train 4-class MI models, 5-class (MI + rest) models, or both")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--eegnet-epochs", type=int, default=120)
    ap.add_argument("--eegnet-patience", type=int, default=30)
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "benchmark.jsonl"))
    args = ap.parse_args(argv)

    os.environ["OMP_NUM_THREADS"] = "1"  # one thread per worker process
    rests = {"no": [False], "yes": [True], "both": [False, True]}[args.rest]
    pipes = args.pipelines.split(",")
    # Slowest jobs first so the pool stays busy.
    jobs = [(s, p, r) for p in sorted(pipes, key=lambda p: p != "eegnet")
            for r in rests for s in _parse_subjects(args.subjects)]
    eegnet_kw = dict(max_epochs=args.eegnet_epochs, patience=args.eegnet_patience, n_threads=1)

    C.RESULTS_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as ex, open(args.out, "a") as fout:
        futs = {ex.submit(run_job, s, p, r, eegnet_kw): (s, p, r) for s, p, r in jobs}
        for fut in as_completed(futs):
            s, p, r = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # keep the other jobs going
                print(f"FAILED A0{s} {p} rest={r}: {e!r}", flush=True)
                continue
            fout.write(json.dumps(res) + "\n")
            fout.flush()
            extra = f" bacc5={res['bacc5']:.3f} restAUC={res['rest_auc']:.3f}" if r else ""
            print(f"A0{s} {p:8s} rest={int(r)} acc={res['acc']:.3f} kappa={res['kappa']:.3f}{extra} "
                  f"infer={res['infer_ms_median']:.2f}ms ({res['total_s']}s)", flush=True)


if __name__ == "__main__":
    main()
