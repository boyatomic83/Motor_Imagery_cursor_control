"""Pseudo-online replay of session E through the exact online code path, as fast as possible.

    python -m micursor.simulate --subjects 1-9 --pipeline ts_lr

Feeds the continuous recording chunk-by-chunk into OnlineDecoder and drives the
CenterOutTask, reproducing what the live LSL demo does (minus wall-clock pacing).
Writes results/online_sim_{pipeline}.json and trajectory plots.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import config as C
from . import data
from .models import MIDecoder
from .online import OnlineDecoder
from .task import CenterOutTask

# Categorical slots 1-4, light-surface steps (identity also carried by position + label).
CLASS_COLORS = {"left_hand": "#257de0", "right_hand": "#f47230", "feet": "#00b894", "tongue": "#f2a600"}


def session_markers(cues: np.ndarray, labels: np.ndarray):
    """(sample_index, kind, class) for every trial, in stream order."""
    out = []
    for cue, lab in zip(cues, labels):
        out.append((int(cue - C.CUE_OFFSET_S * C.FS), "trial_start", None))
        out.append((int(cue), "cue", C.CLASSES[int(lab)]))
    return out


def simulate(decoder: MIDecoder, session: data.Session, chunk: int = 10, tau_s: float = 0.3,
             gamma: float = 1.0, task_kw: dict | None = None, max_samples: int | None = None, keep_outputs: bool = False):
    eeg, cues, labels = session.concatenated()
    if max_samples:
        eeg = eeg[:max_samples]
    ts = np.arange(len(eeg)) / C.FS
    online = OnlineDecoder(decoder, tau_s=tau_s, gamma=gamma)
    task = CenterOutTask(**(task_kw or {}))
    for idx, kind, cls in session_markers(cues, labels):
        if idx < len(eeg):
            task.add_marker(ts[idx], kind, cls)
    outputs, compute = [], []
    for i in range(0, len(eeg), chunk):
        out = online.push(eeg[i:i + chunk], ts[i:i + chunk])
        if out is None:
            continue
        task.step(out.src_ts, out.velocity)
        compute.append(out.compute_s)
        if keep_outputs:
            outputs.append(out)
    task.step(ts[-1] + 10.0, np.zeros(2))  # flush the final trial
    return task, outputs, np.array(compute)


def draw_trajectories(ax, task: CenterOutTask, title: str, small: bool = False):
    from matplotlib.patches import Circle

    colors = CLASS_COLORS
    for c, tp in task.targets.items():
        ax.add_patch(Circle(tp, task.target_radius, fc=colors[c], alpha=0.12, ec=colors[c], lw=1.2))
        if not small:
            ax.text(*(tp * 1.32), c.replace("_", " "), ha="center", va="center", color="#191919", fontsize=10)
    for r in task.results:
        p = np.array(r.path)
        if len(p) < 2:
            continue
        ax.plot(p[:, 1], p[:, 2], color=colors[r.target], lw=0.6 if small else 0.8,
                alpha=0.6 if r.outcome == "hit" else 0.18)
        if r.outcome == "hit":
            ax.plot(p[-1, 1], p[-1, 2], "o", color=colors[r.target], ms=1.8 if small else 2.5)
    s = task.summary()
    ax.set_title(f"{title}\nhit {s['hit_rate']:.0%} · wrong {s['wrong_rate']:.0%} · {s['bits_per_min']:.1f} bits/min",
                 fontsize=8 if small else 10, color="#191919")
    lim = task.arena_radius * (1.05 if small else 1.15)
    ax.set_xlim(-lim, lim); ax.set_ylim(lim, -lim)  # screen coordinates: +y down
    ax.set_aspect("equal"); ax.axis("off")


def plot_trajectories(task: CenterOutTask, title: str, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 6.2), dpi=150)
    draw_trajectories(ax, task, title)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_grid(tasks: dict, pipeline: str, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = len(tasks)
    cols = 3 if n > 4 else n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.3 * rows + 0.5), dpi=150, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (s, task) in zip(axes.flat, tasks.items()):
        draw_trajectories(ax, task, f"A0{s}", small=True)
    handles = [Line2D([], [], color=c, lw=2, label=k.replace("_", " ")) for k, c in CLASS_COLORS.items()]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Cursor paths, every session-E trial ({pipeline}, decoder trained on session T). "
                 "Faint = miss.", fontsize=9, y=0.955, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(path); plt.close(fig)


def main(argv=None):
    from .train import _parse_subjects

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", default="1-9")
    ap.add_argument("--pipeline", default="ts_lr")
    ap.add_argument("--chunk", type=int, default=10)
    cp = C.control_params()
    ap.add_argument("--tau", type=float, default=cp["tau"])
    ap.add_argument("--gamma", type=float, default=cp["gamma"])
    ap.add_argument("--speed", type=float, default=cp["speed"])
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args(argv)

    rows, tasks = [], {}
    for s in _parse_subjects(args.subjects):
        dec = MIDecoder.load(C.MODEL_DIR / f"A0{s}_{args.pipeline}_rest.pkl")
        task, _, comp = simulate(dec, data.load_session(s, "E"), chunk=args.chunk, tau_s=args.tau,
                                 gamma=args.gamma, task_kw=dict(speed=args.speed))
        summ = task.summary() | dict(subject=s, compute_ms_median=float(np.median(comp) * 1e3),
                                     compute_ms_p99=float(np.percentile(comp, 99) * 1e3))
        rows.append(summ)
        tasks[s] = task
        print(f"A0{s}: hit {summ['hit_rate']:.1%} wrong {summ['wrong_rate']:.1%} timeout {summ['timeout_rate']:.1%} "
              f"t_hit {summ['mean_time_to_hit_s']:.2f}s {summ['bits_per_min']:.2f} bits/min "
              f"fix-drift {summ['fixation_excursion_px_median']:.0f}px compute {summ['compute_ms_median']:.2f}ms", flush=True)
        if args.plots:
            plot_trajectories(task, f"A0{s} session E · {args.pipeline} (trained on session T)",
                              C.RESULTS_DIR / f"trajectories_A0{s}_{args.pipeline}.png")
    C.RESULTS_DIR.mkdir(exist_ok=True)
    if args.plots and len(tasks) > 1:
        plot_grid(tasks, args.pipeline, C.RESULTS_DIR / f"fig_trajectories_{args.pipeline}.png")
    out = C.RESULTS_DIR / f"online_sim_{args.pipeline}.json"
    out.write_text(json.dumps(dict(params=vars(args), subjects=rows), indent=1))
    keys = ["hit_rate", "wrong_rate", "timeout_rate", "mean_time_to_hit_s", "bits_per_min"]
    print("mean:", {k: round(float(np.nanmean([r[k] for r in rows])), 3) for k in keys})


if __name__ == "__main__":
    main()
