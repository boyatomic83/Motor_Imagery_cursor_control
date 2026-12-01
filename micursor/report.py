"""Aggregate results into results/RESULTS.md and figures.

    python -m micursor.report
"""
from __future__ import annotations

import json

import numpy as np

from . import config as C
from .models import PIPELINES

# Categorical slots 1-4 (light-surface steps); identity is also carried by legend + table.
PIPE_COLORS = {"csp_lda": "#257de0", "mdm": "#f47230", "ts_lr": "#00b894", "eegnet": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["Inter", "DejaVu Sans"], "font.size": 10, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    return plt


def load_benchmark():
    rows = [json.loads(l) for l in open(C.RESULTS_DIR / "benchmark.jsonl")]
    # keep the latest entry per (subject, pipeline, rest)
    out = {}
    for r in rows:
        out[(r["subject"], r["pipeline"], r["rest"])] = r
    return out


def fig_accuracy(B, pipes, subjects, path):
    plt = _style()
    fig, ax = plt.subplots(figsize=(9.5, 3.6), dpi=160)
    groups = [f"A0{s}" for s in subjects] + ["mean"]
    n = len(pipes)
    w = 0.8 / n
    for i, p in enumerate(pipes):
        acc = [B[(s, p, False)]["acc"] for s in subjects]
        vals = acc + [np.mean(acc)]
        x = np.arange(len(groups)) + (i - (n - 1) / 2) * w
        ax.bar(x, vals, w * 0.92, color=PIPE_COLORS[p], label=f"{PIPELINES[p]['label']} ({np.mean(acc):.1%})")
    ax.axhline(0.25, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(-0.55, 0.26, "chance", color=INK2, fontsize=8, ha="left", va="bottom")
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.set_ylim(0, 1); ax.set_ylabel("4-class accuracy (session E)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=9)
    ax.set_title("Cross-session decoding: trained on day 1 (T), tested on day 2 (E), window cue+0.5–2.5 s",
                 fontsize=10, pad=30, loc="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_time_resolved(B, pipes, subjects, path, online_pipe="ts_lr"):
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=160)
    t = np.array(B[(subjects[0], pipes[0], False)]["time_s"])
    ax = axes[0]
    for p in pipes:
        acc = np.mean([B[(s, p, False)]["time_acc"] for s in subjects], 0)
        ax.plot(t, acc, color=PIPE_COLORS[p], lw=2, label=PIPELINES[p]["label"])
    ax.set_title("Accuracy as the 2 s window slides through the trial", fontsize=10, loc="left")
    ax2 = axes[1]
    key = (subjects[0], online_pipe, True)
    if key in B:
        pt = np.mean([B[(s, online_pipe, True)]["time_ptrue"] for s in subjects], 0)
        pr = np.mean([B[(s, online_pipe, True)]["time_prest"] for s in subjects], 0)
        ax2.plot(t, pt, color=PIPE_COLORS[online_pipe], lw=2, label="P(imagined class)")
        ax2.plot(t, pr, color=INK2, lw=2, ls=(0, (5, 2)), label="P(rest)")
        ax2.set_title(f"Online model ({PIPELINES[online_pipe]['label']} + rest): posterior", fontsize=10, loc="left")
    for a in axes:
        a.axvspan(0, C.MI_DURATION_S, color="#f2f2f2", zorder=0)
        a.text(0.08, 0.96, "imagery period", color=INK2, fontsize=8, transform=a.get_xaxis_transform(), va="top")
        a.axvline(0, color=INK2, lw=1)
        a.set_xlabel("window end relative to cue (s)")
        a.set_ylim(0, 1)
        a.legend(fontsize=8, loc="upper right")
    axes[0].axhline(0.25, color=INK2, lw=1, ls=(0, (4, 3)))
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_ylabel("4-class accuracy (mean of 9)")
    axes[1].set_ylabel("mean probability")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_latency(csv_path, path, title):
    plt = _style()
    d = np.genfromtxt(csv_path, delimiter=",", names=True)
    e2e = d["end_to_end_ms"]
    stages = ["eeg_to_decoder_ms", "compute_ms", "control_to_ui_ms", "ui_to_flip_ms"]
    names = ["EEG → decoder\n(LSL)", "decode\n(filter+classify)", "decoder → UI\n(LSL)", "UI render\n+ flip"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=160, gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]
    ax.hist(e2e, bins=np.arange(0, max(40, np.percentile(e2e, 99.9)) + 0.5, 0.5), color="#257de0", lw=0)
    for q, ls in ((50, "-"), (99, (0, (4, 3)))):
        v = np.percentile(e2e, q)
        ax.axvline(v, color=INK, lw=1, ls=ls)
        ax.text(v, 0.97, f" p{q} {v:.1f} ms", transform=ax.get_xaxis_transform(), fontsize=8, va="top", color=INK)
    ax.set_xlabel("newest EEG sample → frame on screen (ms)"); ax.set_ylabel("decoder updates")
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    med = [np.median(d[s]) for s in stages]
    p95 = [np.percentile(d[s], 95) for s in stages]
    y = np.arange(len(stages))[::-1]
    ax.barh(y, p95, 0.6, color="#cce3fd", label="p95")
    ax.barh(y, med, 0.6, color="#257de0", label="median")
    for yi, m, p in zip(y, med, p95):
        ax.text(p + 0.1, yi, f"{m:.2f} / {p:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlabel("ms (median / p95)"); ax.set_xlim(0, max(p95) * 1.45)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Where the time goes", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return dict(n=len(e2e), median=float(np.median(e2e)), p95=float(np.percentile(e2e, 95)),
                p99=float(np.percentile(e2e, 99)), max=float(e2e.max()),
                stages={s: dict(median=float(m), p95=float(p)) for s, m, p in zip(stages, med, p95)})


def main():
    B = load_benchmark()
    subjects = sorted({k[0] for k in B})
    pipes = [p for p in PIPELINES if all((s, p, False) in B for s in subjects)]
    lines = ["# Results", "", "All numbers: decoder trained on session T (day 1) only, evaluated on session E (day 2).", ""]

    lines += ["## Offline 4-class benchmark (window cue+0.5–2.5 s)", "",
              "| Subject | " + " | ".join(PIPELINES[p]["label"] for p in pipes) + " |",
              "|---|" + "---|" * len(pipes)]
    for s in subjects:
        lines.append(f"| A0{s} | " + " | ".join(f"{B[(s, p, False)]['acc']:.1%} (κ {B[(s, p, False)]['kappa']:.2f})" for p in pipes) + " |")
    lines.append("| **mean ± sd** | " + " | ".join(
        f"**{np.mean([B[(s, p, False)]['acc'] for s in subjects]):.1%}** ± {np.std([B[(s, p, False)]['acc'] for s in subjects]):.1%} "
        f"(κ {np.mean([B[(s, p, False)]['kappa'] for s in subjects]):.2f})" for p in pipes) + " |")
    lines.append("| inference / window | " + " | ".join(
        f"{np.median([B[(s, p, False)]['infer_ms_median'] for s in subjects]):.2f} ms" for p in pipes) + " |")
    lines += ["", "Reference point: the BCI Competition IV 2a winner (FBCSP) scored mean κ = 0.57 on the same split.", ""]

    rest_pipes = [p for p in pipes if all((s, p, True) in B for s in subjects)]
    if rest_pipes:
        lines += ["## Online models: 4 MI classes + rest (idle state)", "",
                  "| Pipeline | 4-class acc | 5-class balanced acc | rest-vs-intent AUC |", "|---|---|---|---|"]
        for p in rest_pipes:
            g = lambda k: np.mean([B[(s, p, True)][k] for s in subjects])
            lines.append(f"| {PIPELINES[p]['label']} | {g('acc'):.1%} | {g('bacc5'):.1%} | {g('rest_auc'):.3f} |")
        lines.append("")

    fig_accuracy(B, pipes, subjects, C.RESULTS_DIR / "fig_accuracy.png")
    fig_time_resolved(B, pipes, subjects, C.RESULTS_DIR / "fig_time_resolved.png")

    for p in PIPELINES:
        f = C.RESULTS_DIR / f"online_sim_{p}.json"
        if not f.exists():
            continue
        sim = json.loads(f.read_text())
        rows = sim["subjects"]
        prm = sim["params"]
        lines += [f"## Pseudo-online center-out task — {PIPELINES[p]['label']} + rest", "",
                  f"Continuous session-E replay through the online code path (10-sample chunks, decode every 40 ms). "
                  f"Control dynamics tau={prm['tau']} s, gamma={prm['gamma']}, speed={prm['speed']:.0f} px/s "
                  f"(chosen on session T by leave-one-run-out). Targets 250 px from centre, radius 60 px, 4 s per trial.", "",
                  "| Subject | hit | wrong target | timeout | time to hit | bits/min |", "|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| A0{r['subject']} | {r['hit_rate']:.1%} | {r['wrong_rate']:.1%} | {r['timeout_rate']:.1%} | "
                         f"{r['mean_time_to_hit_s']:.2f} s | {r['bits_per_min']:.2f} |")
        m = lambda k: np.nanmean([r[k] for r in rows])
        lines += [f"| **mean** | **{m('hit_rate'):.1%}** | {m('wrong_rate'):.1%} | {m('timeout_rate'):.1%} | "
                  f"{m('mean_time_to_hit_s'):.2f} s | **{m('bits_per_min'):.2f}** |", ""]

    lat = {}
    for p in PIPELINES:
        f = C.RESULTS_DIR / f"latency_{p}.csv"
        if f.exists():
            lat[p] = fig_latency(f, C.RESULTS_DIR / f"fig_latency_{p}.png",
                                 f"End-to-end latency, live LSL pipeline ({PIPELINES[p]['label']})")
    if lat:
        lines += ["## Real-time latency (live 3-process LSL pipeline)", "",
                  "| Decoder | updates | median | p95 | p99 | max | EEG→decoder | decode | decoder→UI | render+flip |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for p, L in lat.items():
            st = L["stages"]
            lines.append(f"| {PIPELINES[p]['label']} | {L['n']} | **{L['median']:.1f} ms** | {L['p95']:.1f} ms | {L['p99']:.1f} ms | "
                         f"{L['max']:.1f} ms | " + " | ".join(f"{st[k]['median']:.2f}" for k in st) + " |")
        lines += ["", "Every decoder update of the run is included. 'decode' = filter + covariance/CNN + "
                  "smoothing; 'render+flip' = event-driven frame draw after a control sample arrives.", ""]
        (C.RESULTS_DIR / "latency_summary.json").write_text(json.dumps(lat, indent=1))
    (C.RESULTS_DIR / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
