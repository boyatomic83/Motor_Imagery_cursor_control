# Real-time motor-imagery cursor control

Imagined movement → 2-D cursor velocity, decoded from 22-channel scalp EEG in real time.

A decoder is trained on day 1 of **BCI Competition IV dataset 2a** (9 subjects, 4 imagined
movements: left hand, right hand, feet, tongue). Day 2's *continuous* recording is then
**replayed chunk-by-chunk over LabStreamingLayer as a simulated headset**. A separate decoder
process turns every 40 ms chunk into class probabilities and a velocity, and a third process
moves a cursor through a center-out task. The same control stream can also drive the real OS
mouse pointer.

**Live interactive demo: https://boyatomic83.github.io/Motor_Imagery_cursor_control/**
(in-browser replay of the real decoder stream, with adjustable controller settings, measured
latency and cross-session results; source in `web/`, data exported by `python -m micursor.export_web`)

![demo](results/demo_A07.gif)

*Subject A07, session E, live LSL pipeline (full 100 s video: `results/demo_A07.mp4`). The
target is the movement the subject was cued to imagine; the decoder has never seen this day's
data.*

## Headline numbers

| | |
|---|---|
| **End-to-end latency**: newest EEG sample → frame on screen, live 3-process LSL pipeline, 14,955 updates | **7.2 ms median · 16.4 ms p99 · 52.6 ms max** (TS+LR); 8.0 / 16.1 / 95.5 ms (EEGNet). Every update < 100 ms. |
| **Decode cost per update**: causal filter + covariance + tangent space + LR | 1.9 ms median at 25 Hz updates (one CPU thread) |
| **Offline 4-class accuracy, cross-session** (train day 1 → test day 2, 9 subjects) | Riemannian TS+LR **65.3%** (κ 0.54) · EEGNet 64.4% (κ 0.53) · CSP+LDA 62.6% · MDM 56.8%. Chance = 25%. |
| **Center-out cursor task on day 2** (4 targets, 4 s per trial, all 2,592 trials) | TS+LR: **40.7% hits**, 3.2 bits/min mean; best subjects 7.6–8.3 bits/min |

For context, the BCI Competition IV 2a winner (FBCSP) reported mean κ = 0.57 on the same
train/test split. That figure is the *best κ over time*; ours is measured at one fixed window,
so the comparison is close but not like-for-like.

## Architecture

```mermaid
flowchart LR
    A["micursor.stream<br/>session-E replay<br/>22 ch · 250 Hz<br/>10-sample chunks"] -- "LSL: EEG" --> B
    A -- "LSL: Markers<br/>trial_start · cue/&lt;class&gt;" --> C
    B["micursor.decoder_node<br/>causal 8–30 Hz IIR (stateful)<br/>2 s ring buffer<br/>Riemannian TS+LR / EEGNet<br/>EMA posterior → velocity"] -- "LSL: MI-Control<br/>vx, vy, P(5), timestamps" --> C
    C["micursor.cursor_app<br/>center-out task<br/>event-driven render<br/>latency accounting"]
    B -. "LSL: MI-Control" .-> D["micursor.os_cursor<br/>moves the real pointer"]
```

| Imagined movement | Cursor direction |
|---|---|
| left hand | ← |
| right hand | → |
| feet | ↓ |
| tongue | ↑ |
| rest / no intent | stays still |

Velocity is the probability-weighted sum of these directions after exponential smoothing
(τ) and sharpening (posterior^γ, renormalised). Rest maps to zero, so uncertainty and idling
produce little motion.

### What keeps it honest

1. **One causal signal path.** Training windows are band-passed with the *same* stateful
   `sosfilt` (same steady-state initial conditions) that runs live, never `filtfilt`.
   `tests/test_signal_path.py` checks that chunk-by-chunk online probabilities match offline
   batch decoding to 1e-10 for chunk sizes 1, 7, 10 and 32. The live LSL demo reproduces the
   offline replay trial for trial: same outcomes and same hit times.
2. **Strict day-1 / day-2 split.** Models see only session T. The cursor dynamics (τ, γ,
   speed) are chosen by leave-one-run-out *within* session T (`micursor.tune`, 54 folds ×
   100 settings). Session E is only ever used for the reported numbers. The tuned setting
   predicted 3.33 bits/min on held-out T runs and delivered 3.19 on E.
3. **Intentional control, not passive state detection.** The online model has a 5th **rest**
   class trained on the pre-cue fixation period, so the cursor holds still when nothing is
   being imagined (TS+LR rest-vs-intent AUC 0.85). MI training crops start ≥ 0.5 s after
   the cue, so the visual response to the arrow can't leak into the decoder as a fake
   "intent" signal.
4. **Latency is measured, not estimated.** Each control sample carries the LSL timestamp of
   the newest EEG sample it used, plus decoder receive/send times. The UI stamps the frame
   flip, so every update is decomposed per stage (see below).
5. **Robust to bad data.** NaN dropouts are zeroed before the IIR filter (otherwise they
   poison its state forever) and decoding pauses until they leave the window. Flat channels
   are skipped too, since they'd make the covariance singular. Both are tested.

## Results

### Offline decoding (cross-session)

![accuracy](results/fig_accuracy.png)

![time-resolved](results/fig_time_resolved.png)

The right panel is what the online decoder "sees". As the 2 s window slides into the
imagery period, P(rest) falls and P(imagined class) rises; both reverse after imagery ends.
Per-subject tables: [`results/RESULTS.md`](results/RESULTS.md).

### Pseudo-online cursor control (session E, every trial)

![trajectories](results/fig_trajectories_ts_lr.png)

| | hit | wrong target | timeout | time to hit | bits/min |
|---|---|---|---|---|---|
| TS+LR (+rest), mean of 9 | **40.7%** | 35.8% | 23.5% | 2.20 s | **3.19** |
| best subjects (A01 / A03 / A07) | 56–60% | 14–31% | 14–26% | 2.2–2.8 s | 7.6–8.3 |
| EEGNet (+rest), mean of 9 | 28.6% | 47.6% | 23.8% | 1.72 s | 0.94 |

### Real-time latency

![latency](results/fig_latency_ts_lr.png)

Five minutes of real-time streaming per decoder on a 4-vCPU cloud VM, with every update
included:

| Decoder | median | p95 | p99 | max | EEG→decoder | decode | decoder→UI | render+flip |
|---|---|---|---|---|---|---|---|---|
| TS+LR | **7.2 ms** | 10.6 | 16.4 | 52.6 | 0.33 | 1.88 | 0.28 | 4.48 |
| EEGNet | **8.0 ms** | 11.1 | 16.1 | 95.5 | 0.41 | 1.80 | 0.30 | 5.18 |

(stage columns are medians, in ms)

Tail events are rare (4 of 14,955 updates above 50 ms). They look like OS scheduling stalls
on a shared 4-vCPU VM rather than slow code: the worst ones sit in the decoder→UI stage (the UI
process wasn't scheduled to pull), and single spikes appear in every stage (decode p99.9 is
11 ms, max 34 ms). Pinning processes to cores or using a real-time scheduling class would trim
the tail.

## Findings worth knowing

- **Offline accuracy ≠ online controllability.** EEGNet matches TS+LR offline (64.4% vs
  65.3%) and detects rest better on clean windows (AUC 0.93 vs 0.85). In continuous control,
  though, it hits the wrong target 48% of the time. Its P(rest) collapses from 0.58 to 0.24
  within 0.5 s of the cue, while 75% of the window is still pre-cue fixation. The covariance
  model decays gradually (0.66 → 0.60). The CNN appears to fire on the visual response to the
  cue arrow at the newest edge of the window, a transitional window it never saw in training.
  Self-paced use has no cue, but this replay does, and the overconfidence is amplified by
  γ = 3 sharpening (which was tuned on TS+LR). Calibration on *transitional* windows matters
  as much as accuracy on clean ones.
- **System latency is not response time.** The pipeline adds < 20 ms (p99), but intent
  becomes decodable only as event-related desynchronisation builds up over ~1–2 s inside a
  2 s window. Hits arrive at 2.2 s on average. Shorter windows trade accuracy for
  responsiveness.
- **Tuning objective shapes behaviour.** Maximising bits/min chose a fast, sharp cursor
  (400 px/s, γ = 3, τ = 0.5 s) that triples throughput over the untuned default
  (1.15 → 3.33 bits/min on held-out T runs). The cost is more wrong-target selections: within
  a 4 s trial, a slower cursor turns errors into timeouts rather than hits.
- **Subject variability dominates.** A02, A05 and A06 sit near 42–48% offline for every
  method, and their cursor control is near chance. A05's 5-class models fall to chance with
  every method; it also has the weakest rest-vs-intent separation (AUC 0.63–0.70 for the
  covariance methods).

## Limitations (read before quoting numbers)

- **Pseudo-online, open loop.** The subjects never saw this cursor; the brain signals were
  recorded in 2008 with arrow cues. Closed-loop use changes behaviour (users adapt and the
  decoder can co-adapt), so these are replay numbers, not a user study.
- **Latency scope.** Measured from the moment a chunk is published on LSL (the simulated
  amplifier) to the frame flip. It excludes amplifier/driver buffering and display scan-out,
  since there's no photodiode. The oldest sample in a 10-sample chunk waits up to a further
  36 ms; even adding that, the worst update stays under 100 ms. Headless rendering has no
  vsync; a real 60 Hz display adds 0–16.7 ms.
- **EEG ceiling.** ~3 bits/min (0.05 bits/s) is typical for non-invasive 4-class MI.
  Intracortical systems report bit rates one to two orders of magnitude higher. That gap is
  the reason to implant.

## Run it in GitHub Codespaces

The repo ships with a `.devcontainer` (Python 3.12, CPU PyTorch, ffmpeg, and a browser
desktop) and with the **trained models in `models/`**, so no retraining is needed for the demo.
Pick a 4-core machine.

1. **Code → Codespaces → Create codespace on main**, then wait for `postCreateCommand` to
   finish installing dependencies.
2. Fetch the dataset (the demo replays session E from it):

   ```bash
   ./scripts/download_data.sh
   ```

3. Open the **Ports** tab, then open port **6080** ("Desktop (noVNC)") in the browser and
   connect with the password `vscode`.
4. Run the demo. The pygame window appears in that browser desktop:

   ```bash
   DISPLAY=:1 python -m micursor.demo --subject 7
   ```

Without the desktop, record a video instead:

```bash
python -m micursor.demo --subject 7 --headless --duration 90 --record results/my_demo.mp4
```

Run the tests:

```bash
python -m pytest -q
```

`--os-cursor` moves the pointer of the machine the code runs on. In a codespace that is the
remote desktop's pointer, not your laptop's, so run it locally to steer your own cursor.
The models were pickled with scikit-learn 1.9 / PyTorch 2.15. If a different version refuses
to load them, retrain with `python -m micursor.train --subjects 1-9 --pipelines ts_lr --rest yes`
(about 2 minutes for TS+LR).

## Quickstart (local)

```bash
python -m venv .venv && . .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
./scripts/download_data.sh        # BCI IV 2a, BNCI .mat format (~770 MB); Kaggle mirror as fallback
```

```bash
python -m micursor.train --subjects 1-9 --pipelines ts_lr,eegnet --rest both
```

```bash
python -m micursor.tune --pipeline ts_lr           # control dynamics, session T only
```

```bash
python -m micursor.demo --subject 7 --pipeline ts_lr          # opens the window
```

Move the real mouse pointer as well (needs `pynput`; it moves your actual cursor, so stop it
with Ctrl+C):

```bash
python -m micursor.demo --subject 7 --os-cursor
```

Run the nodes separately, e.g. the decoder on another machine on the same network (LSL
discovers streams automatically):

```bash
python -m micursor.stream --subject 7 --session E
```

```bash
python -m micursor.decoder_node --model models/A07_ts_lr_rest.pkl
```

```bash
python -m micursor.cursor_app
```

To reproduce every number and figure here (~45 min on 4 cores):

```bash
./scripts/reproduce.sh
```

## Layout

| Path | What it does |
|---|---|
| `micursor/data.py` | BNCI `.mat` loader, training crops, evaluation windows |
| `micursor/filters.py` | causal stateful IIR filter, identical offline and online |
| `micursor/models/` | CSP+LDA, MDM, tangent space + LR (pyRiemann), EEGNet-8,2 (PyTorch) |
| `micursor/train.py` | cross-session benchmark (T → E), parallel over jobs |
| `micursor/online.py` | `OnlineDecoder`: chunks → filtered ring buffer → posterior → velocity |
| `micursor/task.py` | `CenterOutTask`: data-time-driven cursor physics and scoring (Wolpaw ITR) |
| `micursor/simulate.py` | fast replay of session E through the exact online code path |
| `micursor/tune.py` | leave-one-run-out selection of τ / γ / speed on session T |
| `micursor/stream.py` | LSL replay of a session as a live headset (EEG + markers) |
| `micursor/decoder_node.py` | LSL EEG in → LSL control out |
| `micursor/cursor_app.py` | pygame UI, event-driven rendering, per-stage latency logging, MP4 recording |
| `micursor/os_cursor.py` | drives the system mouse pointer from the control stream |
| `micursor/report.py` | `results/RESULTS.md` and figures |
| `micursor/export_web.py` | exports real decoder output + summary data for the web demo |
| `web/` | the interactive web demo (static; served from the `gh-pages` branch) |
| `tests/` | signal-path equivalence, dropout handling, task logic, LSL round trip, EEGNet |

Data: Brunner, Leeb, Müller-Putz, Schlögl, Pfurtscheller, *BCI Competition 2008 – Graz data
set A* (BNCI Horizon 2020, 001-2014). EEGNet: Lawhern et al., *J. Neural Eng.* 15 (2018).
Riemannian methods: Barachant et al., *IEEE TBME* 59 (2012); pyRiemann.
