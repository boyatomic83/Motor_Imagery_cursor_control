# Real-Time Motor-Imagery Cursor Control

**Imagined movement → 2-D cursor control, decoded from 22-channel scalp EEG in real time.**

- Live demo: https://boyatomic83.github.io/Motor_Imagery_cursor_control/
- Code: https://github.com/boyatomic83/Motor_Imagery_cursor_control

---

## At a glance

| | |
|---|---|
| End-to-end latency (newest EEG sample → frame on screen) | **7.2 ms median**, 16.4 ms p99; all 14,955 live updates under 100 ms |
| Decode cost per update | 1.9 ms (filter + covariance + tangent space + logistic regression, one CPU thread) |
| 4-class accuracy on an unseen day (9 subjects) | **65.3%** (κ 0.54), Riemannian tangent space + LR; chance is 25% |
| Center-out cursor task, unseen day | 40.7% hits, 3.2 bits/min mean; best subjects 7.6–8.3 bits/min |

---

## The problem

Movement-restoring brain-computer interfaces have to decode *intent*: what the person is
trying to do, at the moment they try to do it, and nothing when they aren't trying. That's
harder than classifying a brain state after the fact. It needs a causal, low-latency signal
path, a decoder that holds up from one day to the next, and an explicit "no intent" state, so
the cursor doesn't drift whenever the brain is active.

This project builds that pipeline end to end on public non-invasive data and measures it
honestly.

## The data

**BCI Competition IV, dataset 2a** (Graz, 2008): 9 subjects, 22 EEG channels at 250 Hz, four
imagined movements (left hand, right hand, both feet, tongue). Each subject has two sessions
recorded on different days, with 288 cued trials each.

- **Session T (day 1):** the only data used for training and tuning.
- **Session E (day 2):** used only for the reported results. It is streamed as if it were a
  live headset.

Each trial: fixation cross at 0 s, an arrow cue at 2 s, motor imagery until 6 s, then a short
break.

## How it works

```
 session-E replay            decoder node                         cursor UI
 22 ch · 250 Hz     LSL      causal 8–30 Hz IIR (stateful)   LSL  center-out task
 10-sample chunks  ─────►    2 s ring buffer                ────► event-driven render
 + cue markers               classifier → 5 probabilities         per-stage latency log
                             smoothing → velocity          ────► (optional) real OS pointer
```

1. **Streaming.** The recorded session is replayed over LabStreamingLayer (LSL) in 40 ms
   chunks on a hard real-time schedule. Each chunk is timestamped at the moment it is
   published, as a real amplifier would. A second LSL stream carries the cue markers.
2. **Decoding.** Every chunk is band-passed with a stateful causal filter and appended to a
   2-second ring buffer, and the window is classified. That's 25 decodes per second.
3. **Control.** The class probabilities are smoothed (time constant τ), sharpened (exponent
   γ), and turned into a velocity: the probability-weighted sum of each class's direction.

   | Imagined movement | Cursor moves |
   |---|---|
   | left hand | left |
   | right hand | right |
   | feet | down |
   | tongue | up |
   | rest (no intent) | stays still |

4. **Display.** The UI redraws as soon as a control sample arrives rather than waiting for a
   fixed frame tick. It logs each update's full latency chain, and can also drive the real
   operating-system mouse pointer.

### Decoders compared

| Method | Idea |
|---|---|
| CSP + LDA | spatial filters that maximise variance differences between classes |
| Riemannian MDM | nearest class mean on the manifold of covariance matrices |
| **Riemannian tangent space + LR** | covariance matrices mapped to a flat tangent space, then logistic regression |
| EEGNet-8,2 | compact convolutional network designed for EEG |

The online models add a fifth **rest** class, trained on the pre-cue fixation period.

## What keeps the results honest

- **One causal signal path.** Training data goes through exactly the same stateful filter the
  live decoder uses, never a zero-phase offline filter. A test checks that chunk-by-chunk live
  output matches offline batch decoding to 1e-10. The live LSL run reproduced the offline
  replay trial for trial.
- **Strict day-1 / day-2 split.** Models and controller settings (τ, γ, cursor speed) were
  chosen using session T only, by leave-one-run-out. The tuned settings predicted
  3.33 bits/min on held-out day-1 runs and delivered 3.19 on day 2.
- **No cue leakage.** Imagery training windows start at least 0.5 s after the cue, so the
  brain's visual response to the arrow can't pose as "intent".
- **Measured latency.** Each control sample carries the timestamp of the newest EEG sample it
  used, so each stage's delay is measured directly rather than estimated.
- **Robust to bad data.** Dropped samples (NaNs) are cleaned before filtering, since otherwise
  they corrupt the filter state permanently. Decoding pauses until the bad data has left the
  window.

## Results

### Accuracy on an unseen day (4 classes, window 0.5–2.5 s after the cue)

| Subject | CSP + LDA | MDM | Tangent space + LR | EEGNet |
|---|---|---|---|---|
| A01 | 76.4% | 74.7% | 81.6% | 74.3% |
| A02 | 43.4% | 41.7% | 45.5% | 43.4% |
| A03 | 78.1% | 72.9% | 83.7% | 85.4% |
| A04 | 63.5% | 56.9% | 60.8% | 52.8% |
| A05 | 43.4% | 41.0% | 41.7% | 51.4% |
| A06 | 46.2% | 40.3% | 47.9% | 43.4% |
| A07 | 65.6% | 49.7% | 78.8% | 73.6% |
| A08 | 72.9% | 69.1% | 78.8% | 77.1% |
| A09 | 74.0% | 65.3% | 69.1% | 78.5% |
| **Mean** | **62.6%** (κ 0.50) | **56.8%** (κ 0.42) | **65.3%** (κ 0.54) | **64.4%** (κ 0.53) |

For reference, the competition winner (filter-bank CSP) reported mean κ 0.57 on the same
split. That was its best κ over time; these figures use one fixed window.

### Cursor control on the unseen day (all 2,592 trials)

Four targets 250 px from the centre, 4 seconds per trial.

| | Hit | Wrong target | Timeout | Time to hit | Bits/min |
|---|---|---|---|---|---|
| Tangent space + LR, mean of 9 | **40.7%** | 35.8% | 23.5% | 2.20 s | **3.19** |
| Best subjects (A01, A03, A07) | 56–60% | 14–31% | 14–26% | 2.2–2.8 s | 7.6–8.3 |
| EEGNet, mean of 9 | 28.6% | 47.6% | 23.8% | 1.72 s | 0.94 |

### Real-time latency (5 minutes of live streaming per decoder)

| Decoder | Median | p95 | p99 | Max | EEG → decoder | Decode | Decoder → UI | Render |
|---|---|---|---|---|---|---|---|---|
| Tangent space + LR | **7.2 ms** | 10.6 | 16.4 | 52.6 | 0.33 | 1.88 | 0.28 | 4.48 |
| EEGNet | **8.0 ms** | 11.1 | 16.1 | 95.5 | 0.41 | 1.80 | 0.30 | 5.18 |

All figures are in milliseconds; the stage columns are medians. Only 4 of 14,955 updates took
longer than 50 ms. Those look like operating-system scheduling stalls on a shared 4-core
cloud machine, not slow code.

## Key findings

1. **Offline accuracy isn't online control.** EEGNet almost matches the Riemannian model
   offline, yet it picks the wrong target 48% of the time when steering. Its belief that the
   user is resting collapses within half a second of the cue, while the 2-second window is
   still mostly pre-cue EEG. It appears to react to the visual response to the cue arrow. How
   well a model is calibrated on *transitional* windows matters as much as its accuracy on
   clean ones.
2. **Low latency isn't fast response.** The pipeline adds under 20 ms, but the brain's
   motor-imagery signal (event-related desynchronisation) takes 1–2 seconds to build up.
   Average time to hit a target is 2.2 s.
3. **The tuning objective shapes behaviour.** Maximising bits/min chose a fast, decisive cursor
   and tripled throughput over default settings. The cost is more wrong-target selections.
4. **People differ more than methods.** Three subjects stay near 45% whatever the model, while
   the best reach about 80%.

## Limitations

- **A replay, not a user study.** The subjects never saw this cursor. Closed-loop use changes
  behaviour as users and decoders adapt to each other.
- **Latency scope.** Measured from LSL publish to frame flip. Amplifier buffering and display
  scan-out aren't included, since there was no photodiode measurement.
- **The EEG ceiling.** About 3 bits/min is typical for non-invasive 4-class motor imagery.
  Intracortical systems report one to two orders of magnitude more, which is why implanted
  BCIs matter.

## Tech stack

Python · NumPy / SciPy · scikit-learn · pyRiemann · PyTorch · pylsl (LabStreamingLayer) ·
pygame · matplotlib · pynput · pytest. The web demo is plain HTML/JavaScript, with the cursor
task ported from Python and verified identical on all 148 exported trials.

## Run it

```bash
pip install -r requirements.txt
./scripts/download_data.sh
python -m micursor.demo --subject 7            # stream → decoder → cursor window
python -m micursor.demo --subject 7 --os-cursor  # also move the real mouse pointer
python -m pytest -q
```

The repository includes trained models and a Codespaces dev container with a browser desktop.
`./scripts/reproduce.sh` regenerates every result (about 45 minutes on 4 cores).

## References

- Brunner, Leeb, Müller-Putz, Schlögl, Pfurtscheller. *BCI Competition 2008, Graz data set A*.
  BNCI Horizon 2020, dataset 001-2014.
- Lawhern et al. *EEGNet: a compact convolutional neural network for EEG-based
  brain–computer interfaces*. Journal of Neural Engineering 15 (2018).
- Barachant et al. *Multiclass brain–computer interface classification by Riemannian
  geometry*. IEEE Transactions on Biomedical Engineering 59 (2012).
