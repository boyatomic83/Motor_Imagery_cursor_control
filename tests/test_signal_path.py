"""The online path must reproduce offline processing exactly, chunk boundaries notwithstanding."""
import numpy as np
import pytest

from micursor import config as C
from micursor.data import windows_at
from micursor.filters import StreamingFilter, causal_filter, design_bandpass
from micursor.models import new_decoder
from micursor.online import OnlineDecoder


def _synthetic_eeg(n, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / C.FS
    x = rng.standard_normal((n, C.N_EEG)) * 10
    x += 20 * np.sin(2 * np.pi * 10 * t)[:, None] * rng.uniform(0.2, 1, C.N_EEG)  # mu rhythm
    x += 300.0  # DC offset: must not cause a start-up transient
    return x


def test_streaming_filter_matches_offline_for_any_chunking():
    x = _synthetic_eeg(5000)
    sos = design_bandpass(8, 30, C.FS)
    ref = causal_filter(x, sos)
    rng = np.random.default_rng(1)
    f = StreamingFilter(sos, C.N_EEG)
    out, i = [], 0
    while i < len(x):
        n = int(rng.integers(1, 40))
        out.append(f.process(x[i:i + n]))
        i += n
    np.testing.assert_allclose(np.concatenate(out), ref, rtol=0, atol=1e-9)
    # steady-state init: no step response from the DC offset
    assert np.abs(ref[:50]).max() < 5 * np.abs(ref[1000:]).std()


@pytest.fixture(scope="module")
def tiny_decoder():
    """TS+LR on synthetic 5-class data where class k modulates the power of channel k."""
    rng = np.random.default_rng(0)
    X, y = [], []
    for k in range(5):
        for _ in range(30):
            w = rng.standard_normal((C.N_EEG, C.WINDOW))
            w[k] *= 3.0
            X.append(w)
            y.append(k)
    dec = new_decoder("ts_lr", 0, include_rest=True)
    return dec.fit(np.array(X), np.array(y))


@pytest.mark.parametrize("chunk", [1, 7, 10, 32])
def test_online_decoder_equals_offline_batch(tiny_decoder, chunk):
    x = _synthetic_eeg(3000, seed=2)
    ts = np.arange(len(x)) / C.FS
    online = OnlineDecoder(tiny_decoder, tau_s=0.0)
    got_ts, got_p = [], []
    for i in range(0, len(x), chunk):
        out = online.push(x[i:i + chunk], ts[i:i + chunk])
        if out is not None:
            got_ts.append(out.src_ts)
            got_p.append(out.probs)
    assert len(got_p) > 0
    xf = causal_filter(x, design_bandpass(*tiny_decoder.band, C.FS))
    ends = np.round(np.array(got_ts) * C.FS).astype(int) + 1  # window ends just after newest sample
    ref = tiny_decoder.predict_proba(windows_at(xf, ends, C.WINDOW))
    np.testing.assert_allclose(np.array(got_p), ref, atol=1e-10)


def test_velocity_is_probability_weighted_direction(tiny_decoder):
    online = OnlineDecoder(tiny_decoder, tau_s=0.0)
    x = _synthetic_eeg(C.WINDOW + 10, seed=3)
    out = online.push(x, np.arange(len(x)) / C.FS)
    dirs = np.array([C.DIRECTIONS[c] for c in C.CLASSES])
    np.testing.assert_allclose(out.velocity, out.smoothed @ dirs)
    assert np.hypot(*out.velocity) <= 1.0 + 1e-12


def test_dropouts_do_not_poison_filter_state(tiny_decoder):
    online = OnlineDecoder(tiny_decoder, tau_s=0.0)
    x = _synthetic_eeg(4000, seed=4)
    x[1000:1010, 3] = np.nan  # a burst of dropped samples on one channel
    ts = np.arange(len(x)) / C.FS
    outs = [(i, online.push(x[i:i + 10], ts[i:i + 10])) for i in range(0, len(x), 10)]
    valid = [(i, o) for i, o in outs if o is not None]
    # no output while the bad samples are inside the 2 s window ...
    assert not any(1000 <= i < 1010 + C.WINDOW - 10 for i, _ in valid)
    # ... and finite outputs afterwards (IIR state survived)
    after = [o for i, o in valid if i >= 1010 + C.WINDOW]
    assert after and all(np.isfinite(o.probs).all() for o in after)
    assert np.isfinite(online.filter.zi).all()
