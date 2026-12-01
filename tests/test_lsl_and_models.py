import uuid

import numpy as np
import pytest

from micursor import config as C


def test_lsl_roundtrip_preserves_samples_and_timestamps():
    pylsl = pytest.importorskip("pylsl")
    from micursor import quiet_lsl
    from micursor.stream import make_eeg_info

    quiet_lsl()
    name = f"test-{uuid.uuid4().hex[:8]}"
    outlet = pylsl.StreamOutlet(make_eeg_info(name, name, 10), chunk_size=10)
    [info] = pylsl.resolve_byprop("name", name, timeout=5)
    inlet = pylsl.StreamInlet(info, processing_flags=pylsl.proc_clocksync)
    inlet.open_stream(timeout=5)
    x = np.random.default_rng(0).standard_normal((200, C.N_EEG)).astype(np.float32)
    stamps = []
    for i in range(0, 200, 10):
        now = pylsl.local_clock()
        outlet.push_chunk(x[i:i + 10], timestamp=now)
        stamps.append(now)
    got, got_ts = [], []
    deadline = pylsl.local_clock() + 5
    while sum(len(g) for g in got) < 200 and pylsl.local_clock() < deadline:
        s, t = inlet.pull_chunk(timeout=0.5, min_samples=1, as_numpy=True)
        if len(t):
            got.append(s)
            got_ts.append(t)
    got, got_ts = np.concatenate(got), np.concatenate(got_ts)
    np.testing.assert_array_equal(got, x)
    # newest sample of each chunk carries its push time; others are spaced at 1/fs
    np.testing.assert_allclose(got_ts[9::10], stamps, atol=1e-6)
    np.testing.assert_allclose(np.diff(got_ts[:10]), 1 / C.FS, atol=1e-6)


def test_eegnet_shapes_and_constraints():
    torch = pytest.importorskip("torch")
    from micursor.models.eegnet import EEGNet, EEGNetClassifier

    net = EEGNet(C.N_EEG, 5, 250)
    assert net(torch.zeros(3, 1, C.N_EEG, 250)).shape == (3, 5)
    with torch.no_grad():
        net.classifier.layer.weight.mul_(100)
    net.apply_constraints()
    assert net.classifier.layer.weight.norm(dim=1).max() <= 0.25 + 1e-5

    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, C.N_EEG, C.WINDOW)) * 10
    y = np.repeat([1, 2, 3, 4], 10)
    clf = EEGNetClassifier(max_epochs=2, patience=5).fit(X, y, groups=np.arange(40))
    p = clf.predict_proba(X[:5])
    assert p.shape == (5, 4) and np.allclose(p.sum(1), 1)


@pytest.mark.skipif(not (C.DATA_DIR / "A01T.mat").exists(), reason="dataset not downloaded")
def test_dataset_loading_and_crops():
    from micursor import data

    s = data.load_session(1, "T")
    assert len(s.runs) == 6 and s.n_trials == 288
    assert all(r.eeg.shape[1] == C.N_EEG for r in s.runs)
    labels = np.concatenate([r.labels for r in s.runs])
    assert np.bincount(labels)[1:].tolist() == [72, 72, 72, 72]
    X, y, g = data.make_crops(s, (8, 30), include_rest=True)
    n_mi, n_rest = len(C.MI_CROP_ENDS_S), len(C.REST_CROP_ENDS_S)
    assert X.shape == (288 * (n_mi + n_rest), C.N_EEG, C.WINDOW)
    assert (y == 0).sum() == 288 * n_rest
    assert len(np.unique(g)) == 288
