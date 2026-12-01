import math

import numpy as np
import pytest

from micursor import config as C
from micursor.task import CenterOutTask, wolpaw_bits


def _run(task, velocity_fn, t_end, dt=0.04):
    t = 0.0
    while t <= t_end:
        task.step(t, np.asarray(velocity_fn(t)))
        t = round(t + dt, 6)


def test_constant_velocity_hits_cued_target_at_expected_time():
    task = CenterOutTask(speed=200, target_dist=250, target_radius=50)
    task.add_marker(0.0, "trial_start")
    task.add_marker(2.0, "cue", "right_hand")
    _run(task, lambda t: (1.0, 0.0), 8.0)
    [r] = task.results
    assert r.outcome == "hit" and r.selected == "right_hand"
    assert r.time_s == pytest.approx((250 - 50) / 200, abs=0.05)


def test_wrong_target_and_timeout():
    task = CenterOutTask(speed=200)
    task.add_marker(0.0, "trial_start")
    task.add_marker(2.0, "cue", "feet")
    task.add_marker(10.0, "trial_start")
    task.add_marker(12.0, "cue", "tongue")
    _run(task, lambda t: (-1.0, 0.0) if t < 10 else (0.0, 0.0), 20.0)
    assert [r.outcome for r in task.results] == ["wrong", "timeout"]
    assert task.results[0].selected == "left_hand"
    assert task.results[1].time_s == C.MI_DURATION_S


def test_cursor_resets_to_centre_at_cue_and_idles_in_fixation():
    task = CenterOutTask(speed=100)
    task.add_marker(0.0, "trial_start")
    task.add_marker(2.0, "cue", "left_hand")
    _run(task, lambda t: (0.0, 0.5), 1.96)  # drift during fixation
    assert task.phase == "fixation" and task.pos[1] > 50
    task.step(2.0, np.zeros(2))
    assert task.phase == "active" and np.allclose(task.pos, 0)


def test_deadzone_suppresses_tiny_velocities():
    task = CenterOutTask(speed=250, deadzone=0.1)
    task.add_marker(0.0, "trial_start")
    _run(task, lambda t: (0.05, 0.05), 1.9)
    assert np.allclose(task.pos, 0)


def test_wolpaw_bits():
    assert wolpaw_bits(1.0, 4) == pytest.approx(2.0)
    assert wolpaw_bits(0.25, 4) == 0.0
    assert wolpaw_bits(0.1, 4) == 0.0
    p = 0.7
    assert wolpaw_bits(p, 4) == pytest.approx(2 + p * math.log2(p) + (1 - p) * math.log2((1 - p) / 3))
