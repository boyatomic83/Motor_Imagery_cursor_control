"""Real-time cursor UI: consumes the decoder's LSL control stream and plays a center-out task.

    python -m micursor.cursor_app                       # window
    python -m micursor.cursor_app --headless --record demo.mp4 --duration 90

Rendering is event-driven: a frame is drawn as soon as a new control sample arrives
(and at --fps otherwise for smooth animation), so a decoded update never waits for a
fixed frame tick. After every flip the app records, for each control sample shown in
that frame, the full latency chain (EEG push -> decoder -> UI -> frame flip).
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
from collections import deque

import numpy as np

from . import config as C

# Categorical slots 1-4 (dark-surface steps, validated adjacent-pair CVD-safe); rest is neutral.
# Class identity is never colour-alone: targets have fixed positions and text labels.
COLORS = {
    "rest": (156, 156, 156), "left_hand": (0x33, 0x8c, 0xed), "right_hand": (0xe7, 0x66, 0x24),
    "feet": (0x00, 0xa8, 0x88), "tongue": (0xd2, 0x8e, 0x05),
}
BG, PANEL, GRID, TEXT, MUTED = (17, 17, 17), (25, 25, 25), (48, 48, 48), (239, 239, 239), (156, 156, 156)
GOOD, BAD = (0x0a, 0xac, 0x23), (0xdc, 0x3c, 0x3d)  # status good / critical (always shown with a text label)
PRETTY = {"rest": "rest", "left_hand": "left hand", "right_hand": "right hand", "feet": "feet", "tongue": "tongue"}


class Recorder:
    def __init__(self, path: str, size: tuple[int, int], fps: int):
        self.fps = fps
        self.proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE)

    def write(self, frame_bytes: bytes) -> None:
        self.proc.stdin.write(frame_bytes)

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true", help="render off-screen (SDL dummy driver)")
    ap.add_argument("--fps", type=int, default=60, help="idle redraw rate; control samples trigger extra frames")
    ap.add_argument("--speed", type=float, default=C.control_params()["speed"], help="cursor speed (px/s) at full confidence")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--record", default=None, help="write an MP4 of the window (30 fps)")
    ap.add_argument("--log", default=None, help="CSV of per-sample latency breakdown")
    ap.add_argument("--title", default="")
    ap.add_argument("--eeg-stream", default=None, help="EEG stream name (default: first stream of type EEG)")
    args = ap.parse_args(argv)

    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame
    from pylsl import StreamInlet, local_clock, proc_clocksync, resolve_byprop

    from . import quiet_lsl

    quiet_lsl()

    from .filters import StreamingFilter, design_bandpass
    from .task import CenterOutTask

    def find(prop, value, timeout=30.0):
        s = resolve_byprop(prop, value, timeout=timeout)
        if not s:
            raise SystemExit(f"no LSL stream {prop}={value}")
        return s[0]

    pygame.display.init()
    pygame.font.init()
    W, H = 1280, 720
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Motor-imagery cursor control")
    font = lambda size, bold=False: pygame.font.SysFont("inter,dejavusans,arial,helvetica", size, bold=bold)
    f_sm, f_md, f_lg, f_xl = font(15), font(18), font(24, True), font(46, True)
    f_mono = pygame.font.SysFont("dejavusansmono,menlo,consolas,monospace", 15)

    ctrl_info = find("type", "Control")
    eeg_info = find("name", args.eeg_stream) if args.eeg_stream else find("type", "EEG")
    mk_info = find("name", eeg_info.name() + "-Markers")
    ctrl = StreamInlet(ctrl_info, max_buflen=5, processing_flags=proc_clocksync)
    eeg = StreamInlet(eeg_info, max_buflen=5, processing_flags=proc_clocksync)
    mk = StreamInlet(mk_info, max_buflen=60, processing_flags=proc_clocksync)
    for inl in (ctrl, eeg, mk):
        inl.open_stream(timeout=10)
        # The first clock-offset estimate blocks for ~175 ms; do it now, not inside the
        # first pull of the live loop (which would queue up a backlog of control samples).
        inl.time_correction(timeout=5)


    task = CenterOutTask(speed=args.speed)
    arena_c = np.array([360.0, 372.0])
    scale = 300.0 / task.arena_radius  # task px -> screen px (arena drawn r=300)

    # Live EEG preview: motor-strip channels band-passed for display.
    show = [C.EEG_CHANNELS.index(c) for c in ("C3", "Cz", "C4")]
    disp_filt = StreamingFilter(design_bandpass(8, 30, C.FS), C.N_EEG)
    eeg_hist = np.zeros((3 * C.FS, 3))

    probs = np.zeros(len(C.CLASSES)); probs[0] = 1.0
    vel = np.zeros(2)
    trail = deque(maxlen=45)
    lat_hist = deque(maxlen=750)          # ~30 s at 25 Hz
    stage_hist = deque(maxlen=750)
    rate_times = deque(maxlen=50)
    rec = Recorder(args.record, (W, H), 30) if args.record else None
    next_rec = None
    logf = open(args.log, "w", newline="") if args.log else None
    logw = csv.writer(logf) if logf else None
    if logw:
        logw.writerow(["src_ts", "eeg_to_decoder_ms", "compute_ms", "control_to_ui_ms", "ui_to_flip_ms", "end_to_end_ms"])

    t_start = local_clock()
    next_frame = t_start
    flash = None
    ended = False
    running = True
    eeg_buf = np.empty((1024, C.N_EEG), dtype=np.float32)

    def draw():
        screen.fill(BG)
        # ---- arena -------------------------------------------------------------
        cx, cy = arena_c
        pygame.draw.circle(screen, GRID, arena_c.astype(int), int(task.target_dist * scale), 1)
        pygame.draw.line(screen, GRID, (cx - 12, cy), (cx + 12, cy), 1)
        pygame.draw.line(screen, GRID, (cx, cy - 12), (cx, cy + 12), 1)
        now = local_clock()
        for c, tp in task.targets.items():
            p = (arena_c + tp * scale).astype(int)
            r = int(task.target_radius * scale)
            col = COLORS[c]
            if task.phase == "active" and c == task.target:
                pulse = 0.5 + 0.5 * np.sin(now * 6)
                glow = pygame.Surface((r * 4, r * 4), pygame.SRCALPHA)
                pygame.draw.circle(glow, (*col, int(40 + 40 * pulse)), (r * 2, r * 2), int(r * 1.6))
                screen.blit(glow, (p[0] - r * 2, p[1] - r * 2))
                pygame.draw.circle(screen, col, p, r)
            else:
                pygame.draw.circle(screen, tuple(int(v * 0.35) for v in col), p, r)
                pygame.draw.circle(screen, col, p, r, 2)
            lab = f_sm.render(PRETTY[c].upper(), True, col)
            off = np.array(C.DIRECTIONS[c]) * (r + 22)
            screen.blit(lab, lab.get_rect(center=(p + off).astype(int)))
        # trail + cursor
        pts = [(arena_c + q * scale) for q in trail]
        for i in range(1, len(pts)):
            a = i / len(pts)
            pygame.draw.line(screen, tuple(int(v * a) for v in TEXT), pts[i - 1], pts[i], 3)
        cur = (arena_c + task.pos * scale).astype(int)
        glow = pygame.Surface((80, 80), pygame.SRCALPHA)
        pygame.draw.circle(glow, (255, 255, 255, 45), (40, 40), 26)
        screen.blit(glow, (cur[0] - 40, cur[1] - 40))
        pygame.draw.circle(screen, TEXT, cur, 11)
        # phase banner
        if task.phase == "active":
            msg, col = f"Imagine: {PRETTY[task.target]}", COLORS[task.target]
        elif task.phase == "fixation":
            msg, col = "Fixation - rest", MUTED
        elif task.phase == "feedback" and task.results:
            r = task.results[-1]
            if r.outcome == "hit":
                msg = f"Hit  {r.time_s:.2f} s"
            elif r.outcome == "wrong":
                msg = f"Wrong target ({PRETTY[r.selected]})"
            else:
                msg = "Timeout"
            col = {"hit": GOOD, "wrong": BAD, "timeout": MUTED}[r.outcome]
        else:
            msg, col = "Waiting for first trial...", MUTED
        t = f_lg.render(msg, True, col)
        screen.blit(t, t.get_rect(center=(int(cx), 36)))
        if flash and now - flash[1] < 0.35:
            a = int(110 * (1 - (now - flash[1]) / 0.35))
            ov = pygame.Surface((720, H), pygame.SRCALPHA)
            ov.fill((*{"hit": GOOD, "wrong": BAD, "timeout": MUTED}[flash[0]], a // 3))
            screen.blit(ov, (0, 0))

        # ---- side panel --------------------------------------------------------
        x0 = 730
        pygame.draw.rect(screen, PANEL, (x0, 0, W - x0, H))
        y = 18
        screen.blit(f_lg.render("Motor-imagery cursor", True, TEXT), (x0 + 24, y)); y += 32
        screen.blit(f_sm.render(args.title, True, MUTED), (x0 + 24, y)); y += 34

        screen.blit(f_md.render("Decoded intent", True, TEXT), (x0 + 24, y)); y += 28
        for i, c in enumerate(C.CLASSES):
            screen.blit(f_sm.render(PRETTY[c], True, MUTED), (x0 + 24, y + 2))
            bw = 300
            pygame.draw.rect(screen, GRID, (x0 + 130, y + 4, bw, 14), border_radius=7)
            pygame.draw.rect(screen, COLORS[c], (x0 + 130, y + 4, max(4, int(bw * probs[i])), 14), border_radius=7)
            screen.blit(f_mono.render(f"{probs[i]:.2f}", True, TEXT), (x0 + 442, y + 1))
            y += 24
        y += 12

        screen.blit(f_md.render("EEG  C3 / Cz / C4  (8-30 Hz)", True, TEXT), (x0 + 24, y)); y += 26
        h_tr, w_tr = 34, W - x0 - 48
        xs = np.linspace(x0 + 24, x0 + 24 + w_tr, eeg_hist.shape[0] // 3)
        for k in range(3):
            yy = y + h_tr // 2 + k * (h_tr + 4)
            sig = eeg_hist[::3, k]
            pts = np.stack([xs, yy - np.clip(sig / 12.0, -1, 1) * h_tr / 2], 1)
            pygame.draw.aalines(screen, (120, 170, 255) if k != 1 else (170, 190, 220), False, pts)
        y += 3 * (h_tr + 4) + 14

        screen.blit(f_md.render("Latency  (newest EEG sample -> frame on screen)", True, TEXT), (x0 + 24, y)); y += 28
        if lat_hist:
            L = np.array(lat_hist)
            screen.blit(f_xl.render(f"{np.median(L):.1f} ms", True, GOOD if np.percentile(L, 95) < 100 else BAD), (x0 + 24, y))
            screen.blit(f_sm.render(f"median   p95 {np.percentile(L, 95):.1f}   p99 {np.percentile(L, 99):.1f}   max {L.max():.1f}",
                                    True, MUTED), (x0 + 24, y + 54))
            S = np.median(np.array(stage_hist), 0)
            names = ["EEG->decoder", "decode", "ctrl->UI", "render"]
            screen.blit(f_mono.render("  ".join(f"{n} {v:.1f}" for n, v in zip(names, S)), True, MUTED), (x0 + 24, y + 76))
            # sparkline vs the 100 ms budget
            sx, sy, sw, sh = x0 + 260, y + 6, W - x0 - 284, 40
            pygame.draw.rect(screen, GRID, (sx, sy, sw, sh), 1)
            Ls = L[-200:]
            px = np.linspace(sx, sx + sw, len(Ls))
            pygame.draw.aalines(screen, GOOD, False, np.stack([px, sy + sh - np.clip(Ls / 100.0, 0, 1) * sh], 1)) if len(Ls) > 1 else None
            screen.blit(f_sm.render("100 ms", True, MUTED), (sx + sw - 46, sy - 18))
        y += 106
        if len(rate_times) > 1 and rate_times[-1] > rate_times[0]:
            rate = (len(rate_times) - 1) / (rate_times[-1] - rate_times[0])
            screen.blit(f_sm.render(f"decoder updates: {rate:.0f} Hz", True, MUTED), (x0 + 24, y - 4))
        y += 22

        s = task.summary()
        screen.blit(f_md.render("Center-out task", True, TEXT), (x0 + 24, y)); y += 28
        if s.get("n"):
            line = (f"trials {s['n']}   hit {s['hit_rate']:.0%}   wrong {s['wrong_rate']:.0%}   "
                    f"timeout {s['timeout_rate']:.0%}   {s['bits_per_min']:.1f} bits/min")
        else:
            line = "no completed trials yet"
        screen.blit(f_sm.render(line, True, MUTED), (x0 + 24, y)); y += 26
        for k, foot in enumerate(("Pseudo-online: BCI Competition IV 2a session E replayed over LSL",
                                  "in real time; decoder trained on session T only")):
            screen.blit(f_sm.render(foot, True, MUTED), (x0 + 24, H - 48 + 20 * k))

    # Warm-up frame (first-time font rasterisation), then sync to the live edge:
    # drop control samples queued while connecting, so stats start from live data.
    draw()
    pygame.display.flip()
    ctrl.flush()
    eeg.flush()
    t_sync = local_clock() + 5.0
    while local_clock() < t_sync:
        smp, _ = ctrl.pull_chunk(timeout=0.5, max_samples=64, min_samples=1)
        if smp and local_clock() - smp[-1][9] < 0.02:
            break
    next_frame = local_clock()

    while running:
        timeout = max(0.0, next_frame - local_clock())
        samples, ts = ctrl.pull_chunk(timeout=timeout, max_samples=64, min_samples=1)
        t_ui = local_clock()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_q)):
                running = False

        mks, mts = mk.pull_chunk(timeout=0.0)
        for (label,), t in zip(mks, mts):
            if label == "session_end":
                ended = True
            elif label.startswith("cue/"):
                task.add_marker(t, "cue", label.split("/", 1)[1])
            elif label == "trial_start":
                task.add_marker(t, "trial_start")
        e, ets = eeg.pull_chunk(timeout=0.0, max_samples=1024, dest_obj=eeg_buf)
        if len(ets):
            f = disp_filt.process(eeg_buf[: len(ets)])[:, show]
            eeg_hist = np.concatenate([eeg_hist[len(f):], f])[-eeg_hist.shape[0]:]

        n_before = len(task.results)
        for smp in samples:
            vel = np.array(smp[0:2])
            probs = np.array(smp[2:7])
            task.step(smp[7], vel)
            if task.phase in ("active", "fixation"):
                trail.append(task.pos.copy())
            rate_times.append(smp[7])
        if task.phase not in ("active", "fixation"):
            trail.clear() if task.phase == "wait" else None
        if len(task.results) > n_before:
            flash = (task.results[-1].outcome, local_clock())
            trail.clear()

        if samples or local_clock() >= next_frame:
            draw()
            pygame.display.flip()
            t_flip = local_clock()
            for smp in samples:
                src_ts, t_recv, t_out = smp[7], smp[8], smp[9]
                stages = ((t_recv - src_ts) * 1e3, (t_out - t_recv) * 1e3, (t_ui - t_out) * 1e3, (t_flip - t_ui) * 1e3)
                e2e = (t_flip - src_ts) * 1e3
                lat_hist.append(e2e)
                stage_hist.append(stages)
                if logw:
                    logw.writerow([f"{src_ts:.6f}", *(f"{v:.3f}" for v in stages), f"{e2e:.3f}"])
            next_frame = t_flip + 1.0 / args.fps
            if rec:
                if next_rec is None:
                    next_rec = t_flip
                while t_flip >= next_rec:
                    rec.write(pygame.image.tobytes(screen, "RGB"))
                    next_rec += 1.0 / rec.fps
        if ended or (args.duration and local_clock() - t_start > args.duration):
            running = False

    if rec:
        rec.close()
    if logf:
        logf.close()
    s = task.summary()
    if lat_hist:
        L = np.array(lat_hist)
        print(f"[cursor] end-to-end latency: median {np.median(L):.1f} ms, p95 {np.percentile(L, 95):.1f} ms, "
              f"p99 {np.percentile(L, 99):.1f} ms, max {L.max():.1f} ms (n={len(L)})", flush=True)
    print(f"[cursor] task: {s}", flush=True)
    pygame.quit()


if __name__ == "__main__":
    main()
