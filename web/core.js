// Port of micursor.task.CenterOutTask + the smoothing/sharpening controller from
// micursor.online, so the browser replays the decoder stream exactly as the Python pipeline.
(function (root) {
  "use strict";
  const CLASSES = ["rest", "left_hand", "right_hand", "feet", "tongue"];
  const DIRS = [[0, 0], [-1, 0], [1, 0], [0, 1], [0, -1]];
  const MI = [1, 2, 3, 4];
  const MI_DURATION = 4.0;

  function bytes(b64) {
    const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    const u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return u;
  }
  function decodeProbs(b64, n) {
    const u = bytes(b64), out = new Float64Array(n * 5);
    for (let i = 0; i < n * 5; i++) out[i] = (u[2 * i] | (u[2 * i + 1] << 8)) / 65535;
    return out;
  }
  function decodeEEG(b64) {
    return new Int8Array(bytes(b64).buffer);
  }

  class Controller {
    constructor(tau, gamma) { this.tau = tau; this.gamma = gamma; this.sm = null; this.prev = null; }
    step(p, t) {
      if (this.sm === null) { this.sm = Array.from(p); this.prev = t; }
      else {
        const a = t > this.prev ? 1 - Math.exp(-(t - this.prev) / this.tau) : 1.0;
        for (let k = 0; k < 5; k++) this.sm[k] = (1 - a) * this.sm[k] + a * p[k];
        this.prev = t;
      }
      let q = this.sm;
      if (this.gamma !== 1.0) {
        const w = q.map(x => x ** this.gamma), s = w.reduce((a, b) => a + b, 0);
        q = w.map(x => x / s);
      }
      let vx = 0, vy = 0;
      for (let k = 0; k < 5; k++) { vx += q[k] * DIRS[k][0]; vy += q[k] * DIRS[k][1]; }
      return [vx, vy];
    }
  }

  class Task {
    constructor(o = {}) {
      this.speed = o.speed ?? 400; this.dist = o.dist ?? 250; this.radius = o.radius ?? 60;
      this.arena = o.arena ?? 330; this.deadzone = o.deadzone ?? 0.05;
      this.targets = MI.map(k => [DIRS[k][0] * this.dist, DIRS[k][1] * this.dist]);
      this.pos = [0, 0]; this.phase = "wait"; this.target = null; this.tCue = null; this.last = null;
      this.pending = []; this.results = []; this.path = [];
    }
    addMarkers(ms) { for (const m of ms) this.pending.push(m); this.pending.sort((a, b) => a[0] - b[0]); }
    step(t, v) {
      while (this.pending.length && this.pending[0][0] <= t) {
        const [ts, kind, cls] = this.pending.shift();
        this._advance(ts, null);
        this._marker(ts, kind, cls);
      }
      this._advance(t, v);
    }
    _marker(ts, kind, cls) {
      if (kind === "trial_start") {
        if (this.phase === "active") this._finish("timeout", null, MI_DURATION);
        this.phase = "fixation"; this.target = null; this.pos = [0, 0];
      } else if (kind === "cue") {
        this.phase = "active"; this.target = CLASSES.indexOf(cls); this.tCue = ts;
        this.pos = [0, 0]; this.path = [[0, 0]];
      }
    }
    _advance(ts, v) {
      if (this.last === null) { this.last = ts; return; }
      const dt = Math.max(0, ts - this.last);
      this.last = ts;
      if (this.phase === "active" && ts - this.tCue >= MI_DURATION) this._finish("timeout", null, MI_DURATION);
      if (v === null || (this.phase !== "fixation" && this.phase !== "active")) return;
      let [vx, vy] = v;
      if (Math.hypot(vx, vy) < this.deadzone) { vx = 0; vy = 0; }
      let x = this.pos[0] + vx * this.speed * dt, y = this.pos[1] + vy * this.speed * dt;
      const r = Math.hypot(x, y);
      if (r > this.arena) { x *= this.arena / r; y *= this.arena / r; }
      this.pos = [x, y];
      if (this.phase === "active") {
        this.path.push([x, y]);
        for (let i = 0; i < 4; i++) {
          const tp = this.targets[i];
          if (Math.hypot(x - tp[0], y - tp[1]) <= this.radius) {
            this._finish(MI[i] === this.target ? "hit" : "wrong", MI[i], ts - this.tCue);
            break;
          }
        }
      }
    }
    _finish(outcome, selected, t) {
      this.results.push({ target: this.target, outcome, selected, t, path: this.path, at: this.last });
      this.phase = "feedback";
    }
    summary() {
      const n = this.results.length;
      if (!n) return { n: 0 };
      const c = o => this.results.filter(r => r.outcome === o).length / n;
      const hit = c("hit"), sel = this.results.reduce((a, r) => a + r.t, 0) / n;
      const bits = wolpaw(hit, 4);
      return { n, hit, wrong: c("wrong"), timeout: c("timeout"), bitsPerMin: bits * 60 / sel };
    }
  }

  function wolpaw(p, n) {
    if (p <= 1 / n) return 0;
    if (p >= 1) return Math.log2(n);
    return Math.log2(n) + p * Math.log2(p) + (1 - p) * Math.log2((1 - p) / (n - 1));
  }

  // Decoder output i covers samples up to index i0 + 10*i; same arithmetic as Python (k / 250).
  function timeOf(rep, i) { return (Math.round(rep.t0 * 250) + 10 * i) / 250; }

  // Whole-segment replay (used for the instant "score with these settings" readout).
  function simulate(rep, probs, prm) {
    const ctl = new Controller(prm.tau, prm.gamma), task = new Task({ speed: prm.speed });
    task.addMarkers(rep.markers);
    for (let i = 0; i < rep.n; i++) {
      const t = timeOf(rep, i);
      task.step(t, ctl.step(probs.subarray(5 * i, 5 * i + 5), t));
    }
    task.step(rep.t0 + rep.n * rep.dt + 10, [0, 0]);
    return task;
  }

  const api = { timeOf, CLASSES, DIRS, decodeProbs, decodeEEG, Controller, Task, simulate, wolpaw };
  if (typeof module !== "undefined") module.exports = api; else root.MICore = api;
})(typeof window !== "undefined" ? window : this);
