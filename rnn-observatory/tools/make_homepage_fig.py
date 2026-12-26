#!/usr/bin/env python3
"""Generate the homepage schematic (rnn_observatory_fig.png, 1200x800).

Clean, restrained scientific figure on a white background featuring the
2,200-neuron spiral wave disk from the launch page paired with a single-unit
activity trace and the nonlinear green-black-purple activity scale.
"""
import math
import os
import random
import subprocess

W, H = 1200, 800
N = 2200
GAMMA = 2.5
GREEN = (32, 212, 96)
PURPLE = (206, 92, 255)

# Disk placement (left hero, generous margins)
CX, CY = 390.0, 405.0
DISK_R = 318.0
INNER_R = 302.0

random.seed(1988)
golden = math.pi * (3 - math.sqrt(5))
node_r = max(2.2, 0.60 * INNER_R / math.sqrt(N))

# Generate spiral wave neurons (identical math/seed to make_specimen.py)
neurons = []
for i in range(N):
    r = math.sqrt((i + 0.5) / N)
    th = i * golden
    x = r * math.cos(th)
    y = r * math.sin(th)
    phase = 2.0 * math.atan2(y, x) - 11.0 * r
    wobble = 0.6 * math.sin(3.0 * th * 0.001 + 5.0 * x) * math.cos(4.0 * y)
    drive = 1.7 * math.sin(phase + wobble) + random.gauss(0.0, 0.5)
    h = math.tanh(drive) * (0.35 + 0.65 * min(1.0, r * 3.0))
    neurons.append((CX + x * INNER_R, CY + y * INNER_R, x, y, h))

# Pick a clearly visible bright purple neuron on the upper-right spiral arm
best_idx = 0
best_score = -1e9
for i, (px, py, x, y, h) in enumerate(neurons):
    if 0.45 < x < 0.78 and -0.45 < y < -0.18 and h > 0.78:
        score = h - abs(x - 0.64) - abs(y + 0.32)
        if score > best_score:
            best_score = score
            best_idx = i
probe_x, probe_y, _, _, probe_h = neurons[best_idx]

# Simulate a chaotic leaky RNN (G=1.8, alpha=0.45) for an authentic irregular trace h_i(t)
rng = random.Random(42)
M = 140
G = 1.8
ALPHA = 0.45
std = G / math.sqrt(M - 1)
Wmat = [[0.0 if i == j else rng.gauss(0.0, std) for j in range(M)] for i in range(M)]
state = [math.tanh(rng.gauss(0.0, 1.0)) for _ in range(M)]
for _ in range(60):
    nxt = []
    for i in range(M):
        s = sum(Wmat[i][j] * state[j] for j in range(M))
        nxt.append((1.0 - ALPHA) * state[i] + ALPHA * math.tanh(s))
    state = nxt

TOTAL_STEPS = 320
T_STEPS = 120
traces = [[] for _ in range(M)]
for _ in range(TOTAL_STEPS):
    nxt = []
    for i in range(M):
        s = sum(Wmat[i][j] * state[j] for j in range(M))
        h_new = (1.0 - ALPHA) * state[i] + ALPHA * math.tanh(s)
        nxt.append(h_new)
        traces[i].append(h_new)
    state = nxt

# Pick an irregular chaotic window starting near probe_h (~+0.8) so neuron color matches t=0
best_win = None
best_win_score = -1e9
for tr in traces:
    for start in range(0, TOTAL_STEPS - T_STEPS, 2):
        win = tr[start : start + T_STEPS]
        if abs(win[0] - probe_h) > 0.16:
            continue
        crossings = sum(1 for a, b in zip(win, win[1:]) if (a < 0) != (b < 0))
        if crossings < 3 or crossings > 12:
            continue
        span = max(win) - min(win)
        score = span * 2.0 + min(crossings, 8) * 0.25 - abs(win[0] - probe_h) * 4.0
        if score > best_win_score:
            best_win_score = score
            best_win = win
trace = best_win if best_win is not None else traces[0][:T_STEPS]

# Right-side trace axes geometry (placed so leader clears both title and +1 label)
AX_L, AX_R = 795.0, 1145.0
AX_T, AX_B = 300.0, 530.0
AX_MID = (AX_T + AX_B) * 0.5
AX_H_HALF = (AX_B - AX_T) * 0.44

trace_pts = []
for k, val in enumerate(trace):
    tx = AX_L + (k / (T_STEPS - 1)) * (AX_R - AX_L)
    ty = AX_MID - val * AX_H_HALF
    trace_pts.append(f"{tx:.1f},{ty:.1f}")
trace_path = "M " + " L ".join(trace_pts)

# Nonlinear green-black-purple gradient stops for the colorbar
grad_stops = []
for k in range(21):
    v = (k / 20.0) * 2.0 - 1.0
    t = abs(v) ** GAMMA
    c = GREEN if v < 0 else PURPLE
    hx = "#%02x%02x%02x" % tuple(round(ch * t) for ch in c)
    grad_stops.append(f'<stop offset="{k * 5}%" stop-color="{hx}"/>')

# Colorbar geometry (aligned under the trace on the right)
CB_X, CB_Y, CB_W, CB_H = AX_L, 628.0, AX_R - AX_L, 18.0

# Clean leader from bright purple neuron horizontally to x=AX_L (above +1 tick), then down to t=0 dot
trace_y0 = AX_MID - trace[0] * AX_H_HALF
disk_edge_x = CX + math.sqrt(max(0.0, DISK_R * DISK_R - (probe_y - CY) ** 2))

svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
    "<defs>",
    '  <linearGradient id="gp-scale" x1="0%" y1="0%" x2="100%" y2="0%">',
    *[f"    {s}" for s in grad_stops],
    "  </linearGradient>",
    "</defs>",
    f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    # Black circular disk
    f'<circle cx="{CX}" cy="{CY}" r="{DISK_R}" fill="#050507"/>',
    f'<circle cx="{CX}" cy="{CY}" r="{DISK_R}" fill="none" stroke="#18181d" stroke-width="2.2"/>',
]

# Spiral wave neurons
for px, py, _, _, h in neurons:
    t = abs(h) ** GAMMA
    if t < 0.012:
        continue
    c = GREEN if h < 0 else PURPLE
    hx = "#%02x%02x%02x" % tuple(round(ch * t) for ch in c)
    svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{node_r:.2f}" fill="{hx}"/>')

# White ring around sampled neuron + crisp leader (white inside disk, dark outside)
ring_r = node_r * 2.5
svg.extend([
    f'<circle cx="{probe_x:.1f}" cy="{probe_y:.1f}" r="{ring_r:.1f}" fill="none" stroke="#ffffff" stroke-width="2.6"/>',
    f'<line x1="{probe_x + ring_r:.1f}" y1="{probe_y:.1f}" x2="{disk_edge_x:.1f}" y2="{probe_y:.1f}" '
    f'stroke="rgba(255,255,255,0.85)" stroke-width="2.0" stroke-dasharray="5 5"/>',
    f'<polyline points="{disk_edge_x:.1f},{probe_y:.1f} {AX_L:.1f},{probe_y:.1f} {AX_L:.1f},{trace_y0:.1f}" '
    f'fill="none" stroke="#18181d" stroke-width="2.0" stroke-dasharray="5 5"/>',
    f'<circle cx="{AX_L:.1f}" cy="{trace_y0:.1f}" r="4.5" fill="#18181d"/>',
    # Minimal right-side trace axes (left/bottom spines + 0 reference)
    f'<line x1="{AX_L}" y1="{AX_MID:.1f}" x2="{AX_R}" y2="{AX_MID:.1f}" stroke="#d6d8df" stroke-width="1.5"/>',
    f'<line x1="{AX_L}" y1="{AX_T}" x2="{AX_L}" y2="{AX_B}" stroke="#18181d" stroke-width="2.2"/>',
    f'<line x1="{AX_L}" y1="{AX_B}" x2="{AX_R}" y2="{AX_B}" stroke="#18181d" stroke-width="2.2"/>',
    # Ticks on Y axis (-1, 0, +1)
    f'<line x1="{AX_L - 7}" y1="{AX_MID - AX_H_HALF:.1f}" x2="{AX_L}" y2="{AX_MID - AX_H_HALF:.1f}" stroke="#18181d" stroke-width="2"/>',
    f'<line x1="{AX_L - 7}" y1="{AX_MID:.1f}" x2="{AX_L}" y2="{AX_MID:.1f}" stroke="#18181d" stroke-width="2"/>',
    f'<line x1="{AX_L - 7}" y1="{AX_MID + AX_H_HALF:.1f}" x2="{AX_L}" y2="{AX_MID + AX_H_HALF:.1f}" stroke="#18181d" stroke-width="2"/>',
    # Trace curve
    f'<path d="{trace_path}" fill="none" stroke="#141418" stroke-width="3.0" stroke-linejoin="round" stroke-linecap="round"/>',
    # Clean, understated labels
    f'<text x="{AX_L - 14}" y="{AX_MID - AX_H_HALF + 7:.1f}" text-anchor="end" font-family="DejaVu Sans, Arial, sans-serif" font-size="21" fill="#4a5060">+1</text>',
    f'<text x="{AX_L - 14}" y="{AX_MID + 7:.1f}" text-anchor="end" font-family="DejaVu Sans, Arial, sans-serif" font-size="21" fill="#4a5060">0</text>',
    f'<text x="{AX_L - 14}" y="{AX_MID + AX_H_HALF + 7:.1f}" text-anchor="end" font-family="DejaVu Sans, Arial, sans-serif" font-size="21" fill="#4a5060">−1</text>',
    f'<text x="{AX_L}" y="{AX_T - 42:.1f}" font-family="DejaVu Sans, Arial, sans-serif" font-size="25" font-weight="500" fill="#141418">Unit activity h(t)</text>',
    f'<text x="{(AX_L + AX_R) * 0.5:.1f}" y="{AX_B + 40:.1f}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="22" fill="#4a5060">Time</text>',
    # Nonlinear Green-Black-Purple scale bar
    f'<rect x="{CB_X}" y="{CB_Y}" width="{CB_W}" height="{CB_H}" fill="url(#gp-scale)" stroke="#18181d" stroke-width="1.5"/>',
    f'<text x="{CB_X}" y="{CB_Y + CB_H + 28:.1f}" text-anchor="start" font-family="DejaVu Sans, Arial, sans-serif" font-size="21" fill="#4a5060">−1</text>',
    f'<text x="{CB_X + CB_W * 0.5:.1f}" y="{CB_Y + CB_H + 28:.1f}" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="21" fill="#4a5060">0</text>',
    f'<text x="{CB_X + CB_W:.1f}" y="{CB_Y + CB_H + 28:.1f}" text-anchor="end" font-family="DejaVu Sans, Arial, sans-serif" font-size="21" fill="#4a5060">+1</text>',
    "</svg>",
])

repo_root = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
svg_path = os.path.join(repo_root, "rnn-observatory", "tools", "rnn_observatory_fig.svg")
png_path = os.path.join(repo_root, "rnn_observatory_fig.png")

with open(svg_path, "w") as f:
    f.write("\n".join(svg) + "\n")

subprocess.run(["rsvg-convert", "-w", str(W), "-h", str(H), svg_path, "-o", png_path], check=True)
os.remove(svg_path)
print(f"wrote {png_path}")
