#!/usr/bin/env python3
"""Generate the static RNN specimen image (rnn_specimen.svg) for the launch page.

Neurons sit on the same Vogel golden-angle disk the app uses. Activity follows a
two-armed spiral wave (a classic structured state of recurrent networks) with a
little deterministic jitter, and is colored with the app's default nonlinear
Green (-1) / Black (0) / Purple (+1) colormap, intensity = |h|^2.5.

Usage: python3 tools/make_specimen.py  (writes ../rnn_specimen.svg)
"""
import math
import os
import random

N = 2200
SIZE = 1000
DISK_R = 0.46 * SIZE
CENTER = SIZE / 2
GAMMA = 2.5
GREEN = (32, 212, 96)
PURPLE = (206, 92, 255)

random.seed(1988)
golden = math.pi * (3 - math.sqrt(5))
node_r = max(2.0, 0.6 * DISK_R / math.sqrt(N))

out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}" '
    f'width="{SIZE}" height="{SIZE}" role="img" '
    f'aria-label="A recurrent neural network of {N} neurons showing a spiral wave of activity">',
    f'<rect width="{SIZE}" height="{SIZE}" fill="#000"/>',
    f'<circle cx="{CENTER}" cy="{CENTER}" r="{DISK_R + node_r * 2.2:.1f}" fill="none" '
    f'stroke="rgba(255,255,255,0.16)" stroke-width="1.5"/>',
]

for i in range(N):
    r = math.sqrt((i + 0.5) / N)
    th = i * golden
    x = r * math.cos(th)
    y = r * math.sin(th)
    # Two-armed spiral wave: phase winds with angle and radius
    phase = 2.0 * math.atan2(y, x) - 11.0 * r
    wobble = 0.6 * math.sin(3.0 * th * 0.001 + 5.0 * x) * math.cos(4.0 * y)
    drive = 1.7 * math.sin(phase + wobble) + random.gauss(0.0, 0.5)
    h = math.tanh(drive) * (0.35 + 0.65 * min(1.0, r * 3.0))
    t = abs(h) ** GAMMA
    c = GREEN if h < 0 else PURPLE
    if t < 0.01:
        continue  # effectively black on black
    rgb = "#%02x%02x%02x" % tuple(round(v * t) for v in c)
    out.append(
        f'<circle cx="{CENTER + x * DISK_R:.1f}" cy="{CENTER + y * DISK_R:.1f}" '
        f'r="{node_r:.2f}" fill="{rgb}"/>'
    )

out.append("</svg>")
dest = os.path.join(os.path.dirname(__file__), "..", "rnn_specimen.svg")
with open(dest, "w") as f:
    f.write("\n".join(out) + "\n")
print(f"wrote {os.path.normpath(dest)} ({len(out) - 4} visible neurons)")
