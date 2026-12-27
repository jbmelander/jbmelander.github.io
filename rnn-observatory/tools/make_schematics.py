#!/usr/bin/env python3
"""Generate clean vector schematics for the RNN Observatory launch page.

Outputs:
  ../schematic_control.svg  — External drive architecture (Keymaps, Metronome, Poke & Camera)
  ../schematic_listen.svg   — Electrophysiology-style threshold audio audit pipeline
"""
from __future__ import annotations

import math
import pathlib
import random

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent
GOLDEN = math.pi * (3.0 - math.sqrt(5.0))


def build_control_svg() -> str:
    cx, cy, R = 480.0, 170.0, 108.0
    n = 96
    km_pts: list[tuple[float, float]] = []
    metro_pts: list[tuple[float, float]] = []
    poke_pts: list[tuple[float, float]] = []
    rest_pts: list[tuple[float, float, str]] = []

    for i in range(n):
        r = math.sqrt((i + 0.5) / n) * (R - 9.0)
        th = i * GOLDEN
        x = cx + r * math.cos(th)
        y = cy + r * math.sin(th)
        nx = (x - cx) / R
        ny = (y - cy) / R

        d_km = math.hypot(nx + 0.36, ny + 0.28)
        d_mt = math.hypot(nx - 0.38, ny + 0.22)
        d_pk = math.hypot(nx + 0.12, ny - 0.44)
        if d_km < 0.34:
            km_pts.append((x, y))
        elif d_mt < 0.33:
            metro_pts.append((x, y))
        elif d_pk < 0.30:
            poke_pts.append((x, y))
        else:
            v = math.sin(nx * 2.8 - ny * 2.1)
            if v > 0.45:
                fill = "#0c3b1d"
            elif v < -0.45:
                fill = "#2d1438"
            else:
                fill = "#1f1f26"
            rest_pts.append((x, y, fill))

    def bezier_paths(
        x0: float,
        y0: float,
        pts: list[tuple[float, float]],
        color: str,
        max_n: int = 6,
        opacity: float = 0.6,
    ) -> str:
        chosen = sorted(pts, key=lambda p: p[1])
        if len(chosen) > max_n:
            step = (len(chosen) - 1) / (max_n - 1)
            chosen = [chosen[round(k * step)] for k in range(max_n)]
        lines = []
        for tx, ty in chosen:
            c1x = x0 + 62.0
            c1y = y0
            c2x = tx - 56.0
            c2y = ty
            lines.append(
                f'<path d="M{x0:.1f},{y0:.1f} C{c1x:.1f},{c1y:.1f} {c2x:.1f},{c2y:.1f} {tx:.1f},{ty:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="1.15" stroke-opacity="{opacity}"/>'
            )
        return "\n    ".join(lines)

    rest_circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.1" fill="{fill}"/>' for x, y, fill in rest_pts
    )
    km_circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#ef4444"/>' for x, y in km_pts
    )
    metro_circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#ce5cff"/>' for x, y in metro_pts
    )
    poke_circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#20d460"/>' for x, y in poke_pts
    )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 620 340" width="620" height="340" role="img" aria-label="Schematic of external control inputs driving the recurrent network: custom keyboard keymaps, BPM metronome pulse, and spatial poke or camera inputs projecting through scaled weights into neuron subsets on the circular disk">
  <rect width="620" height="340" fill="#000000"/>

  <!-- Column headers -->
  <text x="20" y="19" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5" letter-spacing="1.2">INPUT CHANNELS</text>
  <text x="242" y="19" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5" letter-spacing="1.2">WEIGHTED DRIVE I(t)</text>
  <text x="480" y="19" text-anchor="middle" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5" letter-spacing="1.2">RECURRENT DISK</text>

  <!-- Weighted projection curves -->
  <g>
    {bezier_paths(216, 68, km_pts, "#ef4444", max_n=6, opacity=0.58)}
    {bezier_paths(216, 170, metro_pts, "#ce5cff", max_n=5, opacity=0.54)}
    {bezier_paths(216, 272, poke_pts, "#20d460", max_n=5, opacity=0.54)}
  </g>

  <!-- Weight labels in middle channel -->
  <g font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5">
    <rect x="242" y="64" width="60" height="17" fill="#000000" fill-opacity="0.9"/>
    <text x="245" y="76" fill="#f87171">g<tspan dy="2" font-size="7.5">in</tspan><tspan dy="-2"> w</tspan><tspan dy="-3" font-size="7.5">(k)</tspan></text>

    <rect x="242" y="150" width="68" height="17" fill="#000000" fill-opacity="0.9"/>
    <text x="245" y="162" fill="#d88cff">w<tspan dy="2" font-size="7.5">metro</tspan><tspan dy="-2">(t)</tspan></text>

    <rect x="242" y="253" width="68" height="17" fill="#000000" fill-opacity="0.9"/>
    <text x="245" y="265" fill="#4ade80">I<tspan dy="2" font-size="7.5">poke/cam</tspan></text>
  </g>

  <!-- Input Card 1: Custom Keymaps -->
  <g transform="translate(20, 32)">
    <rect width="196" height="72" fill="#0a0a0c" stroke="#363640" stroke-width="1"/>
    <rect width="2.5" height="72" fill="#ef4444"/>
    <text x="12" y="18" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="10.5" font-weight="500">CUSTOM KEYMAPS</text>
    <text x="12" y="31" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9">Hold / Pulse · polyphonic</text>
    <g transform="translate(12, 41)" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5" text-anchor="middle">
      <rect x="0" y="0" width="21" height="20" fill="#2a1114" stroke="#ef4444" stroke-width="1"/>
      <text x="10.5" y="13.5" fill="#fca5a5">A</text>
      <rect x="26" y="0" width="21" height="20" fill="#2a1114" stroke="#ef4444" stroke-width="1"/>
      <text x="36.5" y="13.5" fill="#fca5a5">S</text>
      <rect x="52" y="0" width="21" height="20" fill="#121215" stroke="#2c2c35" stroke-width="1"/>
      <text x="62.5" y="13.5" fill="#8b8b96">D</text>
      <rect x="78" y="0" width="21" height="20" fill="#121215" stroke="#2c2c35" stroke-width="1"/>
      <text x="88.5" y="13.5" fill="#8b8b96">F</text>
    </g>
    <path d="M122,57 L132,57 L132,45 L154,45 L154,57 L166,57 L166,45 L182,45" fill="none" stroke="#ef4444" stroke-width="1.3"/>
    <circle cx="196" cy="36" r="3" fill="#ef4444"/>
  </g>

  <!-- Input Card 2: Metronome -->
  <g transform="translate(20, 134)">
    <rect width="196" height="72" fill="#0a0a0c" stroke="#363640" stroke-width="1"/>
    <rect width="2.5" height="72" fill="#ce5cff"/>
    <text x="12" y="18" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="10.5" font-weight="500">METRONOME</text>
    <text x="12" y="31" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9">Fixed BPM · binary pulse</text>
    <g transform="translate(12, 41)" fill="none" stroke="#ce5cff" stroke-width="1.2">
      <polygon points="5,1 13,1 16,19 2,19"/>
      <line x1="9" y1="16" x2="14.5" y2="4"/>
      <circle cx="12.6" cy="8" r="1.4" fill="#ce5cff" stroke="none"/>
    </g>
    <path d="M40,57 L52,57 L52,44 L59,44 L59,57 L84,57 L84,44 L91,44 L91,57 L116,57 L116,44 L123,44 L123,57 L148,57 L148,44 L155,44 L155,57 L182,57" fill="none" stroke="#ce5cff" stroke-width="1.3"/>
    <circle cx="196" cy="36" r="3" fill="#ce5cff"/>
  </g>

  <!-- Input Card 3: Poke & Camera -->
  <g transform="translate(20, 236)">
    <rect width="196" height="72" fill="#0a0a0c" stroke="#363640" stroke-width="1"/>
    <rect width="2.5" height="72" fill="#20d460"/>
    <text x="12" y="18" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="10.5" font-weight="500">POKE &amp; CAMERA</text>
    <text x="12" y="31" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9">Spatial clamp · motion grid</text>
    <g transform="translate(22, 51)">
      <circle cx="0" cy="0" r="3" fill="#20d460"/>
      <circle cx="0" cy="0" r="8" fill="none" stroke="#20d460" stroke-width="1.1" stroke-dasharray="2.5 2"/>
      <circle cx="0" cy="0" r="12.5" fill="none" stroke="#20d460" stroke-width="0.9" stroke-opacity="0.45"/>
    </g>
    <g transform="translate(52, 41)">
      <rect x="0" y="0" width="6" height="6" fill="#0e4220" stroke="#222228" stroke-width="0.6"/>
      <rect x="7" y="0" width="6" height="6" fill="#20d460" stroke="#222228" stroke-width="0.6"/>
      <rect x="14" y="0" width="6" height="6" fill="#135229" stroke="#222228" stroke-width="0.6"/>
      <rect x="0" y="7" width="6" height="6" fill="#20d460" stroke="#222228" stroke-width="0.6"/>
      <rect x="7" y="7" width="6" height="6" fill="#167c3b" stroke="#222228" stroke-width="0.6"/>
      <rect x="14" y="7" width="6" height="6" fill="#121215" stroke="#222228" stroke-width="0.6"/>
      <rect x="0" y="14" width="6" height="6" fill="#121215" stroke="#222228" stroke-width="0.6"/>
      <rect x="7" y="14" width="6" height="6" fill="#0e4220" stroke="#222228" stroke-width="0.6"/>
      <rect x="14" y="14" width="6" height="6" fill="#167c3b" stroke="#222228" stroke-width="0.6"/>
    </g>
    <text x="84" y="54" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5">r · falloff · 16×16</text>
    <circle cx="196" cy="36" r="3" fill="#20d460"/>
  </g>

  <!-- Recurrent Network Disk -->
  <g>
    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R:.1f}" fill="#050507" stroke="#2d2d36" stroke-width="1.2"/>
    {rest_circles}
    {km_circles}
    {metro_circles}
    {poke_circles}
    <path d="M 432 287 A 122 122 0 0 0 532 285" fill="none" stroke="#8b8b96" stroke-width="1.1"/>
    <polygon points="536,283 527,282 531,289" fill="#8b8b96"/>
    <text x="482" y="314" text-anchor="middle" fill="#b4b4be" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5">W h(t) + I(t)</text>
  </g>
</svg>
'''


def find_chaotic_trace(theta: float = 0.46) -> tuple[list[float], list[float]]:
    rng = random.Random(42)
    m = 120
    g = 1.9
    w = [
        [rng.gauss(0.0, g / math.sqrt(m - 1)) if i != j else 0.0 for j in range(m)]
        for i in range(m)
    ]
    h = [rng.uniform(-0.6, 0.6) for _ in range(m)]
    alpha = 0.40
    hist: list[list[float]] = []
    for step in range(520):
        u = [sum(w[i][j] * h[j] for j in range(m)) for i in range(m)]
        h = [(1.0 - alpha) * h[i] + alpha * math.tanh(u[i]) for i in range(m)]
        if step >= 80:
            hist.append(list(h))

    win = 150
    best: tuple[float, list[float], list[float]] | None = None
    for unit in range(m):
        for start in range(0, len(hist) - win, 6):
            series = [row[unit] for row in hist[start : start + win]]
            crossings: list[float] = []
            last_c = -99
            for t in range(1, len(series)):
                if series[t - 1] < theta <= series[t] and (t - last_c) >= 18:
                    frac = (theta - series[t - 1]) / (series[t] - series[t - 1])
                    crossings.append(t - 1 + frac)
                    last_c = t
            if (
                len(crossings) == 3
                and min(series) < -0.50
                and max(series) > 0.68
                and crossings[0] > 12
                and crossings[-1] < win - 12
            ):
                # Prefer crossings evenly distributed across left, center, right
                span = (
                    (crossings[1] - crossings[0])
                    * (crossings[2] - crossings[1])
                    * (crossings[2] - crossings[0])
                )
                if best is None or span > best[0]:
                    best = (span, series, crossings)
    if best is None:
        raise RuntimeError("No chaotic trace matched criteria")
    return best[1], best[2]


def build_listen_svg() -> str:
    theta = 0.46
    series, crossings = find_chaotic_trace(theta)

    lcx, lcy, lR = 94.0, 170.0, 72.0
    lN = 56
    l_dots: list[tuple[float, float, str]] = []
    for i in range(lN):
        r = math.sqrt((i + 0.5) / lN) * (lR - 8.0)
        th = i * GOLDEN
        x = lcx + r * math.cos(th)
        y = lcy + r * math.sin(th)
        nx = (x - lcx) / lR
        ny = (y - lcy) / lR
        v = math.sin(nx * 2.5 + ny * 2.7)
        fill = "#135229" if v > 0.35 else ("#3a1949" if v < -0.35 else "#222229")
        l_dots.append((x, y, fill))

    probe_indices = [
        max(range(lN), key=lambda i: l_dots[i][0] - abs(l_dots[i][1] - (lcy - 18.0))),
        min(range(lN), key=lambda i: math.hypot(l_dots[i][0] - (lcx - 32.0), l_dots[i][1] - (lcy - 30.0))),
        min(range(lN), key=lambda i: math.hypot(l_dots[i][0] - (lcx - 28.0), l_dots[i][1] - (lcy + 34.0))),
        min(range(lN), key=lambda i: math.hypot(l_dots[i][0] - (lcx + 26.0), l_dots[i][1] - (lcy + 36.0))),
    ]
    probe_colors = ["#20d460", "#4ade80", "#ce5cff", "#a855f7"]
    tap_x, tap_y, _ = l_dots[probe_indices[0]]

    px0, px1 = 216.0, 394.0
    py_top, py_bot = 68.0, 212.0
    py_mid = (py_top + py_bot) / 2.0
    py_scale = (py_bot - py_top) / 2.0
    py_theta = py_mid - theta * py_scale

    trace_pts = []
    for t, val in enumerate(series):
        tx = px0 + (t / (len(series) - 1)) * (px1 - px0)
        ty = py_mid - max(-0.98, min(0.98, val)) * py_scale
        trace_pts.append(f"{tx:.1f},{ty:.1f}")
    trace_d = "M " + " L ".join(trace_pts)

    cross_x_coords = [px0 + (c / (len(series) - 1)) * (px1 - px0) for c in crossings]
    raster_marks = []
    for cx_pos in cross_x_coords:
        raster_marks.append(
            f'<line x1="{cx_pos:.1f}" y1="{py_theta + 4:.1f}" x2="{cx_pos:.1f}" y2="236" '
            f'stroke="#20d460" stroke-width="0.9" stroke-opacity="0.35" stroke-dasharray="2 3"/>'
        )
        raster_marks.append(
            f'<circle cx="{cx_pos:.1f}" cy="{py_theta:.1f}" r="3.6" fill="#000000" stroke="#20d460" stroke-width="1.6"/>'
        )
        raster_marks.append(
            f'<line x1="{cx_pos:.1f}" y1="270" x2="{cx_pos:.1f}" y2="292" stroke="#20d460" stroke-width="2"/>'
        )

    base_dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{fill}"/>' for x, y, fill in l_dots
    )
    probed_dots = "".join(
        f'<circle cx="{l_dots[idx][0]:.1f}" cy="{l_dots[idx][1]:.1f}" r="6.8" fill="none" stroke="{col}" stroke-width="1.4"/>'
        f'<circle cx="{l_dots[idx][0]:.1f}" cy="{l_dots[idx][1]:.1f}" r="3.6" fill="{col}"/>'
        for idx, col in zip(probe_indices, probe_colors)
    )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 620 340" width="620" height="340" role="img" aria-label="Schematic of audio auditing: probed neurons on the circular disk feed live activity traces into a threshold-crossing detector with refractory gating, triggering E major 7 tones, synth voices, hip-hop drum samples, or custom uploaded audio">
  <rect width="620" height="340" fill="#000000"/>

  <!-- Column headers -->
  <text x="94" y="19" text-anchor="middle" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5" letter-spacing="1.2">PROBED UNITS</text>
  <text x="302" y="19" text-anchor="middle" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5" letter-spacing="1.2">THRESHOLD DETECTOR</text>
  <text x="520" y="19" text-anchor="middle" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5" letter-spacing="1.2">AUDIO OUTPUT</text>

  <!-- Left: Circular disk with 4 probed units -->
  <g>
    <circle cx="{lcx:.1f}" cy="{lcy:.1f}" r="{lR:.1f}" fill="#050507" stroke="#2d2d36" stroke-width="1.2"/>
    {base_dots}
    {probed_dots}
    <text x="94" y="264" text-anchor="middle" fill="#b4b4be" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5">4 active probes</text>
    <text x="94" y="279" text-anchor="middle" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5">h<tspan dy="2" font-size="7">i</tspan><tspan dy="-2">(t) or u</tspan><tspan dy="2" font-size="7">i</tspan><tspan dy="-2">(t)</tspan></text>
  </g>

  <!-- Tap wire from probed unit to oscilloscope -->
  <path d="M{tap_x + 7:.1f},{tap_y:.1f} L196,{tap_y:.1f}" fill="none" stroke="#20d460" stroke-width="1.3"/>
  <polygon points="199,{tap_y:.1f} 192,{tap_y - 3.2:.1f} 192,{tap_y + 3.2:.1f}" fill="#20d460"/>

  <!-- Middle: Oscilloscope + Threshold + Event Rail -->
  <g>
    <rect x="200" y="34" width="204" height="202" fill="#0a0a0c" stroke="#363640" stroke-width="1"/>
    <text x="210" y="51" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="10">UNIT #i · h<tspan dy="2" font-size="7.5">i</tspan><tspan dy="-2">(t)</tspan></text>
    <text x="394" y="51" text-anchor="end" fill="#20d460" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9">θ = +0.46</text>

    <line x1="{px0:.1f}" y1="{py_mid:.1f}" x2="{px1:.1f}" y2="{py_mid:.1f}" stroke="#222228" stroke-width="1"/>
    <line x1="{px0:.1f}" y1="{py_theta:.1f}" x2="{px1:.1f}" y2="{py_theta:.1f}" stroke="#20d460" stroke-width="1.1" stroke-dasharray="4 3"/>

    <text x="203" y="72" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="7.5">+1</text>
    <text x="205" y="{py_mid + 3:.1f}" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="7.5">0</text>
    <text x="203" y="216" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="7.5">−1</text>

    <path d="{trace_d}" fill="none" stroke="#e4e4ec" stroke-width="1.45" stroke-linejoin="round"/>

    <rect x="200" y="248" width="204" height="58" fill="#0a0a0c" stroke="#363640" stroke-width="1"/>
    <text x="210" y="262" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5">↑ RISE TRIGGERS · REFRACTORY</text>
    <line x1="{px0:.1f}" y1="292" x2="{px1:.1f}" y2="292" stroke="#2c2c35" stroke-width="1"/>
    {''.join(raster_marks)}
  </g>

  <!-- Routing arrows from trigger rail to 3 voice banks -->
  <g fill="none" stroke="#8b8b96" stroke-width="1.15">
    <path d="M404,274 L420,274 L420,74 L434,74" stroke="#20d460"/>
    <path d="M420,170 L434,170"/>
    <path d="M420,274 L434,274" stroke="#ce5cff"/>
  </g>
  <polygon points="438,74 431,70.8 431,77.2" fill="#20d460"/>
  <polygon points="438,170 431,166.8 431,173.2" fill="#8b8b96"/>
  <polygon points="438,274 431,270.8 431,277.2" fill="#ce5cff"/>

  <!-- Output Card 1: Default Emaj7 Tones -->
  <g transform="translate(438, 34)">
    <rect width="164" height="80" fill="#0a0a0c" stroke="#363640" stroke-width="1"/>
    <rect width="2.5" height="80" fill="#20d460"/>
    <text x="11" y="18" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="10" font-weight="500">EMAJ7 TONES</text>
    <text x="154" y="18" text-anchor="end" fill="#20d460" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8">DEFAULT</text>
    <text x="11" y="34" fill="#b4b4be" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5">E4 · G♯4 · B4 · D♯5</text>
    <path d="M12,58 Q19,44 26,58 T40,58 T54,58 T68,58 T82,58" fill="none" stroke="#20d460" stroke-width="1.3"/>
    <text x="154" y="61" text-anchor="end" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5">110–1200 Hz</text>
  </g>

  <!-- Output Card 2: Synth Voices -->
  <g transform="translate(438, 130)">
    <rect width="164" height="80" fill="#0a0a0c" stroke="#363640" stroke-width="1"/>
    <rect width="2.5" height="80" fill="#8b8b96"/>
    <text x="11" y="18" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="10" font-weight="500">SYNTH VOICES</text>
    <text x="11" y="34" fill="#b4b4be" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9.5">Click · Ping · Pop</text>
    <path d="M12,58 L22,58 L25,44 L29,66 L33,51 L37,61 L42,56 L48,58 L76,58" fill="none" stroke="#b4b4be" stroke-width="1.25"/>
    <text x="154" y="61" text-anchor="end" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5">spike monitor</text>
  </g>

  <!-- Output Card 3: Built-in & Custom Samples -->
  <g transform="translate(438, 226)">
    <rect width="164" height="80" fill="#0a0a0c" stroke="#363640" stroke-width="1"/>
    <rect width="2.5" height="80" fill="#ce5cff"/>
    <text x="11" y="18" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="10" font-weight="500">SAMPLES + UPLOAD</text>
    <text x="11" y="34" fill="#b4b4be" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9">Kick · Snare · Hats</text>
    <g transform="translate(12, 46)" stroke="#ce5cff" stroke-width="1.6">
      <line x1="0" y1="9" x2="0" y2="11"/>
      <line x1="4" y1="2" x2="4" y2="18"/>
      <line x1="8" y1="0" x2="8" y2="20"/>
      <line x1="12" y1="4" x2="12" y2="16"/>
      <line x1="16" y1="6" x2="16" y2="14"/>
      <line x1="20" y1="7" x2="20" y2="13"/>
      <line x1="24" y1="8" x2="24" y2="12"/>
      <line x1="28" y1="9" x2="28" y2="11"/>
    </g>
    <rect x="52" y="47" width="102" height="18" fill="#181020" stroke="#6c3688" stroke-width="0.9"/>
    <text x="103" y="59" text-anchor="middle" fill="#e5b8ff" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5">+ WAV / MP3 / OGG</text>
  </g>
</svg>
'''


def build_neuron_svg() -> str:
    # Single neuron: 4 weighted inputs -> soma with tanh S-curve -> axon with directional arrow
    inputs = [
        (42.0, 54.0, "#20d460", 2.3, "+w₁"),
        (42.0, 91.0, "#ce5cff", 1.7, "−w₂"),
        (42.0, 129.0, "#20d460", 1.2, "+w₃"),
        (42.0, 166.0, "#ce5cff", 2.1, "−w₄"),
    ]
    soma_x, soma_y, soma_r = 166.0, 110.0, 29.0
    in_paths = []
    for ix, iy, col, sw, lbl in inputs:
        # Enter left rim of soma spread slightly vertically
        dy = (iy - soma_y) * 0.34
        ex = soma_x - math.sqrt(max(1.0, soma_r * soma_r - dy * dy)) - 2.0
        ey = soma_y + dy
        c1x = ix + 44.0
        c2x = ex - 32.0
        in_paths.append(
            f'<path d="M{ix + 4:.1f},{iy:.1f} C{c1x:.1f},{iy:.1f} {c2x:.1f},{ey:.1f} {ex:.1f},{ey:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="{sw:.1f}" stroke-opacity="0.9"/>'
        )
        in_paths.append(f'<circle cx="{ix:.1f}" cy="{iy:.1f}" r="3.6" fill="{col}"/>')
        in_paths.append(
            f'<text x="{ix + 12:.1f}" y="{iy - 6:.1f}" fill="{col}" '
            f'font-family="\'IBM Plex Mono\', ui-monospace, monospace" font-size="8.5">{lbl}</text>'
        )

    # Crisp tanh S-curve inside soma
    s_pts = []
    for k in range(25):
        u = -2.6 + (5.2 * k) / 24.0
        sx = soma_x + (u / 2.6) * 14.0
        sy = soma_y - math.tanh(u) * 12.0
        s_pts.append(f"{sx:.1f},{sy:.1f}")
    s_path = "M " + " L ".join(s_pts)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 220" width="340" height="220" role="img" aria-label="Single artificial neuron schematic showing weighted excitatory and inhibitory inputs entering a circular soma that applies a nonlinear activation and sends output activity along an axon arrow">
  <rect width="340" height="220" fill="#000000"/>

  <!-- Top column cues -->
  <text x="20" y="20" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5" letter-spacing="1">WEIGHTED INPUTS</text>
  <text x="166" y="20" text-anchor="middle" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5" letter-spacing="1">SOMA</text>
  <text x="318" y="20" text-anchor="end" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5" letter-spacing="1">AXON</text>

  <!-- Incoming weighted dendrites -->
  <g>
    {"".join(in_paths)}
  </g>

  <!-- Axon with directional arrowhead and downstream fork -->
  <g>
    <line x1="{soma_x + soma_r:.1f}" y1="{soma_y:.1f}" x2="294" y2="{soma_y:.1f}" stroke="#20d460" stroke-width="2.3"/>
    <polygon points="304,110 291,104.2 291,115.8" fill="#20d460"/>
    <!-- Subtle terminal branches -->
    <path d="M266,110 C276,110 282,92 294,88" fill="none" stroke="#20d460" stroke-width="1.15" stroke-opacity="0.45"/>
    <path d="M266,110 C276,110 282,128 294,132" fill="none" stroke="#20d460" stroke-width="1.15" stroke-opacity="0.45"/>
    <circle cx="296" cy="88" r="2.2" fill="#20d460" fill-opacity="0.55"/>
    <circle cx="296" cy="132" r="2.2" fill="#20d460" fill-opacity="0.55"/>
    <text x="252" y="96" text-anchor="middle" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9">output</text>
    <text x="252" y="131" text-anchor="middle" fill="#4ade80" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9">h<tspan dy="2" font-size="7">i</tspan></text>
  </g>

  <!-- Soma (hero neuron motif carried into Panel 2) -->
  <g>
    <circle cx="{soma_x:.1f}" cy="{soma_y:.1f}" r="{soma_r + 5:.1f}" fill="none" stroke="#20d460" stroke-width="1" stroke-opacity="0.28"/>
    <circle cx="{soma_x:.1f}" cy="{soma_y:.1f}" r="{soma_r:.1f}" fill="#0a160e" stroke="#20d460" stroke-width="2"/>
    <circle cx="{soma_x:.1f}" cy="{soma_y:.1f}" r="{soma_r - 3.5:.1f}" fill="none" stroke="#f0f0f3" stroke-width="0.7" stroke-opacity="0.35"/>
    <!-- Tiny axes & tanh curve inside soma -->
    <line x1="{soma_x - 16:.1f}" y1="{soma_y:.1f}" x2="{soma_x + 16:.1f}" y2="{soma_y:.1f}" stroke="#2d3a31" stroke-width="0.8"/>
    <line x1="{soma_x:.1f}" y1="{soma_y - 15:.1f}" x2="{soma_x:.1f}" y2="{soma_y + 15:.1f}" stroke="#2d3a31" stroke-width="0.8"/>
    <path d="{s_path}" fill="none" stroke="#f0f0f3" stroke-width="1.8" stroke-linecap="round"/>
  </g>

  <!-- Bottom formula hint -->
  <text x="166" y="166" text-anchor="middle" fill="#b4b4be" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9">φ( Σ w<tspan dy="2" font-size="7">ij</tspan><tspan dy="-2"> h</tspan><tspan dy="2" font-size="7">j</tspan><tspan dy="-2"> )</tspan></text>
  <text x="166" y="198" text-anchor="middle" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5">weighted sum + nonlinearity</text>
</svg>
'''


def build_ball_svg() -> str:
    # Hundreds of neurons in a ball randomly connected, with the hero neuron from Panel 1 integrated inside
    cx, cy, R = 170.0, 104.0, 82.0
    n = 132
    pts: list[tuple[float, float]] = []
    for i in range(n):
        r = math.sqrt((i + 0.5) / n) * (R - 7.0)
        th = i * GOLDEN
        pts.append((cx + r * math.cos(th), cy + r * math.sin(th)))

    # Pick hero neuron slightly left-of-center so incoming & outgoing connections read cleanly
    hero_idx = min(range(n), key=lambda i: math.hypot(pts[i][0] - (cx - 14.0), pts[i][1] - (cy - 4.0)))
    hx, hy = pts[hero_idx]

    rng = random.Random(77)
    # Background random recurrent mesh
    bg_edges = []
    for _ in range(74):
        a = rng.randrange(n)
        b = rng.randrange(n)
        if a == b or a == hero_idx or b == hero_idx:
            continue
        ax, ay = pts[a]
        bx, by = pts[b]
        if math.hypot(bx - ax, by - ay) < 22.0:
            continue
        mx = (ax + bx) * 0.5 + rng.uniform(-14.0, 14.0)
        my = (ay + by) * 0.5 + rng.uniform(-14.0, 14.0)
        col = "#20d460" if rng.random() > 0.5 else "#ce5cff"
        bg_edges.append(
            f'<path d="M{ax:.1f},{ay:.1f} Q{mx:.1f},{my:.1f} {bx:.1f},{by:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="0.75" stroke-opacity="0.18"/>'
        )

    # Pick 4 incoming neighbors (mostly left/top/bottom) and 3 outgoing neighbors (right/bottom/top) for hero neuron
    in_targets = [
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx - 48), pts[i][1] - (hy - 30))),
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx - 54), pts[i][1] - (hy + 8))),
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx - 36), pts[i][1] - (hy + 46))),
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx + 4), pts[i][1] - (hy - 56))),
    ]
    out_targets = [
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx + 58), pts[i][1] - (hy - 26))),
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx + 66), pts[i][1] - (hy + 14))),
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx + 34), pts[i][1] - (hy + 54))),
    ]

    hero_in_edges = []
    in_cols = ["#20d460", "#ce5cff", "#20d460", "#ce5cff"]
    for idx, col in zip(in_targets, in_cols):
        sx, sy = pts[idx]
        mx = (sx + hx) * 0.5 + (sy - hy) * 0.14
        my = (sy + hy) * 0.5 - (sx - hx) * 0.14
        hero_in_edges.append(
            f'<path d="M{sx:.1f},{sy:.1f} Q{mx:.1f},{my:.1f} {hx:.1f},{hy:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="1.35" stroke-opacity="0.88"/>'
        )

    hero_out_edges = []
    for idx in out_targets:
        tx, ty = pts[idx]
        dx, dy = tx - hx, ty - hy
        dist = math.hypot(dx, dy)
        # End just before target dot radius
        ex = tx - (dx / dist) * 5.2
        ey = ty - (dy / dist) * 5.2
        mx = (hx + ex) * 0.5 - dy * 0.12
        my = (hy + ey) * 0.5 + dx * 0.12
        hero_out_edges.append(
            f'<path d="M{hx:.1f},{hy:.1f} Q{mx:.1f},{my:.1f} {ex:.1f},{ey:.1f}" '
            f'fill="none" stroke="#20d460" stroke-width="1.5" stroke-opacity="0.92"/>'
        )
        # Tiny directional arrowhead along tangent from control point (mx, my) -> (ex, ey)
        ang = math.atan2(ey - my, ex - mx)
        a1 = ang + 2.65
        a2 = ang - 2.65
        p1x, p1y = ex + 5.5 * math.cos(a1), ey + 5.5 * math.sin(a1)
        p2x, p2y = ex + 5.5 * math.cos(a2), ey + 5.5 * math.sin(a2)
        hero_out_edges.append(
            f'<polygon points="{ex:.1f},{ey:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" fill="#20d460"/>'
        )

    in_set = set(in_targets)
    out_set = set(out_targets)
    dots = []
    for i, (x, y) in enumerate(pts):
        if i == hero_idx:
            continue
        if i in in_set:
            col = in_cols[in_targets.index(i)]
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{col}"/>')
        elif i in out_set:
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="#f0f0f3" stroke="#20d460" stroke-width="1"/>')
        else:
            nx = (x - cx) / R
            ny = (y - cy) / R
            v = math.sin(nx * 2.9 + ny * 2.3)
            fill = "#124222" if v > 0.35 else ("#321640" if v < -0.35 else "#262630")
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.7" fill="{fill}"/>')

    # Mini S-curve inside the integrated hero soma (r=9)
    hs_pts = []
    for k in range(13):
        u = -2.4 + (4.8 * k) / 12.0
        hs_pts.append(f"{hx + (u / 2.4) * 4.8:.1f},{hy - math.tanh(u) * 4.0:.1f}")
    hs_path = "M " + " L ".join(hs_pts)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 220" width="340" height="220" role="img" aria-label="Hundreds of neurons arranged inside a circular ball with random recurrent connections, highlighting the single neuron from the first panel integrated inside the network">
  <rect width="340" height="220" fill="#000000"/>

  <!-- Outer population disk -->
  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R:.1f}" fill="#050507" stroke="#2d2d36" stroke-width="1.2"/>

  <!-- Background random recurrent wiring -->
  <g>{"".join(bg_edges)}</g>

  <!-- Hero neuron's incoming & outgoing connections inside the ball -->
  <g>{"".join(hero_in_edges)}</g>
  <g>{"".join(hero_out_edges)}</g>

  <!-- Population dots -->
  <g>{"".join(dots)}</g>

  <!-- Integrated hero neuron (same motif as Panel 1) -->
  <g>
    <circle cx="{hx:.1f}" cy="{hy:.1f}" r="12.5" fill="none" stroke="#20d460" stroke-width="1" stroke-opacity="0.4"/>
    <circle cx="{hx:.1f}" cy="{hy:.1f}" r="9.0" fill="#0a160e" stroke="#20d460" stroke-width="1.8"/>
    <path d="{hs_path}" fill="none" stroke="#f0f0f3" stroke-width="1.2" stroke-linecap="round"/>
  </g>

  <!-- Callout tag pointing to the integrated neuron -->
  <line x1="{hx - 9:.1f}" y1="{hy - 9:.1f}" x2="52" y2="37" stroke="#8b8b96" stroke-width="0.9" stroke-dasharray="2 2"/>
  <text x="16" y="20" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5">SAME NEURON</text>
  <text x="16" y="31" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8">now inside W</text>

  <text x="170" y="206" text-anchor="middle" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5">hundreds of units · random feedback</text>
</svg>
'''


def build_motor_svg() -> str:
    # Self-updating recurrent ball running like a motor (t -> t+1) with Drive in and Observe/Listen out
    cx, cy, R = 170.0, 108.0, 58.0
    n = 88
    dots = []
    for i in range(n):
        r = math.sqrt((i + 0.5) / n) * (R - 6.0)
        th = i * GOLDEN
        x = cx + r * math.cos(th)
        y = cy + r * math.sin(th)
        nx = (x - cx) / R
        ny = (y - cy) / R
        # Spiral wave activity pattern echoing the observatory's nonlinear green/purple colormap
        ang = math.atan2(ny, nx)
        rad = math.hypot(nx, ny)
        val = math.sin(ang * 2.0 + rad * 3.8)
        mag = abs(val) ** 2.1
        if mag < 0.08:
            fill = "#111116"
        elif val > 0:
            g_ch = int(28 + mag * 184)
            r_ch = int(6 + mag * 26)
            b_ch = int(12 + mag * 84)
            fill = f"#{r_ch:02x}{g_ch:02x}{b_ch:02x}"
        else:
            r_ch = int(28 + mag * 178)
            g_ch = int(10 + mag * 82)
            b_ch = int(38 + mag * 217)
            fill = f"#{r_ch:02x}{g_ch:02x}{b_ch:02x}"
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.9" fill="{fill}"/>')

    # Mini live trace on the right output
    t_pts = []
    for k in range(28):
        tx = 258.0 + k * 2.3
        ty = 96.0 - math.sin(k * 0.45) * 10.0 * (0.65 + 0.35 * math.cos(k * 0.17))
        t_pts.append(f"{tx:.1f},{ty:.1f}")
    trace_d = "M " + " L ".join(t_pts)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 220" width="340" height="220" role="img" aria-label="Recurrent neural network ball updating continuously step by step like a running motor, with interactive controls entering on the left and live trace and audio readouts exiting on the right">
  <rect width="340" height="220" fill="#000000"/>

  <!-- Top motor step label -->
  <text x="170" y="20" text-anchor="middle" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5" letter-spacing="1">STEP LOOP · t → t + 1</text>

  <!-- Living active ball -->
  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R:.1f}" fill="#040406" stroke="#2d2d36" stroke-width="1.2"/>
  <g>{"".join(dots)}</g>

  <!-- Opposing clockwise motor-cycle arcs around the ball (r=70) -->
  <g fill="none" stroke-width="1.5">
    <!-- Top clockwise arc (left-top to right-top) -->
    <path d="M 118 61 A 70 70 0 0 1 222 61" stroke="#20d460"/>
    <polygon points="227,66 222,55 215,62" fill="#20d460"/>
    <!-- Bottom clockwise arc (right-bottom to left-bottom) -->
    <path d="M 222 155 A 70 70 0 0 1 118 155" stroke="#ce5cff"/>
    <polygon points="113,150 118,161 125,154" fill="#ce5cff"/>
  </g>

  <!-- Left: Interact / Drive in -->
  <g>
    <text x="16" y="76" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9" font-weight="500">INTERACT</text>
    <text x="16" y="89" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8">Poke · Keys</text>
    <text x="16" y="100" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8">Beat · Cam</text>
    <line x1="16" y1="112" x2="98" y2="112" stroke="#ef4444" stroke-width="1.5"/>
    <polygon points="104,112 95,108 95,116" fill="#ef4444"/>
    <!-- Small pulse glyph under arrow -->
    <path d="M18,131 L28,131 L28,122 L38,122 L38,131 L48,131 L48,122 L56,122 L56,131 L74,131" fill="none" stroke="#ef4444" stroke-width="1.15" stroke-opacity="0.75"/>
  </g>

  <!-- Right: Observe & Listen out -->
  <g>
    <line x1="236" y1="112" x2="256" y2="112" stroke="#20d460" stroke-width="1.5"/>
    <polygon points="259,112 251,108.5 251,115.5" fill="#20d460"/>
    <text x="260" y="76" fill="#f0f0f3" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="9" font-weight="500">OBSERVE</text>
    <path d="{trace_d}" fill="none" stroke="#e4e4ec" stroke-width="1.25"/>
    <line x1="258" y1="114" x2="322" y2="114" stroke="#222228" stroke-width="0.9"/>
    <!-- Mini audio arcs -->
    <g transform="translate(262, 128)" fill="none" stroke="#20d460" stroke-width="1.2">
      <path d="M0,-3 L4,-3 L8,-7 L8,7 L4,3 L0,3 Z" fill="#20d460" stroke="none"/>
      <path d="M12,-4 A6,6 0 0 1 12,4"/>
      <path d="M16,-7 A10,10 0 0 1 16,7" stroke-opacity="0.65"/>
    </g>
    <text x="288" y="131" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8">Listen</text>
  </g>

  <!-- Bottom caption -->
  <text x="170" y="206" text-anchor="middle" fill="#8b8b96" font-family="'IBM Plex Mono', ui-monospace, monospace" font-size="8.5">runs autonomously · live interaction</text>
</svg>
'''


def main() -> None:
    (OUT_DIR / "schematic_neuron.svg").write_text(build_neuron_svg(), encoding="utf-8")
    (OUT_DIR / "schematic_ball.svg").write_text(build_ball_svg(), encoding="utf-8")
    (OUT_DIR / "schematic_motor.svg").write_text(build_motor_svg(), encoding="utf-8")
    (OUT_DIR / "schematic_control.svg").write_text(build_control_svg(), encoding="utf-8")
    (OUT_DIR / "schematic_listen.svg").write_text(build_listen_svg(), encoding="utf-8")
    print("Wrote all 5 schematics cleanly.")


if __name__ == "__main__":
    main()
