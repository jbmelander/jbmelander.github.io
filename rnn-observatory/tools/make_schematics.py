#!/usr/bin/env python3
"""Generate clean, mobile-legible inline SVG schematics for the RNN Observatory launch page.

Injects all five schematics directly into ../index.html between marker comments:
  <!-- BEGIN:schematic_neuron -->  ... <!-- END:schematic_neuron -->
  <!-- BEGIN:schematic_ball -->    ... <!-- END:schematic_ball -->
  <!-- BEGIN:schematic_motor -->   ... <!-- END:schematic_motor -->
  <!-- BEGIN:schematic_control --> ... <!-- END:schematic_control -->
  <!-- BEGIN:schematic_listen -->  ... <!-- END:schematic_listen -->

Inlining lets every SVG inherit the page's loaded IBM Plex Mono webfont via var(--mono).
"""
from __future__ import annotations

import math
import pathlib
import random
import re

OUT_DIR = pathlib.Path(__file__).resolve().parent.parent
INDEX_PATH = OUT_DIR / "index.html"
GOLDEN = math.pi * (3.0 - math.sqrt(5.0))


def build_neuron_svg() -> str:
    # Single neuron: 4 weighted inputs -> white-ring soma with tanh S-curve -> axon arrow
    inputs = [
        (34.0, 56.0, "#ce5cff", 2.4, "+", "1"),
        (34.0, 94.0, "#20d460", 1.8, "−", "2"),
        (34.0, 132.0, "#ce5cff", 1.3, "+", "3"),
        (34.0, 170.0, "#20d460", 2.2, "−", "4"),
    ]
    soma_x, soma_y, soma_r = 176.0, 113.0, 31.0
    in_paths = []
    for ix, iy, col, sw, sign, idx in inputs:
        dy = (iy - soma_y) * 0.34
        ex = soma_x - math.sqrt(max(1.0, soma_r * soma_r - dy * dy)) - 1.5
        ey = soma_y + dy
        c1x = ix + 48.0
        c2x = ex - 34.0
        in_paths.append(
            f'<path d="M{ix + 4:.1f},{iy:.1f} C{c1x:.1f},{iy:.1f} {c2x:.1f},{ey:.1f} {ex:.1f},{ey:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="{sw:.1f}" stroke-opacity="0.9"/>'
        )
        in_paths.append(f'<circle cx="{ix:.1f}" cy="{iy:.1f}" r="3.8" fill="{col}"/>')
        in_paths.append(
            f'<text x="{ix + 12:.1f}" y="{iy - 8:.1f}" fill="{col}" '
            f'font-size="10.5">{sign}w<tspan dy="2.5" font-size="8.5">{idx}</tspan></text>'
        )

    s_pts = []
    for k in range(25):
        u = -2.6 + (5.2 * k) / 24.0
        sx = soma_x + (u / 2.6) * 15.0
        sy = soma_y - math.tanh(u) * 13.0
        s_pts.append(f"{sx:.1f},{sy:.1f}")
    s_path = "M " + " L ".join(s_pts)

    return f'''<svg class="schematic-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 225" width="360" height="225" role="img" aria-label="Single neuron schematic showing positive purple and negative green weighted inputs entering a circular soma with a nonlinear curve and exiting along an axon arrow">
  <rect width="360" height="225" fill="#000000"/>

  <text x="18" y="20" fill="#8b8b96" font-size="10.5">Inputs</text>
  <text x="176" y="20" text-anchor="middle" fill="#8b8b96" font-size="10.5">Soma</text>
  <text x="342" y="20" text-anchor="end" fill="#8b8b96" font-size="10.5">Axon</text>

  <g>{"".join(in_paths)}</g>

  <g>
    <line x1="{soma_x + soma_r:.1f}" y1="{soma_y:.1f}" x2="312" y2="{soma_y:.1f}" stroke="#f0f0f3" stroke-width="2.2"/>
    <polygon points="324,113 310,106.5 310,119.5" fill="#f0f0f3"/>
    <path d="M276,113 C288,113 296,94 313,90" fill="none" stroke="#f0f0f3" stroke-width="1.1" stroke-opacity="0.38"/>
    <path d="M276,113 C288,113 296,132 313,136" fill="none" stroke="#f0f0f3" stroke-width="1.1" stroke-opacity="0.38"/>
    <circle cx="315" cy="90" r="2.2" fill="#f0f0f3" fill-opacity="0.45"/>
    <circle cx="315" cy="136" r="2.2" fill="#f0f0f3" fill-opacity="0.45"/>
    <text x="256" y="97" text-anchor="middle" fill="#f0f0f3" font-size="11">output</text>
    <text x="256" y="135" text-anchor="middle" fill="#b4b4be" font-size="11">h<tspan dy="2.5" font-size="8.5">i</tspan></text>
  </g>

  <g>
    <circle cx="{soma_x:.1f}" cy="{soma_y:.1f}" r="{soma_r + 5:.1f}" fill="none" stroke="#f0f0f3" stroke-width="1" stroke-opacity="0.22"/>
    <circle cx="{soma_x:.1f}" cy="{soma_y:.1f}" r="{soma_r:.1f}" fill="#0b0b0e" stroke="#f0f0f3" stroke-width="1.8"/>
    <line x1="{soma_x - 17:.1f}" y1="{soma_y:.1f}" x2="{soma_x + 17:.1f}" y2="{soma_y:.1f}" stroke="#2c2c36" stroke-width="0.8"/>
    <line x1="{soma_x:.1f}" y1="{soma_y - 16:.1f}" x2="{soma_x:.1f}" y2="{soma_y + 16:.1f}" stroke="#2c2c36" stroke-width="0.8"/>
    <path d="{s_path}" fill="none" stroke="#f0f0f3" stroke-width="2" stroke-linecap="round"/>
  </g>

  <text x="176" y="206" text-anchor="middle" fill="#b4b4be" font-size="11">h<tspan dy="2.5" font-size="8.5">i</tspan><tspan dy="-2.5"> = φ( Σ w</tspan><tspan dy="2.5" font-size="8.5">ij</tspan><tspan dy="-2.5"> h</tspan><tspan dy="2.5" font-size="8.5">j</tspan><tspan dy="-2.5"> )</tspan></text>
</svg>'''


def build_ball_svg() -> str:
    # Hundreds of neutral-gray units in a ball with faint purple/green random weights and the hero neuron inside
    cx, cy, R = 188.0, 108.0, 84.0
    n = 115
    pts: list[tuple[float, float]] = []
    for i in range(n):
        r = math.sqrt((i + 0.5) / n) * (R - 7.5)
        th = i * GOLDEN
        pts.append((cx + r * math.cos(th), cy + r * math.sin(th)))

    hero_idx = min(range(n), key=lambda i: math.hypot(pts[i][0] - (cx - 14.0), pts[i][1] - (cy + 2.0)))
    hx, hy = pts[hero_idx]

    rng = random.Random(77)
    bg_edges = []
    for _ in range(65):
        a = rng.randrange(n)
        b = rng.randrange(n)
        if a == b or a == hero_idx or b == hero_idx:
            continue
        ax, ay = pts[a]
        bx, by = pts[b]
        if math.hypot(bx - ax, by - ay) < 24.0:
            continue
        mx = (ax + bx) * 0.5 + rng.uniform(-14.0, 14.0)
        my = (ay + by) * 0.5 + rng.uniform(-14.0, 14.0)
        col = "#ce5cff" if rng.random() > 0.5 else "#20d460"
        bg_edges.append(
            f'<path d="M{ax:.1f},{ay:.1f} Q{mx:.1f},{my:.1f} {bx:.1f},{by:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="0.8" stroke-opacity="0.16"/>'
        )

    in_targets = [
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx - 48), pts[i][1] - (hy - 30))),
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx - 54), pts[i][1] - (hy + 10))),
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx - 34), pts[i][1] - (hy + 48))),
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx + 6), pts[i][1] - (hy - 56))),
    ]
    out_targets = [
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx + 58), pts[i][1] - (hy - 26))),
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx + 66), pts[i][1] - (hy + 16))),
        min(range(n), key=lambda i: 999 if i == hero_idx else math.hypot(pts[i][0] - (hx + 34), pts[i][1] - (hy + 54))),
    ]

    in_cols = ["#ce5cff", "#20d460", "#ce5cff", "#20d460"]
    hero_in_edges = []
    for idx, col in zip(in_targets, in_cols):
        sx, sy = pts[idx]
        dx, dy = hx - sx, hy - sy
        dist = max(1.0, math.hypot(dx, dy))
        ex = hx - (dx / dist) * 11.2
        ey = hy - (dy / dist) * 11.2
        mx = (sx + ex) * 0.5 + (sy - ey) * 0.14
        my = (sy + ey) * 0.5 - (sx - ex) * 0.14
        hero_in_edges.append(
            f'<path d="M{sx:.1f},{sy:.1f} Q{mx:.1f},{my:.1f} {ex:.1f},{ey:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="1.5" stroke-opacity="0.9"/>'
        )

    hero_out_edges = []
    for idx in out_targets:
        tx, ty = pts[idx]
        dx, dy = tx - hx, ty - hy
        dist = max(1.0, math.hypot(dx, dy))
        sx = hx + (dx / dist) * 11.2
        sy = hy + (dy / dist) * 11.2
        ex = tx - (dx / dist) * 5.0
        ey = ty - (dy / dist) * 5.0
        mx = (sx + ex) * 0.5 - dy * 0.12
        my = (sy + ey) * 0.5 + dx * 0.12
        hero_out_edges.append(
            f'<path d="M{sx:.1f},{sy:.1f} Q{mx:.1f},{my:.1f} {ex:.1f},{ey:.1f}" '
            f'fill="none" stroke="#f0f0f3" stroke-width="1.6" stroke-opacity="0.92"/>'
        )
        ang = math.atan2(ey - my, ex - mx)
        p1x, p1y = ex + 5.8 * math.cos(ang + 2.65), ey + 5.8 * math.sin(ang + 2.65)
        p2x, p2y = ex + 5.8 * math.cos(ang - 2.65), ey + 5.8 * math.sin(ang - 2.65)
        hero_out_edges.append(
            f'<polygon points="{ex:.1f},{ey:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" fill="#f0f0f3"/>'
        )

    in_set = set(in_targets)
    out_set = set(out_targets)
    dots = []
    grays = ["#24242e", "#2a2a34", "#30303b"]
    for i, (x, y) in enumerate(pts):
        if i == hero_idx:
            continue
        if i in in_set:
            col = in_cols[in_targets.index(i)]
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{col}"/>')
        elif i in out_set:
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="#0b0b0e" stroke="#f0f0f3" stroke-width="1.3"/>')
        else:
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{grays[i % 3]}"/>')

    hs_pts = []
    for k in range(13):
        u = -2.4 + (4.8 * k) / 12.0
        hs_pts.append(f"{hx + (u / 2.4) * 5.6:.1f},{hy - math.tanh(u) * 4.8:.1f}")
    hs_path = "M " + " L ".join(hs_pts)

    # Dashed callout leader cleanly from (44, 44) to halo edge of hero neuron
    ldx, ldy = hx - 44.0, hy - 44.0
    ldist = math.hypot(ldx, ldy)
    lex = hx - (ldx / ldist) * 16.5
    ley = hy - (ldy / ldist) * 16.5

    return f'''<svg class="schematic-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 225" width="360" height="225" role="img" aria-label="Ball of over a hundred neurons wired with random positive and negative feedback, highlighting the single neuron from the first panel embedded inside W">
  <rect width="360" height="225" fill="#000000"/>

  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R:.1f}" fill="#050507" stroke="#2d2d36" stroke-width="1.2"/>

  <g>{"".join(bg_edges)}</g>
  <g>{"".join(hero_in_edges)}</g>
  <g>{"".join(hero_out_edges)}</g>
  <g>{"".join(dots)}</g>

  <g>
    <circle cx="{hx:.1f}" cy="{hy:.1f}" r="15" fill="none" stroke="#f0f0f3" stroke-width="1" stroke-opacity="0.28"/>
    <circle cx="{hx:.1f}" cy="{hy:.1f}" r="11" fill="#0b0b0e" stroke="#f0f0f3" stroke-width="1.8"/>
    <path d="{hs_path}" fill="none" stroke="#f0f0f3" stroke-width="1.4" stroke-linecap="round"/>
  </g>

  <line x1="44" y1="44" x2="{lex:.1f}" y2="{ley:.1f}" stroke="#8b8b96" stroke-width="0.95" stroke-dasharray="2.5 2.5"/>
  <text x="14" y="22" fill="#f0f0f3" font-size="10.5">Same neuron</text>
  <text x="14" y="36" fill="#8b8b96" font-size="10.5">inside W</text>

  <text x="188" y="213" text-anchor="middle" fill="#8b8b96" font-size="10.5">hundreds of units, random feedback</text>
</svg>'''


def _arc_with_arrow(cx: float, cy: float, r: float, a_start_deg: float, a_end_deg: float) -> str:
    a0 = math.radians(a_start_deg)
    a1 = math.radians(a_end_deg)
    x0, y0 = cx + r * math.cos(a0), cy + r * math.sin(a0)
    x1, y1 = cx + r * math.cos(a1), cy + r * math.sin(a1)
    # Clockwise tangent direction at a1 is (-sin(a1), cos(a1))
    tx, ty = -math.sin(a1), math.cos(a1)
    ang = math.atan2(ty, tx)
    tip_x, tip_y = x1 + tx * 4.5, y1 + ty * 4.5
    p1x, p1y = tip_x + 8.0 * math.cos(ang + 2.62), tip_y + 8.0 * math.sin(ang + 2.62)
    p2x, p2y = tip_x + 8.0 * math.cos(ang - 2.62), tip_y + 8.0 * math.sin(ang - 2.62)
    return (
        f'<path d="M{x0:.1f},{y0:.1f} A{r:.1f},{r:.1f} 0 0 1 {x1:.1f},{y1:.1f}" '
        f'fill="none" stroke="#e4e4ec" stroke-width="1.6"/>'
        f'<polygon points="{tip_x:.1f},{tip_y:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" fill="#e4e4ec"/>'
    )


def build_motor_svg() -> str:
    # Distinct compact dynamical core (no dot cloud) with opposing clockwise cycle arcs
    cx, cy = 180.0, 112.0
    t_pts = []
    for k in range(28):
        tx = 274.0 + (k / 27.0) * 72.0
        ty = 104.0 - math.sin(k * 0.45) * 10.5 * (0.65 + 0.35 * math.cos(k * 0.17))
        t_pts.append(f"{tx:.1f},{ty:.1f}")
    trace_d = "M " + " L ".join(t_pts)

    return f'''<svg class="schematic-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 225" width="360" height="225" role="img" aria-label="Self-updating dynamical core representing the recurrent network looping step by step from t to t plus 1, with Interact controls entering from the left and Observe trace and Listen audio exiting to the right">
  <rect width="360" height="225" fill="#000000"/>

  <text x="180" y="26" text-anchor="middle" fill="#f0f0f3" font-size="11">t → t + 1</text>

  <!-- Dynamical core -->
  <g>
    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="42" fill="#0a0a0e" stroke="#454552" stroke-width="1.4"/>
    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="34" fill="none" stroke="#1f1f26" stroke-width="1"/>
    <text x="{cx:.1f}" y="109" text-anchor="middle" fill="#f0f0f3" font-size="13">h(t)</text>
    <text x="{cx:.1f}" y="126" text-anchor="middle" fill="#8b8b96" font-size="10.5">N units</text>
  </g>

  <!-- Opposing clockwise motor-cycle arcs -->
  <g>
    {_arc_with_arrow(cx, cy, 58.0, -138.0, -44.0)}
    {_arc_with_arrow(cx, cy, 58.0, 42.0, 136.0)}
  </g>

  <!-- Left: Interact -->
  <g>
    <text x="14" y="80" fill="#f0f0f3" font-size="11.5">Interact</text>
    <text x="14" y="96" fill="#8b8b96" font-size="10.5">Poke, keys,</text>
    <text x="14" y="110" fill="#8b8b96" font-size="10.5">beat, cam</text>
    <line x1="14" y1="126" x2="108" y2="126" stroke="#b4b4be" stroke-width="1.5"/>
    <polygon points="116,126 106,121.5 106,130.5" fill="#b4b4be"/>
    <path d="M14,151 L26,151 L26,141 L38,141 L38,151 L52,151 L52,141 L64,141 L64,151 L86,151" fill="none" stroke="#8b8b96" stroke-width="1.25"/>
  </g>

  <!-- Right: Observe -->
  <g>
    <line x1="246" y1="126" x2="263" y2="126" stroke="#b4b4be" stroke-width="1.5"/>
    <polygon points="271,126 261,121.5 261,130.5" fill="#b4b4be"/>
    <text x="274" y="80" fill="#f0f0f3" font-size="11.5">Observe</text>
    <path d="{trace_d}" fill="none" stroke="#e8e8ee" stroke-width="1.4" stroke-linejoin="round"/>
    <line x1="274" y1="123" x2="346" y2="123" stroke="#222228" stroke-width="0.9"/>
    <g transform="translate(275, 139)" fill="none" stroke="#b4b4be" stroke-width="1.2">
      <path d="M0,-3 L4,-3 L8,-7 L8,7 L4,3 L0,3 Z" fill="#b4b4be" stroke="none"/>
      <path d="M12,-4 A6,6 0 0 1 12,4"/>
      <path d="M16,-7 A10,10 0 0 1 16,7" stroke-opacity="0.65"/>
    </g>
    <text x="299" y="143" fill="#8b8b96" font-size="10.5">Listen</text>
  </g>

  <text x="180" y="212" text-anchor="middle" fill="#8b8b96" font-size="10.5">self-updating loop</text>
</svg>'''


def build_control_svg() -> str:
    # 540 x 315: 3 monochrome input cards -> scaled drive -> dimmed disk (red Pick, ringed Beat, dashed Poke/Cam)
    cx, cy, R = 426.0, 154.0, 94.0
    n = 80
    km_pts: list[tuple[float, float]] = []
    metro_pts: list[tuple[float, float]] = []
    poke_pts: list[tuple[float, float]] = []
    rest_pts: list[tuple[float, float, str]] = []
    grays = ["#23232b", "#292932", "#32323d"]

    for i in range(n):
        r = math.sqrt((i + 0.5) / n) * (R - 9.0)
        th = i * GOLDEN
        x = cx + r * math.cos(th)
        y = cy + r * math.sin(th)
        nx = (x - cx) / R
        ny = (y - cy) / R
        d_km = math.hypot(nx + 0.36, ny + 0.28)
        d_mt = math.hypot(nx - 0.36, ny + 0.22)
        d_pk = math.hypot(nx + 0.08, ny - 0.44)
        if d_km < 0.34:
            km_pts.append((x, y))
        elif d_mt < 0.32:
            metro_pts.append((x, y))
        elif d_pk < 0.29:
            poke_pts.append((x, y))
        else:
            rest_pts.append((x, y, grays[i % 3]))

    # Compute center & radius for subtle dashed ring around poke/cam patch
    pk_cx = sum(p[0] for p in poke_pts) / len(poke_pts)
    pk_cy = sum(p[1] for p in poke_pts) / len(poke_pts)
    pk_r = max(math.hypot(p[0] - pk_cx, p[1] - pk_cy) for p in poke_pts) + 9.0

    def bezier_paths(
        x0: float,
        y0: float,
        pts: list[tuple[float, float]],
        color: str,
        max_n: int = 5,
        opacity: float = 0.65,
        dash: str = "",
    ) -> str:
        chosen = sorted(pts, key=lambda p: p[1])
        if len(chosen) > max_n:
            step = (len(chosen) - 1) / (max_n - 1)
            chosen = [chosen[round(k * step)] for k in range(max_n)]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines = []
        for tx, ty in chosen:
            c1x = x0 + 54.0
            c1y = y0
            c2x = tx - 48.0
            c2y = ty
            lines.append(
                f'<path d="M{x0:.1f},{y0:.1f} C{c1x:.1f},{c1y:.1f} {c2x:.1f},{c2y:.1f} {tx:.1f},{ty:.1f}" '
                f'fill="none" stroke="{color}" stroke-width="1.2" stroke-opacity="{opacity}"{dash_attr}/>'
            )
        return "".join(lines)

    rest_circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.9" fill="{fill}"/>' for x, y, fill in rest_pts
    )
    km_circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.3" fill="#ef4444"/>' for x, y in km_pts
    )
    metro_circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.3" fill="#141418" stroke="#d4d4de" stroke-width="1.25"/>'
        for x, y in metro_pts
    )
    poke_circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="#b4b4be"/>' for x, y in poke_pts
    )

    return f'''<svg class="schematic-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 315" width="540" height="315" role="img" aria-label="External input pathways driving the recurrent network disk: Keymaps targeting a red subset, Metronome targeting a ringed subset, and Poke and camera targeting a spatial patch">
  <rect width="540" height="315" fill="#000000"/>

  <text x="16" y="19" fill="#8b8b96" font-size="10.5">Input channels</text>
  <text x="220" y="19" fill="#8b8b96" font-size="10.5">Scaled drive</text>
  <text x="426" y="19" text-anchor="middle" fill="#8b8b96" font-size="10.5">Target neurons</text>

  <!-- Curved projection lines behind disk dots -->
  <g>
    {bezier_paths(204, 71, km_pts, "#ef4444", max_n=5, opacity=0.68)}
    {bezier_paths(204, 159, metro_pts, "#b4b4be", max_n=5, opacity=0.62, dash="3 2.5")}
    {bezier_paths(204, 247, poke_pts, "#7a7a88", max_n=4, opacity=0.6)}
  </g>

  <!-- Knockout labels for drive weights -->
  <g font-size="11">
    <rect x="218" y="64" width="68" height="19" fill="#000000" fill-opacity="0.92"/>
    <text x="221" y="77" fill="#ef4444">g<tspan dy="2.5" font-size="8.5">in</tspan><tspan dy="-2.5"> w</tspan><tspan dy="-3.5" font-size="8.5">(k)</tspan></text>

    <rect x="218" y="146" width="52" height="19" fill="#000000" fill-opacity="0.92"/>
    <text x="221" y="159" fill="#d4d4de">w<tspan dy="2.5" font-size="8.5">beat</tspan></text>

    <rect x="218" y="229" width="44" height="19" fill="#000000" fill-opacity="0.92"/>
    <text x="221" y="242" fill="#b4b4be">I<tspan dy="2.5" font-size="8.5">ext</tspan></text>
  </g>

  <!-- Card 1: Keymaps -->
  <g transform="translate(16, 34)">
    <rect width="188" height="74" fill="#0a0a0c" stroke="#32323c" stroke-width="1"/>
    <text x="12" y="20" fill="#f0f0f3" font-size="11.5">Keymaps</text>
    <text x="12" y="34" fill="#8b8b96" font-size="10.5">Hold or pulse</text>
    <g transform="translate(12, 44)" font-size="10.5" text-anchor="middle">
      <rect x="0" y="0" width="21" height="20" fill="#1e0d0f" stroke="#ef4444" stroke-width="1"/>
      <text x="10.5" y="14" fill="#fca5a5">A</text>
      <rect x="26" y="0" width="21" height="20" fill="#1e0d0f" stroke="#ef4444" stroke-width="1"/>
      <text x="36.5" y="14" fill="#fca5a5">S</text>
      <rect x="52" y="0" width="21" height="20" fill="#121216" stroke="#32323c" stroke-width="1"/>
      <text x="62.5" y="14" fill="#8b8b96">D</text>
      <rect x="78" y="0" width="21" height="20" fill="#121216" stroke="#32323c" stroke-width="1"/>
      <text x="88.5" y="14" fill="#8b8b96">F</text>
    </g>
    <path d="M122,60 L132,60 L132,47 L153,47 L153,60 L163,60 L163,47 L176,47" fill="none" stroke="#ef4444" stroke-width="1.4"/>
    <circle cx="188" cy="37" r="3" fill="#ef4444"/>
  </g>

  <!-- Card 2: Metronome -->
  <g transform="translate(16, 122)">
    <rect width="188" height="74" fill="#0a0a0c" stroke="#32323c" stroke-width="1"/>
    <text x="12" y="20" fill="#f0f0f3" font-size="11.5">Metronome</text>
    <text x="12" y="34" fill="#8b8b96" font-size="10.5">Fixed BPM</text>
    <g transform="translate(12, 44)" fill="none" stroke="#d4d4de" stroke-width="1.2">
      <polygon points="5,1 13,1 16,19 2,19"/>
      <line x1="9" y1="16" x2="14.5" y2="4"/>
      <circle cx="12.6" cy="8" r="1.4" fill="#d4d4de" stroke="none"/>
    </g>
    <path d="M40,60 L53,60 L53,47 L60,47 L60,60 L84,60 L84,47 L91,47 L91,60 L115,60 L115,47 L122,47 L122,60 L146,60 L146,47 L153,47 L153,60 L176,60" fill="none" stroke="#d4d4de" stroke-width="1.3"/>
    <circle cx="188" cy="37" r="3" fill="#b4b4be"/>
  </g>

  <!-- Card 3: Poke & camera -->
  <g transform="translate(16, 210)">
    <rect width="188" height="74" fill="#0a0a0c" stroke="#32323c" stroke-width="1"/>
    <text x="12" y="20" fill="#f0f0f3" font-size="11.5">Poke &amp; camera</text>
    <text x="12" y="34" fill="#8b8b96" font-size="10.5">Spatial or motion</text>
    <g transform="translate(24, 54)">
      <circle cx="0" cy="0" r="2.8" fill="#a0a0ac"/>
      <circle cx="0" cy="0" r="7.5" fill="none" stroke="#a0a0ac" stroke-width="1.1" stroke-dasharray="2.5 2"/>
      <circle cx="0" cy="0" r="12" fill="none" stroke="#a0a0ac" stroke-width="0.9" stroke-opacity="0.45"/>
    </g>
    <g transform="translate(54, 44)">
      <rect x="0" y="0" width="6" height="6" fill="#2a2a33" stroke="#18181d" stroke-width="0.6"/>
      <rect x="7" y="0" width="6" height="6" fill="#a0a0ac" stroke="#18181d" stroke-width="0.6"/>
      <rect x="14" y="0" width="6" height="6" fill="#4f4f5c" stroke="#18181d" stroke-width="0.6"/>
      <rect x="0" y="7" width="6" height="6" fill="#a0a0ac" stroke="#18181d" stroke-width="0.6"/>
      <rect x="7" y="7" width="6" height="6" fill="#d4d4de" stroke="#18181d" stroke-width="0.6"/>
      <rect x="14" y="7" width="6" height="6" fill="#18181d" stroke="#2c2c35" stroke-width="0.6"/>
      <rect x="0" y="14" width="6" height="6" fill="#18181d" stroke="#2c2c35" stroke-width="0.6"/>
      <rect x="7" y="14" width="6" height="6" fill="#3b3b47" stroke="#18181d" stroke-width="0.6"/>
      <rect x="14" y="14" width="6" height="6" fill="#7a7a88" stroke="#18181d" stroke-width="0.6"/>
    </g>
    <text x="86" y="57" fill="#8b8b96" font-size="10.5">r, falloff</text>
    <circle cx="188" cy="37" r="3" fill="#8b8b96"/>
  </g>

  <!-- Right disk -->
  <g>
    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R:.1f}" fill="#050507" stroke="#2d2d36" stroke-width="1.2"/>
    {rest_circles}
    <circle cx="{pk_cx:.1f}" cy="{pk_cy:.1f}" r="{pk_r:.1f}" fill="none" stroke="#8b8b96" stroke-width="1" stroke-dasharray="3 2.5"/>
    {poke_circles}
    {metro_circles}
    {km_circles}
    <path d="M 380 263 A 118 118 0 0 0 472 263" fill="none" stroke="#8b8b96" stroke-width="1.15"/>
    <polygon points="478,260 468,259 472,267" fill="#8b8b96"/>
    <text x="426" y="292" text-anchor="middle" fill="#b4b4be" font-size="11">W h(t) + I(t)</text>
  </g>
</svg>'''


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
    # 540 x 315: 2-stage layout with no left Vogel disk for crisp legibility on mobile
    theta = 0.46
    series, crossings = find_chaotic_trace(theta)

    px0, px1 = 44.0, 296.0
    py_top, py_bot = 72.0, 200.0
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
    drop_lines = "".join(
        f'<line x1="{cx_pos:.1f}" y1="{py_theta + 4.2:.1f}" x2="{cx_pos:.1f}" y2="218" '
        f'stroke="#20d460" stroke-width="0.95" stroke-opacity="0.35" stroke-dasharray="2 3"/>'
        f'<circle cx="{cx_pos:.1f}" cy="{py_theta:.1f}" r="4.0" fill="#0a0a0c" stroke="#20d460" stroke-width="1.7"/>'
        for cx_pos in cross_x_coords
    )
    spike_ticks = "".join(
        f'<line x1="{cx_pos:.1f}" y1="260" x2="{cx_pos:.1f}" y2="282" stroke="#20d460" stroke-width="2.2"/>'
        for cx_pos in cross_x_coords
    )

    return f'''<svg class="schematic-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 315" width="540" height="315" role="img" aria-label="Two-stage audio monitor schematic showing a simulated single-unit trace crossing threshold theta to emit refractory-gated rising spike triggers into Emaj7 tones, synth voices, or drum and custom audio samples">
  <rect width="540" height="315" fill="#000000"/>

  <text x="16" y="19" fill="#8b8b96" font-size="10.5">Single-unit threshold detector</text>
  <text x="344" y="19" fill="#8b8b96" font-size="10.5">Audio output</text>

  <!-- Trace oscilloscope box -->
  <g>
    <rect x="16" y="34" width="294" height="184" fill="#0a0a0c" stroke="#32323c" stroke-width="1"/>
    <text x="28" y="54" fill="#f0f0f3" font-size="11.5">Unit h<tspan dy="2.5" font-size="8.5">i</tspan><tspan dy="-2.5">(t)</tspan></text>
    <text x="298" y="54" text-anchor="end" fill="#20d460" font-size="11">θ = +0.46</text>

    <line x1="{px0:.1f}" y1="{py_mid:.1f}" x2="{px1:.1f}" y2="{py_mid:.1f}" stroke="#222228" stroke-width="1"/>
    <line x1="{px0:.1f}" y1="{py_theta:.1f}" x2="{px1:.1f}" y2="{py_theta:.1f}" stroke="#20d460" stroke-width="1.2" stroke-dasharray="4 3"/>

    <text x="38" y="{py_top + 4:.1f}" text-anchor="end" fill="#8b8b96" font-size="10.5">+1</text>
    <text x="38" y="{py_mid + 4:.1f}" text-anchor="end" fill="#8b8b96" font-size="10.5">0</text>
    <text x="38" y="{py_bot + 3:.1f}" text-anchor="end" fill="#8b8b96" font-size="10.5">−1</text>

    <path d="{trace_d}" fill="none" stroke="#f0f0f3" stroke-width="1.6" stroke-linejoin="round"/>
    {drop_lines}
  </g>

  <!-- Spike trigger rail -->
  <g>
    <rect x="16" y="230" width="294" height="68" fill="#0a0a0c" stroke="#32323c" stroke-width="1"/>
    <text x="28" y="250" fill="#8b8b96" font-size="10.5">Rise triggers (refractory gated)</text>
    <line x1="{px0:.1f}" y1="282" x2="{px1:.1f}" y2="282" stroke="#2c2c35" stroke-width="1"/>
    {spike_ticks}
  </g>

  <!-- Routing bus -->
  <g fill="none" stroke-width="1.25">
    <path d="M310,259 L325,259 L325,73 L337,73" stroke="#20d460"/>
    <path d="M325,166 L337,166" stroke="#8b8b96"/>
    <path d="M325,259 L337,259" stroke="#8b8b96"/>
  </g>
  <polygon points="343,73 335,69.2 335,76.8" fill="#20d460"/>
  <polygon points="343,166 335,162.2 335,169.8" fill="#8b8b96"/>
  <polygon points="343,259 335,255.2 335,262.8" fill="#8b8b96"/>

  <!-- Output Card 1: Emaj7 tones -->
  <g transform="translate(344, 34)">
    <rect width="180" height="78" fill="#0a0a0c" stroke="#32323c" stroke-width="1"/>
    <text x="12" y="21" fill="#f0f0f3" font-size="11.5">Emaj7 tones</text>
    <text x="168" y="21" text-anchor="end" fill="#20d460" font-size="10.5">default</text>
    <text x="12" y="38" fill="#b4b4be" font-size="10.5">E4, G♯4, B4, D♯5</text>
    <path d="M12,60 Q22,46 32,60 T52,60 T72,60 T92,60 T112,60 T132,60" fill="none" stroke="#20d460" stroke-width="1.4"/>
  </g>

  <!-- Output Card 2: Synth voices -->
  <g transform="translate(344, 127)">
    <rect width="180" height="78" fill="#0a0a0c" stroke="#32323c" stroke-width="1"/>
    <text x="12" y="21" fill="#f0f0f3" font-size="11.5">Synth voices</text>
    <text x="12" y="38" fill="#b4b4be" font-size="10.5">Click, ping, pop</text>
    <path d="M12,60 L26,60 L30,45 L35,69 L40,51 L45,63 L50,58 L57,60 L120,60" fill="none" stroke="#b4b4be" stroke-width="1.35"/>
  </g>

  <!-- Output Card 3: Drum & custom -->
  <g transform="translate(344, 220)">
    <rect width="180" height="78" fill="#0a0a0c" stroke="#32323c" stroke-width="1"/>
    <text x="12" y="21" fill="#f0f0f3" font-size="11.5">Drum &amp; custom</text>
    <text x="12" y="38" fill="#b4b4be" font-size="10.5">Kick, snare, hats</text>
    <g transform="translate(12, 48)" stroke="#b4b4be" stroke-width="1.6">
      <line x1="0" y1="9" x2="0" y2="11"/>
      <line x1="4" y1="2" x2="4" y2="18"/>
      <line x1="8" y1="0" x2="8" y2="20"/>
      <line x1="12" y1="4" x2="12" y2="16"/>
      <line x1="16" y1="6" x2="16" y2="14"/>
      <line x1="20" y1="7" x2="20" y2="13"/>
      <line x1="24" y1="8" x2="24" y2="12"/>
      <line x1="28" y1="9" x2="28" y2="11"/>
    </g>
    <rect x="52" y="48" width="116" height="20" fill="#141418" stroke="#3a3a45" stroke-width="1"/>
    <text x="110" y="62" text-anchor="middle" fill="#d4d4de" font-size="10.5">+ WAV / MP3</text>
  </g>
</svg>'''


def inject_inline_svgs(html: str, svgs: dict[str, str]) -> str:
    for name, svg in svgs.items():
        pattern = re.compile(
            rf"(<!-- BEGIN:{re.escape(name)} -->)(.*?)(<!-- END:{re.escape(name)} -->)",
            re.DOTALL,
        )
        if not pattern.search(html):
            raise RuntimeError(f"Missing marker <!-- BEGIN:{name} --> in {INDEX_PATH}")
        html = pattern.sub(rf"\1\n{svg}\n          \3", html, count=1)
    return html


def main() -> None:
    svgs = {
        "schematic_neuron": build_neuron_svg(),
        "schematic_ball": build_ball_svg(),
        "schematic_motor": build_motor_svg(),
        "schematic_control": build_control_svg(),
        "schematic_listen": build_listen_svg(),
    }
    html = INDEX_PATH.read_text(encoding="utf-8")
    updated = inject_inline_svgs(html, svgs)
    INDEX_PATH.write_text(updated, encoding="utf-8")
    print(f"Injected {len(svgs)} inline SVG schematics into {INDEX_PATH}.")


if __name__ == "__main__":
    main()
