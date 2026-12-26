#!/usr/bin/env python3
"""Generate the homepage schematic (rnn_observatory_fig.png, 1200x800).

Clean, restrained scientific figure on a white background featuring the exact
simulated sparse Gaussian chaotic tanh RNN from make_specimen.py
(N=1600, p=0.10, G=1.45, alpha=0.25, seed=1988, PC1-PC2 phase-ordered Vogel
shells, nonlinear |h|^2.5 green-black-purple colormap) paired with the exact
forward simulated trajectory h(t) of the highlighted bright purple unit.
"""
import math
import os
import random
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from make_specimen import (
    ALPHA,
    BURN_IN,
    G,
    GAMMA,
    GREEN,
    N,
    NUM_SHELLS,
    P_CONN,
    POWER_ITERS,
    PURPLE,
    SEED,
    T,
    build_sparse_weights,
    step_rnn,
    top_two_pcs,
)

W, H_IMG = 1200, 800
FORWARD_STEPS = 160

# Disk placement (left hero, generous margins)
CX, CY = 390.0, 405.0
DISK_R = 318.0
INNER_R = 302.0


def simulate_specimen_and_forward(forward_steps=FORWARD_STEPS):
    rng = random.Random(SEED)
    rows, _ = build_sparse_weights(N, P_CONN, G, rng)

    h = [math.tanh(rng.gauss(0.0, 1.0)) for _ in range(N)]
    for _ in range(BURN_IN):
        h = step_rnn(h, rows, ALPHA)

    H_rec = []
    for _ in range(T):
        H_rec.append(h)
        h = step_rnn(h, rows, ALPHA)

    # Center each neuron across the T recorded steps
    inv_t = 1.0 / T
    means = [sum(H_rec[t][i] for t in range(T)) * inv_t for i in range(N)]
    Hc = [[H_rec[t][i] - means[i] for i in range(N)] for t in range(T)]

    # T x T Gram matrix and top 2 temporal PCs
    sumprod = math.sumprod
    gram = [[0.0] * T for _ in range(T)]
    for t in range(T):
        ht = Hc[t]
        gt = gram[t]
        for s in range(t, T):
            val = sumprod(ht, Hc[s])
            gt[s] = val
            gram[s][t] = val

    pca_rng = random.Random(SEED + 1)
    (v1, lam1, _), (v2, lam2, _) = top_two_pcs(gram, pca_rng, iters=POWER_ITERS)

    # Mode amplitude and phase per neuron
    neuron_modes = []
    for i in range(N):
        c1 = sum(v1[t] * Hc[t][i] for t in range(T))
        c2 = sum(v2[t] * Hc[t][i] for t in range(T))
        neuron_modes.append((math.hypot(c1, c2), math.atan2(c2, c1), i))

    # Non-overlapping Vogel golden-angle disk slots sorted into concentric shells
    golden = math.pi * (3.0 - math.sqrt(5.0))
    slots = []
    for k in range(N):
        r = math.sqrt((k + 0.5) / N)
        phi_raw = k * golden
        phi = math.atan2(math.sin(phi_raw), math.cos(phi_raw))
        slots.append((r, phi, r * math.cos(phi), r * math.sin(phi)))

    neuron_modes.sort(key=lambda item: item[0])
    placed = []
    for s in range(NUM_SHELLS):
        lo = (s * N) // NUM_SHELLS
        hi = ((s + 1) * N) // NUM_SHELLS
        shell_slots = sorted(slots[lo:hi], key=lambda item: item[1])
        shell_neurons = sorted(neuron_modes[lo:hi], key=lambda item: item[1])
        for slot, mode in zip(shell_slots, shell_neurons):
            placed.append((slot[2], slot[3], mode[2]))  # (x, y, neuron_idx)

    # Snapshot t* maximizing PC1-PC2 state norm
    sqrt_l1 = math.sqrt(lam1)
    sqrt_l2 = math.sqrt(lam2)
    t_star = 0
    best_norm = -1.0
    for t in range(T):
        norm = math.hypot(sqrt_l1 * v1[t], sqrt_l2 * v2[t])
        if norm > best_norm:
            best_norm = norm
            t_star = t
    snapshot = H_rec[t_star]

    # Continue the exact same network forward from t* for forward_steps
    forward = [snapshot]
    hf = list(snapshot)
    for _ in range(forward_steps - 1):
        hf = step_rnn(hf, rows, ALPHA)
        forward.append(hf)

    return placed, snapshot, forward, t_star


def pick_probed_neuron(placed, snapshot, forward):
    """Choose a bright purple neuron in the upper-right lobe with a rich forward trace."""
    best = None
    best_score = -1e9
    for x, y, n_idx in placed:
        h0 = snapshot[n_idx]
        if not (0.40 < x < 0.85 and -0.50 < y < -0.10 and h0 > 0.72):
            continue
        tr = [state[n_idx] for state in forward]
        crossings = sum(1 for a, b in zip(tr, tr[1:]) if (a < 0.0) != (b < 0.0))
        if crossings < 2:
            continue
        # Count distinct local extrema to favor rich irregular chaotic excursions
        extrema = sum(
            1
            for k in range(1, len(tr) - 1)
            if (tr[k] > tr[k - 1] and tr[k] > tr[k + 1])
            or (tr[k] < tr[k - 1] and tr[k] < tr[k + 1])
        )
        span = max(tr) - min(tr)
        # Prefer strong purple start, clear negative swing, multiple crossings, clean right edge position
        neg_depth = max(0.0, -min(tr))
        score = (
            span * 2.0
            + neg_depth * 1.4
            + min(crossings, 8) * 0.45
            + min(extrema, 10) * 0.15
            + h0 * 0.5
            - abs(x - 0.65) * 0.35
            - abs(y + 0.30) * 0.35
        )
        if score > best_score:
            best_score = score
            best = (x, y, n_idx, tr, crossings, span)
    return best


def main():
    forward_steps = FORWARD_STEPS
    placed, snapshot, forward, t_star = simulate_specimen_and_forward(forward_steps)
    choice = pick_probed_neuron(placed, snapshot, forward)

    # Check longer window only if 160 steps has no multi-crossing upper-right purple unit
    if choice is None:
        for extra in (220, 260):
            forward_steps = extra
            placed, snapshot, forward, t_star = simulate_specimen_and_forward(forward_steps)
            choice = pick_probed_neuron(placed, snapshot, forward)
            if choice is not None:
                break

    if choice is None:
        raise RuntimeError("No upper-right bright purple neuron with >=2 crossings found")

    x_norm, y_norm, n_idx, trace, crossings, span = choice
    probe_x = CX + x_norm * INNER_R
    probe_y = CY + y_norm * INNER_R
    probe_h = snapshot[n_idx]
    node_r = max(2.0, 0.60 * INNER_R / math.sqrt(N))

    # Right-side trace axes geometry (clears both title and +1 tick)
    AX_L, AX_R = 795.0, 1145.0
    AX_T, AX_B = 300.0, 530.0
    AX_MID = (AX_T + AX_B) * 0.5
    AX_H_HALF = (AX_B - AX_T) * 0.44

    trace_pts = []
    denom = max(1, len(trace) - 1)
    for k, val in enumerate(trace):
        tx = AX_L + (k / denom) * (AX_R - AX_L)
        ty = AX_MID - val * AX_H_HALF
        trace_pts.append(f"{tx:.1f},{ty:.1f}")
    trace_path = "M " + " L ".join(trace_pts)

    # Exact nonlinear green-black-purple gradient stops (gamma=2.5)
    grad_stops = []
    for k in range(21):
        v = (k / 20.0) * 2.0 - 1.0
        t_col = abs(v) ** GAMMA
        c = GREEN if v < 0.0 else PURPLE
        hx = "#%02x%02x%02x" % (round(c[0] * t_col), round(c[1] * t_col), round(c[2] * t_col))
        grad_stops.append(f'<stop offset="{k * 5}%" stop-color="{hx}"/>')

    # Colorbar geometry (aligned under the trace on the right)
    CB_X, CB_Y, CB_W, CB_H = AX_L, 628.0, AX_R - AX_L, 18.0

    # Clean leader from highlighted neuron horizontally past disk edge to x=AX_L, then down to t=0 dot
    trace_y0 = AX_MID - trace[0] * AX_H_HALF
    disk_edge_x = CX + math.sqrt(max(0.0, DISK_R * DISK_R - (probe_y - CY) ** 2))
    ring_r = node_r * 2.5

    # Keep the leader strictly above the +1 label if probe_y is lower than AX_T - 12
    leader_y = min(probe_y, AX_T - 14.0)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H_IMG}" width="{W}" height="{H_IMG}">',
        "<defs>",
        '  <linearGradient id="gp-scale" x1="0%" y1="0%" x2="100%" y2="0%">',
        *[f"    {s}" for s in grad_stops],
        "  </linearGradient>",
        "</defs>",
        f'<rect width="{W}" height="{H_IMG}" fill="#ffffff"/>',
        # Black circular disk
        f'<circle cx="{CX}" cy="{CY}" r="{DISK_R}" fill="#050507"/>',
        f'<circle cx="{CX}" cy="{CY}" r="{DISK_R}" fill="none" stroke="#18181d" stroke-width="2.2"/>',
    ]

    # Genuine simulated neurons (matching make_specimen.py layout & colormap)
    visible = 0
    for x, y, i in placed:
        val = snapshot[i]
        t_col = abs(val) ** GAMMA
        if t_col < 0.01:
            continue
        c = GREEN if val < 0.0 else PURPLE
        hx = "#%02x%02x%02x" % (round(c[0] * t_col), round(c[1] * t_col), round(c[2] * t_col))
        svg.append(
            f'<circle cx="{CX + x * INNER_R:.1f}" cy="{CY + y * INNER_R:.1f}" '
            f'r="{node_r:.2f}" fill="{hx}"/>'
        )
        visible += 1

    # White ring around probed neuron + crisp leader (white inside disk, dark outside)
    if leader_y == probe_y:
        outer_pts = f"{disk_edge_x:.1f},{probe_y:.1f} {AX_L:.1f},{probe_y:.1f} {AX_L:.1f},{trace_y0:.1f}"
    else:
        elbow_x = disk_edge_x + 28.0
        outer_pts = (
            f"{disk_edge_x:.1f},{probe_y:.1f} {elbow_x:.1f},{probe_y:.1f} "
            f"{elbow_x:.1f},{leader_y:.1f} {AX_L:.1f},{leader_y:.1f} {AX_L:.1f},{trace_y0:.1f}"
        )

    svg.extend([
        f'<circle cx="{probe_x:.1f}" cy="{probe_y:.1f}" r="{ring_r:.1f}" fill="none" stroke="#ffffff" stroke-width="2.6"/>',
        f'<line x1="{probe_x + ring_r:.1f}" y1="{probe_y:.1f}" x2="{disk_edge_x:.1f}" y2="{probe_y:.1f}" '
        f'stroke="rgba(255,255,255,0.85)" stroke-width="2.0" stroke-dasharray="5 5"/>',
        f'<polyline points="{outer_pts}" fill="none" stroke="#18181d" stroke-width="2.0" stroke-dasharray="5 5"/>',
        f'<circle cx="{AX_L:.1f}" cy="{trace_y0:.1f}" r="4.5" fill="#18181d"/>',
        # Minimal right-side trace axes (left/bottom spines + 0 reference)
        f'<line x1="{AX_L}" y1="{AX_MID:.1f}" x2="{AX_R}" y2="{AX_MID:.1f}" stroke="#d6d8df" stroke-width="1.5"/>',
        f'<line x1="{AX_L}" y1="{AX_T}" x2="{AX_L}" y2="{AX_B}" stroke="#18181d" stroke-width="2.2"/>',
        f'<line x1="{AX_L}" y1="{AX_B}" x2="{AX_R}" y2="{AX_B}" stroke="#18181d" stroke-width="2.2"/>',
        # Ticks on Y axis (-1, 0, +1)
        f'<line x1="{AX_L - 7}" y1="{AX_MID - AX_H_HALF:.1f}" x2="{AX_L}" y2="{AX_MID - AX_H_HALF:.1f}" stroke="#18181d" stroke-width="2"/>',
        f'<line x1="{AX_L - 7}" y1="{AX_MID:.1f}" x2="{AX_L}" y2="{AX_MID:.1f}" stroke="#18181d" stroke-width="2"/>',
        f'<line x1="{AX_L - 7}" y1="{AX_MID + AX_H_HALF:.1f}" x2="{AX_L}" y2="{AX_MID + AX_H_HALF:.1f}" stroke="#18181d" stroke-width="2"/>',
        # Exact forward simulated trace curve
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

    repo_root = os.path.normpath(os.path.join(SCRIPT_DIR, "..", ".."))
    svg_path = os.path.join(SCRIPT_DIR, "rnn_observatory_fig.svg")
    png_path = os.path.join(repo_root, "rnn_observatory_fig.png")

    with open(svg_path, "w") as f:
        f.write("\n".join(svg) + "\n")

    subprocess.run(["rsvg-convert", "-w", str(W), "-h", str(H_IMG), svg_path, "-o", png_path], check=True)
    os.remove(svg_path)
    print(
        f"wrote {png_path} ({visible}/{N} visible, t*={t_star}, neuron=#{n_idx}, "
        f"pos=({x_norm:.3f}, {y_norm:.3f}), h0={probe_h:.3f}, "
        f"forward_steps={len(trace)}, crossings={crossings}, span={span:.3f}, "
        f"min={min(trace):.3f}, max={max(trace):.3f})"
    )


if __name__ == "__main__":
    main()
