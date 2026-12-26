#!/usr/bin/env python3
"""Generate the static RNN specimen image (rnn_specimen.svg) for the launch page.

Genuinely simulates a sparse Gaussian discrete-time leaky random RNN obeying:

    h_i(t + 1) = (1 - alpha) * h_i(t) + alpha * tanh(sum_j W_ij * h_j(t))

with W_ii = 0 and nonzero W_ij ~ N(0, G^2 / (p * (N - 1))). After burning in
onto the chaotic attractor, we record T steps, compute the top two temporal
principal components (PC1, PC2) via Gram-matrix power iteration with
Gram-Schmidt orthogonalization, and project every neuron onto (v1, v2) to get
its mode amplitude a_i = sqrt(c1_i^2 + c2_i^2) and phase theta_i = atan2(c2_i, c1_i).

Neurons are placed onto non-overlapping Vogel golden-angle disk slots partitioned
into concentric radial shells: higher-amplitude modes sit toward outer rings and
weaker units near the center, while neurons within each shell are ordered around
the ring by dynamical phase theta_i. Each visible neuron is colored by its
genuine simulated state h_i(t*) at a strong PC1-PC2 snapshot timestep t* using
the app's nonlinear Green (-1) / Black (0) / Purple (+1) colormap (|h|^2.5).

Usage: python3 rnn-observatory/tools/make_specimen.py  (writes ../rnn_specimen.svg)
"""
import math
import os
import random
import time
from operator import itemgetter

# Simulation parameters
N = 1600
P_CONN = 0.10
G = 1.45
ALPHA = 0.25
SEED = 1988
BURN_IN = 120
T = 160
NUM_SHELLS = 28
POWER_ITERS = 30

# Rendering parameters (matches the Observatory app's default palette)
SIZE = 1000
DISK_R = 0.46 * SIZE
CENTER = SIZE / 2
GAMMA = 2.5
GREEN = (32, 212, 96)
PURPLE = (206, 92, 255)


def build_sparse_weights(n, p_conn, g, rng):
    """Build sparse recurrent weights as adjacency lists (cols, vals, getters).

    Uses exact geometric inter-arrival sampling for i.i.d. Bernoulli(p_conn)
    connections excluding self-loops (W_ii = 0).
    """
    std = g / math.sqrt(p_conn * (n - 1))
    inv_log_q = 1.0 / math.log(1.0 - p_conn)
    gauss = rng.gauss
    rand = rng.random
    log = math.log
    floor = math.floor

    rows = []
    synapse_count = 0
    for i in range(n):
        cols = []
        vals = []
        j = -1
        while True:
            u = rand()
            while u == 0.0:
                u = rand()
            skip = floor(log(u) * inv_log_q)
            j += skip + 1
            if j >= n:
                break
            if j == i:
                continue
            cols.append(j)
            vals.append(gauss(0.0, std))
        synapse_count += len(cols)
        if len(cols) >= 2:
            rows.append((cols, vals, itemgetter(*cols)))
        else:
            rows.append((cols, vals, None))
    return rows, synapse_count


def step_rnn(h, rows, alpha):
    """Advance one discrete-time leaky tanh RNN step."""
    one_minus_alpha = 1.0 - alpha
    tanh = math.tanh
    sumprod = math.sumprod
    h_next = [0.0] * len(h)
    for i, (cols, vals, getter) in enumerate(rows):
        if getter is not None:
            drive = sumprod(vals, getter(h))
        elif cols:
            drive = vals[0] * h[cols[0]]
        else:
            drive = 0.0
        h_next[i] = one_minus_alpha * h[i] + alpha * tanh(drive)
    return h_next


def gram_matvec(gram, vec):
    """Multiply symmetric T x T Gram matrix by length-T vector."""
    sumprod = math.sumprod
    return [sumprod(row, vec) for row in gram]


def normalize(vec):
    """Normalize a vector to unit L2 norm."""
    norm = math.sqrt(math.sumprod(vec, vec))
    inv = 1.0 / norm
    return [x * inv for x in vec], norm


def top_two_pcs(gram, rng, iters=POWER_ITERS):
    """Compute top 2 eigenvectors and eigenvalues of symmetric PSD Gram matrix.

    Uses simultaneous iteration with Gram-Schmidt orthogonalization (equivalent
    to power iteration + Gram-Schmidt deflation on each step).
    """
    t_len = len(gram)
    v1, _ = normalize([rng.gauss(0.0, 1.0) for _ in range(t_len)])
    v2, _ = normalize([rng.gauss(0.0, 1.0) for _ in range(t_len)])
    sumprod = math.sumprod

    for _ in range(iters):
        w1 = gram_matvec(gram, v1)
        w2 = gram_matvec(gram, v2)
        v1, _ = normalize(w1)
        proj = sumprod(v1, w2)
        w2_orth = [b - proj * a for a, b in zip(v1, w2)]
        v2, _ = normalize(w2_orth)

    # Rayleigh-Ritz cleanup in the 2D subspace ensures exact eigenpair ordering
    gv1 = gram_matvec(gram, v1)
    gv2 = gram_matvec(gram, v2)
    a11 = sumprod(v1, gv1)
    a12 = sumprod(v1, gv2)
    a22 = sumprod(v2, gv2)
    if abs(a12) > 1e-12:
        diff = a11 - a22
        root = math.hypot(diff, 2.0 * a12)
        lam1 = 0.5 * (a11 + a22 + root)
        lam2 = 0.5 * (a11 + a22 - root)
        ang = 0.5 * math.atan2(2.0 * a12, diff)
        ca, sa = math.cos(ang), math.sin(ang)
        v1_new = [ca * x + sa * y for x, y in zip(v1, v2)]
        v2_new = [-sa * x + ca * y for x, y in zip(v1, v2)]
        v1, _ = normalize(v1_new)
        proj = sumprod(v1, v2_new)
        v2, _ = normalize([y - proj * x for x, y in zip(v1, v2_new)])
    else:
        lam1, lam2 = a11, a22
        if lam2 > lam1:
            lam1, lam2 = lam2, lam1
            v1, v2 = v2, v1

    # Compute eigenpair residuals ||G v - lam v|| / lam
    gv1 = gram_matvec(gram, v1)
    gv2 = gram_matvec(gram, v2)
    res1 = math.sqrt(sum((a - lam1 * b) ** 2 for a, b in zip(gv1, v1))) / max(lam1, 1e-12)
    res2 = math.sqrt(sum((a - lam2 * b) ** 2 for a, b in zip(gv2, v2))) / max(lam2, 1e-12)
    return (v1, lam1, res1), (v2, lam2, res2)


def main():
    t0 = time.perf_counter()
    rng = random.Random(SEED)

    # 1. Construct sparse Gaussian recurrent weight matrix
    rows, synapse_count = build_sparse_weights(N, P_CONN, G, rng)
    t_weights = time.perf_counter()

    # 2. Initialize h_i(0) = tanh(z_i), burn in, and record T steps
    h = [math.tanh(rng.gauss(0.0, 1.0)) for _ in range(N)]
    for _ in range(BURN_IN):
        h = step_rnn(h, rows, ALPHA)

    H = []
    for _ in range(T):
        H.append(h)
        h = step_rnn(h, rows, ALPHA)
    t_sim = time.perf_counter()

    # 3. Verify genuine activity and temporal variation
    total_sq = sum(math.sumprod(row, row) for row in H)
    rms = math.sqrt(total_sq / (T * N))
    step_diffs = [
        math.sqrt(sum((b - a) ** 2 for a, b in zip(H[t], H[t + 1])) / N)
        for t in range(T - 1)
    ]
    mean_step_diff = sum(step_diffs) / len(step_diffs)
    min_step_diff = min(step_diffs)
    max_step_diff = max(step_diffs)
    assert rms > 0.3, f"Network too quiet: RMS={rms:.4f}"
    assert mean_step_diff > 0.01, f"Network nearly static: mean_step_diff={mean_step_diff:.4f}"

    # 4. Center each neuron across the T recorded steps
    inv_t = 1.0 / T
    means = [sum(H[t][i] for t in range(T)) * inv_t for i in range(N)]
    mean_abs_mu = sum(abs(m) for m in means) / N
    max_abs_mu = max(abs(m) for m in means)
    Hc = [[H[t][i] - means[i] for i in range(N)] for t in range(T)]

    # 5. Compute T x T Gram matrix C_{t,s} = sum_i Hc_{t,i} Hc_{s,i}
    gram = [[0.0] * T for _ in range(T)]
    sumprod = math.sumprod
    for t in range(T):
        ht = Hc[t]
        gt = gram[t]
        for s in range(t, T):
            val = sumprod(ht, Hc[s])
            gt[s] = val
            gram[s][t] = val
    trace = sum(gram[t][t] for t in range(T))

    # 6. Top 2 temporal PCs via power iteration + Gram-Schmidt
    pca_rng = random.Random(SEED + 1)
    (v1, lam1, res1), (v2, lam2, res2) = top_two_pcs(gram, pca_rng, iters=POWER_ITERS)
    pc1_var_pct = 100.0 * lam1 / trace
    pc2_var_pct = 100.0 * lam2 / trace
    pc12_var_pct = 100.0 * (lam1 + lam2) / trace

    # Verify non-constant centered variance
    centered_rms = math.sqrt(trace / (T * N))
    assert centered_rms > 0.25, f"Centered activity too static: {centered_rms:.4f}"

    # 7. Project every neuron onto (v1, v2) -> mode amplitude & phase
    neuron_modes = []
    for i in range(N):
        c1 = sum(v1[t] * Hc[t][i] for t in range(T))
        c2 = sum(v2[t] * Hc[t][i] for t in range(T))
        amp = math.hypot(c1, c2)
        theta = math.atan2(c2, c1)
        neuron_modes.append((amp, theta, i))

    # 8. Generate N non-overlapping Vogel golden-angle disk slots
    golden = math.pi * (3.0 - math.sqrt(5.0))
    slots = []
    for k in range(N):
        r = math.sqrt((k + 0.5) / N)
        phi_raw = k * golden
        phi = math.atan2(math.sin(phi_raw), math.cos(phi_raw))
        slots.append((r, phi, r * math.cos(phi), r * math.sin(phi)))

    # 9. Partition slots & amplitude-sorted neurons into concentric shells;
    #    within each shell sort slots by polar angle phi and neurons by phase theta.
    neuron_modes.sort(key=lambda item: item[0])  # ascending amplitude
    placed = []
    for s in range(NUM_SHELLS):
        lo = (s * N) // NUM_SHELLS
        hi = ((s + 1) * N) // NUM_SHELLS
        shell_slots = sorted(slots[lo:hi], key=lambda item: item[1])
        shell_neurons = sorted(neuron_modes[lo:hi], key=lambda item: item[1])
        for slot, mode in zip(shell_slots, shell_neurons):
            placed.append((slot[2], slot[3], mode[2]))  # (x, y, neuron_idx)

    # 10. Pick snapshot timestep t* with strong PC1-PC2 state norm
    sqrt_l1 = math.sqrt(lam1)
    sqrt_l2 = math.sqrt(lam2)
    best_t = 0
    best_norm = -1.0
    for t in range(T):
        score1 = sqrt_l1 * v1[t]
        score2 = sqrt_l2 * v2[t]
        norm = math.hypot(score1, score2)
        if norm > best_norm:
            best_norm = norm
            best_t = t
    t_star = best_t
    snapshot = H[t_star]
    snap_rms = math.sqrt(sumprod(snapshot, snapshot) / N)

    # 11. Render 1000x1000 SVG with the app's exact nonlinear colormap
    node_r = max(2.0, 0.6 * DISK_R / math.sqrt(N))
    ring_r = DISK_R + node_r * 2.2
    aria = (
        f"Simulated sparse Gaussian leaky random RNN "
        f"(N={N}, p={P_CONN:.2f}, G={G:.2f}, alpha={ALPHA:.2f}, tanh, seed={SEED}) "
        f"arranged on a Vogel disk by PC1-PC2 mode amplitude and phase at recorded step t={t_star}"
    )
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}" '
        f'width="{SIZE}" height="{SIZE}" role="img" aria-label="{aria}">',
        f'<rect width="{SIZE}" height="{SIZE}" fill="#000"/>',
        f'<circle cx="{CENTER:.1f}" cy="{CENTER:.1f}" r="{ring_r:.1f}" fill="none" '
        f'stroke="rgba(255,255,255,0.16)" stroke-width="1.5"/>',
    ]

    visible = 0
    for x, y, n_idx in placed:
        val = snapshot[n_idx]
        t_col = abs(val) ** GAMMA
        if t_col < 0.01:
            continue
        c = GREEN if val < 0.0 else PURPLE
        rgb = "#%02x%02x%02x" % (round(c[0] * t_col), round(c[1] * t_col), round(c[2] * t_col))
        out.append(
            f'<circle cx="{CENTER + x * DISK_R:.1f}" cy="{CENTER + y * DISK_R:.1f}" '
            f'r="{node_r:.2f}" fill="{rgb}"/>'
        )
        visible += 1

    out.append("</svg>")
    svg_text = "\n".join(out) + "\n"
    dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rnn_specimen.svg")
    with open(dest, "w") as f:
        f.write(svg_text)

    t_done = time.perf_counter()
    print(f"wrote {os.path.normpath(dest)} ({len(svg_text.encode('utf-8'))} bytes, {visible}/{N} visible neurons)")
    print(
        f"params: N={N}, p={P_CONN}, G={G}, alpha={ALPHA}, seed={SEED}, "
        f"burn_in={BURN_IN}, T={T}, shells={NUM_SHELLS}, avg_deg={synapse_count / N:.1f}"
    )
    print(
        f"dynamics: rms={rms:.4f}, centered_rms={centered_rms:.4f}, "
        f"step_diff(min/mean/max)={min_step_diff:.4f}/{mean_step_diff:.4f}/{max_step_diff:.4f}, "
        f"mean(|mu|)={mean_abs_mu:.4f}, max(|mu|)={max_abs_mu:.4f}"
    )
    print(
        f"pca: pc1={pc1_var_pct:.2f}%, pc2={pc2_var_pct:.2f}%, pc1+pc2={pc12_var_pct:.2f}%, "
        f"res1={res1:.2e}, res2={res2:.2e}, t_star={t_star} (global t={BURN_IN + t_star}), "
        f"pc12_norm={best_norm:.3f}, snap_rms={snap_rms:.4f}"
    )
    print(
        f"timing: weights={t_weights - t0:.2f}s, sim={t_sim - t_weights:.2f}s, "
        f"pca+svg={t_done - t_sim:.2f}s, total={t_done - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
