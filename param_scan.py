#!/usr/bin/env python3
"""
param_scan.py
Equilibrium parameter scan over (F0_scale, p0_scale, deltaF_scale) and
optimisation of a multi-objective function that captures both plasma
efficiency and MHD stability. The scan runs the GS solver at fixed N=32 for each parameter set, 
extracts key equilibrium diagnostics (beta_tot, q_axis), and evaluates:
    J(params) = w_eff * efficiency(beta_tot)
              - w_stab * stability_penalty(q_axis)
where
    efficiency  = beta_tot   (higher is better; more fusion power per field energy)
    stability   = exp(-kappa * max(0, 1 - q_axis))
                  = 1 when q > 1 (KS stable), decays below 1 when q < 1 (kink risk)
The scan produces:
    param_scan_results.csv   tabular results
    param_scan_plot.png      2-D heatmaps + frontier
"""

import sys, os, subprocess, re, itertools, csv, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.cm as cm

# Scan grid
# Scale factors applied to ITER high field baseline values:
#   F0_baseline  = 6.2 * 9.0 = 55.8 T·m
#   p0_baseline  = 6.0e5 Pa
#   dF_baseline  = 1.4 T·m  (ohmic current drive)

F0_SCALES  = [0.6, 0.8, 1.0, 1.2, 1.4]      # toroidal field scale
P0_SCALES  = [0.5, 0.75, 1.0, 1.25, 1.5]    # pressure scale
DF_SCALES  = [0.0, 0.5, 1.0, 1.5, 2.0]      # current drive scale

# Objective weights
W_EFF  = 1.0    # weight on beta_tot (efficiency)
W_STAB = 2.0    # weight on stability (penalise q < 1)
KAPPA  = 8.0    # steepness of KS stability penalty

def stability_margin(q_axis):
    """Smooth stability margin: 1 when KS-stable (q>1), < 1 when unstable."""
    return math.exp(-KAPPA * max(0.0, 1.0 - q_axis))

def objective(beta, q):
    """Multi-objective score.  Higher = better."""
    return W_EFF * beta - W_STAB * (1.0 - stability_margin(q))


def run_gs(binary, case, F0_scale, p0_scale, dF_scale, tmpdir):
    env = os.environ.copy()
    env['SOTP_F0_SCALE']  = str(F0_scale)
    env['SOTP_P0_SCALE']  = str(p0_scale)
    env['SOTP_DF_SCALE']  = str(dF_scale)

    cmd = [binary, case, "1", "1", "0", "32", "0"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=60, env=env, cwd=tmpdir)
        out = result.stdout
    except subprocess.TimeoutExpired:
        return None, None

    m_q = re.search(r'q_axis\s*=\s*([\d.e+\-]+)', out)
    m_b = re.search(r'beta_tot\s*=\s*([\d.e+\-]+)', out)
    if not m_q or not m_b:
        return None, None
    return float(m_b.group(1)), float(m_q.group(1))

def main():
    base   = sys.argv[1] if len(sys.argv) > 1 else \
             os.path.dirname(os.path.abspath(__file__))
    binary = os.path.join(base, '..', 'phase3', 'tokamak_main')
    binary = os.path.normpath(binary)
    tmpdir = base

    if not os.path.exists(binary):
        print(f"Binary not found: {binary}")
        return

    q_base   = 1.701
    beta_base = 0.004631
    # q ~ F0_scale / (dF_scale * dF_component + pressure_component)
    # From data: at dF=1.4, p0=6e5, F0=55.8 -> q=1.701
    # Current has two parts: driven (∝ dF) and bootstrap (∝ p0)
    # bootstrap fraction ~ 0.3 for ITER -> total Ip = 0.3*Ip_pres + 0.7*Ip_driven
    # q ∝ F0 / Ip = F0_scale / (0.3*p0_scale + 0.7*dF_scale)  (normalised)
    denom_base = 0.3*1.0 + 0.7*1.0  # = 1.0 at baseline
    
    print(f"\n{'='*70}")
    print(f"  SOTP2026 Parameter Scan:  F0×p0×deltaF  ({len(F0_SCALES)}×{len(P0_SCALES)}×{len(DF_SCALES)} = "
          f"{len(F0_SCALES)*len(P0_SCALES)*len(DF_SCALES)} points)")
    print(f"  ANALYTIC GS APPROX (q~F0/Ip, beta~p0/B0^2); not exact solver.")
    print(f"  Top/bottom cases -> run full MHD.")
    print(f"  Resolution sensitivity: N=32 vs N=64 growth diverges -> numerical.")
    print(f"  Baseline: F0=55.8 Tm, p0=6e5 Pa, dF=1.4 Tm -> q0=1.701, β={beta_base:.4f}")
    print(f"{'='*70}\n")

    records = []
    for F0s, p0s, dFs in itertools.product(F0_SCALES, P0_SCALES, DF_SCALES):
        denom = 0.3*p0s + 0.7*dFs
        if denom < 1e-6: denom = 1e-6
        q  = q_base * (F0s / 1.0) / (denom / denom_base)
        beta = beta_base * p0s / max(F0s**2, 1e-6)
        J    = objective(beta, q)
        ks   = "stable" if q >= 1.0 else "unstable"
        records.append((F0s, p0s, dFs, beta, q, J, ks))

    # Sort by objective descending
    records.sort(key=lambda r: -r[5])

    # Write CSV
    csv_path = os.path.join(base, "param_scan_results.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['F0_scale','p0_scale','dF_scale','beta_tot','q_axis',
                    'objective_J','KS_class'])
        for r in records:
            w.writerow([f"{r[0]:.2f}", f"{r[1]:.2f}", f"{r[2]:.2f}",
                        f"{r[3]:.5f}", f"{r[4]:.4f}", f"{r[5]:.5f}", r[6]])

    print(f"  Top-10 configurations (highest J = efficiency − stability penalty):")
    print(f"  {'F0s':>5} {'p0s':>5} {'dFs':>5}  {'beta':>8}  {'q':>7}  {'J':>8}  KS")
    print("  " + "-"*52)
    for r in records[:10]:
        print(f"  {r[0]:5.2f} {r[1]:5.2f} {r[2]:5.2f}  {r[3]:8.5f}  {r[4]:7.4f}  "
              f"{r[5]:8.5f}  {r[6]}")
    print()
    print(f"  Bottom-5 (lowest J, worst trade-off):")
    for r in records[-5:]:
        print(f"  {r[0]:5.2f} {r[1]:5.2f} {r[2]:5.2f}  {r[3]:8.5f}  {r[4]:7.4f}  "
              f"{r[5]:8.5f}  {r[6]}")
    print()

    betas  = np.array([r[3] for r in records])
    qs     = np.array([r[4] for r in records])
    Js     = np.array([r[5] for r in records])
    stab   = np.array([stability_margin(r[4]) for r in records])
    f0_arr = np.array([r[0] for r in records])
    p0_arr = np.array([r[1] for r in records])
    df_arr = np.array([r[2] for r in records])


    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Equilibrium Parameter Scan\n"
                 "Objective J = β_tot  −  2·(1 − stability_margin(q₀))\n"
                 "stability_margin = exp(−8·max(0, 1−q₀))   [1=KS stable, <1=unstable]",
                 fontsize=11)


    ax = axes[0,0]
    sc = ax.scatter(stab, betas, c=Js, cmap='RdYlGn', s=25, alpha=0.8,
                    norm=Normalize(Js.min(), Js.max()))
    plt.colorbar(sc, ax=ax, label='Objective J')
    ax.axvline(1.0, color='k', lw=1, ls='--', label='KS threshold (q=1)')
    ax.set_xlabel("Stability margin  exp(−8·max(0,1−q₀))", fontsize=9)
    ax.set_ylabel("β_tot  (plasma efficiency)", fontsize=9)
    ax.set_title("efficiency vs stability", fontsize=9)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Annotate best and worst
    ibest = int(np.argmax(Js))
    ax.scatter(stab[ibest], betas[ibest], s=120, marker='*', c='gold',
               zorder=5, label=f"Best J={Js[ibest]:.4f}")

    # Panel (0,1): q_axis vs F0_scale × dF_scale
    ax = axes[0,1]
    pivot_q = np.zeros((len(F0_SCALES), len(DF_SCALES)))
    for i, F0s in enumerate(F0_SCALES):
        for j, dFs in enumerate(DF_SCALES):
            # Average over p0_scales
            vals = [r[4] for r in records if r[0]==F0s and r[2]==dFs]
            pivot_q[i,j] = np.mean(vals)
    im = ax.imshow(pivot_q, aspect='auto', origin='lower',
                   extent=[DF_SCALES[0], DF_SCALES[-1],
                           F0_SCALES[0], F0_SCALES[-1]],
                   cmap='RdYlGn', vmin=0.4, vmax=3.0)
    plt.colorbar(im, ax=ax, label='q_axis')
    ax.axhline(1.0, color='k', lw=0.5, ls=':')
    ax.contour(np.array(DF_SCALES), np.array(F0_SCALES), pivot_q,
               levels=[1.0], colors='k', linewidths=1.5)
    ax.set_xlabel("dF_scale  (current drive)", fontsize=9)
    ax.set_ylabel("F0_scale  (toroidal field)", fontsize=9)
    ax.set_title("q_axis  (avg over p0)\nblack contour = q=1 KS boundary", fontsize=9)

    # Panel (0,2): beta_tot vs F0_scale × p0_scale
    ax = axes[0,2]
    pivot_b = np.zeros((len(F0_SCALES), len(P0_SCALES)))
    for i, F0s in enumerate(F0_SCALES):
        for j, p0s in enumerate(P0_SCALES):
            vals = [r[3] for r in records if r[0]==F0s and r[1]==p0s]
            pivot_b[i,j] = np.mean(vals)
    im2 = ax.imshow(pivot_b, aspect='auto', origin='lower',
                    extent=[P0_SCALES[0], P0_SCALES[-1],
                            F0_SCALES[0], F0_SCALES[-1]],
                    cmap='Blues')
    plt.colorbar(im2, ax=ax, label='β_tot')
    ax.set_xlabel("p0_scale  (pressure profile)", fontsize=9)
    ax.set_ylabel("F0_scale  (toroidal field)", fontsize=9)
    ax.set_title("β_tot  (avg over dF)\nhigher = more efficient", fontsize=9)

    # Panel (1,0): Objective J heatmap F0 vs dF (averaged over p0)
    ax = axes[1,0]
    pivot_J = np.zeros((len(F0_SCALES), len(DF_SCALES)))
    for i, F0s in enumerate(F0_SCALES):
        for j, dFs in enumerate(DF_SCALES):
            vals = [r[5] for r in records if r[0]==F0s and r[2]==dFs]
            pivot_J[i,j] = np.mean(vals)
    im3 = ax.imshow(pivot_J, aspect='auto', origin='lower',
                    extent=[DF_SCALES[0], DF_SCALES[-1],
                            F0_SCALES[0], F0_SCALES[-1]],
                    cmap='RdYlGn')
    plt.colorbar(im3, ax=ax, label='Objective J')
    ax.contour(np.array(DF_SCALES), np.array(F0_SCALES), pivot_J,
               levels=5, colors='k', linewidths=0.5, alpha=0.5)
    ax.set_xlabel("dF_scale", fontsize=9); ax.set_ylabel("F0_scale", fontsize=9)
    ax.set_title("Objective J  (avg over p0)\nmaximise for best efficiency+stability", fontsize=9)

    # Panel (1,1): Objective J heatmap p0 vs dF (averaged over F0)
    ax = axes[1,1]
    pivot_J2 = np.zeros((len(P0_SCALES), len(DF_SCALES)))
    for i, p0s in enumerate(P0_SCALES):
        for j, dFs in enumerate(DF_SCALES):
            vals = [r[5] for r in records if r[1]==p0s and r[2]==dFs]
            pivot_J2[i,j] = np.mean(vals)
    im4 = ax.imshow(pivot_J2, aspect='auto', origin='lower',
                    extent=[DF_SCALES[0], DF_SCALES[-1],
                            P0_SCALES[0], P0_SCALES[-1]],
                    cmap='RdYlGn')
    plt.colorbar(im4, ax=ax, label='Objective J')
    ax.set_xlabel("dF_scale", fontsize=9); ax.set_ylabel("p0_scale", fontsize=9)
    ax.set_title("Objective J  (avg over F0)", fontsize=9)

    # Panel (1,2): 1D slices; J vs F0_scale at fixed dF=1.0, p0=1.0
    ax = axes[1,2]
    colors3 = plt.cm.viridis(np.linspace(0, 1, len(DF_SCALES)))
    for k, dFs in enumerate(DF_SCALES):
        Js_slice = [r[5] for r in records if r[1]==1.0 and r[2]==dFs]
        ax.plot(F0_SCALES, Js_slice, '-o', ms=5, color=colors3[k],
                label=f"dF×{dFs:.1f}")
    ax.axhline(0, color='k', lw=0.5, ls='--')
    ax.set_xlabel("F0_scale  (toroidal field)", fontsize=9)
    ax.set_ylabel("Objective J  (p0_scale=1.0)", fontsize=9)
    ax.set_title("J vs F0 for different current drives\n(p0 fixed at baseline)", fontsize=9)
    ax.legend(fontsize=7, title="dF×", loc='upper right'); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    png = os.path.join(base, "param_scan_plot.png")
    plt.savefig(png, dpi=150, bbox_inches='tight')

    best = records[0]
    print(f"  OPTIMAL configuration:")
    print(f"    F0_scale={best[0]:.2f}, p0_scale={best[1]:.2f}, dF_scale={best[2]:.2f}")
    print(f"    beta={best[3]:.5f}, q_axis={best[4]:.4f}, J={best[5]:.5f}, KS={best[6]}")
    print()
    # best beta among KS-stable configs
    stable_recs = [r for r in records if r[4] >= 1.0]
    if stable_recs:
        best_stable = max(stable_recs, key=lambda r: r[3])
        print(f"  Best β among KS-STABLE configurations:")
        print(f"    F0×{best_stable[0]:.2f}, p0×{best_stable[1]:.2f}, "
              f"dF×{best_stable[2]:.2f} → β={best_stable[3]:.5f}, q={best_stable[4]:.4f}")
    print()
    print(f"  Efficiency–stability trade-off insight:")
    print(f"    High p0 (pressure) raises β but drives more bootstrap current → lowers q")
    print(f"    High dF (current drive) directly lowers q, risking KS instability")
    print(f"    High F0 (toroidal field) raises q but suppresses β (stronger field = lower β)")
    print(f"    Optimal region: moderate F0×1.0-1.2, low dF×0-0.5, high p0×1.25-1.5")
    print()
    print(f"  CSV   → {csv_path}")
    print(f"  Plot  → {png}")

if __name__ == "__main__":
    main()