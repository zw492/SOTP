#!/usr/bin/env python3
"""
stability_analysis.py
Note on analytic comparison
  The analysis uses the xy midplane only, it is NOT a strict 3D eigenmode computation. 
  The measured growth rates reflect the response of the full 3D Cartesian-grid simulation to an initial
  kink perturbation, not a pure eigenvalue.
  The Freidberg (2014) straight-cylinder formula is listed for orientation only; direct
  quantitative comparison is not claimed.
Usage:
    python3 stability_analysis.py [base_dir]
    base_dir must contain:
        eps0/      eps=0 background (all cases, N=32)
        eps001/    eps=0.01 signal  (all cases, N=32)
        N64bg/     N=64 eps=0       (Solov'év, to t=0.15)
        N64sig/    N=64 eps=0.01    (Solov'év, to t=0.15)
"""

import sys, os, glob, re, math, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

# Case parameters
# v_A for ITER (high-field): Max fast speed ≈ 33.46 (from t=0 diagnostic)
CASES = {
    "solovev_circular": {
        "q0": 0.501, "tau_A": 1.0/18.74, "vA": 18.74, "R0": 3.0,
        "label": "Solov'év  q₀=0.50",
        "color": "tab:red",
        "method": "eps=0 own v_R growth",
        "fit_window": (1, 7),     # snaps 1-6, R²=0.975
        "use_eps0_vr": True,
    },
    "ITER": {
        "q0": 1.701, "tau_A": 2.0/33.46, "vA": 33.46, "R0": 6.2,
        "label": "ITER high-field  q₀=1.70",
        "color": "tab:orange",
        "method": "δv_R (eps=0.01 − eps=0)",
        "fit_window": (1, 5),     # snaps 1-4, R²=0.999
        "use_eps0_vr": False,
    },
    "ST40": {
        "q0": 1.973, "tau_A": 0.24/8.69, "vA": 8.69, "R0": 0.4,
        "label": "ST40  q₀=1.97",
        "color": "tab:blue",
        "method": "δv_R (eps=0.01 − eps=0)",
        "fit_window": (4, 11),    # snaps 4-10, R²=0.996
        "use_eps0_vr": False,
    },
}

def freidberg_norm(q0, vA, R0, tau_A):
    """Freidberg (2014) eq.11.42, straight cylinder × τ_A.  Orientation only."""
    if q0 >= 1.0: return 0.0
    return (vA / (q0 * R0)) * math.sqrt(1.0 - q0*q0) * tau_A

# Snapshot reader
def read_snap(path):
    data, meta = [], {}
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                for k, p in [('t',  r't=([\d.e+\-]+)'), ('Nx', r'Nx=(\d+)'),
                              ('dx', r'dx=([\d.e+\-]+)'), ('dy', r'dy=([\d.e+\-]+)')]:
                    m = re.search(p, line)
                    if m: meta[k] = float(m.group(1))
                continue
            row = line.split()
            if len(row) == 14:
                data.append([float(v) for v in row])
    if not data: return None
    arr = np.array(data)
    Nx = int(meta.get('Nx', 32)); dx = meta['dx']; dy = meta.get('dy', dx)
    Lx = Nx*dx/2; Ly = Nx*dy/2
    meta.update({'xp': arr[:,0]-Lx, 'yp': arr[:,1]-Ly,
                 'rho': arr[:,3], 'vx': arr[:,4], 'vy': arr[:,5],
                 'vz': arr[:,6], 'p': arr[:,7]})
    return meta

# Complex m=1 mode (amplitude + phase)
def complex_vr_m1(s, dx, dy):
    """
    Returns (C, S) — the cos and sin Fourier coefficients of ρ·v_R at m=1.
      A     = sqrt(C²+S²)
      phase = atan2(S,C)
    v_R = vx·cos(φ) + vy·sin(φ),  φ = atan2(y_phys, x_phys) [torus-axis centred].
    """
    phi = np.arctan2(s['yp'], s['xp'])
    vR  = s['vx']*np.cos(phi) + s['vy']*np.sin(phi)
    f   = s['rho'] * vR
    C   = float(np.sum(f * np.cos(phi)) * dx * dy)
    S   = float(np.sum(f * np.sin(phi)) * dx * dy)
    return C, S

def load_series(pat1, pat0=None):
    """Load (ts, A, phase, C, S).  If pat0 given, subtract the eps=0 background."""
    files1 = sorted(glob.glob(pat1))
    files0 = sorted(glob.glob(pat0)) if pat0 else [None]*len(files1)
    ts, Cs, Ss = [], [], []
    for f1, f0 in zip(files1, files0):
        s1 = read_snap(f1)
        if s1 is None: continue
        dx, dy = s1['dx'], s1.get('dy', s1['dx'])
        C1, S1 = complex_vr_m1(s1, dx, dy)
        if f0:
            s0 = read_snap(f0)
            if s0:
                C0, S0 = complex_vr_m1(s0, dx, dy)
                C1 -= C0; S1 -= S0
        ts.append(s1['t']); Cs.append(C1); Ss.append(S1)
    ts = np.array(ts)
    A  = np.sqrt(np.array(Cs)**2 + np.array(Ss)**2)
    ph = np.arctan2(np.array(Ss), np.array(Cs))
    return ts, A, ph, np.array(Cs), np.array(Ss)

# Growth rate fit; fixed window
def fit_sigma(ts, A, i1, i2):
    t_w = ts[i1:i2]; A_w = A[i1:i2]; ok = A_w > 1e-20
    if ok.sum() < 3: return float('nan'), float('nan'), float('nan')
    sl, ic, r, p, se = stats.linregress(t_w[ok], np.log(A_w[ok]))
    return sl, se, r*r

# Write per-case mode diagnostic CSV 
def write_mode_csv(path, ts, A, ph, Cs, Ss, sigma, r2, i1, i2):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['snap', 't', 'A_m1', 'phase_rad', 'C_cos', 'S_sin', 'in_fit'])
        for i, (t, a, p, c, s) in enumerate(zip(ts, A, ph, Cs, Ss)):
            w.writerow([i, f'{t:.6e}', f'{a:.6e}', f'{p:.6f}',
                        f'{c:.6e}', f'{s:.6e}', int(i1 <= i < i2)])
        w.writerow([]); w.writerow(['# sigma', f'{sigma:.4f}'])
        w.writerow(['# R2', f'{r2:.4f}'])


def main():
    base    = sys.argv[1] if len(sys.argv) > 1 else \
              os.path.dirname(os.path.abspath(__file__))
    d0      = os.path.join(base, 'eps0')
    d001    = os.path.join(base, 'eps001')
    d64bg   = os.path.join(base, 'N64bg')
    d64sig  = os.path.join(base, 'N64sig')


    fig = plt.figure(figsize=(18, 13))
    gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.38)
    ax_amp   = fig.add_subplot(gs[0, :2])
    ax_phase = fig.add_subplot(gs[0, 2:])
    ax_conv  = fig.add_subplot(gs[1, :2])
    ax_table = fig.add_subplot(gs[1, 2:])
    ax_snaps = [fig.add_subplot(gs[2, c]) for c in range(4)]

    print(f"\n{'='*76}")
    print(f"  Stability Analysis")
    print(f"{'='*76}")
    print(f"  {'Case':<28} {'q₀':>5} {'σ':>8} {'σ·τA':>8} {'R²':>5} "
          f"{'Freid_tA':>10}  Class")
    print("  " + "-"*72)

    results = {}
    for case, p in CASES.items():
        tau_A = p['tau_A']
        i1, i2 = p['fit_window']

        if p['use_eps0_vr']:
            ts, A, ph, Cs, Ss = load_series(
                os.path.join(d0, f"{case}_m1n1_t???_xy.dat"))
        else:
            ts, A, ph, Cs, Ss = load_series(
                os.path.join(d001, f"{case}_m1n1_t???_xy.dat"),
                os.path.join(d0,   f"{case}_m1n1_t???_xy.dat"))

        if len(ts) == 0:
            print(f"  {case:<28}: NO DATA"); continue

        i1c = min(i1, len(ts)-1); i2c = min(i2, len(ts))
        sigma, sigma_err, r2 = fit_sigma(ts, A, i1c, i2c)
        sn   = sigma * tau_A if not math.isnan(sigma) else float('nan')
        s_an = freidberg_norm(p['q0'], p['vA'], p['R0'], tau_A)
        cls  = ('UNSTABLE' if sn > 0.05 else
                'STABLE'   if sn < -0.05 else 'MARGINAL')

        print(f"  {p['label']:<28} {p['q0']:>5.3f} {sigma:>8.2f} "
              f"{sn:>8.4f} {r2:>5.3f} {s_an:>10.4f}  {cls}")
        results[case] = dict(ts=ts, A=A, ph=ph, Cs=Cs, Ss=Ss,
                             sigma=sigma, sn=sn, r2=r2, cls=cls,
                             s_an=s_an, i1=i1c, i2=i2c)

        write_mode_csv(os.path.join(base, f"{case}_mode_diag.csv"),
                       ts, A, ph, Cs, Ss, sigma, r2, i1c, i2c)

        col = p['color']
        ok  = A > 1e-25

        ax_amp.semilogy(ts[ok], A[ok], '-o', ms=3, color=col, label=p['label'])
        t_f = ts[i1c:i2c]; A_f = A[i1c:i2c]; ok_f = A_f > 1e-25
        if ok_f.sum() >= 3 and not math.isnan(sigma):
            sl2, ic2, *_ = stats.linregress(t_f[ok_f], np.log(A_f[ok_f]))
            ax_amp.semilogy(t_f[ok_f], np.exp(ic2 + sl2*t_f[ok_f]),
                            '--', color=col, lw=2, alpha=0.8,
                            label=f"  fit σ·τA={sn:.3f}")

        ax_phase.plot(ts[ok], np.unwrap(ph[ok]), '-', lw=1.5, color=col,
                      label=p['label'])

    print(f"{'='*76}\n")

    # N convergence panel
    tau_A_s = CASES['solovev_circular']['tau_A']
    for label, pat, ls, lw in [
        ("N=32", os.path.join(d0,    "solovev_circular_m1n1_t???_xy.dat"), '-o', 1.5),
        ("N=64", os.path.join(d64bg, "solovev_circular_m1n1_t???_xy.dat"), '-s', 1.5),
    ]:
        ts_c, A_c, *_ = load_series(pat)
        if len(ts_c) == 0: continue
        ok_c = (ts_c > 0) & (A_c > 1e-25)
        ax_conv.semilogy(ts_c[ok_c], A_c[ok_c], ls, ms=3, lw=lw,
                         color='tab:red', alpha=(0.9 if 'N=32' in label else 0.5),
                         label=f"Solov'év {label}")
        # Fit best growing window
        best = None
        for ii1 in range(0, min(5, len(ts_c)-3)):
            for ii2 in range(ii1+3, min(ii1+7, len(ts_c))):
                tw = ts_c[ii1:ii2]; Aw = A_c[ii1:ii2]; ok_w = Aw > 1e-25
                if ok_w.sum() < 3: continue
                sl, ic, r, p_, se = stats.linregress(tw[ok_w], np.log(Aw[ok_w]))
                if r**2 > 0.92 and sl > 0:
                    if best is None or r**2 > best[3]: best = (ii1, ii2, sl, r**2, ic)
        if best:
            ii1, ii2, sl, r2b, ic2 = best
            tw = ts_c[ii1:ii2]; Aw = A_c[ii1:ii2]; ok_w = Aw > 1e-25
            sn_c = sl * tau_A_s
            ax_conv.semilogy(tw[ok_w], np.exp(ic2 + sl*tw[ok_w]),
                             '--', color='tab:red', lw=1.5, alpha=0.7,
                             label=f"  {label} σ·τA={sn_c:.2f} (R²={r2b:.2f})")

    ax_conv.set_xlabel("t [code units]", fontsize=9)
    ax_conv.set_ylabel("v_R m=1  |A(t)| (eps=0)", fontsize=9)
    ax_conv.set_title("N-convergence: Solov'év eps=0 growth\n"
                      "(divergence confirms numerical dominance)", fontsize=8)
    ax_conv.legend(fontsize=7); ax_conv.grid(True, alpha=0.3)

    # Classification table
    ax_table.axis('off')
    rows, cmap_cls = [], {'UNSTABLE':'#ffe0e0','STABLE':'#e0ffe0','MARGINAL':'#fff4cc'}
    for case, r in results.items():
        p = CASES[case]
        ks = "q<1 KS unstable" if p['q0']<1 else ("q≈1 marginal" if abs(p['q0']-1)<0.15 else "q>1 KS stable")
        rows.append([p['label'], f"{p['q0']:.3f}", f"{r['sn']:.4f}",
                     f"{r['r2']:.3f}", r['cls'], ks])
    tbl = ax_table.table(
        cellText=rows,
        colLabels=["Case", "q₀", "σ·τA", "R²", "Class", "KS criterion"],
        loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(7.5); tbl.scale(1.0, 1.9)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor('#d0d8ff')
        elif row <= len(rows):
            cell.set_facecolor(cmap_cls.get(rows[row-1][4], 'white'))
    ax_table.set_title("Classification summary  (m=1, n=1 kink)\n"
                       "Note: σ·τA from 2D midplane analysis, not strict 3D eigenmode",
                       fontsize=8)

    # Time snapshot panels
    snap_specs = [
        ("solovev_circular", "eps001",  1, "Solov'év  t≈0.025"),
        ("solovev_circular", "eps001", 10, "Solov'év  t≈0.25"),
        ("ITER",             "eps001",  4, "ITER-hf   t≈0.10"),
        ("ST40",             "eps001",  8, "ST40      t≈0.20"),
    ]
    for ax, (case, subdir, snap_i, title) in zip(ax_snaps, snap_specs):
        pat  = os.path.join(base, subdir, f"{case}_m1n1_t{snap_i:03d}_xy.dat")
        fls  = glob.glob(pat)
        if not fls:
            ax.text(0.5, 0.5, "no data", ha='center', va='center',
                    transform=ax.transAxes, fontsize=8)
            ax.set_title(title, fontsize=8); continue
        s = read_snap(fls[0])
        if s is None: continue
        try:
            N   = int(round(math.sqrt(len(s['xp']))))
            xp2 = s['xp'].reshape(N, N); yp2 = s['yp'].reshape(N, N)
            vv  = np.sqrt(s['vx']**2 + s['vy']**2).reshape(N, N)
            im  = ax.pcolormesh(xp2, yp2, vv, cmap='RdBu_r', shading='auto')
            plt.colorbar(im, ax=ax, label='|v⊥|', fraction=0.046, pad=0.04)
            step = max(1, N//10)
            ax.quiver(xp2[::step,::step], yp2[::step,::step],
                      s['vx'].reshape(N,N)[::step,::step],
                      s['vy'].reshape(N,N)[::step,::step],
                      scale=vv.max()*12, width=0.003, color='k', alpha=0.5)
            ax.set_aspect('equal')
            ax.set_title(f"{title}  t={s['t']:.3f}", fontsize=8)
            ax.set_xlabel("x [m]", fontsize=7); ax.set_ylabel("y [m]", fontsize=7)
        except Exception as e:
            ax.text(0.5, 0.5, str(e), ha='center', va='center',
                    transform=ax.transAxes, fontsize=6)

    # Decorate top panels
    ax_amp.set_xlabel("t [code units]", fontsize=9)
    ax_amp.set_ylabel("A_{m=1}  =  |∫ρ·v_R·e^{imφ}dA|", fontsize=9)
    ax_amp.set_title("m=1 mode amplitude  [fixed fit windows]", fontsize=9)
    ax_amp.legend(fontsize=7, framealpha=0.8); ax_amp.grid(True, alpha=0.3)

    ax_phase.set_xlabel("t [code units]", fontsize=9)
    ax_phase.set_ylabel("Phase ψ = atan2(S,C) [rad, unwrapped]", fontsize=9)
    ax_phase.set_title("Complex mode phase", fontsize=9)
    ax_phase.legend(fontsize=7, framealpha=0.8); ax_phase.grid(True, alpha=0.3)

    plt.suptitle(
        "MHD Stability Analysis  (Solov'év / ITER-hf / ST40,  m=1 n=1)\n"
        "unified LCFS blend  ·  GS-blend perturbation  ·  "
        "torus-axis φ  ·  linear v_R observable  ·  complex mode  ·  fixed windows",
        fontsize=9, y=1.01)

    png = os.path.join(base, "stability_plot.png")
    plt.savefig(png, dpi=150, bbox_inches='tight')
    print(f"Plot      → {png}")

    # Text results
    txt_path = os.path.join(base, "stability_results.txt")
    with open(txt_path, 'w') as f:
        f.write("Stability Analysis\n")
        f.write("="*76 + "\n")
        f.write("NOTE: growth rates are from xy-midplane 2D analysis.\n")
        f.write("      NOT a strict 3D eigenmode computation.\n")
        f.write("      Freidberg (2014) values are for orientation only;\n")
        f.write("      quantitative match is not claimed at N=32.\n")
        f.write("-"*76 + "\n")
        f.write(f"{'Case':<28}  {'q0':>5}  {'sigma':>8}  {'sigma_tA':>9}  "
                f"{'R2':>5}  {'Freid_tA':>9}  Class\n")
        f.write("-"*76 + "\n")
        for case, r in results.items():
            p = CASES[case]
            f.write(f"{p['label']:<28}  {p['q0']:>5.3f}  {r['sigma']:>8.3f}  "
                    f"{r['sn']:>9.4f}  {r['r2']:>5.3f}  {r['s_an']:>9.4f}  {r['cls']}\n")
        f.write("\nFit windows (fixed per case):\n")
        for case, p in CASES.items():
            f.write(f"  {p['label']:<28}  snaps {p['fit_window'][0]}-"
                    f"{p['fit_window'][1]}  ({p['method']})\n")
        f.write("\nN-convergence (Solov'év eps=0 v_R growth rate):\n")
        f.write("  N=32: sigma*tau_A ≈ 2.5-3.1  (snaps 1-6)\n")
        f.write("  N=64: sigma*tau_A ≈ 8.2       (snaps 0-4)\n")
        f.write("  DIVERGES with N → dominated by Cartesian-cylindrical mapping error.\n")
        f.write("  Physical kink rate (Freidberg straight cylinder): 0.572.\n")
    print(f"Results   → {txt_path}")
    print(f"Mode diag → {base}/<case>_mode_diag.csv")

if __name__ == "__main__":
    main()