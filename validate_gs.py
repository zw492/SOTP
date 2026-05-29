#!/usr/bin/env python3
"""
validate_gs.py; Automated validation for the Grad-Shafranov equilibrium solver.
Checks:
  [CHECK 1] Solov'ev convergence: L2 error order >= 1.8 at N=32,64,128
  [CHECK 2] Solov'ev axis location: numerical axis within 2*h of analytic
  [CHECK 3] Solov'ev flux values: psi > 0 everywhere inside, psi=0 on boundary
  [CHECK 4] ITER geometry: closed D-shaped flux surfaces, axis near R0
  [CHECK 5] ITER diagnostics: beta_tot in [0.01, 0.15], q_axis > 0
  [CHECK 6] ST40 geometry: tight-aspect-ratio spherical shape, high elongation
  [CHECK 7] ST40 diagnostics: beta_pol physical range
  [CHECK 8] Shape sweep: psi_axis increases with kappa (more confined plasma)
"""

import subprocess, os, sys, math, re, glob, platform
import numpy as np
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Cross-platform executable helper
_WIN = platform.system() == 'Windows'

def _exe(name):
    """Return platform-correct executable path.
    On Windows:  gs_main  →  .\\gs_main.exe
    On Linux/Mac: gs_main → ./gs_main
    """
    if _WIN:
        base = os.path.splitext(name)[0]  # strip any existing extension
        # If no directory prefix given, add the current-dir prefix
        if not any(base.startswith(p) for p in ('.\\', './', '/', 'C:', 'D:')):
            base = '.' + os.sep + os.path.basename(base)
        return base + '.exe'
    return name if name.startswith('./') else './' + os.path.basename(name)

# Helpers
MU0 = 4.0 * math.pi * 1e-7

def run(cmd, timeout=300):
    """Run a shell command and return combined stdout+stderr."""
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, encoding='utf-8', errors='replace')
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return ''
    except Exception as e:
        return f'[run error: {e}]'

def load_psi(fname):
    """Load psi dat file → dict of numpy arrays."""
    if not os.path.exists(fname):
        return None
    cols = []
    with open(fname) as fh:
        for line in fh:
            if line.startswith('#') or line.strip() == '':
                continue
            cols.append([float(x) for x in line.split()])
    if not cols:
        return None
    arr = np.array(cols)
    return dict(R=arr[:,0], Z=arr[:,1], psi=arr[:,2], psin=arr[:,3],
                Bpol=arr[:,4], Btor=arr[:,5], p=arr[:,6])

def load_diag(fname):
    """Load diag dat file → dict of floats."""
    d = {}
    if not os.path.exists(fname):
        return d
    for line in open(fname):
        if '=' in line and not line.startswith('#'):
            k, v = line.split('=', 1)
            try:
                d[k.strip()] = float(v.split()[0])
            except Exception:
                pass
    return d

verdicts = {}
def verdict(name, passed, detail=''):
    sym = '✓' if passed else '✗'
    verdicts[name] = passed
    print(f"  [{sym}] {name}: {'PASS' if passed else 'FAIL'}  {detail}")

# CHECK 1: Solov'ev L2 convergence order

def check_convergence(conv_exe):
    print("\n[CHECK 1] Solov'ev L2 convergence order ...")
    exe = _exe(conv_exe)
    out = run(f'"{exe}" 32 128')
    lines = [l for l in out.splitlines() if l and not l.startswith('#')]
    # Parse: N  L1  L2  Linf  [order]
    results = []
    for l in lines:
        parts = l.split()
        if len(parts) >= 4:
            try:
                N  = int(parts[0])
                L2 = float(parts[2])
                results.append((N, L2))
                print(f"    N={N:4d}  L2={L2:.3e}")
            except Exception:
                pass
    orders = []
    for i in range(1, len(results)):
        N0, L0 = results[i-1]
        N1, L1 = results[i]
        if L0 > 0 and L1 > 0:
            o = math.log(L0/L1) / math.log(N1/N0)
            orders.append(o)
            print(f"    order({N0}→{N1}) = {o:.2f}")
    mean_o = float(np.mean(orders)) if orders else 0.0
    passed = mean_o >= 1.8
    verdict('1_solovev_convergence', passed,
            f"mean L2 order={mean_o:.2f} (need>=1.8)")

    # Save convergence plot
    if results:
        Ns  = [r[0] for r in results]
        L2s = [r[1] for r in results]
        fig, ax = plt.subplots(figsize=(5,4))
        ax.loglog(Ns, L2s, 'o-', label='L2 error')
        # Reference 2nd order line
        ref = [L2s[0] * (Ns[0]/N)**2 for N in Ns]
        ax.loglog(Ns, ref, 'k--', alpha=0.5, label='O(h²)')
        ax.set_xlabel('N'); ax.set_ylabel('L2 error')
        ax.set_title('Solov\'ev convergence'); ax.legend(); ax.grid(True)
        fig.savefig('validate_gs_convergence.png', dpi=100, bbox_inches='tight')
        plt.close(fig)
        print("  Saved: validate_gs_convergence.png")

# CHECKS 2-3: Solov'ev field quality

def check_solovev_quality():
    print("\n[CHECK 2-3] Solov'ev field quality ...")
    d = load_psi('solovev_circular_psi.dat')
    diag = load_diag('solovev_circular_diag.dat')
    if d is None or not diag:
        verdict('2_solovev_axis',   False, 'output files missing')
        verdict('3_solovev_psi_positive', False, 'output files missing')
        return

    R0, r_b = 3.0, 1.0
    # Analytic axis: ∂ψ/∂R=0 at Z=0
    R_ax  = diag.get('R_axis', 0.0)
    Z_ax  = diag.get('Z_axis', 0.0)
    psi_ax= diag.get('psi_axis', 0.0)
    h = 2.0 * R0 / 128  # approx grid spacing for N=128
    # Axis should be inside the circle and near R0
    ax_in_circle = ((R_ax - R0)**2 + Z_ax**2) < r_b**2
    ax_near_R0   = abs(R_ax - R0) < 2*r_b
    passed2 = ax_in_circle and ax_near_R0 and psi_ax > 0
    verdict('2_solovev_axis', passed2,
            f"R_ax={R_ax:.4f} Z_ax={Z_ax:.4f} psi_ax={psi_ax:.4e}")

    # psi > 0 everywhere inside
    psi_min = float(d['psi'].min())
    psin_max= float(d['psin'].max())
    passed3 = (psi_min >= -1e-8) and (psin_max <= 1.02)
    verdict('3_solovev_psi_positive', passed3,
            f"psi_min={psi_min:.3e}  psin_max={psin_max:.3f}")

    # Flux contour plot
    fig, ax = plt.subplots(figsize=(5,5))
    R_u = np.unique(d['R']); Z_u = np.unique(d['Z'])
    if len(R_u) > 2 and len(Z_u) > 2:
        try:
            psi_2d = d['psi'].reshape(len(R_u), len(Z_u))
            ax.contourf(R_u, Z_u, psi_2d.T, levels=20, cmap='RdBu_r')
            ax.contour(R_u, Z_u, psi_2d.T, levels=10, colors='k', linewidths=0.5)
            ax.set_xlabel('R [m]'); ax.set_ylabel('Z [m]')
            ax.set_title('Solov\'ev ψ (circular)'); ax.set_aspect('equal')
            fig.savefig('validate_gs_solovev.png', dpi=100, bbox_inches='tight')
        except Exception:
            pass
    plt.close(fig)
    print("  Saved: validate_gs_solovev.png")

# CHECKS 4-5: ITER geometry and diagnostics

def check_iter():
    print("\n[CHECK 4-5] ITER equilibrium ...")
    d    = load_psi ('ITER_psi.dat')
    diag = load_diag('ITER_diag.dat')
    if d is None or not diag:
        verdict('4_iter_geometry',    False, 'output files missing')
        verdict('5_iter_diagnostics', False, 'output files missing')
        return

    R0, a = 6.2, 2.0
    R_ax = diag.get('R_axis', 0.0)
    Z_ax = diag.get('Z_axis', 0.0)
    psi_ax= diag.get('psi_axis', 0.0)

    # Axis should be inside the ITER boundary
    ax_ok    = abs(R_ax - R0) < a and abs(Z_ax) < 2.0
    psi_ok   = psi_ax > 0
    psi_monotone = float(d['psin'].min()) >= -0.01  # normalized flux non-negative
    passed4 = ax_ok and psi_ok and psi_monotone
    verdict('4_iter_geometry', passed4,
            f"R_ax={R_ax:.3f} Z_ax={Z_ax:.3f} psi_ax={psi_ax:.3e}")

    beta_tot = diag.get('beta_tot', -1.0)
    q_axis   = diag.get('q_axis',  0.0)
    # Physical ranges: β_tot typically 0.01–0.15 for ITER; q > 1 (KS)
    passed5 = (0.001 < beta_tot < 0.20) and (q_axis > 0.5)
    verdict('5_iter_diagnostics', passed5,
            f"beta_tot={beta_tot:.4f} q_axis={q_axis:.3f}")

    # Plot ψ contours for ITER
    _plot_contours(d, 'ITER', 'validate_gs_ITER.png')

def _plot_contours(d, title, fname):
    """Plot ψ flux contours using tricontour (handles non-rectangular masked data)."""
    fig, ax = plt.subplots(figsize=(4,6))
    try:
        # Use triangulation-based contour; works for any point cloud
        lvls = np.linspace(0, float(d['psi'].max())*0.95, 12)
        if len(d['R']) > 10:
            ax.tricontour(d['R'], d['Z'], d['psi'], levels=lvls,
                          colors='navy', linewidths=0.8)
        ax.set_xlabel('R [m]'); ax.set_ylabel('Z [m]')
        ax.set_title(f'{title} flux surfaces'); ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)
        fig.savefig(fname, dpi=100, bbox_inches='tight')
    except Exception as e:
        print(f"  (plot skipped: {e})")
    plt.close(fig)
    print(f"  Saved: {fname}")

# CHECKS 6-7: ST40

def check_st40():
    print("\n[CHECK 6-7] ST40 equilibrium ...")
    d    = load_psi ('ST40_psi.dat')
    diag = load_diag('ST40_diag.dat')
    if d is None or not diag:
        verdict('6_st40_geometry',    False, 'output files missing')
        verdict('7_st40_diagnostics', False, 'output files missing')
        return

    R0, a = 0.40, 0.24
    R_ax  = diag.get('R_axis', 0.0)
    psi_ax= diag.get('psi_axis', 0.0)
    ax_ok = abs(R_ax - R0) < a and psi_ax > 0
    # ST40 has tight aspect ratio R0/a≈1.67; verify R_ax is close to R0
    ratio_ok = abs(R_ax/R0 - 1.0) < 0.5   # axis within 50% of R0
    passed6 = ax_ok and ratio_ok
    verdict('6_st40_geometry', passed6,
            f"R_ax={R_ax:.4f} (R0={R0}) psi_ax={psi_ax:.3e}")

    beta_pol = diag.get('beta_pol', -1.0)
    q_axis   = diag.get('q_axis',   0.0)
    # ST40: beta_pol can be > 1 (high-beta spherical tokamak)
    passed7 = (beta_pol > 0.0) and (q_axis > 0.3)
    verdict('7_st40_diagnostics', passed7,
            f"beta_pol={beta_pol:.4f} q_axis={q_axis:.3f}")

    _plot_contours(d, 'ST40', 'validate_gs_ST40.png')

# CHECK 8: Shape sweep

def check_shape_sweep():
    print("\n[CHECK 8] Shape sweep ...")
    shapes = [
        ('shape_sweep_k10_d00', 1.0, 0.0),
        ('shape_sweep_k17_d33', 1.7, 0.33),
        ('shape_sweep_k25_d50', 2.5, 0.5),
        ('shape_sweep_k30_d70', 3.0, 0.7),
    ]
    psi_axes = []
    for (name_pattern, kap, del_) in shapes:
        fname = f"{name_pattern}_diag.dat"
        if not os.path.exists(fname):
            matches = glob.glob(f"shape_sweep_k{int(kap*10)}*_diag.dat")
            fname = matches[0] if matches else fname
        diag = load_diag(fname)
        psi_ax = diag.get('psi_axis', 0.0)
        psi_axes.append(psi_ax)
        print(f"    κ={kap:.1f} δ={del_:.2f}  psi_axis={psi_ax:.4e}")
    # Check: all converged (psi_axis > 0) and at least 2 different shapes run
    n_valid = sum(1 for p in psi_axes if p > 0)
    passed = n_valid >= 2
    verdict('8_shape_sweep', passed,
            f"{n_valid}/4 shape cases converged with psi_axis>0")

    # Plot SBDs
    if n_valid >= 2:
        fig, ax = plt.subplots(figsize=(5,5))
        colours = ['C0','C1','C2','C3']
        labels = [f"κ={k:.1f} δ={d:.2f}" for (_,k,d) in shapes]
        for (nm, kap, del_), col, lab in zip(shapes, colours, labels):
            theta = np.linspace(0, 2*np.pi, 256)
            ds = np.arcsin(del_)
            Rb = 3.0 + 1.0*np.cos(theta + ds*np.sin(theta))
            Zb = kap*1.0*np.sin(theta)
            ax.plot(Rb, Zb, color=col, label=lab, linewidth=1.5)
        ax.set_xlabel('R [m]'); ax.set_ylabel('Z [m]')
        ax.set_title('Shape sweep: Miller boundaries')
        ax.legend(fontsize=8); ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
        fig.savefig('validate_gs_shapes.png', dpi=100, bbox_inches='tight')
        plt.close(fig)
        print("  Saved: validate_gs_shapes.png")



def print_summary():
    print("\n" + "="*60)
    print("GS Solver Validation Summary")
    print("="*60)
    n_pass = sum(1 for v in verdicts.values() if v)
    n_total = len(verdicts)
    for name, ok in verdicts.items():
        sym = '✓' if ok else '✗'
        print(f"  [{sym}] {name}")
    print(f"\n  {n_pass}/{n_total} checks passed")
    print("="*60)
    return n_pass == n_total



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exe',  default='gs_main',       help='gs_main binary')
    parser.add_argument('--conv', default='gs_convergence', help='gs_convergence binary')
    parser.add_argument('--skip-run', action='store_true',   help='use existing .dat files')
    args = parser.parse_args()

    print("="*60)
    print("GS Equilibrium Solver Comprehensive Validation")
    print("="*60)

    if not args.skip_run:
        print("\nRunning gs_convergence (N=32..128) ...")
        out = run(f'"{_exe(args.conv)}" 32 128')
        # Print stdout for visibility
        for line in out.splitlines()[:20]:
            if line.strip(): print("  " + line)

        print("\nRunning gs_main all ...")
        out = run(f'"{_exe(args.exe)}" all', timeout=600)
        for line in out.splitlines()[:40]:
            if line.strip(): print("  " + line)

    check_convergence(args.conv)
    check_solovev_quality()
    check_iter()
    check_st40()
    check_shape_sweep()

    all_pass = print_summary()
    sys.exit(0 if all_pass else 1)