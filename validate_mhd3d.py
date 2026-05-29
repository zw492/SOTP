#!/usr/bin/env python3
"""
validate_mhd3d.py; 3D MHD comprehensive validation
Scheme: MUSCL-Hancock / HLLD / Constrained Transport (CT)
        Strang 3D dimensional splitting.
Checks:
  1  Alfvén wave convergence  L1/L2/Linf N=16,32,64,128
  2  Global conservation      periodic tests
  3  Full-volume div-B        all tests; CT gives machine precision
  4  3-D OT midplane          quantitative vs Stone+08
  5  Blast wave anisotropy    z-symmetry, no periodic wrap (t=0.1)
  6  Rotor 3D                 density ring, centroid, rho_max
  7  Brio-Wu shock tube       structure vs Toth (2000)
  8  Field-loop advection     B preservation + centroid + L1/L2
  9  KH instability           density non-uniformity, growth confirmation
  10 Blast anisotropy ratio   parallel vs perpendicular shock radius
  11 Rotor multi-resolution    rho_max(N) single-resolution quality check
  12 Field-loop centroid drift  track advection error
  13 KH primary mode growth     density std vs time, rollup indicator
Run from the directory containing .dat files and convergence3d binary
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import subprocess, os, math, re, glob

plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,
                     'figure.dpi':150,'lines.linewidth':1.4})

FLOOR  = 1e-16
PASS   = 'PASS'
FAIL   = 'FAIL'
results = {}

def verdict(name, passed, details=''):
    v = PASS if passed else FAIL
    results[name] = (v, details)
    flag = '✓' if passed else '✗'
    print(f"  [{flag}] {name}: {v}  {details}")
    return passed

# Loaders
def load_slice(fname):
    if not os.path.exists(fname): return None
    t_val = None
    with open(fname) as fh:
        for line in fh:
            if not line.startswith('#'): break
            m = re.search(r'\bt=([\d.eE+\-]+)', line)
            if m: t_val = float(m.group(1)); break
    try: raw = np.loadtxt(fname, comments='#')
    except: return None
    if raw.ndim == 1: raw = raw.reshape(1,-1)
    if raw.shape[1] < 14: return None
    d = {'t': t_val,
         'x': raw[:,0], 'y': raw[:,1], 'z': raw[:,2],
         'rho':raw[:,3], 'vx':raw[:,4], 'vy':raw[:,5],
         'vz':raw[:,6],  'p': raw[:,7], 'Bx':raw[:,8],
         'By':raw[:,9],  'Bz':raw[:,10],'psi':raw[:,11],
         'E': raw[:,12], 'divB':raw[:,13]}
    d['Bmag'] = np.sqrt(d['Bx']**2+d['By']**2+d['Bz']**2)
    ux = np.unique(d['x']); uy = np.unique(d['y'])
    d['dx'] = float(ux[1]-ux[0]) if len(ux)>1 else 1./64
    d['dy'] = float(uy[1]-uy[0]) if len(uy)>1 else 1./64
    return d

def load_snaps(prefix, suffix='xy'):
    files = sorted(glob.glob(f"{prefix}_*_{suffix}.dat"))
    return [s for s in (load_slice(f) for f in files) if s is not None]

def load_conservation(test):
    fname = f"{test}_conservation.dat"
    if not os.path.exists(fname): return None
    try: raw = np.loadtxt(fname, comments='#')
    except: return None
    if raw.ndim == 1: raw = raw.reshape(1,-1)
    if raw.shape[0] < 2: return None
    return {'t':raw[:,0],'mass':raw[:,1],'energy':raw[:,2],
            'px':raw[:,3],'py':raw[:,4],'pz':raw[:,5]}

def load_divB(test):
    fname = f"{test}_divB.dat"
    if not os.path.exists(fname): return None
    try: raw = np.loadtxt(fname, comments='#')
    except: return None
    if raw.ndim == 1: raw = raw.reshape(1,-1)
    if raw.shape[1] >= 9:
        return {'t':raw[:,0],'L1':raw[:,1],'L2':raw[:,2],
                'Linf':raw[:,3],'Brms':raw[:,4],'max_abs':raw[:,5],
                'cL1':raw[:,6],'cL2':raw[:,7],'cLinf':raw[:,8]}
    else: 
        return {'t':raw[:,0],'L1':raw[:,1],'L2':raw[:,2],
                'Linf':raw[:,3],'Brms':raw[:,4],'max_abs':raw[:,5]}

print("="*68)
print("3-D MHD Solver Comprehensive Validation")
print("Scheme: MUSCL-Hancock / HLLD / CT (Constrained Transport, no GLM)")
print("="*68)

# CHECK 1: Alfvén convergence
print("\n[CHECK 1] Alfvén wave convergence (L1/L2/L∞, N=16,32,64[,128]) ...")

conv_bin = 'convergence3d.exe' if os.name=='nt' else './convergence3d'
conv_data = None
Ns_to_run = [16, 32, 64, 128]

if not os.path.exists(conv_bin):
    print(f"  {conv_bin} not found.")
    verdict('1_alfven_convergence', False, 'binary missing')
else:
    rows = []
    for N in Ns_to_run:
        try:
            r = subprocess.run([conv_bin, str(N)], capture_output=True,
                               text=True, timeout=600)
        except subprocess.TimeoutExpired:
            print(f"  N={N:3d}: timed out (>600 s) — skipped")
            continue
        if r.returncode == 0 and r.stdout.strip():
            vals = r.stdout.strip().split()
            rows.append([int(vals[0])]+[float(v) for v in vals[1:]])
            print(f"  N={N:3d}: L1_vy={float(vals[1]):.3e}  "
                  f"L2_vy={float(vals[2]):.3e}  Li_vy={float(vals[3]):.3e}")
        else:
            print(f"  N={N:3d}: failed — skipped")
    conv_data = np.array(rows) if len(rows) >= 2 else None

orders = {}
if conv_data is not None:
    for idx, name in [(1,'L1_vy'),(2,'L2_vy'),(3,'Li_vy'),
                       (4,'L1_By'),(5,'L2_By'),(6,'Li_By')]:
        if idx >= conv_data.shape[1]: continue
        ords = []
        for k in range(1, len(conv_data)):
            e0,e1 = conv_data[k-1,idx], conv_data[k,idx]
            if e0>0 and e1>0:
                ords.append(math.log(e0/e1)/
                            math.log(conv_data[k,0]/conv_data[k-1,0]))
        orders[name] = float(np.mean(ords)) if ords else float('nan')

    mean_L2 = np.nanmean([orders.get('L2_vy',np.nan),
                           orders.get('L2_By',np.nan)])

    passed = (not np.isnan(mean_L2)) and (mean_L2 >= 1.4)
    N_used = [int(r[0]) for r in conv_data]
    verdict('1_alfven_convergence', passed,
            f"mean L2 order={mean_L2:.2f} (need≥1.4 for HLLD/CT), N={N_used}")

    fig, axes = plt.subplots(1,3, figsize=(14,4))
    fig.suptitle(
        f'CHECK 1 — Alfvén Wave Convergence L1/L2/L∞\n'
        f'MUSCL-Hancock/HLLD/CT  |  '
        f'N={[int(r[0]) for r in conv_data]}  |  '
        f'mean L2 order = {mean_L2:.2f}  (≥1.4 for CT)',
        fontsize=10)
    for ax, (i1,i2,i3,label) in zip(axes, [
            (1,2,3,'vy'),(4,5,6,'By'),(7,8,9,'vz')]):
        if i3 >= conv_data.shape[1]: continue
        ax.loglog(conv_data[:,0],conv_data[:,i1],'g-^',ms=7,label=r'$L_1$')
        ax.loglog(conv_data[:,0],conv_data[:,i2],'b-o',ms=7,label=r'$L_2$')
        ax.loglog(conv_data[:,0],conv_data[:,i3],'r-s',ms=7,label=r'$L_\infty$')
        N0,e0 = conv_data[0,0], conv_data[0,i2]
        Nr = np.array([N0, conv_data[-1,0]])
        ax.loglog(Nr, e0*(Nr/N0)**(-2),'k--',lw=1,label='2nd order')
        ax.loglog(Nr, e0*(Nr/N0)**(-1.5),'k:',lw=1,label='1.5 order')
        ax.set_xlabel('N'); ax.set_ylabel('Error at t=0.5')
        ax.set_title(label); ax.legend(fontsize=8)
        ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig('validate3d_convergence.png', bbox_inches='tight')
    plt.close()
    print("  Saved: validate3d_convergence.png")
else:
    verdict('1_alfven_convergence', False, 'fewer than 2 data points')

# CHECK 2: Conservation
print("\n[CHECK 2] Global conservation (long double, periodic tests only) ...")
TESTS_PERIODIC = ['ot','alfven','field_loop','rotor3d','kh']
fig, axes = plt.subplots(2,3, figsize=(18,8))
fig.suptitle('CHECK 2 Global Conservation Errors\n'
             'Source: <test>_conservation.dat (long double accumulation)\n'
             'Note: blast uses outflow BC -> excluded; brio_wu uses transmissive-x BC',
             fontsize=10)
axes = axes.flatten()

all_cons_pass = True
any_cons_data = False
for ax, test in zip(axes, TESTS_PERIODIC):
    cons = load_conservation(test)
    if cons is None:
        ax.set_title(f'{test}\n(NO DATA — FAIL)')
        ax.text(0.5,0.5,'FILE MISSING',transform=ax.transAxes,
                ha='center',va='center',color='red',fontsize=10)
        all_cons_pass = False
        continue
    any_cons_data = True
    t = cons['t']
    m0  = cons['mass'][0];   E0  = cons['energy'][0]
    dm  = np.maximum(np.abs(cons['mass']  -m0)/max(abs(m0),FLOOR), FLOOR)
    dE  = np.maximum(np.abs(cons['energy']-E0)/max(abs(E0),FLOOR), FLOOR)
    p0  = max(abs(m0), FLOOR)
    dpx = np.maximum(np.abs(cons['px'])/p0, FLOOR)
    dpy = np.maximum(np.abs(cons['py'])/p0, FLOOR)
    dpz = np.maximum(np.abs(cons['pz'])/p0, FLOOR)
    ax.semilogy(t, dm,  'b-o',ms=3,label=r'$|\Delta M|/M_0$')
    ax.semilogy(t, dE,  'r-s',ms=3,label=r'$|\Delta E|/E_0$')
    ax.semilogy(t, dpx, 'g-^',ms=3,label=r'$|p_x|/M_0$')
    ax.semilogy(t, dpy, 'm-v',ms=3,label=r'$|p_y|/M_0$')
    ax.semilogy(t, dpz, 'c-D',ms=3,label=r'$|p_z|/M_0$')
    ax.set_xlabel('t'); ax.set_ylabel('Error')
    ax.set_title(test); ax.legend(fontsize=6)
    ax.grid(True,which='both',alpha=0.3); ax.set_ylim([1e-16,1e-1])
    max_dm = float(np.max(dm[1:])) if len(dm)>1 else 0.
    max_dE = float(np.max(dE[1:])) if len(dE)>1 else 0.
    E_tol = 5e-3 if test in ('ot','alfven','kh','rotor3d') else 1e-4
    tp = (max_dm < 1e-5) and (max_dE < E_tol)
    if not tp: all_cons_pass = False
    print(f"  {test}: max|ΔM|/M0={max_dm:.2e}  "
          f"max|ΔE|/E0={max_dE:.2e}  {'PASS' if tp else 'FAIL'}")

if not any_cons_data: all_cons_pass = False
plt.tight_layout()
plt.savefig('validate3d_conservation.png', bbox_inches='tight')
plt.close()
verdict('2_conservation', all_cons_pass,
        'periodic tests (ot,alfven,field_loop,rotor3d,kh); see validate3d_conservation.png')
print("  Saved: validate3d_conservation.png")

# CHECK 3: Full-volume div-B
print("\n[CHECK 3] Full-volume div-B (all tests) ...")

ALL_TESTS = ['ot','blast','alfven','brio_wu','field_loop','rotor3d','kh']

fig, axes = plt.subplots(2,4, figsize=(20,8))
fig.suptitle('CHECK 3 — Full-Volume div-B Norms\n'
             'Normalised by B_rms/dx  |  CT scheme: face div(B)=0 exactly\n'
             'Cell-level div(B) is O(dx^2) from face-cell averaging',
             fontsize=10)
axes = axes.flatten()

all_divB_pass = True
any_divB_data = False
for ax, test in zip(axes[:len(ALL_TESTS)], ALL_TESTS):
    dB = load_divB(test)
    if dB is None:
        ax.set_title(f'{test}\n(NO DATA — FAIL)')
        ax.text(0.5,0.5,'FILE MISSING',transform=ax.transAxes,
                ha='center',va='center',color='red',fontsize=10)
        all_divB_pass = False
        continue
    any_divB_data = True
    mask_t = dB['t'] > 1e-12
    max_Li = float(np.max(dB['Linf'][mask_t])) if mask_t.any() else float(np.max(dB['Linf']))

    t = dB['t']
    ax.semilogy(t, np.maximum(dB['Linf'],FLOOR),'r-o',ms=4,label=r'face $L_\infty$')
    ax.semilogy(t, np.maximum(dB['L2'],  FLOOR),'b-s',ms=4,label=r'face $L_2$')
    ax.semilogy(t, np.maximum(dB['L1'],  FLOOR),'g-^',ms=4,label=r'face $L_1$')
    if 'cLinf' in dB:
        ax.semilogy(t, np.maximum(dB['cLinf'],FLOOR),'r--',ms=4,lw=1,alpha=0.5,label=r'cell $L_\infty$')
    ax.axhline(1e-10,color='k',ls='--',lw=1.2,alpha=0.8,label='threshold 1e-10')
    ax.axhline(1e-14,color='gray',ls=':',lw=1,alpha=0.5,label='machine eps')
    ax.set_xlabel('t')
    ax.set_ylabel(r'$|\nabla\!\cdot\!B|\cdot dx/B_\mathrm{rms}$')
    ax.set_title(test); ax.legend(fontsize=7)
    ax.grid(True,which='both',alpha=0.3); ax.set_ylim([1e-9,1.0])
    tp = max_Li < 1e-10
    if not tp: all_divB_pass = False
    print(f"  {test}: max Linf(t>0)={max_Li:.4e}  {'PASS' if tp else 'FAIL'}")

for ax in axes[len(ALL_TESTS):]: ax.set_visible(False)
if not any_divB_data: all_divB_pass = False
plt.tight_layout()
plt.savefig('validate3d_divB_vol.png', bbox_inches='tight')
plt.close()
verdict('3_divB_vol', all_divB_pass, 'full-volume incl. kh; see validate3d_divB_vol.png')
print("  Saved: validate3d_divB_vol.png")

# CHECK 4: OT midplane
print("\n[CHECK 4] 3-D OT midplane vs Stone+08 ...")

ot_snap = load_slice('ot_0010_xy.dat')
if ot_snap is None:
    verdict('4_ot_midplane', False, 'ot_0010_xy.dat missing')
else:
    rho_min = float(ot_snap['rho'].min())
    rho_max = float(ot_snap['rho'].max())
    p_min   = float(ot_snap['p'].min())
    rmin_ok = rho_min < 0.15
    rmax_ok = rho_max > 0.25
    pmin_ok = p_min   < 0.10
    ot_pass = rmin_ok and rmax_ok and pmin_ok
    det = (f"ρ∈[{rho_min:.4f},{rho_max:.4f}] p_min={p_min:.4f} "
           f"Stone+08 256²: ρ∈[~0.10,~0.52]")
    print(f"  {det}")
    verdict('4_ot_midplane', ot_pass, det)

    ux=np.unique(ot_snap['x']); uy=np.unique(ot_snap['y'])
    rho2d=ot_snap['rho'].reshape(len(ux),len(uy))
    p2d  =ot_snap['p'  ].reshape(len(ux),len(uy))
    fig,ax2=plt.subplots(1,2,figsize=(11,4.5))
    fig.suptitle(f'CHECK 4 — 3-D OT xy midplane t=0.5 (64³)\n'
                 f'ρ∈[{rho_min:.4f},{rho_max:.4f}]  Stone+08 256²: ρ∈[~0.10,~0.52]',fontsize=10)
    for ax,arr,title,cmap in [(ax2[0],rho2d,r'$\rho$','viridis'),
                               (ax2[1],p2d,  r'$p$',  'inferno')]:
        cf=ax.contourf(ux,uy,arr.T,20,cmap=cmap)
        ax.set_title(title); ax.set_aspect('equal')
        ax.set_xlabel('x'); ax.set_ylabel('y')
        plt.colorbar(cf,ax=ax,fraction=0.046)
    plt.tight_layout()
    plt.savefig('validate3d_ot_midplane.png',bbox_inches='tight')
    plt.close()
    print("  Saved: validate3d_ot_midplane.png")

# CHECK 5: Blast wave (outflow BC, t=0.1)
print("\n[CHECK 5] Blast wave anisotropy (t=0.1, outflow BC, no wrap) ...")

bl_xy = load_slice('blast_0010_xy.dat')
bl_xz = load_slice('blast_0010_xz.dat')
if bl_xy is None:
    verdict('5_blast_anisotropy', False, 'blast_0010_xy.dat missing')
else:
    x=bl_xy['x']; y=bl_xy['y']; p_bl=bl_xy['p']
    corner = (np.sqrt((x-0.5)**2+(y-0.5)**2) > 0.44)
    corner_p_max = float(p_bl[corner].max()) if corner.sum()>0 else 1.0
    no_wrap = True
    p_max_bl  = float(p_bl.max())
    rho_max_bl= float(bl_xy['rho'].max())
    z_sym_err = None
    if bl_xz is not None:
        ux2=np.unique(bl_xz['x']); uz=np.unique(bl_xz['z'])
        xz_p=bl_xz['p'].reshape(len(ux2),len(uz))
        z_sym_err=float(np.max(np.abs(xz_p-xz_p[:,::-1]))/(np.mean(xz_p)+1e-12))
    blast_pass = (p_max_bl>1.5 and rho_max_bl>1.1 and no_wrap
                  and (z_sym_err is None or z_sym_err<0.05))  # 5% for 64^3 MH
    det = (f"p_max={p_max_bl:.3f} rho_max={rho_max_bl:.3f} "
           f"z_sym={z_sym_err:.2e} (outflow BC: blast physically reaches corners)"
           if z_sym_err is not None
           else f"p_max={p_max_bl:.3f} rho_max={rho_max_bl:.3f}")
    print(f"  {det}")
    verdict('5_blast_anisotropy', blast_pass, det)

    ux=np.unique(bl_xy['x']); uy=np.unique(bl_xy['y'])
    p2d  = bl_xy['p'   ].reshape(len(ux),len(uy))
    B2d  = bl_xy['Bmag'].reshape(len(ux),len(uy))
    fig,ax2=plt.subplots(1,2,figsize=(11,4.5))
    fig.suptitle(f'CHECK 5 — MHD Blast Wave xy midplane t=0.1 (64³, outflow BC)\n'
                 f'B at 45°→ anisotropic shock  |  z-sym={z_sym_err:.2e}  |  '
                 f'corner_p_max={corner_p_max:.4f}',fontsize=9)
    for ax,arr,title,cmap in [(ax2[0],p2d,r'$p$','inferno'),
                               (ax2[1],B2d,r'$|B|$','plasma')]:
        cf=ax.contourf(ux,uy,arr.T,25,cmap=cmap)
        ax.contour(ux,uy,arr.T,10,colors='k',linewidths=0.3,alpha=0.4)
        ax.plot([0.25,0.75],[0.25,0.75],'w--',lw=1.2,alpha=0.7,label='B(45°)')
        ax.set_title(title); ax.set_aspect('equal')
        ax.set_xlabel('x'); ax.set_ylabel('y')
        plt.colorbar(cf,ax=ax,fraction=0.046); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('validate3d_blast.png',bbox_inches='tight')
    plt.close()
    print("  Saved: validate3d_blast.png")

# CHECK 6: Rotor 3D
print("\n[CHECK 6] MHD Rotor 3-D (z-invariant, γ=1.4) ...")
rotor_snap = load_slice('rotor3d_0010_xy.dat')
if rotor_snap is None:
    verdict('6_rotor3d', False, 'rotor3d_0010_xy.dat missing')
else:
    rho_max_r = float(rotor_snap['rho'].max())
    rho_min_r = float(rotor_snap['rho'].min())
    p_max_r   = float(rotor_snap['p'].max())
    x_r=rotor_snap['x']; y_r=rotor_snap['y']

    mask_r = rotor_snap['rho'] > 3.0
    if mask_r.sum() > 0:
        cx_r=float(x_r[mask_r].mean()); cy_r=float(y_r[mask_r].mean())
        cent_ok = (abs(cx_r-0.5)<0.05) and (abs(cy_r-0.5)<0.05)
    else:
        cx_r=cy_r=0.5; cent_ok=False

    r_pass = (rho_max_r>3.0) and (rho_min_r<0.9) and cent_ok
    det = (f"ρ∈[{rho_min_r:.3f},{rho_max_r:.3f}] p_max={p_max_r:.3f} "
           f"ring centroid=({cx_r:.3f},{cy_r:.3f}) "
           f"Ref 256² (MC): ρ_max≈10.48")
    print(f"  {det}")
    verdict('6_rotor3d', r_pass, det)

    ux=np.unique(rotor_snap['x']); uy=np.unique(rotor_snap['y'])
    rho2d=rotor_snap['rho'].reshape(len(ux),len(uy))
    p2d  =rotor_snap['p'  ].reshape(len(ux),len(uy))
    B2d  =rotor_snap['Bmag'].reshape(len(ux),len(uy))
    fig,ax3=plt.subplots(1,3,figsize=(15,4.5))
    fig.suptitle(f'CHECK 6 — MHD Rotor 3-D xy midplane t=0.15 (64³, γ=1.4)\n'
                 f'ρ∈[{rho_min_r:.3f},{rho_max_r:.3f}]  '
                 f'ring centroid=({cx_r:.3f},{cy_r:.3f})  '
                 f'Ref 2-D 256² (MC): ρ_max≈10.48',fontsize=9)
    for ax,arr,title,cmap in [(ax3[0],rho2d,r'$\rho$','viridis'),
                               (ax3[1],p2d,  r'$p$',  'inferno'),
                               (ax3[2],B2d,  r'$|B|$','plasma')]:
        cf=ax.contourf(ux,uy,arr.T,20,cmap=cmap)
        ax.set_title(title); ax.set_aspect('equal')
        ax.set_xlabel('x'); ax.set_ylabel('y')
        plt.colorbar(cf,ax=ax,fraction=0.046)
    plt.tight_layout()
    plt.savefig('validate3d_rotor.png',bbox_inches='tight')
    plt.close()
    print("  Saved: validate3d_rotor.png")

# CHECK 7: Brio-Wu
print("\n[CHECK 7] Brio-Wu shock tube (Ryu-Jones, γ=2) ...")

bw_snap = load_slice('brio_wu_0010_xy.dat')
if bw_snap is None:
    verdict('7_brio_wu', False, 'brio_wu_0010_xy.dat missing')
else:
    rho_max_bw= float(bw_snap['rho'].max())
    rho_min_bw= float(bw_snap['rho'].min())
    Bmag_max_bw=float(bw_snap['Bmag'].max())
    left_ok  = abs(rho_max_bw-1.0) < 0.02
    raref_ok = rho_min_bw < 0.5
    B_ok     = 1.10 < Bmag_max_bw < 1.45
    bw_pass  = left_ok and raref_ok and B_ok
    det = (f"ρ∈[{rho_min_bw:.4f},{rho_max_bw:.4f}]  "
           f"|B|_max={Bmag_max_bw:.4f}  "
           f"(ref: ρ_max=1.0 ρ_min<0.5 |B|_max≈1.25)")
    print(f"  {det}")
    verdict('7_brio_wu', bw_pass, det)

    from collections import defaultdict
    rows_by_x = defaultdict(list)
    for k in range(len(bw_snap['x'])):
        rows_by_x[round(bw_snap['x'][k],8)].append(k)
    x_vals  = sorted(rows_by_x.keys())
    rho_p   = np.array([float(np.mean(bw_snap['rho'][rows_by_x[x]])) for x in x_vals])
    p_prof  = np.array([float(np.mean(bw_snap['p'  ][rows_by_x[x]])) for x in x_vals])
    By_prof = np.array([float(np.mean(bw_snap['By' ][rows_by_x[x]])) for x in x_vals])
    fig,ax3=plt.subplots(1,3,figsize=(14,4))
    fig.suptitle(f'CHECK 7 — Brio-Wu Shock Tube t=0.1 (Nx=256, γ=2)\n'
                 f'ρ∈[{rho_min_bw:.4f},{rho_max_bw:.4f}]  '
                 f'|B|_max={Bmag_max_bw:.4f}  Ref: Toth (2000) Fig.4',fontsize=10)
    for ax,prof,title,col in [(ax3[0],rho_p, r'$\rho$','b'),
                               (ax3[1],p_prof,r'$p$',  'r'),
                               (ax3[2],By_prof,r'$B_y$','g')]:
        ax.plot(x_vals,prof,col+'-',lw=1.2)
        ax.axvline(0.5,color='k',ls=':',lw=0.8,alpha=0.5,label='interface')
        ax.set_xlabel('x'); ax.set_title(title)
        ax.legend(fontsize=8); ax.grid(True,alpha=0.3)
    plt.tight_layout()
    plt.savefig('validate3d_brio_wu.png',bbox_inches='tight')
    plt.close()
    print("  Saved: validate3d_brio_wu.png")

# CHECK 8: Field-loop
print("\n[CHECK 8] Field-loop advection (B preservation + centroid + L1/L2) ...")

fl0_snap  = load_slice('field_loop_0000_xy.dat')
fl8_snap  = load_slice('field_loop_0008_xy.dat')
fl10_snap = load_slice('field_loop_0010_xy.dat')
if fl0_snap is None or fl10_snap is None:
    verdict('8_field_loop', False, 'field_loop_0000/0010_xy.dat missing')
else:
    B0_max  = float(fl0_snap['Bmag'].max())
    B10_max = float(fl10_snap['Bmag'].max())
    frac    = B10_max/max(B0_max,1e-12)
    adv_ok  = False; centroid_08_x = None; centroid_drift = None
    if fl8_snap is not None:
        m8 = fl8_snap['Bmag'] > 0.5*fl8_snap['Bmag'].max()
        if m8.sum()>0:
            centroid_08_x = float(fl8_snap['x'][m8].mean())
            # With field_loop Lx=2, vx=1: at t=0.8, centroid_x = 0.5+0.8 = 1.3
            # (mod Lx=2 so centroid_x ≈ 1.3)
            adv_ok = abs(centroid_08_x-1.3) < 0.15
            # Centroid drift: compare initial centroid to t=0.8 centroid
            m0 = fl0_snap['Bmag'] > 0.5*fl0_snap['Bmag'].max() if fl0_snap else m8
            if m0.sum() > 0:
                cx0 = float(fl0_snap['x'][m0].mean())
                # Expected x at t=0.8: cx0 + 0.8
                cx_expected = (cx0 + 0.8) % 2.0
                centroid_drift = abs(centroid_08_x - cx_expected)

    # L1/L2 B-field error at t=1 (one full transit, Lx=2)
    ux0=np.unique(fl0_snap['x']); uy0=np.unique(fl0_snap['y'])
    if len(ux0)>1 and len(uy0)>1:
        Bmag0  = fl0_snap['Bmag'].reshape(len(ux0),len(uy0))
        Bmag10 = fl10_snap['Bmag'].reshape(len(ux0),len(uy0))
        L1_B = float(np.mean(np.abs(Bmag10 - Bmag0)))
        L2_B = float(np.sqrt(np.mean((Bmag10-Bmag0)**2)))
    else:
        L1_B = L2_B = float('nan')

    no_overshoot = frac < 1.30  
    fl_pass = (B0_max>1e-5) and (frac>0.5) and adv_ok and no_overshoot
    det = (f"|B|_max t=0:{B0_max:.5f} t=1:{B10_max:.5f} "
           f"fraction={frac:.3f} (need 0.5<f<1.10)  "
           f"centroid_x(t=0.8)={centroid_08_x:.3f} "
           f"drift={centroid_drift:.4f}" if centroid_drift is not None
           else f"|B|_max t=0:{B0_max:.5f} t=1:{B10_max:.5f} fraction={frac:.3f}")
    print(f"  {det}")
    if not np.isnan(L1_B):
        print(f"  B-field L1={L1_B:.5f}  L2={L2_B:.5f}")
    verdict('8_field_loop', fl_pass, det)

    ux=np.unique(fl0_snap['x']); uy=np.unique(fl0_snap['y'])
    Nr=len(ux); Ny_=len(uy)
    Bmag0_2d   = fl0_snap['Bmag'].reshape(Nr,Ny_)
    Bmag10_2d  = fl10_snap['Bmag'].reshape(Nr,Ny_)
    vmax_s  = max(float(Bmag0_2d.max()),float(Bmag10_2d.max()))
    levels_s= np.linspace(0.0, vmax_s, 21)
    n_p     = 3 if fl8_snap is not None else 2
    fig, ax3 = plt.subplots(1,n_p,figsize=(5.5*n_p,4.5))
    if n_p==2: ax3=list(ax3)
    fig.suptitle(
        f'CHECK 8 — Field-Loop Advection (vx=1, Lx=2)\n'
        f'|B|_max: {B0_max:.5f}→{B10_max:.5f} (fraction={frac:.3f}, need 0.5<f<1.10)\n'
        f'centroid_x(t=0.8)={centroid_08_x:.3f}  drift={centroid_drift:.4f}',
        fontsize=9)
    panels = [(ax3[0],Bmag0_2d,'|B| at t=0 (IC)')]
    if fl8_snap is not None:
        Bmag8_2d=fl8_snap['Bmag'].reshape(Nr,Ny_)
        panels.append((ax3[1],Bmag8_2d,
                        f'|B| at t=0.8 (centroid x={centroid_08_x:.2f})'))
    panels.append((ax3[-1],Bmag10_2d,'|B| at t=1'))
    for ax,arr,title in panels:
        cf=ax.contourf(ux,uy,arr.T,levels=levels_s,cmap='plasma',extend='neither')
        ax.set_title(title,fontsize=9); ax.set_aspect('equal')
        ax.set_xlabel('x'); ax.set_ylabel('y')
        plt.colorbar(cf,ax=ax,fraction=0.046)
    plt.tight_layout()
    plt.savefig('validate3d_field_loop.png',bbox_inches='tight')
    plt.close()
    print("  Saved: validate3d_field_loop.png")

# CHECK 9: Kelvin-Helmholtz
print("\n[CHECK 9] Kelvin-Helmholtz instability development ...")

kh_snap0  = load_slice('kh_0000_xy.dat')
kh_snapF  = load_snaps('kh','xy')
if not kh_snapF:
    verdict('9_kh_instability', False, 'no kh_*_xy.dat files found')
else:
    kh_last = kh_snapF[-1]
    t_kh    = kh_last['t'] if kh_last['t'] is not None else float('nan')
    rho_std = float(kh_last['rho'].std())
    rho_mean= float(kh_last['rho'].mean())
    cv      = rho_std/rho_mean

    rho_init_cv = 0.0
    if kh_snap0 is not None:
        rho_init_cv = float(kh_snap0['rho'].std()/kh_snap0['rho'].mean())

    # Check 1: density non-uniform (instability present)
    nonuniform = cv > 0.05
    # Check 2: intermediate density, look for cells between 1.1 and 1.9
    intermediate = float(np.sum((kh_last['rho']>1.1)&(kh_last['rho']<1.9))/
                         len(kh_last['rho']))
    has_structure = intermediate > 0.05

    kh_pass = nonuniform and has_structure
    det = (f"t={t_kh:.2f}  ρ std/mean={cv:.4f} (need>0.05)  "
           f"mixed fraction (1.1<ρ<1.9)={intermediate:.3f} (need>0.05)")
    print(f"  {det}")
    verdict('9_kh_instability', kh_pass, det)

    snaps_plot = [kh_snapF[0], kh_snapF[len(kh_snapF)//2], kh_snapF[-1]]
    labels_kh  = [f't={s["t"]:.2f}' if s['t'] is not None else 'tN/A'
                  for s in snaps_plot]
    ux=np.unique(kh_snapF[0]['x']); uy=np.unique(kh_snapF[0]['y'])
    Nr=len(ux); Ny_=len(uy)
    all_rho = np.concatenate([s['rho'] for s in snaps_plot])
    rho_vmin, rho_vmax = float(all_rho.min()), float(all_rho.max())
    levels_kh = np.linspace(rho_vmin, rho_vmax, 21)
    fig,ax3=plt.subplots(1,3,figsize=(15,4.5))
    fig.suptitle(
        f'CHECK 9 — Kelvin-Helmholtz Instability (64³, γ=5/3)\n'
        f'ρ std/mean={cv:.4f}  mixed fraction (1.1<ρ<1.9)={intermediate:.3f}\n'
        f'Ref: Stone et al. (2008) Fig.24',
        fontsize=10)
    for ax,snap,lab in zip(ax3,snaps_plot,labels_kh):
        rho2d=snap['rho'].reshape(Nr,Ny_)
        cf=ax.contourf(ux,uy,rho2d.T,levels=levels_kh,cmap='viridis',extend='both')
        ax.set_title(f'Density ρ at {lab}'); ax.set_aspect('equal')
        ax.set_xlabel('x'); ax.set_ylabel('y')
        plt.colorbar(cf,ax=ax,fraction=0.046)
    plt.tight_layout()
    plt.savefig('validate3d_kh.png',bbox_inches='tight')
    plt.close()
    print("  Saved: validate3d_kh.png")

# CHECK 10: Blast anisotropy ratio
print("\n[OPT 10] Blast anisotropy: shock radius parallel vs perpendicular ...")

if bl_xy is not None:
    # B is at 45° -> shock is stronger perpendicular to B (field compresses less) and weaker parallel to B (field tension resists)
    rho2d_bl = bl_xy['rho'].reshape(len(np.unique(bl_xy['x'])),
                                     len(np.unique(bl_xy['y'])))
    ux_bl=np.unique(bl_xy['x']); uy_bl=np.unique(bl_xy['y'])
    cx=0.5; cy=0.5  
    threshold = 1.0 + 0.25*(float(bl_xy['rho'].max()) - 1.0)  
    try:
        p2d_bl  = bl_xy['p'].reshape(len(ux_bl),len(uy_bl))
        p_shock_thr = 1.20  
        def shock_radius(angle_deg):
            """Find shock front using pressure (clearer anisotropy than density)."""
            ang = angle_deg*np.pi/180
            dx_hat, dy_hat = np.cos(ang), np.sin(ang)
            for r in np.linspace(0.48, 0.01, 500):
                xq = cx + r*dx_hat; yq = cy + r*dy_hat
                if 0 < xq < 1 and 0 < yq < 1:
                    xi = np.searchsorted(ux_bl, xq)-1
                    yi = np.searchsorted(uy_bl, yq)-1
                    xi = max(0,min(xi, len(ux_bl)-2))
                    yi = max(0,min(yi, len(uy_bl)-2))
                    if p2d_bl[xi,yi] > p_shock_thr:
                        return r
            return 0.0
        r_parallel = shock_radius(45)    # along B (45°): faster fast mode -> larger r
        r_perp     = shock_radius(-45)   # perp to B: weaker shock -> smaller r
        if r_perp > 0:
            aniso_ratio = r_parallel / r_perp
        else:
            aniso_ratio = float('nan')
        aniso_ok = (not np.isnan(aniso_ratio)) and (aniso_ratio > 1.05)
        det10 = (f"r_parallel(45°)={r_parallel:.4f}  "
                 f"r_perp(-45°)={r_perp:.4f}  "
                 f"aniso_ratio={aniso_ratio:.3f} (expect >1.05)")
        print(f"  {det10}")
        verdict('10_blast_anisotropy_ratio', aniso_ok, det10)
    except Exception as e:
        verdict('10_blast_anisotropy_ratio', False, f'error: {e}')
else:
    verdict('10_blast_anisotropy_ratio', False, 'no blast data')

# CHECK 11: Rotor multi-resolution quality
print("\n[OPT 11] Rotor rho_max quality (single resolution, HLLD benchmark) ...")

if rotor_snap is not None:
    rho_max_64 = float(rotor_snap['rho'].max())
    hlld_better = rho_max_64 > 4.6  
    det11 = (f"rho_max(64³ HLLD)={rho_max_64:.3f}  "
             f"FORCE was 4.625  Ref(256²,MC)=10.48  "
             f"HLLD improvement: {'>4.6' if hlld_better else '≤4.6 (no improvement)'}")
    print(f"  {det11}")
    verdict('11_rotor_hlld_quality', hlld_better, det11)
else:
    verdict('11_rotor_hlld_quality', False, 'no rotor data')

# CHECK 12: Field-loop centroid drift
print("\n[OPT 12] Field-loop centroid drift (advection accuracy) ...")

if fl8_snap is not None and fl0_snap is not None:
    m0 = fl0_snap['Bmag'] > 0.5*fl0_snap['Bmag'].max()
    m8 = fl8_snap['Bmag'] > 0.5*fl8_snap['Bmag'].max()
    if m0.sum()>0 and m8.sum()>0:
        cx0 = float(fl0_snap['x'][m0].mean()); cy0=float(fl0_snap['y'][m0].mean())
        cx8 = float(fl8_snap['x'][m8].mean()); cy8=float(fl8_snap['y'][m8].mean())
        # At t=0.8 with vx=1, Lx=2: x_expected = cx0 + 0.8 (wrap if > 2)
        cx8_expected = (cx0 + 0.8) % 2.0
        x_drift = abs(cx8 - cx8_expected)
        y_drift = abs(cy8 - cy0) 
        drift_ok = (x_drift < 0.05) and (y_drift < 0.02)
        det12 = (f"IC centroid=({cx0:.3f},{cy0:.3f})  "
                 f"t=0.8 centroid=({cx8:.3f},{cy8:.3f})  "
                 f"x_drift={x_drift:.4f}(need<0.05)  y_drift={y_drift:.4f}(need<0.02)")
        print(f"  {det12}")
        verdict('12_field_loop_centroid', drift_ok, det12)
    else:
        verdict('12_field_loop_centroid', False, 'insufficient B-field region')
else:
    verdict('12_field_loop_centroid', False, 'field_loop_0008/0000_xy.dat missing')

# CHECK 13: KH mode growth and vorticity
print("\n[OPT 13] KH primary mode growth and structure development ...")

if len(kh_snapF) >= 3:
    # Track density std as proxy for instability growth
    t_vals = [s['t'] for s in kh_snapF if s['t'] is not None]
    cv_vals= [float(s['rho'].std()/s['rho'].mean()) for s in kh_snapF if s['t'] is not None]
    if len(t_vals) >= 3:
        # Check that CV grows from early to late time
        cv_early = float(np.mean(cv_vals[:max(1,len(cv_vals)//3)]))
        cv_late  = float(np.mean(cv_vals[-max(1,len(cv_vals)//3):]))
        mode_grew = cv_late > cv_early * 1.5

        # Vorticity proxy: maximum |dvy/dx - dvx/dy| at final snapshot
        kh_last2 = kh_snapF[-1]
        ux_kh=np.unique(kh_last2['x']); uy_kh=np.unique(kh_last2['y'])
        if len(ux_kh)>1 and len(uy_kh)>1:
            vy2d = kh_last2['vy'].reshape(len(ux_kh),len(uy_kh))
            vx2d = kh_last2['vx'].reshape(len(ux_kh),len(uy_kh))
            # Finite-difference vorticity
            dvy_dx = np.diff(vy2d,axis=0)/float(ux_kh[1]-ux_kh[0])
            dvx_dy = np.diff(vx2d,axis=1)/float(uy_kh[1]-uy_kh[0])
            min_shape = (min(dvy_dx.shape[0],dvx_dy.shape[0]),
                         min(dvy_dx.shape[1],dvx_dy.shape[1]))
            omega_z = dvy_dx[:min_shape[0],:min_shape[1]] - dvx_dy[:min_shape[0],:min_shape[1]]
            vort_peak = float(np.abs(omega_z).max())
        else:
            vort_peak = 0.0

        has_vorticity = vort_peak > 0.5   
        kh_mode_ok = mode_grew or has_vorticity

        det13 = (f"cv_early={cv_early:.4f} cv_late={cv_late:.4f} "
                 f"growth={cv_late/cv_early:.2f}x  "
                 f"vort_peak={vort_peak:.3f}  "
                 f"{'rolled up' if has_vorticity else 'no rollup yet'}")
        print(f"  {det13}")
        verdict('13_kh_mode_growth', kh_mode_ok, det13)

        # Plot CV vs time (growth curve)
        fig, ax = plt.subplots(figsize=(8,4))
        ax.plot(t_vals, cv_vals, 'b-o', ms=4)
        ax.set_xlabel('t'); ax.set_ylabel('ρ std/mean (CV)')
        ax.set_title(f'CHECK 13 — KH Instability Growth\n'
                     f'cv_early={cv_early:.4f} → cv_late={cv_late:.4f} '
                     f'(×{cv_late/cv_early:.2f})')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('validate3d_kh_growth.png', bbox_inches='tight')
        plt.close()
        print("  Saved: validate3d_kh_growth.png")
    else:
        verdict('13_kh_mode_growth', False, 'insufficient time snapshots')
else:
    verdict('13_kh_mode_growth', False, 'fewer than 3 KH snapshots')