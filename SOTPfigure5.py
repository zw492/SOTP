"""
SOTPfigure5.py generates lcfs_flux_contours.png
GS equilibrium flux surfaces for four (kappa, delta) combinations (2x2 layout).
"""
import subprocess, numpy as np, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cases = [
    (1.70, 0.33, 'ITER baseline\n'+r'$\kappa=1.7,\ \delta=0.33$', 'blue'),
    (2.00, 0.33, r'$\kappa=2.0,\ \delta=0.33$',                    'green'),
    (1.70, 0.50, r'$\kappa=1.7,\ \delta=0.50$',                    'red'),
    (2.00, 0.50, r'$\kappa=2.0,\ \delta=0.50$',                    'purple'),
]

fig, axes = plt.subplots(2,2,figsize=(12,14))
axes = axes.flatten()

for ax,(kappa,delta,label,col) in zip(axes,cases):
    tag = 'shape_k%.1fd%.2f' % (kappa,delta)
    env = os.environ.copy()
    env['SOTP_KAPPA']=str(kappa); env['SOTP_DELTA']=str(delta)
    env['SOTP_RUN_TAG']=tag
    result = subprocess.run(
        ['./tokamak_main','ITER','1','1','0.0','64','0'],
        capture_output=True,text=True,env=env)
    fname = 'ITER_m1n1_%s_psi.dat' % tag
    if not os.path.exists(fname): print('Missing:',fname); continue
    d=np.loadtxt(fname,comments='#')
    R_u=np.unique(d[:,0]); Z_u=np.unique(d[:,1])
    NR=len(R_u); NZ=len(Z_u)
    R2d=d[:,0].reshape(NR,NZ); Z2d=d[:,1].reshape(NR,NZ)
    psin2d=d[:,3].reshape(NR,NZ)
    ax.contour(R2d,Z2d,psin2d,levels=[0.2,0.4,0.6,0.8],
               colors=[col],linewidths=0.9,alpha=0.8)
    ax.contour(R2d,Z2d,(psin2d>0).astype(float),levels=[0.5],
               colors=['black'],linewidths=2.2)
    mq=re.search(r'q_axis\s*=\s*([\d.e+\-]+)',result.stdout)
    mR=re.search(r'R_axis\s*=\s*([\d.e+\-]+)',result.stdout)
    mZ=re.search(r'Z_axis\s*=\s*([\d.e+\-]+)',result.stdout)
    q=float(mq.group(1)) if mq else 0.0
    R_ax=float(mR.group(1)) if mR else 6.2
    Z_ax=float(mZ.group(1)) if mZ else 0.0
    ax.plot(R_ax,Z_ax,'k+',ms=10,mew=2)
    ax.set_xlim([3.8,8.8]); ax.set_ylim([-4.2,4.2])
    ax.set_aspect('equal')
    ax.set_xlabel('$R$ [m]',fontsize=11); ax.set_ylabel('$Z$ [m]',fontsize=11)
    ax.set_title(label+'\n$q_\\mathrm{axis}=%.3f$'%q,fontsize=10)
    ax.grid(True,alpha=0.25)

plt.suptitle(
    'ITER plasma shape variation — GS equilibrium flux surfaces\n'
    r'$R_0=6.2\,$m, $a=2.0\,$m, $B_0=5.3\,$T, $I_p=15\,$MA'
    '\n'
    r'Coloured: $\bar\Psi=0.2,0.4,0.6,0.8$  |  Black: LCFS  |  +: magnetic axis',
    fontsize=10)
plt.tight_layout()
plt.savefig('lcfs_flux_contours.png',dpi=150,bbox_inches='tight')
print('Saved lcfs_flux_contours.png')
