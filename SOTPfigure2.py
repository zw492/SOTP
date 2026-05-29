"""
SOTPfigure2.py generates gs_equilibrium_annotated.png
GS equilibrium solution for ITER baseline with annotated flux surfaces.
"""
import subprocess, numpy as np, re, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

env = os.environ.copy()
env['SOTP_KAPPA'] = '1.70'
env['SOTP_DELTA'] = '0.33'
env['SOTP_RUN_TAG'] = 'fig_gs_eq'

subprocess.run(
    ['./tokamak_main', 'ITER', '1', '1', '0.0', '64', '0'],
    capture_output=True, text=True, env=env
)

d = np.loadtxt('ITER_m1n1_fig_gs_eq_psi.dat', comments='#')
R_pts=d[:,0]; Z_pts=d[:,1]; psin_pts=d[:,3]
R_u=np.unique(R_pts); Z_u=np.unique(Z_pts)
NR=len(R_u); NZ=len(Z_u)
R2d=R_pts.reshape(NR,NZ); Z2d=Z_pts.reshape(NR,NZ)
psin2d=psin_pts.reshape(NR,NZ)

fig, ax = plt.subplots(1,1,figsize=(5,7))
ax.contourf(R2d,Z2d,psin2d,levels=np.linspace(0,1,50),cmap='plasma_r',alpha=0.85)
cs=ax.contour(R2d,Z2d,psin2d,levels=[0.2,0.4,0.6,0.8],
              colors=['#FFD700'],linewidths=1.0,alpha=0.9)
ax.clabel(cs,fmt={0.2:r'$\bar\Psi=0.2$',0.4:r'$\bar\Psi=0.4$',
                  0.6:r'$\bar\Psi=0.6$',0.8:r'$\bar\Psi=0.8$'},
          fontsize=8,inline=True,inline_spacing=4)
mask2d=(psin2d>0).astype(float)
ax.contour(R2d,Z2d,mask2d,levels=[0.5],colors=['white'],linewidths=2.5)
ax.plot(6.507,-0.040,'w+',ms=14,mew=2.5,zorder=10)

ax.annotate('Magnetic axis\n($O$-point, $\\nabla\\Psi=0$)',
            xy=(6.507,-0.040),xytext=(7.8,1.5),fontsize=8.5,color='white',
            arrowprops=dict(arrowstyle='->',color='white',lw=1.2),
            bbox=dict(boxstyle='round,pad=0.3',fc='black',alpha=0.5,ec='white'))
ax.annotate('LCFS\n(last closed flux surface)',
            xy=(8.05,0.0),xytext=(8.2,-2.2),fontsize=8.5,color='white',
            arrowprops=dict(arrowstyle='->',color='white',lw=1.2),
            bbox=dict(boxstyle='round,pad=0.3',fc='black',alpha=0.5,ec='white'))
ax.annotate('Flux surfaces\n($\\bar\\Psi=$ const)',
            xy=(5.5,2.5),xytext=(3.8,3.5),fontsize=8.5,color='white',
            arrowprops=dict(arrowstyle='->',color='white',lw=1.2),
            bbox=dict(boxstyle='round,pad=0.3',fc='black',alpha=0.5,ec='white'))

ax.set_xlabel('$R$ [m]',fontsize=11); ax.set_ylabel('$Z$ [m]',fontsize=11)
ax.set_xlim([3.8,9.2]); ax.set_ylim([-4.2,4.2]); ax.set_aspect('equal')
ax.set_facecolor('black'); fig.patch.set_facecolor('#111111')
ax.set_title('GS equilibrium — ITER baseline\n'
             r'$\kappa=1.7$, $\delta=0.33$, $B_0=5.3\,$T, $q_\mathrm{axis}=1.002$',
             fontsize=10,pad=8)
ax.grid(True,alpha=0.15,color='white')
plt.tight_layout()
plt.savefig('gs_equilibrium_annotated.png',dpi=150,
            bbox_inches='tight',facecolor='#111111')
print('Saved gs_equilibrium_annotated.png')
