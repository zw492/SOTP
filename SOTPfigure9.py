"""
SOTPfigure9.py generates validate_ot_t1.png
Orszag-Tang vortex density and pressure at t=1.0 (256x256).
Prerequisites:
    mhd2d binary at mhd2d331/mhd2d
    main.cpp t_end must be set to 1.0 for OT (line: t_end = 1.0;) OR use MHD2D_TEND env var if implemented
Note: Change t_end from 0.5 to 1.0 in main.cpp before running:
  sed -i 's/t_end = 0.5;/t_end = 1.0;/' main.cpp
  make -j4
  ./mhd2d ot
  sed -i 's/t_end = 1.0;/t_end = 0.5;/' main.cpp  # restore
"""
import numpy as np, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_snap(fname):
    with open(fname) as f:
        for l in f:
            m=re.search(r'Nx=(\d+)\s+Ny=(\d+)',l)
            if m: Nx,Ny=int(m.group(1)),int(m.group(2)); break
    d=np.loadtxt(fname,comments='#')
    x=d[:,0].reshape(Nx,Ny); y=d[:,1].reshape(Nx,Ny)
    rho=d[:,2].reshape(Nx,Ny); p=d[:,6].reshape(Nx,Ny)
    return x,y,rho,p

# Assumes ot_0010.dat is the t=1.0 snapshot (run after changing t_end=1.0)
x,y,rho,p=load_snap('ot_0010.dat')
print(f'rho: [{rho.min():.4f}, {rho.max():.4f}]')
print(f'p:   [{p.min():.4f}, {p.max():.4f}]')

fig,axes=plt.subplots(1,2,figsize=(11,5))

im0=axes[0].pcolormesh(x,y,rho,cmap='viridis',shading='auto')
axes[0].set_title(r'Density $\rho$,  $t=1.0$',fontsize=11)
axes[0].set_xlabel('$x$',fontsize=10); axes[0].set_ylabel('$y$',fontsize=10)
plt.colorbar(im0,ax=axes[0])
axes[0].text(0.03,0.97,f'min={rho.min():.4f}  max={rho.max():.4f}',
             transform=axes[0].transAxes,fontsize=8,va='top',
             bbox=dict(fc='white',alpha=0.75))

im1=axes[1].pcolormesh(x,y,p,cmap='inferno',shading='auto')
axes[1].set_title(r'Pressure $p$,  $t=1.0$',fontsize=11)
axes[1].set_xlabel('$x$',fontsize=10); axes[1].set_ylabel('$y$',fontsize=10)
plt.colorbar(im1,ax=axes[1])
axes[1].text(0.03,0.97,f'min={p.min():.4f}  max={p.max():.4f}',
             transform=axes[1].transAxes,fontsize=8,va='top',
             bbox=dict(fc='white',alpha=0.75))

plt.suptitle(
    r'Orszag--Tang vortex — MUSCL-Hancock/FORCE/Strang ($256\times256$), $t=1.0$',
    fontsize=10)
plt.tight_layout()
plt.savefig('validate_ot_t1.png',dpi=150,bbox_inches='tight')
print('Saved validate_ot_t1.png')
