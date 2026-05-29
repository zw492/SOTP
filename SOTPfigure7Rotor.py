"""
SOTPfigure7Rotor.py generates validate_rotor_fields.png
MHD rotor rho, |B|, p, Mach at t=0.15 (256x256, gamma=5/3).
"""
import numpy as np, re, subprocess, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_snap(fname):
    with open(fname) as f:
        for l in f:
            m=re.search(r'Nx=(\d+)\s+Ny=(\d+)',l)
            if m: Nx,Ny=int(m.group(1)),int(m.group(2)); break
    d=np.loadtxt(fname,comments='#')
    # Columns: x y rho vx vy vz p Bx By Bz psi divB
    x=d[:,0].reshape(Nx,Ny); y=d[:,1].reshape(Nx,Ny)
    rho=d[:,2].reshape(Nx,Ny)
    vx=d[:,3].reshape(Nx,Ny); vy=d[:,4].reshape(Nx,Ny)
    p=d[:,6].reshape(Nx,Ny)
    Bx=d[:,7].reshape(Nx,Ny); By=d[:,8].reshape(Nx,Ny)
    Bmag=np.sqrt(Bx**2+By**2)
    cs=np.sqrt(5/3*np.maximum(p,1e-12)/np.maximum(rho,1e-12))
    mach=np.sqrt(vx**2+vy**2)/cs
    return x,y,rho,Bmag,p,mach

# Run rotor (gamma=5/3 default)
subprocess.run(['./mhd2d','rotor'],capture_output=True)
x,y,rho,Bmag,p,mach=load_snap('rotor_0010.dat')

fig,axes=plt.subplots(2,2,figsize=(11,9))
fig.suptitle(r'MHD Rotor — MUSCL-Hancock/FORCE/Strang ($256\times256$), $t=0.15$'
             '\nCompare with Balsara & Spicer (1999) [ROT1] Fig. 1 (400x400)',
             fontsize=10)

fields=[
    (rho,  r'Density $\rho$','viridis',
     f'min={rho.min():.3f}  max={rho.max():.3f}'),
    (Bmag, r'$|\mathbf{B}|$','plasma',
     f'min={Bmag.min():.3f}  max={Bmag.max():.3f}'),
    (p,    r'Pressure $p$','inferno',
     f'min={p.min():.3f}  max={p.max():.3f}'),
    (mach, r'Mach number','RdBu_r',
     f'min={mach.min():.3f}  max={mach.max():.3f}'),
]
for (field,title,cmap,stats),ax in zip(fields,axes.flatten()):
    im=ax.pcolormesh(x,y,field,cmap=cmap,shading='auto')
    ax.set_title(f'{title}\n{stats}',fontsize=9)
    ax.set_xlabel('$x$',fontsize=9); ax.set_ylabel('$y$',fontsize=9)
    plt.colorbar(im,ax=ax)

plt.tight_layout()
plt.savefig('validate_rotor_fields.png',dpi=150,bbox_inches='tight')
print('Saved validate_rotor_fields.png')
