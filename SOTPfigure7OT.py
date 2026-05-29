"""
SOTPfigure7OT.py generates validate_ot_fields.png
Orszag-Tang vortex density at t=0, 0.25, 0.5 and pressure at t=0.5.
"""
import numpy as np, re, subprocess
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

# Run OT to t=0.5 (default)
subprocess.run(['./mhd2d','ot'],capture_output=True)

fig,axes=plt.subplots(2,2,figsize=(11,9))
fig.suptitle(r'Orszag--Tang Vortex — MUSCL-Hancock/FORCE/Strang ($256\times256$)'
             '\nCompare density maps with Stone et al. (2008) [Athena] Fig. 11',
             fontsize=10)

snaps=[(0,'ot_0000.dat',r'Density $\rho$, $t=0$'),
       (1,'ot_0005.dat',r'Density $\rho$, $t=0.25$'),
       (2,'ot_0010.dat',r'Density $\rho$, $t=0.5$'),
       (3,'ot_0010.dat',r'Pressure $p$, $t=0.5$')]

for (panel,fname,title),ax in zip(snaps,axes.flatten()):
    x,y,rho,p=load_snap(fname)
    field=rho if panel<3 else p
    cmap='viridis' if panel<3 else 'inferno'
    im=ax.pcolormesh(x,y,field,cmap=cmap,shading='auto')
    ax.set_title(f'{title}\nmin={field.min():.4f}  max={field.max():.4f}',fontsize=9)
    ax.set_xlabel('$x$',fontsize=9); ax.set_ylabel('$y$',fontsize=9)
    plt.colorbar(im,ax=ax)
    if panel==2:
        ax.text(0.03,0.97,
                f'min={rho.min():.4f}  max={rho.max():.4f}\n'
                f'[OT3] Stone et al.: $\\approx$[0.10, 0.52]',
                transform=ax.transAxes,fontsize=7.5,va='top',
                bbox=dict(fc='white',alpha=0.7))

plt.tight_layout()
plt.savefig('validate_ot_fields.png',dpi=150,bbox_inches='tight')
print('Saved validate_ot_fields.png')
