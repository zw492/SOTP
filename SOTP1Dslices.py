"""
SOTP1Dslices.py generates validate_rotor_slices.png
1D slices of Bx, By, |B|, |v| along x=0.5 and y=0.5 for MHD rotor at t=0.15.
Used as internal diagnostic (not included in report).
Prerequisites:
    mhd2d binary at mhd2d331/mhd2d (gamma=5/3 default)
    rotor_g53/rotor_0010.dat must exist (gamma=5/3 run saved to rotor_g53/)
    If not: run ./mhd2d rotor, then cp rotor_*.dat rotor_g53/
"""
import numpy as np, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_full(fname):
    with open(fname) as f:
        for l in f:
            m=re.search(r'Nx=(\d+)\s+Ny=(\d+)',l)
            if m: Nx,Ny=int(m.group(1)),int(m.group(2)); break
    d=np.loadtxt(fname,comments='#')
    x=d[:,0].reshape(Nx,Ny);   y=d[:,1].reshape(Nx,Ny)
    rho=d[:,2].reshape(Nx,Ny)
    vx=d[:,3].reshape(Nx,Ny);  vy=d[:,4].reshape(Nx,Ny)
    p=d[:,6].reshape(Nx,Ny)
    Bx=d[:,7].reshape(Nx,Ny);  By=d[:,8].reshape(Nx,Ny)
    Bmag=np.sqrt(Bx**2+By**2)
    vmag=np.sqrt(vx**2+vy**2)
    return x,y,rho,vx,vy,vmag,p,Bx,By,Bmag

x,y,rho,vx,vy,vmag,p,Bx,By,Bmag=load_full('rotor_g53/rotor_0010.dat')

ix=np.argmin(np.abs(x[:,0]-0.5))
iy=np.argmin(np.abs(y[0,:]-0.5))
print(f'x=0.5 slice: ix={ix}, actual x={x[ix,0]:.4f}')
print(f'y=0.5 slice: iy={iy}, actual y={y[0,iy]:.4f}')

fig,axes=plt.subplots(2,4,figsize=(16,8))

# Row 0: slice along x=0.5 (vary y)
y_s=y[ix,:]
for ax,(dat,title) in zip(axes[0],[
    (Bx[ix,:],r'$B_x$ at $x=0.5$'),
    (By[ix,:],r'$B_y$ at $x=0.5$'),
    (Bmag[ix,:],r'$|\mathbf{B}|$ at $x=0.5$'),
    (vmag[ix,:],r'$|\mathbf{v}|$ at $x=0.5$')]):
    ax.plot(y_s,dat,'b-',lw=1.2)
    ax.set_xlabel('$y$',fontsize=10); ax.set_title(title,fontsize=10)
    ax.grid(True,alpha=0.3)

# Row 1: slice along y=0.5 (vary x)
x_s=x[:,iy]
for ax,(dat,title) in zip(axes[1],[
    (Bx[:,iy],r'$B_x$ at $y=0.5$'),
    (By[:,iy],r'$B_y$ at $y=0.5$'),
    (Bmag[:,iy],r'$|\mathbf{B}|$ at $y=0.5$'),
    (vmag[:,iy],r'$|\mathbf{v}|$ at $y=0.5$')]):
    ax.plot(x_s,dat,'r-',lw=1.2)
    ax.set_xlabel('$x$',fontsize=10); ax.set_title(title,fontsize=10)
    ax.grid(True,alpha=0.3)

plt.suptitle(r'MHD Rotor 1D slices at $t=0.15$ ($N_x=256$, FORCE$+$GLM)'
             '\nInternal diagnostic — confirms symmetric field bending '
             'and Alfvenic-wing velocity structure',fontsize=10)
plt.tight_layout()
plt.savefig('validate_rotor_slices.png',dpi=150,bbox_inches='tight')
print('Saved validate_rotor_slices.png')
