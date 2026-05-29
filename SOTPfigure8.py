"""
SOTPfigure8.py generates validate_divB_evolution.png
Evolution of max|div B| for OT vortex with and without GLM cleaning.
Prerequisites:
    mhd2d binary (with NO_GLM env var support) at mhd2d331/mhd2d
Steps:
  1. Runs OT with GLM (default), saves snapshots to ot_glm/
  2. Runs OT without GLM (NO_GLM=1), saves snapshots to ot_noglm/
  3. Computes normalised max|divB| from each snapshot and plots.
Note: main.cpp must have the NO_GLM env var hook:
  const char* no_glm = std::getenv("NO_GLM");
  CH_GLM = (no_glm && std::atoi(no_glm)==1) ? 0.0 : std::max(Smax_x, Smax_y);
"""
import numpy as np, re, os, shutil, subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def compute_divB_norm(fname):
    with open(fname) as f:
        t_val=None
        for l in f:
            m=re.search(r'#\s*t\s*=\s*([\d.e+\-]+)',l)
            if m: t_val=float(m.group(1))
            mg=re.search(r'Nx=(\d+)\s+Ny=(\d+)',l)
            if mg: Nx,Ny=int(mg.group(1)),int(mg.group(2)); break
    d=np.loadtxt(fname,comments='#')
    with open(fname) as f:
        for l in f:
            m=re.search(r'dx=([\d.e+\-]+)\s+dy=([\d.e+\-]+)',l)
            if m: dx=float(m.group(1)); dy=float(m.group(2)); break
    Bx=d[:,7].reshape(Nx,Ny); By=d[:,8].reshape(Nx,Ny)
    dBx=(np.roll(Bx,-1,0)-np.roll(Bx,1,0))/(2*dx)
    dBy=(np.roll(By,-1,1)-np.roll(By,1,1))/(2*dy)
    divB=np.abs(dBx+dBy)
    Brms=np.sqrt(np.mean(Bx**2+By**2))
    return t_val, divB.max()/(Brms/dx)*100

# Run GLM
subprocess.run(['./mhd2d','ot'],capture_output=True)
os.makedirs('ot_glm',exist_ok=True)
for i in range(11):
    f=f'ot_{i:04d}.dat'
    if os.path.exists(f): shutil.copy(f,f'ot_glm/{f}')

# Run no-GLM
env=os.environ.copy(); env['NO_GLM']='1'
subprocess.run(['./mhd2d','ot'],capture_output=True,env=env)
os.makedirs('ot_noglm',exist_ok=True)
for i in range(11):
    f=f'ot_{i:04d}.dat'
    if os.path.exists(f): shutil.copy(f,f'ot_noglm/{f}')

t_glm=[]; norm_glm=[]
t_ng=[];  norm_ng=[]
for i in range(11):
    for lst_t,lst_n,folder in [(t_glm,norm_glm,'ot_glm'),
                                (t_ng, norm_ng, 'ot_noglm')]:
        fname=f'{folder}/ot_{i:04d}.dat'
        if os.path.exists(fname):
            t,n=compute_divB_norm(fname)
            lst_t.append(t); lst_n.append(n)

# Absolute max|divB| (recompute without normalisation)
def compute_divB_abs(fname):
    with open(fname) as f:
        for l in f:
            mg=re.search(r'Nx=(\d+)\s+Ny=(\d+)',l)
            if mg: Nx,Ny=int(mg.group(1)),int(mg.group(2)); break
    d=np.loadtxt(fname,comments='#')
    with open(fname) as f:
        for l in f:
            m=re.search(r'dx=([\d.e+\-]+)\s+dy=([\d.e+\-]+)',l)
            if m: dx=float(m.group(1)); dy=float(m.group(2)); break
    Bx=d[:,7].reshape(Nx,Ny); By=d[:,8].reshape(Nx,Ny)
    dBx=(np.roll(Bx,-1,0)-np.roll(Bx,1,0))/(2*dx)
    dBy=(np.roll(By,-1,1)-np.roll(By,1,1))/(2*dy)
    return np.abs(dBx+dBy).max()

abs_glm=[compute_divB_abs(f'ot_glm/ot_{i:04d}.dat') for i in range(11)
         if os.path.exists(f'ot_glm/ot_{i:04d}.dat')]
abs_ng =[compute_divB_abs(f'ot_noglm/ot_{i:04d}.dat') for i in range(11)
         if os.path.exists(f'ot_noglm/ot_{i:04d}.dat')]

fig,axes=plt.subplots(1,2,figsize=(12,5))

axes[0].semilogy(t_glm,abs_glm,'b-o',ms=5,lw=1.8,label='With GLM cleaning')
axes[0].semilogy(t_ng, abs_ng, 'r--s',ms=5,lw=1.8,label='Without GLM cleaning')
axes[0].set_xlabel('$t$',fontsize=11)
axes[0].set_ylabel(r'$\max|\nabla\cdot\mathbf{B}|$',fontsize=11)
axes[0].set_title('Absolute $\\max|\\nabla\\cdot\\mathbf{B}|$',fontsize=11)
axes[0].legend(fontsize=10); axes[0].grid(True,alpha=0.35)

axes[1].semilogy(t_glm,norm_glm,'b-o',ms=5,lw=1.8,label='With GLM cleaning')
axes[1].semilogy(t_ng, norm_ng, 'r--s',ms=5,lw=1.8,label='Without GLM cleaning')
axes[1].set_xlabel('$t$',fontsize=11)
axes[1].set_ylabel(r'$\max|\nabla\cdot\mathbf{B}|\,/\,(B_\mathrm{rms}/\Delta x)$',
                   fontsize=11)
axes[1].set_title('Normalised $\\max|\\nabla\\cdot\\mathbf{B}|$',fontsize=11)
axes[1].legend(fontsize=10); axes[1].grid(True,alpha=0.35)

plt.suptitle('Orszag--Tang vortex: $|\\nabla\\cdot\\mathbf{B}|$ evolution '
             'with and without GLM cleaning\n'
             '$N_x=256$, $t\\in[0,0.5]$',fontsize=10)
plt.tight_layout()
plt.savefig('validate_divB_evolution.png',dpi=150,bbox_inches='tight')
print('Saved validate_divB_evolution.png')
