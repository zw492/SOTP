"""
SOTPfigure6.py generates param_scan_result.png
5x5 parameter scan heatmaps (q_axis, beta_tot, objective J).
"""
import subprocess, numpy as np, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

sF0_vals = [0.40, 0.60, 0.80, 1.00, 1.20]
sp0_vals = [0.50, 1.00, 1.50, 2.00, 2.50]
sDF_fixed = 0.668

q_grid   = np.zeros((len(sF0_vals), len(sp0_vals)))
beta_grid= np.zeros_like(q_grid)
J_grid   = np.zeros_like(q_grid)

for i, sF0 in enumerate(sF0_vals):
    for j, sp0 in enumerate(sp0_vals):
        env = os.environ.copy()
        env['SOTP_F0_SCALE'] = str(sF0)
        env['SOTP_P0_SCALE'] = str(sp0)
        env['SOTP_DF_SCALE'] = str(sDF_fixed)
        result = subprocess.run(
            ['./tokamak_main','ITER','1','1','0.0','32','0'],
            capture_output=True,text=True,env=env)
        mq=re.search(r'q_axis\s*=\s*([\d.e+\-]+)',result.stdout)
        mb=re.search(r'beta_tot\s*=\s*([\d.e+\-]+)',result.stdout)
        q=float(mq.group(1)) if mq else 0.5
        b=float(mb.group(1)) if mb else 0.0
        q_grid[i,j]=q; beta_grid[i,j]=b
        J_grid[i,j]=b-2*(1-np.exp(-8*max(0,1-q)))

sF0_arr=np.array(sF0_vals); sp0_arr=np.array(sp0_vals)
sF0_2d,sp0_2d=np.meshgrid(sF0_arr,sp0_arr,indexing='ij')

fig,axes=plt.subplots(1,3,figsize=(15,5))

# q_axis heatmap
im0=axes[0].pcolormesh(sF0_2d,sp0_2d,q_grid,cmap='RdYlGn',
                        vmin=0,vmax=2.5,shading='nearest')
axes[0].contour(sF0_2d,sp0_2d,q_grid,levels=[1.0],colors='black',linewidths=2)
axes[0].plot(0.651,2.499,'r*',ms=12,label='Dakota optimum',zorder=5)
axes[0].plot(1.0,1.0,'kx',ms=10,mew=2,label='ITER baseline',zorder=5)
plt.colorbar(im0,ax=axes[0])
axes[0].set_xlabel('$s_{F_0}$',fontsize=11); axes[0].set_ylabel('$s_{p_0}$',fontsize=11)
axes[0].set_title('$q_\\mathrm{axis}$',fontsize=11)
axes[0].legend(fontsize=8)

# beta_tot heatmap
im1=axes[1].pcolormesh(sF0_2d,sp0_2d,beta_grid,cmap='hot_r',shading='nearest')
axes[1].plot(0.651,2.499,'r*',ms=12,zorder=5)
axes[1].plot(1.0,1.0,'kx',ms=10,mew=2,zorder=5)
plt.colorbar(im1,ax=axes[1])
axes[1].set_xlabel('$s_{F_0}$',fontsize=11); axes[1].set_ylabel('$s_{p_0}$',fontsize=11)
axes[1].set_title('$\\beta_\\mathrm{tot}$',fontsize=11)

# Objective J heatmap
divnorm=mcolors.TwoSlopeNorm(vmin=J_grid.min(),vcenter=0,vmax=J_grid.max())
im2=axes[2].pcolormesh(sF0_2d,sp0_2d,J_grid,cmap='RdYlGn',
                        norm=divnorm,shading='nearest')
axes[2].plot(0.651,2.499,'r*',ms=12,
             label=f'Dakota optimum\n($s_{{F_0}}=0.651$, $s_{{p_0}}=2.499$)',zorder=5)
axes[2].plot(1.0,1.0,'kx',ms=10,mew=2,label='ITER baseline',zorder=5)
plt.colorbar(im2,ax=axes[2])
axes[2].set_xlabel('$s_{F_0}$',fontsize=11); axes[2].set_ylabel('$s_{p_0}$',fontsize=11)
axes[2].set_title('Objective $J$',fontsize=11)
axes[2].legend(fontsize=8)

for ax in axes:
    ax.set_xticks(sF0_vals); ax.set_yticks(sp0_vals)

fig.suptitle(
    f'param_scan.py — Coarse 5x5 Grid Scan (ITER, dF={sDF_fixed}, B0=5.3T)\n'
    f'Slice at Dakota optimal dF={sDF_fixed} — optimum (red star) lies on this surface',
    fontsize=9)
plt.tight_layout()
plt.savefig('param_scan_result.png',dpi=150,bbox_inches='tight')
print('Saved param_scan_result.png')
