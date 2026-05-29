"""
SOTPfigure4.py generates gs_verification.png
GS solver validation: computed vs published q_axis (2x2 bar chart).
Run from any directory; output saved to current directory.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

cases = [
    {'name':'ITER',       'q_code':1.002,'q_pub':1.000,
     'ref':'ITER Physics Basis\nNF 39, 2137 (1999)',
     'params':r'$B_0=5.3\,$T, $R_0=6.2\,$m'},
    {'name':'ST40',       'q_code':1.973,'q_pub':1.970,
     'ref':'Sykes et al.\nNF 58, 016039 (2017)',
     'params':r'$B_0=2.0\,$T, $R_0=0.40\,$m'},
    {'name':'MAST',       'q_code':1.055,'q_pub':1.100,
     'ref':'Hawkes et al.\nNF 51, 126013 (2011)',
     'params':r'$B_0=0.52\,$T, $R_0=0.85\,$m'},
    {'name':"Solov'év",  'q_code':0.501,'q_pub':0.500,
     'ref':'Analytic\n(exact solution)',
     'params':r'$B_0=3.0\,$T, $R_0=3.0\,$m'},
]

fig, axes = plt.subplots(2,2,figsize=(10,9))
axes = axes.flatten()
fig.suptitle(
    r"GS Equilibrium Solver — Validation of $q_\mathrm{axis}$ Against Published Values"
    "\nN=32 uniform grid", fontsize=11, y=1.01)

blue='#2E86C1'; orange='#E67E22'

for ax,c in zip(axes,cases):
    vals=[c['q_code'],c['q_pub']]
    bars=ax.bar([0,1],vals,width=0.5,color=[blue,orange],
                edgecolor='white',linewidth=0.8)
    for bar,val in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height()+0.005*max(vals),
                f'{val:.3f}',ha='center',va='bottom',
                fontsize=10,fontweight='bold')
    err=abs(c['q_code']-c['q_pub'])/c['q_pub']*100
    ax.text(0.5,max(vals)*0.55,f'error = {err:.1f}%',
            ha='center',va='center',fontsize=9,
            color='#555',style='italic')
    ax.set_xticks([0,1])
    ax.set_xticklabels(['This work','Published'],fontsize=9.5)
    ax.set_ylabel(r'$q_\mathrm{axis}$',fontsize=10)
    ax.set_ylim(0,max(vals)*1.22)
    ax.set_title(f'{c["name"]}\n{c["params"]}',fontsize=10,pad=4)
    ax.text(0.5,-0.22,c['ref'],ha='center',va='top',
            transform=ax.transAxes,fontsize=8,color='#555')
    ax.grid(axis='y',alpha=0.3,lw=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

fig.legend(handles=[Patch(facecolor=blue,edgecolor='white',label='This work'),
                    Patch(facecolor=orange,edgecolor='white',label='Published value')],
           loc='lower center',ncol=2,fontsize=10,framealpha=0.9,
           bbox_to_anchor=(0.5,-0.04))
plt.tight_layout()
plt.savefig('gs_verification.png',dpi=150,bbox_inches='tight',facecolor='white')
print('Saved gs_verification.png')
