"""
SOTPfigure3.py generates dakota_flowchart.png
Flowchart of the Dakota optimisation framework.
Run from any directory; output saved to current directory.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(8,13))
ax.set_xlim(0,8); ax.set_ylim(0,13)
ax.axis('off'); fig.patch.set_facecolor('white')

def box(ax,x,y,w,h,label,sublabel=None,
        color='#E6F1FB',ec='#185FA5',tc='#0C447C'):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x-w/2,y-h/2),w,h,boxstyle="round,pad=0.12",
        linewidth=1.3,edgecolor=ec,facecolor=color))
    if sublabel:
        ax.text(x,y+0.22,label,ha='center',va='center',
                fontsize=11,fontweight='bold',color=tc)
        ax.text(x,y-0.22,sublabel,ha='center',va='center',
                fontsize=8.5,color=ec)
    else:
        ax.text(x,y,label,ha='center',va='center',
                fontsize=11,fontweight='bold',color=tc)

def arrow_down(ax,x,y1,y2,color='#444'):
    ax.annotate('',xy=(x,y2),xytext=(x,y1),
        arrowprops=dict(arrowstyle='->',color=color,lw=1.3))

def diamond(ax,x,y,w,h,label,sublabel,
            color='#E6F1FB',ec='#185FA5',tc='#0C447C'):
    dx,dy=w/2,h/2
    pts=np.array([[x,y+dy],[x+dx,y],[x,y-dy],[x-dx,y]])
    ax.add_patch(plt.Polygon(pts,closed=True,facecolor=color,
                             edgecolor=ec,linewidth=1.3))
    ax.text(x,y+0.15,label,ha='center',va='center',
            fontsize=11,fontweight='bold',color=tc)
    ax.text(x,y-0.20,sublabel,ha='center',va='center',
            fontsize=8.5,color=ec)

Ys=[12.2,10.9,9.6,8.3,7.0,5.4,3.8,2.4]

box(ax,4,Ys[0],2.4,0.65,'Start',
    color='#F1EFE8',ec='#5F5E5A',tc='#2C2C2A')
box(ax,4,Ys[1],4.6,1.0,'Dakota DIRECT',
    r'Select  s = (s_F$_0$, s_p$_0$, s_ΔF)',
    color='#E6F1FB',ec='#185FA5',tc='#0C447C')
box(ax,4,Ys[2],4.6,1.0,'Python driver',
    'Set env vars, call GS solver',
    color='#E1F5EE',ec='#0F6E56',tc='#085041')
box(ax,4,Ys[3],4.6,1.0,'GS solver  (Picard + SOR)',
    r'Compute  β$_{tot}$,  q$_{axis}$',
    color='#EEEDFE',ec='#534AB7',tc='#3C3489')
box(ax,4,Ys[4],5.2,1.0,'Evaluate objective and constraints',
    r'f = β$_{tot}$ (penalised),   g$_1$ = 1 − q$_{axis}$,   g$_2$ = β$_N$ − 2.5',
    color='#E1F5EE',ec='#0F6E56',tc='#085041')
diamond(ax,4,Ys[5],3.0,1.2,'Budget','exhausted?',
        color='#E6F1FB',ec='#185FA5',tc='#0C447C')
box(ax,4,Ys[6],4.6,1.0,'Optimal solution',
    r'Return  s*,  β$_{tot}$*,  q$_{axis}$*,  β$_N$*',
    color='#EAF3DE',ec='#3B6D11',tc='#27500A')
box(ax,4,Ys[7],2.4,0.65,'End',
    color='#F1EFE8',ec='#5F5E5A',tc='#2C2C2A')

for i,j in [(0,1),(1,2),(2,3),(3,4)]:
    arrow_down(ax,4,Ys[i]-0.33,Ys[j]+0.50)
arrow_down(ax,4,Ys[4]-0.50,Ys[5]+0.60)
arrow_down(ax,4,Ys[5]-0.60,Ys[6]+0.50)
ax.text(4.15,(Ys[5]-0.60+Ys[6]+0.50)/2,'Yes',
        ha='left',va='center',fontsize=9.5,color='#3B6D11')
arrow_down(ax,4,Ys[6]-0.50,Ys[7]+0.33)

lx=0.55; dia_left_x=4-3.0/2; dia_y=Ys[5]; top_y=Ys[1]+0.50
ax.annotate('',xy=(lx,dia_y),xytext=(dia_left_x,dia_y),
    arrowprops=dict(arrowstyle='-',color='#185FA5',lw=1.3))
ax.plot([lx,lx],[dia_y,top_y],'-',color='#185FA5',lw=1.3)
ax.annotate('',xy=(4-4.6/2,top_y),xytext=(lx,top_y),
    arrowprops=dict(arrowstyle='->',color='#185FA5',lw=1.3))
ax.text(lx-0.12,dia_y+0.15,'No',
        ha='right',va='bottom',fontsize=9.5,color='#185FA5')

ax.set_title('Dakota optimisation framework — process flowchart',
             fontsize=12,pad=12)
plt.tight_layout()
plt.savefig('dakota_flowchart.png',dpi=150,bbox_inches='tight',facecolor='white')
print('Saved dakota_flowchart.png')
