"""
SOTPfigure1.py generates tokamak_schematic.png
Schematic poloidal cross section of a tokamak reactor.
Run from any directory; output saved to current directory.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(1, 1, figsize=(7, 8))
ax.set_xlim(-0.5, 5.5); ax.set_ylim(-4.2, 4.2)
ax.set_aspect('equal')
ax.set_xlabel('$R$ [m] (schematic)', fontsize=11)
ax.set_ylabel('$Z$ [m] (schematic)', fontsize=11)
ax.set_facecolor('#0a0a1a'); fig.patch.set_facecolor('#0a0a1a')

theta = np.linspace(0, 2*np.pi, 300)
R0=2.5; a=1.1; kappa=1.65; delta=0.33; ds=np.arcsin(delta)

# Vacuum vessel
a_v=a*1.35; kappa_v=kappa*1.25
R_v = R0 + a_v*np.cos(theta + np.arcsin(delta*1.1)*np.sin(theta))
Z_v = kappa_v*a_v*np.sin(theta)
ax.fill(R_v, Z_v, color='#2C3E50', alpha=0.8, zorder=1)
ax.plot(R_v, Z_v, '-', color='#7F8C8D', lw=2.5, zorder=2)

# Plasma D-shape
R_p = R0 + a*np.cos(theta + ds*np.sin(theta))
Z_p = kappa*a*np.sin(theta)
ax.fill(R_p, Z_p, color='#E8593C', alpha=0.85, zorder=3)
ax.plot(R_p, Z_p, '-', color='white', lw=2.0, zorder=4)

# Inner flux surfaces
for frac, ls in [(0.65,'--'),(0.35,':')]:
    a_f=a*frac
    ax.plot(R0+a_f*np.cos(theta+ds*np.sin(theta)),
            kappa*a_f*np.sin(theta),
            ls, color='#F9CA4F', lw=1.1, alpha=0.9, zorder=5)

# Magnetic axis
ax.plot(R0+0.05, 0, 'w+', ms=16, mew=2.5, zorder=9)

# Central solenoid
ax.add_patch(mpatches.FancyBboxPatch(
    (0.15,-1.5), 0.35, 3.0, boxstyle="round,pad=0.05",
    edgecolor='#E74C3C', facecolor='#922B21', lw=2.0, alpha=0.9, zorder=6))
for z_s in np.linspace(-1.35, 1.35, 10):
    ax.plot([0.18,0.47],[z_s,z_s],'-',color='#E74C3C',lw=0.8,alpha=0.7,zorder=7)

# TF coil cross-sections (inboard + outboard pairs)
for z_pos in [-3.0,-1.8,0.0,1.8,3.0]:
    for x0 in [0.65, 3.95]:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0,z_pos-0.22),0.32,0.44,boxstyle="round,pad=0.03",
            edgecolor='#0C447C',facecolor='#185FA5',lw=1.5,alpha=0.9,zorder=6))
    for sign in [1,-1]:
        ax.plot([0.97,3.95],[z_pos+sign*0.22,z_pos+sign*0.22],
                '-',color='#185FA5',lw=0.8,alpha=0.5,zorder=5)

# PF coil cross-sections
for z_pos in [-3.3,-2.0,2.0,3.3]:
    ax.add_patch(mpatches.FancyBboxPatch(
        (4.38,z_pos-0.20),0.36,0.40,boxstyle="round,pad=0.03",
        edgecolor='#0F6E56',facecolor='#1D9E75',lw=1.5,alpha=0.9,zorder=6))

ax.axvline(x=0.0,color='white',lw=0.8,ls=':',alpha=0.4,zorder=1)
ax.text(0.0,4.0,'Axis of\nsymmetry',fontsize=7.5,
        color='white',alpha=0.5,ha='center',va='top')

kw = dict(fontsize=9,color='white')
bb = dict(boxstyle='round,pad=0.25',alpha=0.75)
annotations = [
    ('Plasma\n(D-T fuel)',(R0+0.3,1.2),(4.85,2.8),'#E8593C','#922B21','#E74C3C'),
    ('Magnetic\naxis',(R0+0.05,0.0),(4.85,1.3),'#F9CA4F','#7D6608','#F9CA4F'),
    ('LCFS',(R0+a*0.96,0.5),(4.85,0.1),'white','#2C3E50','white'),
    ('Flux surfaces\n($\\bar{\\Psi}=$ const)',(R0+a*0.6,1.4),(4.85,-1.1),'#F9CA4F','#7D6608','#F9CA4F'),
    ('Vacuum\nvessel',(R0+a_v*0.90,-1.0),(4.85,-2.5),'#7F8C8D','#2C3E50','#7F8C8D'),
    ('TF coil\n(cross-sect.)',(0.81,-3.0),(-0.3,-3.6),'#85B7EB','#042C53','#185FA5'),
    ('PF coil\n(cross-sect.)',(4.56,2.0),(-0.3,2.8),'#5DCAA5','#04342C','#1D9E75'),
    ('Central\nsolenoid',(0.32,-1.0),(-0.3,-1.0),'#E74C3C','#4A1B0C','#E74C3C'),
]
for txt,xy,xytext,ac,fc,ec in annotations:
    ha='center' if xytext[0]<0 else 'left'
    ax.annotate(txt,xy=xy,xytext=xytext,**kw,ha=ha,
                arrowprops=dict(arrowstyle='->',color=ac,lw=1.3),
                bbox=dict(fc=fc,ec=ec,**bb))

ax.set_title('Schematic poloidal cross-section of a tokamak\n'
             '(TF = toroidal field; PF = poloidal field)',
             fontsize=11,color='white',pad=10)
ax.tick_params(colors='white')
ax.spines[:].set_color('#444')
for label in ax.get_xticklabels()+ax.get_yticklabels():
    label.set_color('white')

plt.tight_layout()
plt.savefig('tokamak_schematic.png',dpi=150,bbox_inches='tight',facecolor='#0a0a1a')
print('Saved tokamak_schematic.png')
