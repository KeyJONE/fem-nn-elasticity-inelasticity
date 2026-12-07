"""Draw the beam, reference strains and training points (Figures 8–10)."""
from pathlib import Path
from tempfile import TemporaryDirectory

from publication_pdf import save_cropped
import numpy as np
from scipy.io import loadmat
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Circle, Polygon
from matplotlib.ticker import FormatStrFormatter

root = Path(__file__).resolve().parents[1]
dense = loadmat(root / "data" / "refined_q4_reference.mat")
coarse = loadmat(root / "data" / "coarse_system.mat")
xf, ef = dense["nodes"], dense["elements"].astype(int) - 1
xc, ec = coarse["node_coord"], coarse["element"]
assert len(xf) == 15152 and len(ef) == 14848 and len(xc) == 1004 and len(ec) == 928
assert np.array_equal(xf[:len(xc)], xc)
eps = dense["strainTensorNodal"]
assert np.array_equal(2*eps[:,2], dense["strainEngineeringNodal"][:,2])
mpl.rcParams.update({"font.family":"Times New Roman", "mathtext.fontset":"stix", "font.size":8.5, "xtick.labelsize":8,
                     "ytick.labelsize":8, "axes.linewidth":0.55, "xtick.major.width":0.5, "ytick.major.width":0.5,
                     "xtick.major.size":2, "ytick.major.size":2, "xtick.major.pad":2, "ytick.major.pad":2,
                     "axes.labelpad":1, "pdf.fonttype":42, "savefig.dpi":600, "axes.unicode_minus":True})
colors = ["#536477", "#CE5000", "#8D407C", "#008267", "#0474A7"]
labels = ["Interior nodes", "Shear loading boundary", "Traction-free boundary", "$u=0$", "$u=v=0$"]
mm = 1 / 25.4

def axmm(fig, x, y, w, h):
    W,H = fig.get_size_inches()/mm
    return fig.add_axes((x/W, y/H, w/W, h/H))

def txt(fig, x, y, s, ha="center", **kwargs):
    W,H = fig.get_size_inches()/mm
    return fig.text(x/W, y/H, s, ha=ha, va="center", **kwargs)

def edges(elements):
    e = np.sort(np.vstack((elements[:,[0,1]],elements[:,[1,2]],elements[:,[2,3]],elements[:,[3,0]])), axis=1)
    return np.unique(e, axis=0, return_counts=True)

def node_groups(x,e):
    euniq,n = edges(e)
    b = np.unique(euniq[n==1])
    mask = np.zeros(len(x), bool)
    mask[b] = True
    bottom = np.isclose(x[:,1], 0, atol=1e-7)
    left = np.isclose(x[:,0], 0, atol=1e-7) & ~bottom
    top = np.isclose(x[:,1], 1, atol=1e-7) & ~left
    free = mask & ~(left|bottom|top)
    return [~mask, top, free, left, bottom], euniq

gc, edc = node_groups(xc,ec)
gf, edf = node_groups(xf,ef)

def sample_ax(ax):
    ax.set(xlim=(0,2), ylim=(0,1), aspect="equal", xlabel="$x$ (m)", ylabel="$y$ (m)", xticks=[0,.5,1,1.5,2], yticks=[0,.5,1])
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))

def mesh(ax, x, e, groups, fine=False, zoom=False):
    lc=LineCollection(x[e], colors="#a5adb4" if fine else "#aeb5ba", linewidths=.18 if not fine or zoom else .11, zorder=1)
    ax.add_collection(lc)
    for k,(g,co) in enumerate(zip(groups, colors)):
        size = (.32 if k==0 else 1.8) if not fine else ((.32 if k==0 else 1.1) if zoom else (.035 if k==0 else .74))
        ax.scatter(x[g,0],x[g,1],s=size,marker='o',facecolors=co,linewidths=0,clip_on=zoom,zorder=2)

def geometry():
    fig = plt.figure(figsize=(160*mm,137.5*mm))
    handles=[Line2D([],[],color=c,marker='o',linestyle='none',markersize=3,markeredgewidth=0,label=t) for c,t in zip(colors,labels)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.996),ncol=3,frameon=False,
               handletextpad=.2,columnspacing=1,fontsize=8.5,labelspacing=.2, borderaxespad=0)
    ax = axmm(fig,28,59,104,52)
    ax.set(xlim=(0,2),ylim=(0,1),aspect="equal")
    ax.axis('off')
    ax.add_patch(Rectangle((0,0),2,1,fc="#f5f5f5",ec='none'))
    ax.add_patch(Circle((.5,.5),.1,facecolor='white',edgecolor=colors[2],linewidth=1.0))
    def line(a,b,c='black',w=.65,**kw):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=c,lw=w,clip_on=False,**kw)
    def note(x,y,t,**kw):
        ax.text(x,y,t,ha='center',va='center',clip_on=False,**kw)
    def arrow(a,b,c='black',style='-|>',scale=6,w=.7):
        ax.annotate('',xy=b,xytext=a,annotation_clip=False,
                    arrowprops=dict(arrowstyle=style,color=c,linewidth=w,mutation_scale=scale,shrinkA=0,shrinkB=0))
    for a,b,c in [((0,0),(2,0),colors[4]),((0,1),(2,1),colors[1]),((0,0),(0,1),colors[3]),((2,0),(2,1),colors[2])]:
        line(a,b,c,1.)
    for x in np.linspace(.035,1.96,26):line((x,0),(x-.035,-.035),colors[4],.55)
    for y in np.linspace(.065,.92,6):
        ax.add_patch(Polygon([(-.002,y),(-.044,y-.020),(-.044,y+.020)],closed=True,fill=False,edgecolor=colors[3],lw=.55,clip_on=False))
        for dy in [-.011,.011]:ax.add_patch(Circle((-.055,y+dy),.007,fc='white',ec=colors[3],lw=.5,clip_on=False))
    line((-.069,.027),(-.069,.957),colors[3],.7)
    for x in np.arange(.32,2.05,.32):arrow((x,1.075),(x-.13*x,1.075),colors[1],scale=6)
    note(1.0,1.148,r'$t_x=-(10\ \mathrm{Pa/m})x,\quad t_y=0$',color=colors[1])
    for i,x in enumerate(np.linspace(0,2,5)):
        ax.plot(x,1,marker='x',ms=4.2,mew=1,color='black',clip_on=False)
        note(x+.035 if i==0 else x-.035 if i==4 else x,.936,str(i+1),fontsize=8)
    note(1.55,.872,'Probe points 1–5',fontsize=8.3)
    line((0,.5),(.5,.5),'#6c6c6c',.5,ls='--');line((.5,0),(.5,.5),'#6c6c6c',.5,ls='--')
    note(.23,.567,'0.5 m');note(.66,.22,'0.5 m')
    arrow((.84,.67),(.577,.563),w=.6);note(1.0,.70,r'$r=0.1$ m')
    for x in (0,2):line((x,-.06),(x,-.16),'#666',.45)
    arrow((0,-.125),(2,-.125),style='<->');note(1,-.193,r'$L=2$ m')
    for y in (0,1):line((2.04,y),(2.16,y),'#666',.45)
    arrow((2.12,0),(2.12,1),style='<->');note(2.19,.5,r'$H=1$ m',rotation=90)
    note(-.125,.5,r'$u=0$',color=colors[3],rotation=90)
    note(1.65,-.055,r'$u=v=0$',color=colors[4],bbox=dict(facecolor='white',edgecolor='none',pad=.2))
    txt(fig,28,124.7,'(a)',ha='left')
    txt(fig,80,124.7,'Geometry, boundary conditions and probe points',fontsize=11.5)
    a=axmm(fig,10.2,9.5,58,29); mesh(a,xc,edc,gc);sample_ax(a)
    b=axmm(fig,81,9.5,58,29); mesh(b,xf,edf,gf,True);sample_ax(b)
    txt(fig,10.2,43,'(b)',ha='left')
    txt(fig,39.2,43,'Coarse training mesh',fontsize=11.5)
    txt(fig,81,43,'(c)',ha='left')
    txt(fig,110,43,'Refined evaluation mesh',fontsize=11.5)
    z=axmm(fig,142.5,16,16,16);mesh(z,xf,edf,gf,True,True)
    z.set(xlim=(.34,.66),ylim=(.34,.66),aspect='equal',xticks=[],yticks=[])
    z.spines[:].set_visible(False)
    txt(fig,150.5,34.6,'Hole detail',fontsize=8)
    return fig

def strains():
    fig=plt.figure(figsize=(160*mm,99*mm))
    tri = mtri.Triangulation(xf[:,0],xf[:,1],np.vstack((ef[:,[0,1,2]],ef[:,[0,2,3]])))
    specs=[(2.0,51,0,'(a)',r'$\varepsilon_{xx}$'),(82,51,1,'(b)',r'$\varepsilon_{yy}$'),
           (42,1.5,2,'(c)',r'$\varepsilon_{xy}=\gamma_{xy}/2$')]
    for x,y,j,letter,title in specs:
        w=76; ax=axmm(fig,x,y,w,w/2)
        field=eps[:,j];lo,hi=np.min(field),np.max(field)
        im=ax.tricontourf(tri,field,levels=np.linspace(lo,hi,97),cmap='jet',antialiased=False,zorder=-1)
        ax.set_rasterization_zorder(0)
        ax.set(xlim=(0,2),ylim=(0,1),aspect='equal')
        ax.axis('off')
        cbax=axmm(fig,x+30,y+w/2+5,w-34,1.75)
        cb=fig.colorbar(im,cax=cbax,orientation='horizontal',ticks=[lo,(hi+lo)/2,hi])
        cb.outline.set_visible(False); cb.set_ticklabels([f'{v:.3g}' if v != 0 else '0' for v in (lo,(lo+hi)/2,hi)],fontfamily='STIXGeneral')
        cb.ax.tick_params(labelsize=8,pad=3,length=1.7)
        txt(fig,x,y+w/2+5,letter,ha='left')
        txt(fig,x+5.7,y+w/2+5,title,ha='left',fontsize=11.5)
    return fig

def sampling():
    fig=plt.figure(figsize=(160*mm,70*mm))
    a=axmm(fig,10.2,18,67,33.5);b=axmm(fig,89.5,18,67,33.5)
    X,Y=np.meshgrid(np.linspace(0,2,300),np.linspace(0,1,150))
    keep=(X-.5)**2+(Y-.5)**2 >= .1**2
    assert int(keep.sum())==44296
    ink='#435d7a';accent='#b74627'
    bottom=keep & (Y==0)
    assert np.count_nonzero(bottom)==300
    a.scatter(X[keep & ~bottom],Y[keep & ~bottom],s=.06,lw=0,c=ink,rasterized=False,clip_on=False)
    a.scatter(X[bottom],Y[bottom],s=.64,lw=0,c=accent,clip_on=False,zorder=3)
    n=5000; t=np.linspace(0,1,n); θ=np.linspace(0,2*np.pi,n)
    for x,y in [(2*t,0*t+1),(0*t,t),(0*t+2,t),(.5+.1*np.cos(θ),.5+.1*np.sin(θ))]:
        a.scatter(x,y,s=.15,lw=0,c=accent,clip_on=False,zorder=3)
    interior=gc[0]; b.scatter(xc[interior,0],xc[interior,1],s=1.0,lw=0,c=ink)
    b.scatter(xc[~interior,0],xc[~interior,1],s=1.45,lw=0,c=accent,clip_on=False,zorder=3)
    for ax in (a,b):sample_ax(ax)
    txt(fig,8,65,'(a)',ha='left')
    txt(fig,43.7,65,'mDEM sampling on a 300 × 150 grid',fontsize=9.5)
    detail_size=8
    txt(fig,43,61,'44,296 grid points outside the hole',fontsize=detail_size)
    txt(fig,43,56.5,'500,000 Adam epochs (Fuhg and Bouklas, 2022)',fontsize=detail_size)
    txt(fig,87.3,65,'(b)',ha='left')
    txt(fig,123,65,'Training nodes on the coarse Q4 mesh',fontsize=9.5)
    txt(fig,123,61,'1,004 nodes shared by FEM-NN and DFEM',fontsize=detail_size)
    txt(fig,123,56.5,'50,000 Adam steps per method',fontsize=detail_size)
    handles=[Line2D([],[],color=c,marker='o',linestyle='none',markersize=3,markeredgewidth=0,label=lab)
             for c,lab in [(ink,'Domain points / interior nodes'),(accent,'Boundary samples / nodes')]]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,7.4/70),ncol=2,frameon=False,
               handletextpad=.25,columnspacing=1,fontsize=8,borderaxespad=0)
    return fig


def main():
    figures = [("Fig08_beam_geometry_meshes", geometry),
               ("Fig09_beam_reference_strains", strains),
               ("Fig10_beam_sampling_comparison", sampling)]
    with TemporaryDirectory() as temp:
        raw = []
        for name, create in figures:
            path = Path(temp) / (name + ".pdf")
            figure = create()
            figure.savefig(path)
            plt.close(figure)
            raw.append(path)
        save_cropped(raw, root / "figures")


if __name__ == "__main__":
    main()
