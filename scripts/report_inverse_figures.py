"""Rebuild the seven introductory and inverse figures from the saved experiment outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import loadmat

root=Path(__file__).resolve().parents[1]
out=root/"docs/deliverables/figures"
out.mkdir(parents=True, exist_ok=True)
runs=[root/"runs"/n for n in ("inverse_adam5k_lbfgs50k_seed0","inverse_n100_noise05_seed0","forward_baseline")]
plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
def save(fig,i):
    fig.savefig(out/f"figure-{i:02}.pdf",bbox_inches="tight",dpi=170)
    plt.close(fig)
def read_fields(run):
    with np.load(run/"predictions.npz") as z:
        m=np.isclose(z["snapshot_coordinates"][:,2],10)
        xy=z["snapshot_coordinates"][m,:2]
        order=np.lexsort((xy[:,0],xy[:,1]))
        xs,ys=np.unique(xy[:,0]),np.unique(xy[:,1])
        def field(kind):
            p=z["snapshot_pressure_"+kind][m]
            return np.column_stack((z["snapshot_velocity_"+kind][m],p-p.mean()))[order].reshape(len(ys),len(xs),3)
        return xs,ys,field("reference"),field("predicted")
x,y,r,a=read_fields(runs[0])
xx,yy,rr,b=read_fields(runs[1])
for left,right in [(x,xx),(y,yy),(r,rr)]:np.testing.assert_allclose(left,right)
fields=["$u$","$v$","Centered $p$"]
def maps(i,arrays,titles):
    f,axes=plt.subplots(3,len(arrays),figsize=(2.65*len(arrays)+.6,4.8),squeeze=False,layout="constrained")
    for k,row in enumerate(axes):
        v=np.stack([arr[:,:,k] for arr in arrays]);lo,hi=v.min(),v.max()
        if k:hi=max(hi,-lo);lo=-hi
        for j,ax in enumerate(row):
            im=ax.pcolormesh(x,y,v[j],shading="nearest",rasterized=True,cmap=["viridis","RdBu_r","RdBu_r"][k],vmin=lo,vmax=hi)
            ax.set(aspect="equal",xticks=[1,4,8],yticks=[-2,0,2])
            if j==0:ax.set_ylabel(fields[k]+"\n$y$")
            if k==0:ax.set_title(titles[j])
            if k==2:ax.set_xlabel("$x$")
        f.colorbar(im,ax=list(row),shrink=.7)
    save(f,i)
f,axes=plt.subplots(1,3,figsize=(9.3,2.65),layout="constrained")
titles=[r"(a) Streamwise velocity $u$",r"(b) Cross-stream velocity $v$",r"(c) Centered pressure $p^c$"]
for k,ax in enumerate(axes):
    v=r[:,:,k];lim=abs(v).max()
    im=ax.pcolormesh(x,y,v,rasterized=True,shading="nearest",cmap=["viridis","RdBu_r","RdBu_r"][k],vmin=-lim if k else v.min(),vmax=lim if k else v.max())
    ax.set(aspect="equal",title=titles[k],xlabel="$x$",ylabel="$y$" if k==0 else "",xticks=[1,4,8],yticks=[-2,0,2],xlim=(1,8),ylim=(-2,2))
    ax.tick_params(labelleft=k==0,pad=2,length=3)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#354551")
    cb=f.colorbar(im,ax=ax,orientation="horizontal",shrink=.92,aspect=28,pad=.06)
    cb.set_ticks([[0,.4,.8,1.2],[-.4,0,.4],[-.25,0,.25]][k])
    cb.ax.tick_params(labelsize=9,pad=1,length=3)
save(f,1)
from matplotlib.patches import FancyBboxPatch
f=plt.figure(figsize=(9.2,2.55))
ax=f.add_axes([0,0,1,1],xlim=(0,10),ylim=(0,3))
ax.axis("off")
def box(x,y,w,h,title,detail,loss=False):
    edge,fill=("#267166","#eef6f2") if loss else ("#315c79","#eff5f9")
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.09",
                                fc=fill,ec=edge,lw=1.25))
    ax.text(x+w/2,y+h*.69,title,ha="center",va="center",weight="bold",size=11,color="#183849")
    ax.text(x+w/2,y+h*.29,detail,ha="center",va="center",size=10,color="#213944")
def arrow(x,y,xx,yy):
    ax.annotate("",(xx,yy),(x,y),arrowprops=dict(arrowstyle="-|>",lw=1.25,color="#476371",shrinkA=1,shrinkB=1))
box(.09,1.45,1.63,.93,"Coordinates",r"Normalize $(x,y,t)$")
box(2.03,1.45,1.83,.93,"Network",r"$8\times20$, tanh  $\to\ (\psi,p)$")
box(4.18,1.45,2.04,.93,"Differentiate",r"$u=\psi_y,\quad v=-\psi_x$")
box(6.86,2.1,2.65,.68,"Velocity observations",r"$\mathcal{L}_{\rm data}(u,v)$",True)
box(6.86,1.08,2.65,.68,"Momentum residuals",r"$\mathcal{L}_{\rm physics}(f,g)$",True)
arrow(1.74,1.915,2.01,1.915);arrow(3.88,1.915,4.16,1.915)
for branch_y in (2.44,1.42):
    arrow(6.24,1.915,6.83,branch_y)
    ax.plot([9.54,9.8],[branch_y,branch_y],color="#476371",lw=1.1)
ax.plot([9.8,9.8],[1.42,2.44],color="#476371",lw=1.1)
ax.plot([9.8,9.8,8.23],[1.42,.79,.79],color="#476371",lw=1.1)
arrow(8.23,.79,8.23,.58)
ax.add_patch(FancyBboxPatch((1.72,.08),7.82,.48,boxstyle="round,pad=.02,rounding_size=.07",fc="#f4f4f1",ec="#354b59",lw=1.65))
ax.text(5.63,.32,r"Minimize $\mathcal{L}_{\rm data}+\mathcal{L}_{\rm physics}$ over $\theta,\lambda_1,\lambda_2$     |     Adam $\to$ L-BFGS",ha="center",va="center",size=11)
save(f,2)

f,axes=plt.subplots(1,3,figsize=(8.6,2.45),layout="constrained")
for j,run in enumerate(runs[:2]):
    h=np.genfromtxt(run/"history.csv",delimiter=",",names=True,dtype=None,encoding="utf8")
    for ax,key in zip(axes,["total","lambda1","lambda2"]):
        ax.plot(h["step"]/1000,h[key],color=["#176778","#ad5427"][j],lw=1.65,label=["A: dense, clean","B: sparse, noisy"][j])
axes[0].set_yscale("log")
axes[0].legend(frameon=False,fontsize=8)
for ax,title,ref in zip(axes,["Training objective","Convection coefficient","Diffusion coefficient"],[None,1,.01]):
    if ref is not None: ax.axhline(ref,color="#78848a",lw=.85,zorder=0)
    ax.axvline(5,color="#a8b1b5",lw=.85,zorder=0)
    ax.set(title=title,xlabel="Iterations (thousands)",xticks=[0,25,50])
save(f,4)
maps(6,[r,a,b],["Reference","Dense, clean","Sparse, noisy"])
