"""Build the forward-study figures from local runs (CPU inference only)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sciml.config import Config
from sciml.data import DEFAULT_DATA, load_data
from sciml.evaluate import _predict
from sciml.model import PINN
from sciml._artifacts import load_checkpoint, sha256

out = ROOT / "output/forward_study"
out.mkdir(exist_ok=True, parents=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#aab4bd"})
names = ["forward_baseline"] + [f"forward_window_{a}_{b}_adam10k_lbfgs5k_seed0"
                                for a,b in [(0,4),(2,6),(4,8)]]
runs = [ROOT / "runs" / name for name in names]
data = load_data(DEFAULT_DATA)
digest = sha256(DEFAULT_DATA)
torch.set_num_threads(2)
frames = [40,60,80]
order = np.lexsort((data.xy[:,0],data.xy[:,1]))
xs,ys = (np.unique(data.xy[:,i]) for i in (0,1))
assert np.allclose(data.xy[order], np.stack(np.meshgrid(xs,ys),axis=-1).reshape(-1,2))
snap = np.empty((3,3,len(data.xy),3))  # frame, method, space, field
def fields(uv,p):
    return np.column_stack((uv,p-p.mean()))
for j,k in enumerate(frames):
    snap[j,0] = fields(data.velocity[:,:,k], data.pressure[:,k])

errs = np.empty((2,80,3))
diff_sq = np.zeros_like(errs)
ref_sq = np.zeros((80,3))
baseline = {}
for i,run in enumerate(runs):
    cfg = Config.load(run/"config.json")
    ck = load_checkpoint(run/"checkpoint.pt")
    assert ck["data_sha256"] == digest and ck["config_fingerprint"] == cfg.fingerprint
    with np.load(run/"samples.npz") as f:
        model = PINN(f["lower"],f["upper"],cfg)
    model.load_state_dict(ck["model"])
    for j in (range(3) if i==0 else [i-1]):
        xyz = np.column_stack((data.xy,np.full(len(data.xy),data.times[frames[j]])))
        snap[j,int(i>0)+1] = fields(*_predict(model,xyz,4096,torch.device("cpu")))
    with np.load(run/"predictions.npz") as f:
        t,ids = f["test_time_indices"],f["test_indices"]
        r = np.column_stack((f["test_velocity_reference"], f["test_pressure_reference_centered"]))
        p = np.column_stack((f["test_velocity_predicted"], f["test_pressure_predicted_centered"]))
    lo,hi = [(1,80),(1,40),(41,60),(61,80)][i]
    for k in range(lo,hi+1):
        idx=np.flatnonzero(t==k)
        idx=idx[np.argsort(ids[idx])]
        assert len(idx)==500
        if i==0:
            baseline[k]=(ids[idx],r[idx])
            ref_sq[k-1]=(r[idx]**2).sum(axis=0)
        else:
            assert np.array_equal(ids[idx],baseline[k][0]) and np.allclose(r[idx],baseline[k][1])
        diff_sq[int(i>0),k-1]=((p[idx]-r[idx])**2).sum(axis=0)
errs=100*np.sqrt(diff_sq/ref_sq)
def score(a,b):
    return 100*np.sqrt(diff_sq[:,a:b].sum(axis=1)/ref_sq[a:b].sum(axis=0))

figdir=out/"figures"
figdir.mkdir(exist_ok=True)
colors=["#a14b12","#006d75","#6554a0"]
methods=["Long interval [0, 19.9]","Sliding windows","Single window [0, 8]"]
curves=list(errs)
control=ROOT / "runs/forward_single_0_8_seed0/predictions.npz"
if control.exists():
    with np.load(control) as f:
        ids=f["test_indices"]; times=f["test_time_indices"]
        pred=np.column_stack((f["test_velocity_predicted"],f["test_pressure_predicted_centered"]))
        ref=np.column_stack((f["test_velocity_reference"],f["test_pressure_reference_centered"]))
    by_time=[]
    for k in range(1,81):
        ix=np.flatnonzero(times==k)
        ix=ix[np.argsort(ids[ix])]
        np.testing.assert_array_equal(ids[ix],baseline[k][0])
        np.testing.assert_allclose(ref[ix],baseline[k][1])
        by_time.append(100*np.linalg.norm(pred[ix]-ref[ix],axis=0)/np.linalg.norm(ref[ix],axis=0))
    curves.append(np.asarray(by_time))
fig,axes=plt.subplots(1,3,figsize=(12,3.9))
fig.subplots_adjust(top=.74,bottom=.18,left=.065,right=.98,wspace=.24)
for field,(ax,label) in enumerate(zip(axes,["Streamwise velocity  $u$","Transverse velocity  $v$","Centered pressure  $p$"])):
    for m,curve in enumerate(curves):
        ax.plot(data.times[1:81],curve[:,field],color=colors[m],lw=2.3,
                marker=["o","s","^"][m],markevery=(4+3*m,12),ms=4,label=methods[m])
    ax.set(xlim=(0,8.03),ylim=(0,None),xticks=[0,2,4,6,8],xlabel="Time, $t$")
    ax.set_title(label,fontsize=12,fontweight="bold")
    ax.grid(axis="y",color="#e4e8ea",linestyle="-"); ax.set_axisbelow(True)
axes[0].set_ylabel("Relative error (%)")
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.99),ncol=len(curves),frameon=False)
fig.savefig(figdir/"error_over_time.png",dpi=180);plt.close(fig)

fig,ax=plt.subplots(figsize=(10,3.3))
fig.subplots_adjust(left=.14,right=.97,top=.92,bottom=.22)
for i in range(3):
    start=2*i
    y=2-i
    ax.barh(y,4,left=start,height=.42,color="#d9e7e9")
    retained=0 if i==0 else start+2
    ax.barh(y,start+4-retained,left=retained,height=.42,color="#006d75")
    if i:
        ax.annotate("",xy=(start,y+.22),xytext=(start,y+.77),
                    arrowprops=dict(arrowstyle="-|>",color="#a14b12",lw=2))
ax.set(yticks=[2,1,0],yticklabels=["Window 1","Window 2","Window 3"],
       xticks=range(9),xlim=(-.08,8.08),ylim=(-.45,2.48),xlabel="Time, $t$")
ax.spines["left"].set_visible(False);ax.tick_params(axis="y",length=0)
fig.savefig(figdir/"window_schedule.png",dpi=180);plt.close(fig)

def field_grid(filename,rows,variables,labels):
    fig,axs=plt.subplots(3,4,figsize=(11,6.6),layout="constrained",
                         gridspec_kw={"width_ratios":[1,1,1,.055]})
    for row,(j,v) in enumerate(zip(rows,variables)):
        vals=snap[np.array(rows)[np.array(variables)==v],:,:,v]
        low,high=vals.min(),vals.max()
        if v: high=max(high,-low); low=-high
        for col,ax in enumerate(axs[row,:3]):
            im=ax.pcolormesh(xs,ys,snap[j,col,order,v].reshape(len(ys),len(xs)),shading="nearest",
                             cmap="RdBu_r" if v else "viridis",vmin=low,vmax=high)
            ax.set(aspect="equal",xlim=(1,8),ylim=(-2,2),xticks=[1,4,8],yticks=[-2,0,2])
            ax.tick_params(labelsize=9)
            if col==0:ax.set_ylabel(labels[row]+"\n$y$")
            if row==0:ax.set_title((["Simulation reference"]+methods)[col],weight="bold",fontsize=13)
            if row==2:ax.set_xlabel("$x$")
        fig.colorbar(im,cax=axs[row,3]).ax.tick_params(labelsize=9)
    fig.savefig(figdir/filename,dpi=180);plt.close(fig)
field_grid("transverse_wake.png",[0,1,2],[1,1,1],["$t=4$","$t=6$","$t=8$"])
field_grid("fields_at_t8.png",[2]*3,[0,1,2],["$u$","$v$","Centered $p$"])
for a,b in [(0,40),(40,60),(60,80),(0,80)]:
    print(a,b,np.round(score(a,b),2))
