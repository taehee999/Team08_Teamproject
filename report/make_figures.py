"""Build the six report figures from the archived JSONL logs, without retraining.

From the repository root: python report/make_figures.py
Requires NumPy and Matplotlib. Use --evidence PATH only to select another copy
of the six evidence/*.jsonl files with the same schema and study design.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
INK, MID, GRID = "#192B3B", "#526578", "#DCE3EA"
BLUE, RED, PURPLE = PALETTE = ("#176FA3", "#BB3929", "#7546A4")
NAMES = ["AdamW", "AdEMAMix 0.999", "AdEMAMix 0.9999"]
LM = ["adamw_b09", "ademamix_b3_0999", "ademamix_b3_09999"]
FM = ["adamw", "mix999", "mix9999"]
PATTERNS = ["-", (0,(4,1.5)), (0,(1.5,1.1))]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.4, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#82909B", "axes.linewidth": .55,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MID,"ytick.color": MID, "xtick.labelsize":8,"ytick.labelsize":8,
    "xtick.major.size":2.5,"ytick.major.size":2.5, "axes.axisbelow":True,
    "axes.titlesize":9,"axes.titleweight":"bold", "axes.titlepad":6,
    "legend.frameon":False, "legend.fontsize":8.1, "legend.handlelength":2,
    "pdf.fonttype":42, "mathtext.fontset":"dejavusans", "savefig.facecolor":"white",
})

def read(root, name):
    with (root / (name+".jsonl")).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def canvas():
    return plt.figure(figsize=(6.55,2.25))

def axis(fig, pos, grid="y"):
    ax=fig.add_axes(pos)
    if grid: ax.grid(axis=grid, color=GRID, lw=.55)
    return ax

def save(fig,name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/(name+".png"),dpi=400)
    fig.savefig(OUT/(name+".pdf"),metadata={"CreationDate":None, "ModDate":None})
    plt.close(fig)

def legend(fig, names=NAMES, colors=PALETTE, patterns=PATTERNS, y=1.002):
    items=[Line2D([],[],lw=1.9,ls=ls,color=c,label=s) for s,c,ls in zip(names,colors,patterns)]
    fig.legend(handles=items,loc="upper center",ncol=len(names),bbox_to_anchor=(.5,y),columnspacing=2)

def first_hit(trace, threshold):
    points=sorted(trace.items())
    return next((points[i][0] for i in range(len(points)-2)
                 if all(v<=threshold for _,v in points[i:i+3])),None)

def decay():
    f=canvas()
    ax=axis(f,[.095,.215,.851,.73])
    x=np.geomspace(1,100000,600)
    ax.set_xscale("log")
    ax.axhline(.5,c=MID,lw=.75,ls=(0,(3,3)))
    for beta,c,ls in zip([.9,.999,.9999],PALETTE,PATTERNS):
        h=np.log(.5)/np.log(beta)
        ax.plot(x,beta**x,c=c,ls=ls,lw=1.8)
        ax.scatter(h,.5,s=24,color=c,zorder=4,ec="white",lw=.6)
        ax.annotate(f"β = {beta:g}\n{h:,.0f} updates",(h,.5),xytext=(6,6),
                    textcoords="offset points",color=c,weight="bold",fontsize=8.3)
    ax.set(xlim=(1,100000),ylim=(0,1.03),xlabel="Updates since the gradient (log scale)",
           yticks=[0,.25,.5,.75,1],yticklabels=["0%","25%","50%","75%","100%"],ylabel="Weight remaining",
           xticks=[1,10,100,1000,10000,100000],xticklabels=["1","10","100","1,000","10,000","100,000"])
    ax.xaxis.set_minor_locator(NullLocator())
    save(f,"decay")

def toy(evaluations, runs):
    f=canvas()
    keys={r["run_key"]:(r["method"],r["record"]["reset_slow"],r["seed"]) for r in runs
          if r["phase"]=="shift" and r["method"] in ["mix_1000","mix_10000"]}
    curves=defaultdict(dict)
    for r in evaluations:
        if r["run_key"] in keys:
            curves[keys[r["run_key"]]][r["step"]-1500]=r["objective"]
    colors=[BLUE,"#B45514"]
    styles=["-",(0,(4,1.5))]
    legend(f,["Keep slow average","Reset slow average"],colors,styles,1.002)
    for i,(method,beta,lr) in enumerate([("mix_1000",".999",".03"),("mix_10000",".9999",".003")]):
        ax=axis(f,[[.105,.21,.39,.55],[.575,.21,.396,.55]][i])
        ax.set_title(f"β₃ = 0{beta}   ·   learning rate 0{lr}")
        ax.set_yscale("log")
        for reset,c,ls in zip([False,True],colors,styles):
            traces=[curves[method,reset,s] for s in range(60,65)]
            x=sorted(traces[0])
            assert x==list(range(0,1501,25)) and all(sorted(t)==x for t in traces)
            y=np.mean([[t[k] for k in x] for t in traces],axis=0)
            ax.plot(x,y,lw=1.65,c=c,ls=ls)
            if i:
                ax.scatter(x[-1],y[-1],s=13,c=c,zorder=3)
                ax.annotate(f"{y[-1]:.4f}",(x[-1],y[-1]),xytext=(-3,9 if reset else 5),
                            textcoords="offset points",ha="right",weight="bold",color=c,fontsize=8)
        ax.set(xlim=(-10,1510),xticks=[0,500,1000,1500],xticklabels=["0","500","1,000","1,500"],
               xlabel="Updates after the shift")
        if not i:
            ax.set(ylim=(.00008,25000),yticks=[.0001,.01,1,100,10000],ylabel="Mean objective (log scale)")
        else:
            ax.set(ylim=(.001,100),yticks=[.001,.01,.1,1,10,100])
        ax.yaxis.set_minor_locator(NullLocator())
    save(f,"toy")

def fashion(evaluations,runs):
    f=canvas()
    keys={r["run_key"]:(r["method"],r["seed"]) for r in runs
          if r["study"]=="fashion" and r["learning_rate_or_peak"]==.001}
    curves=defaultdict(dict)
    for r in evaluations:
        if r["run_key"] in keys:
            curves[keys[r["run_key"]]][r["step"]]=r["loss"]
    legend(f)
    a=axis(f,[.08,.215,.45,.605])
    b=axis(f,[.672,.215,.30,.605],grid="x")
    a.axhline(.5,color=MID,ls=(0,(2,2)),lw=.75)
    a.text(1970,.515,"Target 0.50",ha="right",color=MID,fontsize=8)
    for i,(method,c,ls) in enumerate(zip(FM,PALETTE,PATTERNS)):
        traces=[curves[method,s] for s in range(60,65)]
        x=np.arange(100,2001,100)
        y=np.mean([[t[k] for k in x] for t in traces],axis=0)
        a.plot(x,y,c=c,lw=1.5,ls=ls)
        hits=[first_hit(t,.5) for t in traces]
        assert None not in hits
        # Each dot is a seed. Stack equal times vertically to retain ties.
        for k in sorted(set(hits)):
            n=hits.count(k)
            b.scatter([k]*n,i+(np.arange(n)-(n-1)/2)*.185,s=21,
                      color=c,ec="white",lw=.4,zorder=4)
        b.text(735,i,f"{mean(hits):.0f}",color=c,ha="right",va="center",weight="bold")
    a.set(ylabel="Mean validation CE",xlabel="Training updates",xlim=(75,2025),ylim=(.295,.665),
          xticks=[100,500,1000,1500,2000],xticklabels=["100","500","1,000","1,500","2,000"])
    b.set(yticks=[0,1,2],yticklabels=["AdamW","0.999","0.9999"],ylim=(2.46,-.88),
          xlim=(140,750),xticks=[200,300,400,500,600],xlabel="Updates to target")
    b.text(735,-.68,"Mean",ha="right",va="center",fontsize=8,weight="bold")
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y",length=0)
    save(f,"fashion")

def reversal(checkpoints):
    obs={(r["seed"],r["step"],r["method"]):r["full_val_ce"] for r in checkpoints
         if r["study"]=="lm_1.86m" and r["phase"]=="long"}
    x=[5,10,20]
    diffs=np.array([[obs[s,k*1000,LM[2]]-obs[s,k*1000,LM[1]] for k in x] for s in range(50,55)])
    assert np.all(diffs[:,:2]<0) and np.all(diffs[:,2]>0)
    f=canvas()
    ax=axis(f,[.124,.215,.846,.732])
    ax.axhline(0,color=MID,lw=.95,ls=(0,(3,3)))
    for v in diffs:
        ax.plot(x,v,c="#A3B0BC",lw=.85,marker="o",ms=3.2)
    y=diffs.mean(axis=0)
    ax.plot(x,y,color=INK,lw=1.7)
    for k,d,c in zip(x,y,[PURPLE,PURPLE,RED]):
        ax.scatter(k,d,s=36,c=c,ec="white",lw=.75,zorder=4)
        ax.annotate(f"{d:+.3f}".replace("-","−"),(k,d),xytext=(0,10 if d>0 else -18),
                    textcoords="offset points",ha="center",weight="bold",color=c,fontsize=9)
    ax.text(4,.038,"Above zero favors 0.999",color=RED,fontsize=8.4)
    ax.text(20.8,-.049,"Below zero favors 0.9999",ha="right",color=PURPLE,fontsize=8.4)
    ax.text(20.8,-.077,"Gray lines show five paired runs",ha="right",color=MID,fontsize=8)
    ax.set(ylabel="Validation CE difference",xlabel="Training updates",xlim=(3.7,21.3),
           ylim=(-.091,.065),xticks=x,xticklabels=["5,000","10,000","20,000"],
           yticks=[-.08,-.04,0,.04])
    save(f,"reversal")

def language_curves(rows):
    traces=defaultdict(dict)
    for r in rows:
        if r["phase"]=="long" and r["method"] in LM:
            traces[r["method"],r["seed"]][r["step"]]=r["val_loss"]
    return traces

def large(checkpoints,small,big):
    f=canvas()
    a=axis(f,[.117,.20,.375,.636],grid="x")
    b=axis(f,[.59,.20,.387,.636])
    a.set_title("Mean updates to sustained CE ≤ 5",loc="left")
    b.set_title("5.29M final validation CE",loc="left")
    for j,(traces,seeds,label) in enumerate([(small,range(50,55),"1.86M"),(big,range(40,43),"5.29M")]):
        for i,(method,c) in enumerate(zip(LM,PALETTE)):
            hits=[first_hit(traces[method,s],5.) for s in seeds]
            y=i+4.4*j
            if i==0:
                a.text(0,y-.71,label+" parameters",weight="bold",fontsize=8,va="center")
            if all(h is None for h in hits):
                a.text(0,y,f"0 of {len(hits)} reached by 50,000",color=c,va="center",fontsize=8)
                continue
            assert None not in hits
            v=mean(hits)
            a.barh(y,v,color=c,height=.54)
            a.text(v+310,y,f"{v:,.0f}",va="center",color=c,weight="bold",fontsize=7.9)
    a.set(yticks=[0,1,2,4.4,5.4,6.4],yticklabels=["AdamW","0.999","0.9999"]*2,ylim=(7,-1.22),
          xticks=[0,5000,10000,15000],xticklabels=["0","5k","10k","15k"],xlim=(0,19400))
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y",length=0)
    obs={(r["seed"],r["method"]):r["full_val_ce"] for r in checkpoints if r["study"]=="lm_5.29m"
         and r["phase"]=="long" and r["step"]==50000}
    z=np.array([[obs[s,m] for m in LM] for s in [40,41,42]])
    for row in z:
        b.plot(range(3),row,c="#939FAB",lw=1.05)
        b.scatter(range(3),row,c=PALETTE,s=19,ec="white",lw=.4,zorder=3)
    for i,(v,c) in enumerate(zip(z.mean(axis=0),PALETTE)):
        b.plot([i-.105,i+.105],[v,v],lw=2.8,color=c,solid_capstyle="butt",zorder=4)
        b.annotate(f"{v:.3f}",(i,v),xytext=(-8 if i==1 else 0,8),textcoords="offset points",
                   color=c,weight="bold",ha="center",fontsize=8.6)
    b.text(.03,.935,"Gray lines pair seeds",transform=b.transAxes,color=MID,fontsize=8)
    b.text(.03,.817,"Bars show means",transform=b.transAxes,color=MID,fontsize=8)
    b.set(xticks=range(3),xticklabels=["AdamW","0.999","0.9999"],yticks=[4.5,5,5.5,6,6.5,7],
          xlim=(-.27,2.28),ylim=(4.26,7.16))
    save(f,"large")

def stability(big):
    f=canvas()
    legend(f,patterns=["-"]*3,y=1.002)
    for i in [0,1]:
        a=axis(f,[[.09,.216,.407,.54],[.568,.216,.407,.54]][i])
        a.set_title(["All observations (log scale)","Same runs, enlarged below CE 9"][i],loc="left")
        for method,c in zip(LM,PALETTE):
            for seed in [40,41,42]:
                t=big[method,seed]
                x=sorted(t)
                a.plot(np.array(x)/1000,[t[k] for k in x],lw=.85,c=c,alpha=.91)
        if not i:
            a.set_yscale("log")
            a.set(ylim=(3.8,460),yticks=[5,10,30,100,300],yticklabels=["5","10","30","100","300"],
                  ylabel="Diagnostic CE")
            a.yaxis.set_minor_locator(NullLocator())
            t=big[LM[2],40]
            k=max(t,key=t.get)
            a.scatter(k/1000,t[k],c=PURPLE,s=18,zorder=5)
            a.annotate(f"{t[k]:.1f} at {k:,}",(k/1000,t[k]),xytext=(6,-3),
                       textcoords="offset points",color=PURPLE,weight="bold",fontsize=8)
        else:
            a.set(ylim=(4,9),yticks=range(4,10))
        a.set(xlim=(0,50),xticks=[0,10,20,30,40,50],xlabel="Training updates (thousands)")
    save(f,"stability")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,default=HERE.parent/"evidence")
    root=p.parse_args().evidence
    runs=read(root,"runs")
    cp=read(root,"lm_checkpoints")
    small=language_curves(read(root,"lm_1.86m_evaluations"))
    big=language_curves(read(root,"lm_5.29m_evaluations"))
    decay()
    toy(read(root,"toy_evaluations"),runs)
    fashion(read(root,"fashion_evaluations"),runs)
    reversal(cp)
    large(cp,small,big)
    stability(big)

if __name__=="__main__":
    main()
