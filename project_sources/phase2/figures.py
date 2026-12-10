import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from phase2.common import PH,PLAN,read,lines
sys.path.insert(0,str(PH/".plot"))
os.environ["MPLCONFIGDIR"]=str(PH/".plot-cache"/"mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS=dict(E0="#6b7280",E1="#303948",E2="#108167",E3="#b96a18",E4="#395ca8",E5="#9768a3",E6="#c74242")

def save(fig,name):
    fig.tight_layout()
    fig.savefig(PH/"figures"/(name+".png"),dpi=175,bbox_inches="tight")
    plt.close(fig)

def render(data,agg,timing):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"axes.axisbelow":True,
                         "grid.alpha":.2,"font.size":10,"figure.figsize":(8.1,4.4)})
    test=[r for r in agg if r["split"]=="test"]
    vals={r["method"]:r for r in agg if r["split"]=="validation"}
    fig,ax=plt.subplots()
    x=np.arange(len(test))
    heights=[r["accuracy_pct"] for r in test]
    ax.bar(x,heights,color=[COLORS[r["method"]] for r in test],width=.67)
    ax.errorbar(x,heights,yerr=[r["accuracy_pct_sd"] or 0 for r in test],fmt="none",ecolor="#17212d",capsize=3)
    ax.set(xticks=x,xticklabels=[r["method"]+"\n"+r["name"] for r in test],ylabel="Official test accuracy (%)",title="GSM8K accuracy on 1,319 questions")
    ax.tick_params(axis="x",labelsize=8);save(fig,"accuracy")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for method in ["E2","E3","E4","E5","E6"]:
        arr=[]
        for r in data:
            if r["method"]==method and r["split"]=="validation":
                arr.append([s["loss"] for s in lines(PH/"runs"/r["model_run"]/"steps.jsonl")])
        a=np.array(arr);ax=axes[0 if method in ("E2","E3") else 1]
        # Display a five-update trailing mean; all raw losses are retained.
        means=np.array([np.convolve(v,np.ones(5)/5,mode="valid") for v in a])
        steps=np.arange(5,5+means.shape[1])
        ax.plot(steps,means.mean(0),label=method,color=COLORS[method]);ax.fill_between(steps,means.min(0),means.max(0),color=COLORS[method],alpha=.11)
    for ax,title in zip(axes,["Cross entropy","Reverse KL"]):
        ax.set(xlabel="Optimizer update",ylabel="Training loss",title=title+" (5-update mean)");ax.legend()
    save(fig,"convergence")
    fig,ax=plt.subplots()
    for method in list(COLORS)[2:]:
        v=vals[method];ax.plot([0,v["standalone_train_h"]],[vals["E0"]["accuracy_pct"],v["accuracy_pct"]],"o--",color=COLORS[method],label=method)
        subset=[r for r in data if r["method"]==method and r["split"]=="validation"]
        ax.scatter([r["standalone_train_h"] for r in subset],[r["accuracy_pct"] for r in subset],s=17,color=COLORS[method],alpha=.5)
    ax.legend();ax.set(xlabel="Cumulative standalone training cost (logical NPU-h)",ylabel="Validation accuracy (%)",title="Initial and final validation endpoints (200 questions)")
    save(fig,"validation_cost")
    groups={"fixed_generation":"Fixed generation","online_generation":"Online generation","offline_teacher":"Teacher scoring","teacher_forward":"Teacher scoring",
            "target_read":"Target file I/O","target_write":"Target file I/O","data":"Data","student_forward":"Student forward","loss":"Loss / diagnostics",
            "backward":"Backward","optimizer":"Optimizer","checkpoint":"Checkpoint"}
    methods=list(COLORS)[2:]
    stages=defaultdict(lambda:defaultdict(float))
    for r in timing:
        if r["kind"]=="train" and r["period"]=="all" and r["stage"] in groups:
            stages[r["method"]][groups[r["stage"]]]+=r["seconds"]/vals[r["method"]]["n_seeds"]
    stages["E4"]["Shared E3 generation"]=sum(r["shared_teacher_generation_h"] for r in data if r["method"]=="E4" and r["split"]=="validation")*3600/vals["E4"]["n_seeds"]
    fig,ax=plt.subplots(figsize=(9.4,4.5));bottom=np.zeros(len(methods))
    labels=list(dict.fromkeys(list(groups.values())+["Shared E3 generation"]))
    for i,key in enumerate(labels):
        v=np.array([stages[m][key] for m in methods])
        ax.bar(methods,v,bottom=bottom,label=key,color=plt.cm.tab20(i/max(1,len(labels)-1)));bottom+=v
    ax.legend(loc="upper left",bbox_to_anchor=(1.01,1),fontsize=8)
    ax.set(ylabel="Seconds per training run (mean)",title="Measured training stages, including attributed shared generation");save(fig,"stages")
    fig,ax=plt.subplots()
    ax.bar(methods,[vals[m]["train_peak_gib"] for m in methods],color=[COLORS[m] for m in methods])
    ax.set(ylabel="Peak allocated memory (GiB)",title="Maximum allocator usage during training (seed mean)");save(fig,"peak_memory")
    fig,ax=plt.subplots()
    for r in [s for s in data if s["split"]=="test" and s["method"] in methods]:
        ax.scatter(r["standalone_train_h"],r["accuracy_pct"],color=COLORS[r["method"]],s=28,alpha=.55)
    for r in test:
        if r["method"] in methods:
            ax.plot(r["standalone_train_h"],r["accuracy_pct"],"D",color=COLORS[r["method"]],label=r["method"])
    ax.legend();ax.set(xlabel="Standalone training cost (logical NPU-h)",ylabel="Official test accuracy (%)",title="Accuracy and training cost (dots: seeds, diamonds: means)");save(fig,"accuracy_cost")
