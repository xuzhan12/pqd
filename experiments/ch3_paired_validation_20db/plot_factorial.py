"""Plot the test rows in factorial.csv at the three fixed observation lengths."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).parent
with (folder/"factorial.csv").open() as handle:
    cases = {(r["seconds"], r["mode"]): r for r in csv.DictReader(handle) if r["split"]=="test"}
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                     "font.size":9,"axes.spines.top":False,"axes.spines.right":False})
fig, axes = plt.subplots(1,3,figsize=(6.1,2.65),sharey=True)
for ax, seconds in zip(axes, ("0.8","1.6","2.4")):
    for policy,label,color,mark in (("gate","谱峰门控","#995338","s"),("fixed","固定候选行","#146b75","o")):
        rows=[cases[seconds,f"{source}_{policy}"] for source in ("raw","residual")]
        ax.plot([0,1],[100*int(r["tp"])/int(r["positive"]) for r in rows],
                color=color,marker=mark,linewidth=1.8,markersize=5,label=label)
    ax.set(xlim=(-.15,1.15),ylim=(-4,105),xticks=[0,1],xticklabels=["原波形","同步残差"],title=seconds+" s")
    ax.grid(axis="y",alpha=.2)
axes[0].set_ylabel("测试检出率（%）")
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",frameon=False,ncol=2)
fig.subplots_adjust(left=.11,right=.98,top=.85,bottom=.29,wspace=.22)
fig.savefig(folder/"factorial.png",dpi=400)
