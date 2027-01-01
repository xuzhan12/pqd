"""Render the central portions of the two mismatch scans; CSVs contain the full ranges."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder=Path(__file__).parent
def read(name):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))
mains=read("mains.csv")
tones=read("tones.csv")
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                     "font.size":8.5,"axes.spines.right":False,"axes.spines.top":False,
                     "axes.unicode_minus":False})
fig,axes=plt.subplots(1,2,figsize=(6.1,2.8))
for bg,name,col,mark,ls in [("0","正常背景","#18777a","o","-"),("4","含谐波背景","#ac6248","x","--")]:
    part=sorted((float(r["actual_hz"]),100*int(r["fp"])/int(r["n"])) for r in mains
                if r["background"]==bg and 49.9<=float(r["actual_hz"])<=50.1)
    axes[0].plot(*zip(*part),ls,color=col,marker=mark,markersize=4,label=name)
    part=[r for r in tones if r["background"]==bg and abs(float(r["offset"]))<=1]
    xy=[]
    for offset in sorted({float(r["offset"]) for r in part}):
        rows=[r for r in part if float(r["offset"])==offset]
        xy.append((offset,100*sum(int(r["tp"]) for r in rows)/sum(int(r["n"]) for r in rows)))
    axes[1].plot(*zip(*xy),ls,color=col,marker=mark,markersize=4)
for ax,xlabel,ylabel,title in zip(axes,["实际工频（Hz）","间谐波频偏（Hz）"],["调幅误报率（%）","间谐波检出率（%）"],
                                 ["（a）固定半周模板","（b）固定候选频率行"]):
    ax.set(xlabel=xlabel,ylabel=ylabel,title=title,ylim=(-4,104))
    ax.grid(axis="y",alpha=.2)
axes[0].set_xticks([49.9,49.95,50,50.05,50.1],["49.90","49.95","50.00","50.05","50.10"])
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc="lower center",frameon=False)
fig.subplots_adjust(left=.1,right=.98,wspace=.33,top=.86,bottom=.31)
fig.savefig(folder/"mismatch.png",dpi=350)
