"""Draw C4 from the saved coordinates without recomputing an embedding."""
import csv
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out=Path(__file__).resolve().parents[1]/'experiments/c4_features26'
z=np.load(out/'embedding.npz')
y=z['y']
pred=z['pred']
with np.load(Path(os.environ['PQD_ROOT'])/'experiments/frozen_fractional26_20db/test.npz') as ref:
    np.testing.assert_array_equal(ref['y_true'],y)
    full=ref['y_pred']
    assert sum(full==y)==7773
stats=list(csv.DictReader((out/'neighborhood.csv').open()))
check=list(csv.DictReader((out/'sensitivity.csv').open()))
for r in check:
    if r['k']=='15':
        v=next(s for s in stats if s['stage']==r['stage'] and s['class_id']=='-1')
        assert abs(float(r['agreement'])-float(v['same_label_15nn_192d']))<1e-10
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':8,'pdf.fonttype':42,'axes.unicode_minus':False})
names='正常 暂降 暂升 中断 谐波 调幅 振荡 脉冲 缺口 间谐波 降谐 升调 断脉 降振 升缺 谐调 谐间 调缺 降谐调 升谐振 断调脉 降缺间 谐调缺 降谐调振 升谐缺间 断谐调脉'.split()
palette=['#586578','#2669ba','#df6d25','#24936b','#984693','#b89e15','#c23a48','#00a3bc','#78533b','#635aca',
         '#9fbe47','#b46c90','#006052','#5ca8ea','#95560b','#984df0','#0987a4','#8494ae','#cf413c','#007289',
         '#c48124','#27815a','#4a4b95','#944559','#c85b97','#61812f']
def axes_grid(height,bottom):
    fig,axes=plt.subplots(2,2,figsize=(7.05,height))
    fig.subplots_adjust(left=.025,right=.975,top=.937,bottom=bottom,wspace=.08,hspace=.23)
    for a in axes.flat:
        a.set_xticks([])
        a.set_yticks([])
        a.set_facecolor('#fbfcfd')
        for s in a.spines.values():
            s.set_color('#d6dfe6')
            s.set_linewidth(.55)
    return fig,axes
def export(fig,name):
    fig.canvas.draw()
    skill=Path.home()/'.codex/skills/nature-figure/scripts'
    if skill.exists():
        sys.path.insert(0,str(skill))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=out/(name+'_alignment.json'))
    fig.savefig(out/(name+'.pdf'))
    fig.savefig(out/(name+'.png'),dpi=450)
    fig.savefig(out/(name+'_preview.png'),dpi=125)
    plt.close(fig)

fig,axes=axes_grid(7.85,.236)
order=np.random.default_rng(42).permutation(len(y))
markers=['o','^','s']
for i,(a,key,title) in enumerate(zip(axes.flat,['low','high','weighted','head'],['低频分支','高频分支','注意力加权后','分类头前'])):
    xy=z[key]
    val=next(float(r['agreement']) for r in check if r['stage']==key and r['k']=='15')
    a.set_title(f'({chr(97+i)})  {title}',loc='left',fontsize=9.2,color='#153c54',weight='bold')
    a.set_title(f'同类近邻占比  {val:.2%}',loc='right',fontsize=7.4,color='#285b67')
    for j,mark in enumerate(markers):
        idx=order[np.minimum(y[order]//10,2)==j]
        a.scatter(*xy[idx].T,c=np.array(palette)[y[idx]],s=2.8,marker=mark,linewidths=0,alpha=.68,rasterized=True)
handles=[Line2D([],[],ls='',marker=markers[i//10],color=c,ms=4,label=f'{i:02}  {names[i]}') for i,c in enumerate(palette)]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.045),ncol=6,frameon=False,
           columnspacing=1,handlelength=.8,handletextpad=.4,fontsize=7.3)
fig.text(.5,.017,'各图独立降维，点色按真实类别标记。占比由原始 192 维特征的 15 个最近邻计算。',ha='center',fontsize=7.4)
export(fig,'C4_layers')
fig,axes=axes_grid(6.7,.108)
xy=z['head']
records=[]
for i,(a,(u,v,base,extra)) in enumerate(zip(axes.flat,[(0,9,'正常','间谐波'),(4,16,'谐波','谐波＋间谐波'),(0,6,'正常','振荡'),(1,13,'暂降','暂降＋振荡')])):
    a.scatter(*xy.T,c='#d5dce2',s=1.9,linewidths=0,rasterized=True)
    for k,c,m in [(u,'#126c88','o'),(v,'#cf5429','^')]:
        a.scatter(*xy[y==k].T,c=c,s=7,marker=m,alpha=.8,linewidths=0,rasterized=True)
    def counts(p):
        return [int(sum((y==u)&(p==v))),int(sum((y==v)&(p==u)))]
    early,late=counts(pred),counts(full)
    records.append([u,v,*early,*late])
    a.set_title(f'({chr(97+i)})  {base} 与 {extra}',loc='left',fontsize=9,color='#153c54',weight='bold')
    a.text(.035,.035,f'双向错分   {sum(early)} → {sum(late)} 条',transform=a.transAxes,fontsize=7.8,
           bbox=dict(facecolor='white',alpha=.93,edgecolor='none',pad=2))
fig.legend(handles=[Line2D([],[],ls='',marker=m,color=c,ms=5,label=s) for m,c,s in [('o','#126c88','前一类'),('^','#cf5429','后一类'),('o','#d5dce2','其余类别')]],loc='lower center',bbox_to_anchor=(.5,.035),ncol=3,frameon=False)
fig.text(.5,.017,'四图共用短窗分类头前的坐标。错分数按短窗网络 → 完整系统排列，每对共 600 条。',ha='center',fontsize=7.4)
export(fig,'C4_pairs')
with (out/'paired_errors.csv').open('w',newline='') as f:
    csv.writer(f).writerows([['a','b','short_a_to_b','short_b_to_a','full_a_to_b','full_b_to_a'],*records])
