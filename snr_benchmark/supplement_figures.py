"""Publish paired measurements with absolute amplitude and Wilson intervals."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
out=Path(__file__).resolve().parents[1]/'experiments/supplement26'
for b in (4,12):
    z=np.load(out/f'S1_{b}.npz')
    freq=z['hz']
    fig,axes=plt.subplots(5,5,figsize=(13,9),sharex=True,sharey=True,layout='constrained')
    norm=Normalize(-65,0)
    for i,name in enumerate(['STFT','Morlet CWT','标准 S 变换','FHSCST（窗长换算）','同步残差候选行']):
        for j,label in enumerate(['正常','调幅','间谐波','谐波叠加调幅','谐波叠加间谐波']):
            ax=axes[i,j]
            a=z['maps'][i,j]
            t=.3+np.arange(a.shape[-1])*.05
            db=20*np.log10(np.maximum(a,1e-8))
            if i<3:
                ax.pcolormesh(t,freq,db,cmap='viridis',norm=norm,shading='nearest')
            else:
                ax.set_facecolor('#edf1f3')
                for k in np.where(np.isfinite(a[:,0]))[0]:
                    ax.scatter(t,np.full_like(t,freq[k]),c=db[k],s=12 if b==4 else 6,marker='s',norm=norm,cmap='viridis',linewidths=0)
            ax.set_ylim(15,355)
            ax.set_yticks([50,150,250,325])
            if j==0: ax.set_ylabel(name+'\n频率 / Hz')
            if i==0: ax.set_title(label)
            if i==4: ax.set_xlabel('时间 / s')
    fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=axes,label='幅值 / dB（参考 1 p.u.）',shrink=.75)
    fig.savefig(out/f'S1_{b}.png',dpi=240)
    plt.close(fig)
def interval(k,n):
    p=k/n
    q=1.96**2/n
    half=1.96*np.sqrt(p*(1-p)/n+q/(4*n))
    return [round(100*v,4) for v in [p,(p+q/2-half)/(1+q),(p+q/2+half)/(1+q)]]
data=list(csv.DictReader((out/'S2.csv').open()))
with (out/'S2_summary.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['dB','s','target','method','TP','FP','TPR_pct','TPR_lo','TPR_hi','FPR_pct','FPR_lo','FPR_hi'])
    for row in data:
        if row['split']!='test' or row['freq']!='0' or row['harmonic']!='0':continue
        key=['db','seconds','target','method']
        group=[v for v in data if v['split']=='test' and v['freq']=='0' and all(v[k]==row[k] for k in key)]
        tp,fp,pos,neg=[sum(int(v[k]) for v in group) for k in ['tp','fp','positive','negative']]
        assert pos==neg==600
        w.writerow([row[k] for k in key]+[tp,fp]+interval(tp,pos)+interval(fp,neg))
