"""Fixed-seed, matched dual-branch ablations and original training trajectory."""
import csv
import json
import torch
from torch import nn
from .supplement_base import BASE, META, OUT, build_model, DEFAULT_DATA_DIR, noisy_split, sha256
from .train_eval import Recipe, train_and_evaluate, seed_everything

class Backbone(nn.Module):
    cudnn_benchmark=False
    def __init__(self,group):
        super().__init__()
        net=build_model('dual_spectral_bands',26)
        net.low.cls=None
        self.frontend=net.frontend
        self.low=None if group=='B' else net.low
        self.high=None if group=='A' else net.high
        self.fusion=net.fusion if group=='D' else None
        self.head=nn.Sequential(net.fusion_fc,net.final_cls)

    def classify(self,lo,hi):
        if self.high is None:
            z=self.low(lo)[0]
        elif self.low is None:
            z=self.high(hi)[0]
        else:
            a,b=self.low(lo)[0],self.high(hi)[0]
            z=self.fusion(a,b)[0] if self.fusion else (a+b)/2
        return self.head(z)

    def forward(self,x):
        return self.classify(*self.frontend(x))

def c1():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    hist=META['history']
    assert len(hist)==79 and max(hist,key=lambda a:a['val_accuracy'])['epoch']==64
    with (OUT/'C1.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=hist[0].keys())
        w.writeheader()
        w.writerows(hist)
    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for i,key,name,color in [(0,'train_loss','训练损失','#1d547c'),(1,'train_accuracy','训练准确率','#1d547c'),(1,'val_accuracy','验证准确率','#c05b31')]:
        ax=axes[i]
        ax.plot([a['epoch'] for a in hist],[a[key]*(100 if i else 1) for a in hist],color=color,label=name)
        ax.set(xlabel='训练轮次',ylabel='准确率（%）' if i else '损失')
    for ax in axes:
        ax.axvline(64,color='#218276',ls='--',label='最佳验证轮次 64')
        ax.legend(frameon=False)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'C1.png',dpi=300)
    print('C1',hist[63],flush=True)

def c2():
    torch.cuda.set_per_process_memory_fraction(.83)
    splits={k:noisy_split(DEFAULT_DATA_DIR,k,'20dB',42) for k in ['train','val','test']}
    hashes={k:sha256(a[0]) for k,a in splits.items()}
    assert hashes==META['data_sha256']
    for seed in (42,43,44):
        for group in 'ABCD':
            folder=OUT/f'C2_{group}_{seed}'
            if (folder/'metrics.json').exists() and (folder/'best.pt').exists():
                continue
            seed_everything(seed)
            model=Backbone(group)
            recipe=Recipe(**dict(META['recipe'],seed=seed,aux_cls_weight=0.))
            info=dict(label=group,condition='20dB',class_names=META['class_names'],data_sha256=hashes)
            metrics=train_and_evaluate(model,splits,recipe,folder,info,device='cuda',record_val_loss=True)
            print('C2',group,seed,metrics['test_accuracy'],flush=True)
            del model
            torch.cuda.empty_cache()

if __name__=='__main__':
    c1()
    c2()

