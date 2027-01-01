"""Summarize paired short-window runs, then measure synchronized batch-one latency."""
import csv
import json
import platform
import time
import numpy as np
import torch
from torch import nn
from .supplement_base import OUT,BASE,build_model,fh,pipeline,final
from .supplement_network import Backbone
from .supplement_signal import write

def summarize():
    rows=[]
    pairs=[]
    history=[]
    recall=[]
    for seed in [42,43,44]:
        pred={}
        for group in 'ABCD':
            folder=OUT/f'C2_{group}_{seed}'
            m=json.loads((folder/'metrics.json').read_text())
            with np.load(folder/'predictions.npz') as z:
                if group=='A':
                    y=z['y_true']
                np.testing.assert_array_equal(y,z['y_true'])
                pred[group]=z['y_pred']
            assert len(y)==7800 and np.isclose((pred[group]==y).mean(),m['test_accuracy'])
            rows.append(dict(group=group,seed=seed,correct=int(sum(pred[group]==y)),
                **{k:m[k] for k in ['n_parameters','epochs_run','best_epoch','best_val_accuracy','test_accuracy','test_macro_f1']}))
            for i,value in enumerate(m['test_per_class_accuracy']):
                recall.append(dict(group=group,seed=seed,label=i,recall=value))
            history.extend(dict(group=group,seed=seed,**epoch) for epoch in m['history'])
        for a,b in ['AC','BC','CD']:
            u,v=pred[a]==y,pred[b]==y
            pairs.append(dict(seed=seed,comparison=a+b,gained=sum(v&~u),lost=sum(u&~v),net=int(v.sum()-u.sum())))
    write('C2.csv',rows)
    write('C2_pairs.csv',pairs)
    write('C2_recall.csv',recall)
    write('C2_history.csv',history)
    stats=[]
    for group in 'ABCD':
        r=dict(group=group)
        for key in ['test_accuracy','test_macro_f1']:
            values=[v[key] for v in rows if v['group']==group]
            r[key]=np.mean(values)
            r[key+'_sd']=np.std(values,ddof=1)
        stats.append(r)
    write('C2_means.csv',stats)

def macs(net,run):
    counts=[]
    def add(layer,x,y):
        counts.append(y.numel()*layer.weight[0].numel())
    hooks=[m.register_forward_hook(add) for m in net.modules() if isinstance(m,(nn.Linear,nn.Conv1d,nn.Conv2d))]
    run(0)
    for hook in hooks:
        hook.remove()
    return sum(counts)

def measure(label,run,params='',ops=''):
    for i in range(50):
        run(i)
    result=[]
    raw=[]
    for repeat in range(3):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for i in range(1000):
            torch.cuda.synchronize()
            begin=time.perf_counter_ns()
            run(i)
            torch.cuda.synchronize()
            times.append((time.perf_counter_ns()-begin)/1e6)
        row=dict(model=label,repeat=repeat+1,params=params,MACs=ops,p50_ms=np.median(times),
                 p95_ms=np.percentile(times,95),peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        result.append(row)
        raw.append(times)
        print(row,flush=True)
    np.save(OUT/f'latency_{label}.npy',raw)
    return result

@torch.no_grad()
def timed():
    torch.cuda.set_per_process_memory_fraction(.83)
    x,y=fh.records('test')
    order=np.random.default_rng(26013).permutation(len(y))[:1000]
    np.save(OUT/'timing_ids.npy',order)
    data=np.ascontiguousarray(x[order])
    rows=[]
    for group in 'ABCD':
        net=Backbone(group).cuda().eval()
        ck=torch.load(OUT/f'C2_{group}_42/best.pt',map_location='cpu',weights_only=True)
        net.load_state_dict(ck['model'])
        z=(torch.from_numpy(data[:,:1280]).cuda()-ck['mean'])/ck['std']
        # Exclude the precomputed input cache from peak model memory.
        lo,hi=net.frontend(z[:1])
        low=torch.empty((1000,*lo.shape[1:]),device='cuda')
        high=torch.empty((1000,*hi.shape[1:]),device='cuda')
        for j in range(0,1000,50):
            low[j:j+50],high[j:j+50]=net.frontend(z[j:j+50])
        def forward(i):
            return net.classify(low[i:i+1],high[i:i+1])
        params=sum(p.numel() for p in net.parameters())
        ops=macs(net,forward)
        result=measure(group,forward,params,ops)
        for v in result:
            v['peak_MiB']-=sum(t.numel()*t.element_size() for t in (low,high,z,lo,hi))/2**20
        rows.extend(result)
        del low,high,z,lo,hi,net
        write('C3.csv',rows)
    net=build_model('dual_spectral_bands',26).cuda().eval()
    ck=torch.load(BASE/'best.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(ck['model'])
    def short(i):
        w=torch.from_numpy(data[i:i+1,:1280]).cuda()
        return net((w-ck['mean'])/ck['std'])['logits'].argmax(1).item()
    rows.extend(measure('short',short,sum(p.numel() for p in net.parameters()),macs(net,short)))
    write('C3.csv',rows)
    del net
    full=pipeline()
    def run(i):
        return full(data[i:i+1])[0]
    ref=np.load(final.OUT/'test.npz')['y_pred'][order]
    actual=np.array([run(i) for i in range(1000)])
    print('batch differences',sum(ref!=actual),flush=True)
    np.savez(OUT/'batch_check.npz',ref=ref,actual=actual)
    rows.extend(measure('full',run))
    write('C3.csv',rows)
    (OUT/'C3_env.json').write_text(json.dumps(dict(device=torch.cuda.get_device_name(),cpu=platform.processor(),
        torch=torch.__version__,cuda=torch.version.cuda,batch=1,precision='fp32',sample_seed=26013,
        batch_differences=int(sum(ref!=actual)),warmup=50,repeats=3,count=1000),indent=2))
if __name__=='__main__':
    summarize()
    timed()
