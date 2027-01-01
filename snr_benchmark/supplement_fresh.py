"""Check locked checkpoints on new waveforms without parameter selection."""
import numpy as np
import torch
from sklearn.metrics import f1_score
from .supplement_base import OUT, fh, sha256, pipeline
from .supplement_network import Backbone
from .supplement_signal import write

@torch.no_grad()
def verify():
    torch.cuda.set_per_process_memory_fraction(.83)
    seed=8251037
    x,y=fh.records(seed)
    rows=[]
    predictions={'labels':y}
    digest=sha256(x)
    for group in 'ABCD':
        model=Backbone(group).cuda().eval()
        for train_seed in [42,43,44]:
            ck=torch.load(OUT/f'C2_{group}_{train_seed}/best.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(ck['model'])
            data=(torch.from_numpy(x[:,:1280]).cuda()-ck['mean'])/ck['std']
            pred=torch.cat([model(batch).argmax(1) for batch in data.split(128)]).cpu().numpy()
            predictions[f'{group}_{train_seed}']=pred
            rows.append(dict(wave_seed=seed,wave_hash=digest,group=group,training=train_seed,n=len(y),
                correct=sum(pred==y),accuracy=np.mean(pred==y),macro_f1=f1_score(y,pred,average='macro')))
            print(group,train_seed,rows[-1]['correct'],flush=True)
    pred=pipeline()(x)
    predictions['full']=pred
    rows.append(dict(wave_seed=seed,wave_hash=digest,group='full',training=42,n=len(y),
        correct=sum(pred==y),accuracy=np.mean(pred==y),macro_f1=f1_score(y,pred,average='macro')))
    np.savez_compressed(OUT/'fresh.npz',**predictions)
    write('fresh.csv',rows)
    print('full',rows[-1]['correct'],flush=True)
if __name__=='__main__':
    verify()
