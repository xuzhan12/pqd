"""C4: matched 20 dB feature geometry of the archived 0.2 s classifier."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import scipy
import sklearn
import torch
from sklearn.manifold import TSNE
from .supplement_base import BASE, META, ROOT, DEFAULT_DATA_DIR, noisy_split, sha256, build_model

OUT = ROOT / 'experiments/c4_features26'
OUT.mkdir(exist_ok=True)
LAYERS = ('low','high','weighted','head')

@torch.no_grad()
def extract():
    x,y = noisy_split(DEFAULT_DATA_DIR,'test','20dB',42)
    assert sha256(x) == META['data_sha256']['test']
    assert np.all(np.bincount(y)==300) and len(y)==7800
    ck = torch.load(BASE/'best.pt',map_location='cpu',weights_only=True)
    net = build_model('dual_spectral_bands',26).eval().cuda()
    net.load_state_dict(ck['model'])
    store = {key:[] for key in LAYERS}
    pred = []
    for v in torch.from_numpy(x).split(128):
        lo,hi = net.frontend((v.cuda()-ck['mean'])/ck['std'])
        low = net.low(lo)[0]
        high = net.high(hi)[0]
        weighted = net.fusion(low,high)[0]
        head = net.fusion_fc(weighted)
        pred.append(net.final_cls(head).argmax(1).cpu().numpy())
        for key,z in zip(LAYERS,[low,high,weighted,head]):
            store[key].append(z.cpu().numpy())
    pred = np.concatenate(pred)
    with np.load(BASE/'predictions.npz') as ref:
        np.testing.assert_array_equal(ref['y_true'],y)
        np.testing.assert_array_equal(ref['y_pred'],pred)
    assert (pred==y).sum()==7026
    return {k:np.concatenate(v) for k,v in store.items()},y,pred

def agreement(features,y,k=15):
    z=torch.as_tensor(features,device='cuda',dtype=torch.float64)
    labels=torch.as_tensor(y,device='cuda')
    rates=[]
    for start in range(0,len(z),512):
        dist=torch.cdist(z[start:start+512],z)
        dist[:,start:start+len(dist)].fill_diagonal_(float('inf'))
        ids=dist.topk(k,largest=False).indices
        rates.append((labels[ids]==labels[start:start+len(ids),None]).double().mean(1))
    return torch.cat(rates).cpu().numpy()

def main():
    features,y,pred=extract()
    print('verified',len(y),sum(pred==y),flush=True)
    info=dict(model=META['model'],epoch=META['best_epoch'],classes=META['class_names'],
              x_sha256=META['data_sha256']['test'],y_sha256=sha256(y),
              weights_sha256=hashlib.sha256((BASE/'best.pt').read_bytes()).hexdigest(),
              device=torch.cuda.get_device_name(),torch=torch.__version__,numpy=np.__version__,
              scipy=scipy.__version__,sklearn=sklearn.__version__,n=len(y),correct=int(sum(pred==y)))
    np.savez_compressed(OUT/'features.npz',y=y,pred=pred,**features)
    coords={}
    rows=[]
    for key,z in features.items():
        assert z.shape==(7800,192) and np.isfinite(z).all()
        rates=agreement(z,y)
        print(key,'original',rates.mean(),flush=True)
        tsne=TSNE(n_components=2,perplexity=30,init='pca',random_state=42,learning_rate='auto',n_iter=1000,n_jobs=4)
        xy=tsne.fit_transform(z)
        assert np.isfinite(xy).all()
        coords[key]=xy
        info[key]=dict(kl=float(tsne.kl_divergence_),n_iter=int(tsne.n_iter_),sha256=sha256(z))
        projected=agreement(xy,y)
        for i in [-1,*range(26)]:
            use=np.ones(len(y),bool) if i<0 else y==i
            rows.append([key,i,'overall' if i<0 else META['class_names'][i],sum(use),
                         rates[use].mean(),projected[use].mean(),(pred[use]==y[use]).mean()])
        print(key,'2D',projected.mean(),flush=True)
        np.savez(OUT/'embedding.npz',y=y,pred=pred,**coords)
    with (OUT/'neighborhood.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['stage','class_id','class','n','same_label_15nn_192d','same_label_15nn_2d','short_classifier_recall'],*rows])
    (OUT/'metadata.json').write_text(json.dumps(info,indent=2))
    np.savetxt(OUT/'coordinates.csv',np.column_stack([np.arange(len(y)),y,pred,*coords.values()]),
               delimiter=',',fmt=['%d']*3+['%.8g']*8,comments='',
               header='test_index,label,prediction,'+','.join(k+'_'+v for k in LAYERS for v in 'xy'))

if __name__=='__main__':
    main()
