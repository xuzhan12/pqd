from pathlib import Path
import csv
import numpy as np

out=Path(__file__).resolve().parents[1]/'experiments/c4_features26'
data=np.load(out/'features.npz')
y=data['y']
pred=data['pred']
rows=[]
pairs=[]
for name in ['low','high','weighted','head']:
    z=data[name].astype(np.float64)
    ids=[]
    # Independent CPU squared-distance evaluation of the original feature spaces.
    norms=(z*z).sum(1)
    for i in range(0,len(y),256):
        d=norms[None,:]+norms[i:i+256,None]-2*(z[i:i+256]@z.T)
        np.fill_diagonal(d[:,i:i+len(d)],np.inf)
        ids.append(d.argsort(axis=1)[:,:30])
    neighbors=y[np.vstack(ids)]
    for k in [5,15,30]:
        rows.append([name,k,np.mean(neighbors[:,:k]==y[:,None])])
    for a,b in [(0,6),(0,9),(4,15),(4,16),(1,13),(18,23)]:
        for src,dst in [(a,b),(b,a)]:
            pairs.append([name,src,dst,int(sum(y==src)),np.mean(neighbors[y==src,:15]==dst),
                          int(((pred==dst)&(y==src)).sum())])
with (out/'sensitivity.csv').open('w',newline='') as f:
    csv.writer(f).writerows([['stage','k','agreement'],*rows])
with (out/'pair_detail.csv').open('w',newline='') as f:
    csv.writer(f).writerows([['stage','from','to','n','neighbor_fraction','short_confusions'],*pairs])
print(rows)
print(pairs[-12:])
