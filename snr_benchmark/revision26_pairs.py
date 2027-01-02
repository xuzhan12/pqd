"""Recompute validation tradeoffs and aggregate matched new samples."""
from snr_benchmark.revision26 import out, fh, ctr, final, paired
import json, math
import numpy as np
import torch
data=json.loads((out/'results.json').read_text())
rows=[data['split'+str(k)] for k in fh.BLIND]
summary={}
for name in ['dscnn','direct','peak_magnitude','paired_magnitude']:
    n=sum(r[name][0][0] for r in rows)
    a,b=[sum(r[name][1][j] for r in rows) for j in [0,1]]
    assert n==sum(r['base'][0] for r in rows)+a-b
    summary[name]=[n,a,b,min(1,2*sum(math.comb(a+b,j) for j in range(min(a,b)+1))/2**(a+b))]
with torch.no_grad():
    for split in ['val','test']:
        x,y=fh.records(split)
        z=np.load(ctr.OUT/f'{split}.npz')
        np.testing.assert_array_equal(z['y_true'],y)
        old=z['paired_complex']
        m=np.isin(old,[0,6])
        score=torch.cat([final.first.evidence(v.cuda(),0) for v in torch.from_numpy(x[m,:1280]).split(24)]).cpu().numpy()
        assert np.isfinite(score).all()
        summary[split]=dict(n=int(m.sum()),correct=int(sum(old[m]==y[m])),cuts={str(c):paired(y[m],np.where(score>c,6,0),old[m])[:2] for c in (-.5,0,.5)})
print(summary)
(out/'paired.json').write_text(json.dumps(summary,indent=2))
