import sys, json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from snr_benchmark import paired_fhscst as tr
import numpy as np
import torch
cuts={}; rows=[]
for name in ('val','test'):
 x,y=tr.records(name);idx=np.flatnonzero(np.isin(y,[0,4,5,15])); truth=np.isin(y[idx],[5,15])
 for blocks in (4,8,12):
  w=torch.from_numpy(x[idx,tr.ctx.N:blocks*tr.ctx.N])
  v=torch.cat([tr.row_scores(z.cuda()) for z in w.split(48)]).cpu().numpy()[:,:,0]
  for j,mode in enumerate(tr.MODES):
   for target in (.01,.05):
    k=blocks,j,target
    if name=='val':cuts[k]=float(np.quantile(v[~truth,j],1-target,method='higher'))
    p=v[:,j]>cuts[k]
    rows.append([name,blocks,mode,target,cuts[k],int(sum(p&~truth)),int(sum(p&truth))])
out=Path('experiments/fhscst_detection26_20db');out.mkdir(parents=True,exist_ok=True);(out/'metrics.json').write_text(json.dumps(rows))
