"""Supplementary diagnostics at common FPR, distinct from validation-fixed results."""
import numpy as np
from sklearn.metrics import roc_curve,roc_auc_score
from .supplement_signal import METHODS,OUT,write
rows=[]
for db in [20,30,40,0]:
    for b in (4,12):
        z=np.load(OUT/f'S2_test_{db}_{b}.npz')
        y=z['labels']
        for j,name in enumerate(METHODS):
            a=z['scores'][:,j]
            for target,positive,v in [('AM',[5,15],a[:,0]),('tone',[9,16],a[:,1:].max(1))]:
                use=np.isin(y,[0,4,*positive])
                t=np.isin(y[use],positive)
                fpr,tpr,_=roc_curve(t,v[use],drop_intermediate=False)
                rows.append(dict(db=db or 'clean',seconds=b/5,method=name,target=target,
                    tpr_at_most_1pct=tpr[fpr<=.01].max(),partial_auc_standardized_5pct=roc_auc_score(t,v[use],max_fpr=.05)))
write('S2_roc.csv',rows)
