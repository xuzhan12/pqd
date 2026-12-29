"""Independent replication of the conditional Gaussian overlap Monte Carlo."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from snr_benchmark import transient_edge_overlap as edge, transient_overlap_refined as nominal

OUT=Path("experiments/transient_overlap_replication26_20db")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    seed=8119721
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    t=np.arange(edge.N)/edge.FS
    report=dict(seed=seed,pairs={})
    for a,b,count,fn in ((0,6,4096,nominal.overlap),(1,13,2048,edge.overlap),(18,23,2048,edge.overlap)):
        values=np.asarray([fn(a,rng,t) for _ in range(count)])
        report["pairs"][f"{a}_{b}"]=dict(count=count,risk=float(values.mean()),
                                         se=float(values.std(ddof=1)/math.sqrt(count)))
        print(a,report["pairs"][f"{a}_{b}"],flush=True)
    p=list(report["pairs"].values())
    risk=sum(x["risk"] for x in p)*2/26
    se=np.linalg.norm([x["se"] for x in p])*2/26
    report.update(floor=risk,se=se,estimated_optimistic_ceiling=1-risk,
                  upper_95_one_sided=1-risk+1.645*se)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
