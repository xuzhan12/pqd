"""Verify all evaluation-waveform hashes against the original frozen-system loader."""
import hashlib, json
from pathlib import Path
from snr_benchmark.paired_fhscst import records
d=Path(__file__).resolve().parents[1]/"experiments"/"matched_24s_classifiers"
expected=json.loads((d/"lda.json").read_text())["waveform_sha256"]
verified={}
for split in ("test",9448701,9448702,9448703):
    x,_=records(split)
    digest=hashlib.sha256(memoryview(x)).hexdigest()
    assert digest==expected[str(split)],split
    verified[str(split)]=digest
    del x
(d/"verified_waveform_hashes.json").write_text(json.dumps(verified,indent=2))
