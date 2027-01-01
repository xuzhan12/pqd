# Frozen upstream module ablations, 26 classes, 20 dB

Run `python -m snr_benchmark.frozen_upstream_snr` from the project root with the archived checkpoints, 20 dB predictions, data and validation configurations present. Then run `python -m snr_benchmark.summarize_frozen_validation`. All modules and thresholds stay frozen. Arrays are generated locally; paired class counts, prediction hashes, artifact checksums, seeds, versions and hardware are archived.

* no_physical_heads bypasses only the two learned logit corrections. Shared background extraction, oscillation matching and the short-window group likelihood still operate.
* no_context bypasses the entire 0.8 s candidate stage, including its embedded candidate-specific short checks. Short-window logits feed the 2.4 s frequency-row stage directly.
* no_fhscst bypasses only the long-window frequency-row review. The 0.8 s labels feed both final rules directly. All arms retain the 2.4 s acquisition budget including the final steady notch check.

Short labels and feature rows are recomputed from waveforms. Both terminal rules depend only on the incoming label and waveform: changed entries are recomputed, identical entries reuse the exact final baseline decision. For every split, both the full upstream entrance and final predictions must match the previous archived arrays sample for sample. In metrics.json the ablated-arm gained/lost fields are relative to full. paired_classes.csv also gives the reverse direction explicitly. The independent seeds generate fresh examples from the same distribution, with the same frozen model.
