# Corrected M4 formal results — 2026-10-02

This directory is the corrected M4 subset of the 24-case repair campaign. It is intentionally separated from `research/experiments/completed24/`, which is retained as historical data and contains the pre-correction placement configuration.

## Scientific identity

- Model: M4 / NVLabs GDN2-1.3B pure recurrent GDN2
- Architectures: A1 and A3
- Traces: traceA, traceB, coder, thinking
- Completed cases: 8/8
- Corrected simulator source commit: `241ae4eca611e134783b690b92475e6ea9042281`
- Execution: hpccube Slurm compute nodes, M4 DP8 bundle
- Correction: static model weights and token embeddings are resident/pinned in HBM when they fit; historical backing-placement contamination is not used for these results.

## Contents

`browse/` contains compact per-case configuration/status/summary/progress/provenance files for direct inspection.

`raw/` contains the complete byte-for-byte result trees for all eight cases as a split gzip-compressed tar stream. Reassemble with:

```bash
cat raw/M4_corrected_full_20261002.tar.gz.part-* > M4_corrected_full_20261002.tar.gz
tar -xzf M4_corrected_full_20261002.tar.gz
```

Verify each part against `raw/SHA256SUMS`. `M4_CORRECTED_MANIFEST.json` additionally records SHA256 and byte size for every original result file in every case.

Do not overwrite or reinterpret the historical `completed24` M4 records with these corrected records; this directory is the authoritative corrected M4 freeze.