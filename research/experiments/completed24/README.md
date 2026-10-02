# Completed 24 — M1/M3/M4 frozen experiment set

Private preservation index for the 24 completed TokenSimHBF logical experiments:
M1/M3/M4 x A1/A3 x traceA/traceB/coder/thinking.

Every results/<model>/<architecture>/<trace>/record.json contains the exact runtime case configuration, exact source-code commit, compact completion metrics, integrity hashes for case/status/summary, and a SHA256 inventory for the raw result payload.

The exact source commits are already present in this private repository and are pinned in SOURCE_LOCK.json. Large raw JSONL payloads remain in the immutable node04 preservation copy because individual streams are hundreds of MB; they are cryptographically bound to these Git records.

FROZEN24_MANIFEST.json is the 24-case index. SHA256SUMS protects this GitHub preservation bundle itself.
