# Provenance and restore policy

Archive date: 2026-09-29

Scientific production base:
- TokenSim release: v2026.09.24-research
- Base commit: eb6b2f09a6298a9c7b23da559249ca4c3da071b3

Scope:
- M1, M3, M4
- A1 and A3
- thinking, traceA, traceB, coder
- 24 completed formal cases total

Rules:
1. Never substitute a related or older run for an authoritative completed case.
2. Preserve case.json, status.json, summary.json, progress.json and all five science JSONL streams.
3. Preserve postcheck / partition manifests / host-worker metadata when present.
4. The node04 archive is authoritative for the full payload. GitHub stores the manifest, provenance and recoverable compressed/split payload indexes.
5. SHA256 manifests are generated after the remote M1/M3 payload sync completes.

The 12 M1/M3 non-coder payloads are being synchronized from the rental server into node04 with rsync --partial --append-verify. The archive manifest explicitly marks payload completeness so an incomplete transfer cannot be mistaken for a preserved result.
