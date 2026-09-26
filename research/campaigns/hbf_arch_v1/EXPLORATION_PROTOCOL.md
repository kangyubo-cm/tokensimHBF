# Controlled mechanism screen v1

Status: implementation and fixed configuration being prepared under the user's delegated urgent exploration request. Distinct from original full-trace512; do not mix results or claim project completion.

First cohort: B200 eight GPUs,8 approved models×4 approved memory architectures=32 cells. Inherit declared model precision,TP/DP,fabric and memory sizes from the current approved prefix-off case. One unified corrected runtime. Controlled workload:8 simultaneous requests,each1024 input tokens and129 output tokens (first output plus128decode), prefix off; round-robin DP placement is an explicit balanced controlled-burst policy, not production trace replay. No claim that nominal CLI4QPS describes a burst.

This cohort estimates inference behavior at this declared operating point: TTFT,TPOT,output throughput,weight/KV/state traffic,cache hits/misses,writeback and capacity outcomes. It does not estimate full-trace latency tails,production prefix hit rate or optimal hardware. Controlled total model size/precision differences remain explanatory variables; do not attribute all cross-model effects only to attention type.

Per-case timeout900wall seconds plus120seconds controlled finalization grace; incomplete cases remain incomplete and carry no performance-success label. Exact code/config/plan/assets are frozen. Full Parquet events and original integer JSON payloads remain available. Existing session checker then independent collector verify identities,request counts,token counts and causal request times. Full512 source inventory remains unchanged.

One existing dispatcher handles both classes under shared max50 workers,192GB reservation,48GB hostfree,20GiB disk floor. Exploratory jobs have temporary higher priority. Protected advanced/uncertain old workers are not touched. Any low-progress full task explicitly deferred for resource reallocation keeps original attempt/output and is marked waiting/deferred; no checkpoint-resume claim. Full phase barrier includes deferred jobs, so later GPU waves cannot silently jump ahead.

After the first balanced cohort, expand context/concurrency and validate selected phenomena against preselected real-trace windows across all4 traces. Select windows from workload properties before seeing hardware outcomes; report warmup and limits. The original full-trace scope remains later validation, not silently replaced by synthetic results.

Verified fixes included: exact large-integer payload retained while float summary is explicitly projected; oversized amplified transfer split within physical staging capacity without enlarging buffers; existing single-step route sharing; existing compressed-KV residency index; existing bounded template-size/resource-bookkeeping CPU optimization. Focused numeric/cache tests reused where inputs unchanged; new boundary and scheduler tests added.
