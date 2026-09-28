# 2026-09-28 host-speed diagnosis and final56 handoff

Current authorized scope is M1/M3/M4/M5/M6/M7/M8 × A1/A3 × four complete official traces (56 cases), with M2 optional last and A2/A4 cancelled. The B200, prefix-off, node-QPS4 science settings remain unchanged. The second host is running twelve M1/M3 non-coder DP4 bundles at commit eb6b2f09a6298a9c7b23da559249ca4c3da071b3; node04 runs four M1/M3 coder bundles and M4 A1/A3 coder. Do not restart a live production attempt.

## Measured bottleneck

The second host reproduced 128 complete official M3/A1 traceB requests under cProfile on spare physical CPU 48. The profile contains 9,231 dynamic-batch calls, 2,622,628 native wave-executor calls, 2,580,774 native primary-consume calls, and 179,246,021 profiled function calls. Cumulative time in HybridMoeMemorySystem.process_step was 128.45 s of 182.33 s profiler-accounted time; native wave execution self time was 33.72 s. The event-loop primitives were small. Writer.__call__ self time was 3.24 s. These cumulative figures overlap and cProfile inflates wall time, so they are diagnostic proportions, not an unprofiled case runtime or speedup claim.

A short unprofiled M3/A3 8-request/4,096-prompt/64-decode-step core probe took 2.59 CPU seconds. This bounded probe is not a full-trace ETA.

## Rejected host-only candidates

- GC-off versus GC-on for identical M3/A3 8-request/4,096-prompt/512-step probes: 17.548 versus 18.031 CPU seconds, only 2.7% improvement. Science hashes were identical. These two probes shared diagnostic CPU 48 accidentally, so their wall times are not a clean comparison; process CPU time remains informative. No production change.
- A gated adjacent-stage native-call fusion preserved all probed scientific fields (one M3/A3 resource busy-time round-off was 5.42e-20 s), but measured CPU gains were M1/A1 1.64%, M1/A3 -1.03%, M3/A1 4.03%, M3/A3 7.93%. It did not meet the user's 10% priority threshold, so the candidate source was restored to the original eb6 state and was not deployed.

The major validated host-side acceleration remains the already running TP2×DP4 independent-replica bundle, whose 128-request paired smokes measured approximately 2.5–2.7× wall speedup with matching science fields. Do not claim that this short result predicts every full trace.

## Queue and evidence state

M4 A1/A3 traceA 128-request smokes both passed on the second host: 128 requests, 207,663 input tokens, 42,844 output tokens, GC not_modeled/accounting_only, no related-work mechanism. Six M4 A1/A3 non-coder cases were added to the second-host immutable manifest and priority queue. The twelve existing P0 parent PIDs were retained. The controller CPU pool represented only 48 cores while allowing 48 priority slots, causing a restart failure; it now represents all 52 physical cores while still capping P0 at 48, leaving four for other work. No simulator science or running worker changed. M5 A1/A3 traceA 128-request smokes both passed with 128 requests, 207,663 input and 42,844 output tokens; all eight M5 A1/A3 formal cases were appended behind M4 in the same queue, with all twelve P0 parent PIDs preserved. M6 paired A1/A3 smoke checks remain in progress on spare physical CPUs 48–49. The separate hbf-final56-admit-m6 user service will independently postcheck both, append all eight M6 cases to the single queue, restart only the controller and verify existing worker PIDs. It will leave the queue unchanged if either smoke fails.

On node04, the M3/A3 coder bundle was producing fresh output although its queue entry had been misclassified failed. The entry was restored against the exact live PID and four fresh shard files, and an independent user service now performs automatic postchecks. All four coder bundle PIDs and outputs were preserved. The inherited 16-core priority mask was disabled in that coder-only controller; the running bundles remain pinned to CPUs 0–15.

M7/M8 now have sixteen exact B200 A1/A3 candidate cases relocated from the approved hbf_arch_v1 manifests. All configuration-file and complete-plan hashes preflighted on the second host. A separate immutable release afe109a expands only the static-P1 model admission guard; its M7 A1/A3 paired smokes are running on spare physical CPUs 50–51. The hbf-final56-admit-m7m8 service waits for M6 admission, runs M8 A1 then A3 diagnostic smokes at low host priority, independently postchecks all four M7/M8 smokes, then appends 16 cases to the same queue with a controller-only restart and PID check. A failed smoke leaves formal scope unchanged. M7/M8 remain outside the formal queue until that receipt exists. No A2/A4, H100, prefix-on, or QPS sweep should be reintroduced.
