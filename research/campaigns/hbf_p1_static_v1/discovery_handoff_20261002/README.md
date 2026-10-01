# M2 / Kimi K3 staged discovery

The current user decision replaces the old large sweep. Main matrix: M1-M5 plus full Kimi K3 (new M6), A1/A3, four complete official traces = 48. M1/M3/M4 repair and reruns belong to an external owner; this worktree does not change them. Legacy DeepSeek-V4.1 (old M6), Kimi K2.7 and Llama405 keep separate identities and historical outputs.

Discovery is A1 + thinking only. First use32K/256K/1M at4QPS and1/4/16/64QPS at256K. The shared256K/4QPS point occurs once: six unique axis points per model, twelve total. Two explicit smooth/bursty points per model add four, giving sixteen initial unique cases. Expanded axes are optional, not launched mechanically; they give twenty-four unique axis cases, not eighty. Refine only around a measured cliff.

All points use the same64 consecutive real thinking requests. The selected source ordinals are1886-1949, after600 seconds. Original window1821-1884 contained an output47275tokens, which cannot fit a32K total context without truncation. Therefore the generator selects the first NEXT continuous64-request window with every original output fitting32K; no internal request is deleted or rearranged. This feasibility selection is explicit and does not represent the entire production-tail distribution.

Provisional context definition is the maximum INPUT PLUS ORIGINAL OUTPUT. Inputs share one scale factor per context point and differ by less than one rounding token from the original relative ratios; outputs, request/session/parent IDs stay unchanged. Source block identities are retained where available. Additional padding identities are deterministic, marked as derived input, and make no claim about token semantics or model accuracy. This definition awaits the user's length-definition reply; manifests can be regenerated before launch.

Original arrival gap ratios are preserved under QPS time scaling. Smooth arrivals are i/QPS; bursts are groups of8 at intervals8/QPS. All modes have request_count/QPS observation windows, so meanQPS is identical while instantaneous arrivals differ. Parents outside the clip are explicitly marked. Session reactivation depth is not being studied now.

Qwen3.5-397B official config max context is262144; Kimi K3 is1048576. Unsupported M2 lengths are labelled synthetic architectural stress, not native model accuracy. Native model geometry and benchmark kernel efficiencies are separate claims.

Execution order:32K/256K anchors, QPS extremes, paired burstiness, then1M. Each case has a900-second host budget; timeout is INCOMPLETE, never performance success, and cannot block the remaining queue. A validated model/deployment binding with exact code/source identity is required before launch. The code currently prepares inputs and guards admission; it has NOT produced discovery simulator results yet.

Model readiness: existing M2 native code is available but carries the old forced-external embedding deployment. Kimi K3 source geometry is available (93 layers, 69KDA/24Gated-MLA, latentMoE3584,896 routed experts/top16, mixedMXFP4/BF16, AttnRes). The phase2 profile is a prototype and is not automatically accepted as complete validated A1 model execution. Reuse the external repair's capacity-aware HBM/SSD interface when delivered; do not modify their M1/M3/M4 work or start invalid baselines.
