"""Refresh the four M1/M2 rank ledgers after the FP8 model profiles change.

Run build_qwen35_fp8_profiles.py first. Bundle provenance and scope are kept
from the reviewed architecture files; rank rows come from the current model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from TokenSim.hardware import HardwareContext  # noqa: E402
from TokenSim.hardware.campaign_memory import MemorySystemProfile  # noqa: E402
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem  # noqa: E402


def main() -> None:
    context = HardwareContext.load(ROOT / "data")
    directory = ROOT / "data" / "memory_systems" / "hbf_arch_v1"
    for model_label in ("m1", "m2"):
        for architecture in ("a2", "a3"):
            path = directory / f"{model_label}_{architecture}_tensor_residency.json"
            bundle = json.loads(path.read_text())
            model = context.model(Path(bundle["source_model"]).stem)
            profile = MemorySystemProfile.from_file(
                ROOT / Path(bundle["source_memory_profile"]).relative_to("tokensim-hbf")
            )
            device = context.device(profile.device_id)
            tp = 2 if model_label == "m1" else 8
            ranks = []
            for rank_id in range(8):
                system = HybridMoeMemorySystem(
                    profile, model, device, tensor_parallel_size=tp, tp_rank=rank_id % tp
                )
                ranks.append(system.residency_ledger(rank_id))
            bundle["ranks"] = ranks
            path.write_text(json.dumps(bundle, indent=2) + "\n")
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
