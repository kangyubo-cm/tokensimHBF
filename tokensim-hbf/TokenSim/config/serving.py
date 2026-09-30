"""Serving-runtime overheads outside the model's forward pass.

Real serving stacks add latency that no kernel table contains: the API server
and inter-process hop before a request reaches the scheduler, the pipeline of
asynchronous scheduling (a request arriving while step N runs can join step
N+2 at the earliest, because N+1 was already scheduled), and detokenization /
streaming before a client sees a token. All default to zero (TokenSim's
original behaviour); calibrate them against the target stack.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from TokenSim.errors import ConfigurationError


@dataclass(frozen=True)
class ServingOverheads:
    # Arrival -> visible to the scheduler (frontend, tokenizer, IPC).
    admission_delay_s: float = 0.0
    # Steps a request arriving at a busy worker skips beyond the one about to
    # be scheduled (1 models vLLM V1 asynchronous scheduling: join step N+2).
    admission_lag_steps: int = 0
    # Token produced on the device -> seen by the client (detokenize, stream).
    output_delay_s: float = 0.0
    # Extra output delay per request running in the step that produced the
    # token (API-server output processing grows with the number of streams).
    output_delay_per_running_s: float = 0.0

    def __post_init__(self) -> None:
        if min(self.admission_delay_s, self.output_delay_s, self.output_delay_per_running_s, self.admission_lag_steps) < 0:
            raise ConfigurationError("serving overheads must be non-negative")

    def to_dict(self) -> dict:
        return asdict(self)
