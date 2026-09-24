"""Process-local vLLM scheduler tracing, enabled only by HBF_SCHED_TRACE_DIR.

Loaded through PYTHONPATH for a diagnostic run; installed vLLM files are not
modified. No token contents are recorded. Each engine writes its own file.
"""
import os

if os.environ.get("HBF_SCHED_TRACE_DIR"):
    import atexit
    import importlib.abc
    import importlib.machinery
    import json
    from pathlib import Path
    import sys
    import time

    def patch(module):
        cls = module.Scheduler
        if getattr(cls, "_hbf_trace_installed", False):
            return
        original = cls.schedule
        handle = None
        count = 0

        def schedule(self, *args, **kwargs):
            nonlocal handle, count
            output = original(self, *args, **kwargs)
            stamp = time.perf_counter()
            if output.total_num_scheduled_tokens == 0:
                return output
            if handle is None:
                directory = Path(os.environ["HBF_SCHED_TRACE_DIR"])
                directory.mkdir(parents=True, exist_ok=True)
                handle = (directory / f"scheduler-{os.getpid()}.jsonl").open("w", buffering=1024 * 1024)
                atexit.register(handle.close)
                config = {"type": "config", "scheduler_class": type(self).__name__,
                          "block_size": self.block_size,
                          "kv_blocks": self.kv_cache_manager.kv_cache_config.num_blocks,
                          "max_tokens": self.max_num_scheduled_tokens,
                          "max_sequences": self.max_num_running_reqs,
                          "reserve_full_isl": self.scheduler_reserve_full_isl,
                          "watermark_blocks": self.kv_cache_manager.watermark_blocks}
                handle.write(json.dumps(config) + "\n")
            requests = []
            for rid, tokens in output.num_scheduled_tokens.items():
                request = self.requests[rid]
                requests.append({"id": rid, "tokens": tokens,
                                 "computed_before": request.num_computed_tokens - tokens,
                                 "prompt": request.num_prompt_tokens,
                                 "total_tokens": request.num_tokens,
                                 "output_placeholders": request.num_output_placeholders,
                                 "arrival": request.arrival_time,
                                 "preemptions": request.num_preemptions})
            row = {"type": "step", "index": count, "t": stamp,
                   "running": len(self.running), "waiting": len(self.waiting),
                   "kv_free": self.kv_cache_manager.block_pool.get_num_free_blocks(),
                   "preempted": sorted(output.preempted_req_ids), "requests": requests,
                   "hook_prepare_s": time.perf_counter() - stamp}
            handle.write(json.dumps(row) + "\n")
            count += 1
            if count % 64 == 0:
                handle.flush()
            return output

        cls.schedule = schedule
        cls._hbf_trace_installed = True

    class HookLoader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original
        def create_module(self, spec):
            method = getattr(self.original, "create_module", None)
            return method(spec) if method else None
        def exec_module(self, module):
            self.original.exec_module(module)
            patch(module)

    class HookFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != "vllm.v1.core.sched.scheduler":
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is not None and spec.loader is not None:
                spec.loader = HookLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, HookFinder())
