"""Host-only fork GC protection; no simulated state, cache, or timing changes."""
import gc, os

def enabled():
    return os.environ.get("TOKENSIM_HOST_FORK_GC_FREEZE", "0") == "1"

def enable_child_gc():
    if enabled():
        gc.enable()

def start_process(process):
    if not enabled():
        return process.start()
    was_enabled = gc.isenabled()
    already_frozen = gc.get_freeze_count() != 0
    gc.disable()
    if not already_frozen:
        gc.freeze()
    try:
        return process.start()
    finally:
        if not already_frozen:
            gc.unfreeze()
        if was_enabled:
            gc.enable()
