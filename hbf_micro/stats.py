"""Keep granularity amplification, GC overhead and causal delay distinct."""
from dataclasses import dataclass

@dataclass
class ByteStats:
    host_read_bytes: int = 0
    host_write_bytes: int = 0
    foreground_physical_read_bytes: int = 0
    rmw_read_bytes: int = 0
    host_page_program_bytes: int = 0
    gc_read_bytes: int = 0
    gc_program_bytes: int = 0
    erase_bytes: int = 0
    erase_operations: int = 0

    def result(self, *, gc_modeled, erase_modeled):
        host = self.host_write_bytes
        rounded = self.host_page_program_bytes
        programs = rounded + self.gc_program_bytes
        return {**self.__dict__,
                "physical_read_bytes": self.foreground_physical_read_bytes + self.rmw_read_bytes + self.gc_read_bytes,
                "physical_program_bytes": programs,
                "read_amplification": self.foreground_physical_read_bytes / self.host_read_bytes if self.host_read_bytes else None,
                "write_granularity_amplification": rounded / host if host else None,
                "gc_waf": programs / rounded if gc_modeled and rounded else None,
                "total_waf": programs / host if gc_modeled and host else None,
                "gc_read_bytes": self.gc_read_bytes if gc_modeled else None,
                "gc_program_bytes": self.gc_program_bytes if gc_modeled else None,
                "erase_operations": self.erase_operations if erase_modeled else None,
                "erase_bytes": self.erase_bytes if erase_modeled else None,
                "gc_status": "blocking_greedy_reference" if gc_modeled else "not_modeled"}
