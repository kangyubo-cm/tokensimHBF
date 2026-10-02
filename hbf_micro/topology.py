"""Named route templates. All rates must be provided, never inferred from HBM labels."""
from .media import PathHop


def package_path(kind, *, tsv_Bps, base_Bps, phy_Bps, gpu_Bps,
                 hop_latency_s, h2f_Bps=None, bridge_Bps=None):
    internal=[PathHop("tsv",tsv_Bps,hop_latency_s,role="internal"),
              PathHop("hbf_base",base_Bps,hop_latency_s,role="base"),
              PathHop("hbf_phy",phy_Bps,hop_latency_s,role="phy")]
    if kind in {"gpu_hbf_direct","co_located_hbm_hbf"}:
        return tuple(internal+[PathHop("gpu_hbf_link",gpu_Bps,hop_latency_s,scope="global",role="package")])
    if kind=="gpu_hbm_hbf_cascaded":
        if h2f_Bps is None or bridge_Bps is None:
            raise ValueError("cascaded path needs explicit H2F and HBM-base bridge rates")
        return tuple(internal+[PathHop("h2f",h2f_Bps,hop_latency_s,role="package"),
            PathHop("hbm_base_bridge",bridge_Bps,hop_latency_s,role="package"),
            PathHop("gpu_hbm_link",gpu_Bps,hop_latency_s,scope="global",role="package")])
    raise ValueError("unknown package route")
