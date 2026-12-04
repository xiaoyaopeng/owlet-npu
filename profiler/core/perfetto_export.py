"""
Owlet Visual Profiler — Chrome Trace Event / Perfetto JSON Exporter.

Converts a parsed Owlet TraceModel dict into standard Chrome Trace Event Format
(compatible with https://ui.perfetto.dev and chrome://tracing).

SPDX-License-Identifier: Apache-2.0
"""

import json
from typing import Any, Dict, List

from .trace_schema import TRACK_DEFS, TRACK_GROUPS


def export_perfetto_json(trace: Dict[str, Any], out_path: str) -> int:
    """Write Chrome/Perfetto JSON file and return total emitted event count."""
    meta = trace["meta"]
    freq_mhz = float(meta.get("freq_mhz", 200))
    cyc_to_us = 1.0 / freq_mhz  # cycles / MHz = microseconds
    bytes_per_beat = meta.get("dma_bus_width", 128) // 8

    events: List[Dict[str, Any]] = []

    # Map group -> pid for clean process grouping in Perfetto UI
    group_pids = {g["id"]: idx + 1 for idx, g in enumerate(TRACK_GROUPS)}
    for g in TRACK_GROUPS:
        pid = group_pids[g["id"]]
        events.append({
            "name": "process_name", "ph": "M", "pid": pid, "tid": 0,
            "args": {"name": g["name"]},
        })
        events.append({
            "name": "process_sort_index", "ph": "M", "pid": pid, "tid": 0,
            "args": {"sort_index": pid},
        })

    # Layer track under control group
    ctrl_pid = group_pids["control"]
    events.append({
        "name": "thread_name", "ph": "M", "pid": ctrl_pid, "tid": 100,
        "args": {"name": "Layers / Operators"},
    })
    events.append({
        "name": "thread_sort_index", "ph": "M", "pid": ctrl_pid, "tid": 100,
        "args": {"sort_index": 0},
    })

    for ly in trace.get("layers", []):
        events.append({
            "name": ly["label"],
            "cat": ly["op_name"],
            "ph": "X",
            "ts": round(ly["start"] * cyc_to_us, 4),
            "dur": round(ly["dur"] * cyc_to_us, 4),
            "pid": ctrl_pid,
            "tid": 100,
            "args": {
                "cycles": ly["dur"],
                "dtype": ly["dtype"],
                "shape": ly.get("shape", ""),
                "mac_ops": ly["mac_ops"],
                "overlap_cyc": ly["overlap_cyc"],
                "ddr_rd_bytes": ly["ddr_rd_bytes"],
                "ddr_wr_bytes": ly["ddr_wr_bytes"],
            },
        })

    # Hardware state tracks
    for tid_str, flat in trace.get("tracks", {}).items():
        tid = int(tid_str)
        tdef = TRACK_DEFS.get(tid)
        if not tdef:
            continue
        pid = group_pids[tdef["group"]]
        thread_id = tid + 1
        events.append({
            "name": "thread_name", "ph": "M", "pid": pid, "tid": thread_id,
            "args": {"name": tdef["name"]},
        })
        events.append({
            "name": "thread_sort_index", "ph": "M", "pid": pid, "tid": thread_id,
            "args": {"sort_index": tid + 1},
        })
        states = tdef["states"]
        for i in range(0, len(flat), 4):
            s, d, st, lseq = flat[i], flat[i + 1], flat[i + 2], flat[i + 3]
            st_info = states.get(st, {"name": f"State {st}"})
            events.append({
                "name": st_info["name"],
                "cat": tdef["short"],
                "ph": "X",
                "ts": round(s * cyc_to_us, 4),
                "dur": round(d * cyc_to_us, 4),
                "pid": pid,
                "tid": thread_id,
                "args": {"start_cycle": s, "cycles": d, "layer_seq": lseq},
            })

    # Counter tracks (MAC utilization % and DDR bandwidth GB/s)
    bins = trace.get("bins", {})
    ts_arr = bins.get("t", [])
    dur_arr = bins.get("dur", [])
    ml_arr = bins.get("mac_lanes", [])
    rd_arr = bins.get("ddr_rd", [])
    wr_arr = bins.get("ddr_wr", [])

    comp_pid = group_pids["compute"]
    mem_pid = group_pids["memory"]
    for i in range(len(ts_arr)):
        cyc = max(1, dur_arr[i])
        t_us = round(ts_arr[i] * cyc_to_us, 4)
        mac_pct = round(100.0 * ml_arr[i] / (64.0 * cyc), 2)
        rd_gbps = round((rd_arr[i] * bytes_per_beat * freq_mhz) / (cyc * 1000.0), 3)
        wr_gbps = round((wr_arr[i] * bytes_per_beat * freq_mhz) / (cyc * 1000.0), 3)
        events.append({
            "name": "MAC Utilization (%)",
            "ph": "C",
            "ts": t_us,
            "pid": comp_pid,
            "args": {"MAC_Util_Pct": mac_pct},
        })
        events.append({
            "name": "DDR Bandwidth (GB/s)",
            "ph": "C",
            "ts": t_us,
            "pid": mem_pid,
            "args": {"Read_GBps": rd_gbps, "Write_GBps": wr_gbps},
        })

    payload = {
        "displayTimeUnit": "ms",
        "otherData": {
            "profiler": "Owlet Visual Profiler",
            "freq_mhz": meta.get("freq_mhz", 200),
            "dma_bus_width": meta.get("dma_bus_width", 128),
            "total_cycles": meta.get("total_cycles", 0),
        },
        "traceEvents": events,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    return len(events)
