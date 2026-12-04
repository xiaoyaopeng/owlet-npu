"""
Owlet Visual Profiler — Binary `.owtr` Parser & Trace Data Model.

Parses cycle-accurate hardware traces emitted by `soc_trace_collector.h`,
optionally enriches layers with `metadata.json`, performs intelligent RLE
compaction for web visualization, and produces a compact JSON payload consumed
by the NVVP-style interactive timeline viewer.

SPDX-License-Identifier: Apache-2.0
"""

import json
import os
import struct
from typing import Any, Dict, List, Optional, Tuple

from .trace_schema import (
    OP_TYPE_NAMES,
    TRACK_DEFS,
    TRK_CMDQ_CSR,
    TRK_DDR_BUS,
    TRK_DMA_RD,
    TRK_DMA_WR,
    TRK_MAC,
    TRK_PPU_AUX,
    TRK_SRAM_IFM,
    TRK_SRAM_OFM,
    TRK_SRAM_PARAM,
    TRK_SRAM_WGT,
    TRK_STALL,
    schema_payload,
)

HEADER_STRUCT = struct.Struct("<4sIIIIIQQQQQ")
LAYER_STRUCT  = struct.Struct("<IHBBQQQ15I")
BIN_STRUCT    = struct.Struct("<QII21Hh")
EVENT_STRUCT  = struct.Struct("<QIBBh")

NUM_TRACKS = len(TRACK_DEFS)


def _merge_rle_track(
    ev_list: List[Tuple[int, int, int, int]],
    gap_merge: int = 0,
    min_dur: int = 1,
) -> List[Tuple[int, int, int, int]]:
    """Coalesce adjacent same-state intervals within `gap_merge` cycles."""
    if not ev_list:
        return []
    ev_list.sort(key=lambda x: x[0])
    out: List[Tuple[int, int, int, int]] = []
    cs, cd, cst, cl = ev_list[0]
    for s, d, st, ly in ev_list[1:]:
        if st == cst and ly == cl and s <= (cs + cd + gap_merge):
            end = max(cs + cd, s + d)
            cd = end - cs
        else:
            if cd >= min_dur:
                out.append((cs, cd, cst, cl))
            cs, cd, cst, cl = s, d, st, ly
    if cd >= min_dur:
        out.append((cs, cd, cst, cl))
    return out


def _cap_track_events(
    ev_list: List[Tuple[int, int, int, int]],
    max_per_track: int,
) -> Tuple[List[Tuple[int, int, int, int]], int, bool, int]:
    """Keep track events within `max_per_track` without distorting duty cycle.

    Never coalesces across large gaps (which would turn sparse 1-cycle stalls
    into solid bars) and never drops early layers by duration sorting. When a
    high-frequency track exceeds `max_per_track`, keeps an exact chronological
    prefix up to `exact_end_cycle` and lets the viewer fall back to lossless
    CounterBins beyond that boundary.
    """
    if not ev_list:
        return [], 0, False, 0
    ev_list.sort(key=lambda x: x[0])
    if len(ev_list) <= max_per_track:
        end_c = max(s + d for s, d, _, _ in ev_list)
        return ev_list, 0, False, end_c

    # Only allow tiny 1-cycle micro-gap coalescing (preserves real duty cycle)
    cur = _merge_rle_track(ev_list, gap_merge=1, min_dur=1)
    if len(cur) <= max_per_track:
        end_c = max(s + d for s, d, _, _ in cur)
        return cur, 1, False, end_c

    # Keep exact chronological prefix so early zoomed inspection is 100% faithful
    kept = cur[:max_per_track]
    exact_end = kept[-1][0] + kept[-1][1]
    return kept, 1, True, exact_end


def load_metadata_layers(meta_path: Optional[str]) -> List[Dict[str, Any]]:
    """Load optional layer shape/op annotations from metadata.json."""
    if not meta_path or not os.path.isfile(meta_path):
        return []
    with open(meta_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "layers" in data:
        return list(data["layers"])
    if isinstance(data, list):
        return data
    return []


def parse_owtr(
    owtr_path: str,
    meta_path: Optional[str] = None,
    title: Optional[str] = None,
    max_events_per_track: int = 80000,
    cycle_window: Optional[Tuple[int, int]] = None,
    gap_merge: int = 0,
) -> Dict[str, Any]:
    """Parse a binary `.owtr` hardware trace into a viewer-ready dict."""
    with open(owtr_path, "rb") as f:
        raw_hdr = f.read(HEADER_STRUCT.size)
        if len(raw_hdr) != HEADER_STRUCT.size:
            raise ValueError(f"Truncated OWTR header in {owtr_path}")
        (
            magic,
            version,
            dma_bus_width,
            freq_mhz,
            bin_cycles,
            num_tracks,
            start_cycle,
            end_cycle,
            num_layers,
            num_bins,
            num_events,
        ) = HEADER_STRUCT.unpack(raw_hdr)

        if magic != b"OWTR":
            raise ValueError(f"Invalid OWTR magic: {magic!r}")
        if version != 1:
            raise ValueError(f"Unsupported OWTR version: {version}")

        raw_layers = f.read(num_layers * LAYER_STRUCT.size)
        raw_bins   = f.read(num_bins * BIN_STRUCT.size)
        raw_events = f.read(num_events * EVENT_STRUCT.size)

    meta_layers = load_metadata_layers(meta_path)

    # Normalize timestamps relative to start_cycle so timeline starts at cycle 0
    origin = start_cycle
    total_cycles = max(1, end_cycle - start_cycle)

    # Optional sub-window filter (relative cycles [w0, w1])
    win_start = 0 if cycle_window is None else max(0, cycle_window[0])
    win_end   = total_cycles if cycle_window is None else min(total_cycles, cycle_window[1])

    # ─── Decode Layer Spans ───
    layers: List[Dict[str, Any]] = []
    for i in range(num_layers):
        vals = LAYER_STRUCT.unpack_from(raw_layers, i * LAYER_STRUCT.size)
        (
            seq_id, hw_lid, op_type, data_type,
            s_cyc, e_cyc, mac_ops,
            mac_act, comp_cyc, dma_rd_cyc, dma_wr_cyc, overlap_cyc,
            ddr_rd_b, ddr_wr_b,
            st_act, st_wgt, st_db, st_store,
            sr_ifm, sr_ofm, sr_wgt, sr_prm,
        ) = vals
        rel_s = max(0, s_cyc - origin)
        rel_e = max(rel_s + 1, e_cyc - origin)
        if rel_e < win_start or rel_s > win_end:
            continue
        dur = rel_e - rel_s
        op_name = OP_TYPE_NAMES.get(op_type, f"Op{op_type}")
        dtype_name = "INT16" if data_type else "INT8"

        # Match metadata only when 1:1 layer mapping exists (or via hw_layer_id)
        shape_str = ""
        meta_name = ""
        ml = None
        if meta_layers:
            if len(meta_layers) == num_layers and seq_id < len(meta_layers):
                ml = meta_layers[seq_id]
            elif hw_lid < len(meta_layers):
                cand = meta_layers[hw_lid]
                cand_op = cand.get("op_type")
                if cand_op is None or cand_op == op_type:
                    ml = cand
        if ml is not None:
            in_h = ml.get("in_h") or ml.get("ih")
            in_w = ml.get("in_w") or ml.get("iw")
            in_c = ml.get("in_c") or ml.get("ic")
            out_h = ml.get("out_h") or ml.get("oh")
            out_w = ml.get("out_w") or ml.get("ow")
            out_c = ml.get("out_c") or ml.get("oc")
            kh = ml.get("kernel_h") or ml.get("kh")
            kw = ml.get("kernel_w") or ml.get("kw")
            if all(x is not None for x in (in_h, in_w, in_c, out_h, out_w, out_c)):
                ktag = f" k{kh}x{kw}" if (kh and kw and op_type in (0, 1, 6)) else ""
                shape_str = f"{in_h}x{in_w}x{in_c} -> {out_h}x{out_w}x{out_c}{ktag}"
            meta_name = ml.get("name", "")

        label = f"E{seq_id} {op_name}" if (meta_layers and len(meta_layers) != num_layers) else f"L{seq_id} {op_name}"
        if meta_name:
            label = f"{label} ({meta_name})"

        bytes_per_beat = dma_bus_width // 8
        layers.append({
            "seq_id": seq_id,
            "hw_layer_id": hw_lid,
            "label": label,
            "op_type": op_type,
            "op_name": op_name,
            "dtype": dtype_name,
            "shape": shape_str,
            "start": rel_s,
            "dur": dur,
            "mac_ops": mac_ops,
            "mac_active": mac_act,
            "compute_cyc": comp_cyc,
            "dma_rd_cyc": dma_rd_cyc,
            "dma_wr_cyc": dma_wr_cyc,
            "overlap_cyc": overlap_cyc,
            "ddr_rd_bytes": ddr_rd_b * bytes_per_beat,
            "ddr_wr_bytes": ddr_wr_b * bytes_per_beat,
            "stall_act": st_act,
            "stall_wgt": st_wgt,
            "stall_db": st_db,
            "stall_store": st_store,
            "sram_ifm": sr_ifm,
            "sram_ofm": sr_ofm,
            "sram_wgt": sr_wgt,
            "sram_param": sr_prm,
        })

    # ─── Decode Counter Bins (columnar arrays for fast canvas rendering) ───
    bin_cols: Dict[str, List[int]] = {
        "t": [], "dur": [], "mac_lanes": [],
        "mac_act": [], "mac_idle": [], "ppu": [],
        "st_act": [], "st_wgt": [], "st_db": [], "st_store": [],
        "dma_wgt": [], "dma_ifm": [], "dma_prm": [], "dma_oth": [], "dma_wr": [],
        "ddr_rd": [], "ddr_wr": [], "ddr_wait": [], "overlap": [],
        "s_ifm": [], "s_ofm": [], "s_wgt": [], "s_prm": [], "cmdq": [],
        "layer": [],
    }
    totals = {
        "cycles": 0, "mac_ops": 0, "mac_active": 0, "mac_starved": 0,
        "ppu_aux": 0, "stall_act": 0, "stall_wgt": 0, "stall_db": 0, "stall_store": 0,
        "dma_rd_wgt": 0, "dma_rd_ifm": 0, "dma_rd_param": 0, "dma_rd_other": 0,
        "dma_wr": 0, "ddr_rd_beats": 0, "ddr_wr_beats": 0, "ddr_wait": 0,
        "overlap": 0, "sram_ifm": 0, "sram_ofm": 0, "sram_wgt": 0, "sram_param": 0,
        "cmdq_csr": 0,
    }

    for i in range(num_bins):
        vals = BIN_STRUCT.unpack_from(raw_bins, i * BIN_STRUCT.size)
        s_cyc = vals[0] - origin
        cyc   = vals[1]
        if s_cyc + cyc < win_start or s_cyc > win_end:
            continue
        bin_cols["t"].append(max(0, s_cyc))
        bin_cols["dur"].append(cyc)
        bin_cols["mac_lanes"].append(vals[2])
        bin_cols["mac_act"].append(vals[3])
        bin_cols["mac_idle"].append(vals[4])
        bin_cols["ppu"].append(vals[5])
        bin_cols["st_act"].append(vals[6])
        bin_cols["st_wgt"].append(vals[7])
        bin_cols["st_db"].append(vals[8])
        bin_cols["st_store"].append(vals[9])
        bin_cols["dma_wgt"].append(vals[10])
        bin_cols["dma_ifm"].append(vals[11])
        bin_cols["dma_prm"].append(vals[12])
        bin_cols["dma_oth"].append(vals[13])
        bin_cols["dma_wr"].append(vals[14])
        bin_cols["ddr_rd"].append(vals[15])
        bin_cols["ddr_wr"].append(vals[16])
        bin_cols["ddr_wait"].append(vals[17])
        bin_cols["overlap"].append(vals[18])
        bin_cols["s_ifm"].append(vals[19])
        bin_cols["s_ofm"].append(vals[20])
        bin_cols["s_wgt"].append(vals[21])
        bin_cols["s_prm"].append(vals[22])
        bin_cols["cmdq"].append(vals[23])
        bin_cols["layer"].append(vals[24])

        totals["cycles"]       += cyc
        totals["mac_ops"]      += vals[2]
        totals["mac_active"]   += vals[3]
        totals["mac_starved"]  += vals[4]
        totals["ppu_aux"]      += vals[5]
        totals["stall_act"]    += vals[6]
        totals["stall_wgt"]    += vals[7]
        totals["stall_db"]     += vals[8]
        totals["stall_store"]  += vals[9]
        totals["dma_rd_wgt"]   += vals[10]
        totals["dma_rd_ifm"]   += vals[11]
        totals["dma_rd_param"] += vals[12]
        totals["dma_rd_other"] += vals[13]
        totals["dma_wr"]       += vals[14]
        totals["ddr_rd_beats"] += vals[15]
        totals["ddr_wr_beats"] += vals[16]
        totals["ddr_wait"]     += vals[17]
        totals["overlap"]      += vals[18]
        totals["sram_ifm"]     += vals[19]
        totals["sram_ofm"]     += vals[20]
        totals["sram_wgt"]     += vals[21]
        totals["sram_param"]   += vals[22]
        totals["cmdq_csr"]     += vals[23]

    # ─── Decode RLE Events per track ───
    per_track: Dict[int, List[Tuple[int, int, int, int]]] = {t: [] for t in range(NUM_TRACKS)}
    for i in range(num_events):
        s_cyc, dur, tid, sid, lseq = EVENT_STRUCT.unpack_from(raw_events, i * EVENT_STRUCT.size)
        if tid >= NUM_TRACKS or dur == 0:
            continue
        rel_s = s_cyc - origin
        if rel_s + dur < win_start or rel_s > win_end:
            continue
        if rel_s < 0:
            dur = dur + rel_s
            rel_s = 0
        if dur > 0:
            per_track[tid].append((rel_s, dur, sid, lseq))

    packed_tracks: Dict[str, List[int]] = {}
    track_meta: Dict[str, Dict[str, Any]] = {}
    for tid in range(NUM_TRACKS):
        raw_cnt = len(per_track[tid])
        ev = _merge_rle_track(per_track[tid], gap_merge=gap_merge) if gap_merge > 0 else per_track[tid]
        ev, eff_gap, truncated, exact_end = _cap_track_events(ev, max_events_per_track)
        flat: List[int] = []
        for s, d, st, ly in ev:
            flat.extend((s, d, st, ly))
        packed_tracks[str(tid)] = flat
        track_meta[str(tid)] = {
            "raw_events": raw_cnt,
            "stored_events": len(ev),
            "coalesce_gap": max(gap_merge, eff_gap),
            "truncated": truncated,
            "exact_end_cycle": exact_end if truncated else win_end,
        }

    bytes_per_beat = dma_bus_width // 8
    span_cycles = max(1, win_end - win_start)
    totals["ddr_rd_bytes"] = totals["ddr_rd_beats"] * bytes_per_beat
    totals["ddr_wr_bytes"] = totals["ddr_wr_beats"] * bytes_per_beat
    totals["peak_bw_gbps"] = round((bytes_per_beat * freq_mhz) / 1000.0, 3)
    totals["avg_bw_gbps"]  = round(
        ((totals["ddr_rd_bytes"] + totals["ddr_wr_bytes"]) * freq_mhz) / (span_cycles * 1000.0),
        3,
    )
    totals["mac_util_pct"] = round(
        100.0 * totals["mac_ops"] / (64.0 * span_cycles), 2
    )
    totals["overlap_pct"] = round(100.0 * totals["overlap"] / span_cycles, 2)

    return {
        "meta": {
            "title": title or os.path.basename(owtr_path),
            "source": "rtl_verilator",
            "dma_bus_width": dma_bus_width,
            "freq_mhz": freq_mhz,
            "bin_cycles": bin_cycles,
            "origin_cycle": origin,
            "start_cycle": win_start,
            "end_cycle": win_end,
            "total_cycles": span_cycles,
            "num_layers": len(layers),
            "num_bins": len(bin_cols["t"]),
            "track_stats": track_meta,
        },
        "schema": schema_payload(),
        "summary": totals,
        "layers": layers,
        "bins": bin_cols,
        "tracks": packed_tracks,
    }


def write_owtr(
    out_path: str,
    dma_bus_width: int,
    freq_mhz: int,
    bin_cycles: int,
    start_cycle: int,
    end_cycle: int,
    layers: List[Tuple],
    bins: List[Tuple],
    events: List[Tuple],
) -> None:
    """Write a binary `.owtr` file (used by demo_synth and tests)."""
    hdr = HEADER_STRUCT.pack(
        b"OWTR", 1, dma_bus_width, freq_mhz, bin_cycles, NUM_TRACKS,
        start_cycle, end_cycle, len(layers), len(bins), len(events),
    )
    with open(out_path, "wb") as f:
        f.write(hdr)
        for ly in layers:
            f.write(LAYER_STRUCT.pack(*ly))
        for b in bins:
            f.write(BIN_STRUCT.pack(*b))
        for ev in events:
            f.write(EVENT_STRUCT.pack(*ev))
