"""
Owlet Visual Profiler — Track, Group, and State Schema.

Mirrors the TrackId / state enumerations in capture/soc_trace_collector.h so
hardware traces, offline synthesized traces, Perfetto exports, and the WebGL/
Canvas timeline viewer share a single source of truth.

SPDX-License-Identifier: Apache-2.0
"""

from typing import Dict, List, Any

OP_TYPE_NAMES: Dict[int, str] = {
    0: "Conv2D",
    1: "DWConv",
    2: "FC",
    3: "Pooling",
    4: "EltwiseAdd",
    5: "Resize",
    6: "Deconv2D",
    7: "Concat",
    8: "EltwiseMul",
}

OP_TYPE_COLORS: Dict[int, str] = {
    0: "#2e8b57",  # Conv2D: sea green
    1: "#1f9d8b",  # DWConv: teal
    2: "#4c78a8",  # FC: steel blue
    3: "#3b82f6",  # Pooling: bright blue
    4: "#8b5cf6",  # Add: violet
    5: "#ec4899",  # Resize: pink
    6: "#059669",  # Deconv: emerald
    7: "#64748b",  # Concat: slate
    8: "#a855f7",  # Mul: purple
}

# Track IDs (must match owlet::TrackId in soc_trace_collector.h)
TRK_CMDQ_CSR   = 0
TRK_MAC        = 1
TRK_PPU_AUX    = 2
TRK_STALL      = 3
TRK_DMA_RD     = 4
TRK_DMA_WR     = 5
TRK_DDR_BUS    = 6
TRK_SRAM_IFM   = 7
TRK_SRAM_OFM   = 8
TRK_SRAM_WGT   = 9
TRK_SRAM_PARAM = 10

TRACK_GROUPS: List[Dict[str, Any]] = [
    {
        "id": "control",
        "name": "Execution & Control",
        "color": "#60a5fa",
        "tracks": ["layers", TRK_CMDQ_CSR],
    },
    {
        "id": "compute",
        "name": "Compute Engines",
        "color": "#34d399",
        "tracks": [TRK_MAC, TRK_PPU_AUX, TRK_STALL, "counter_mac"],
    },
    {
        "id": "memory",
        "name": "External Memory / DMA",
        "color": "#fb923c",
        "tracks": [TRK_DMA_RD, TRK_DMA_WR, TRK_DDR_BUS, "counter_ddr"],
    },
    {
        "id": "sram",
        "name": "On-Chip SRAM (172 KB)",
        "color": "#c084fc",
        "tracks": [TRK_SRAM_IFM, TRK_SRAM_OFM, TRK_SRAM_WGT, TRK_SRAM_PARAM],
    },
]

TRACK_DEFS: Dict[int, Dict[str, Any]] = {
    TRK_CMDQ_CSR: {
        "id": TRK_CMDQ_CSR,
        "key": "cmdq_csr",
        "name": "CMDQ / Host CSR",
        "group": "control",
        "short": "CMDQ",
        "states": {
            1: {"name": "CMDQ Active", "color": "#38bdf8"},
            2: {"name": "Host CSR Access", "color": "#94a3b8"},
        },
    },
    TRK_MAC: {
        "id": TRK_MAC,
        "key": "mac",
        "name": "MAC Row / DW Array",
        "group": "compute",
        "short": "MAC",
        "states": {
            1: {"name": "MAC Active (64-lane)", "color": "#22c55e"},
            2: {"name": "MAC Starved (Idle)", "color": "#eab308"},
        },
    },
    TRK_PPU_AUX: {
        "id": TRK_PPU_AUX,
        "key": "ppu_aux",
        "name": "PPU / Aux Engines",
        "group": "compute",
        "short": "PPU",
        "states": {
            1: {"name": "PPU Requant / Drain", "color": "#06b6d4"},
            2: {"name": "Pooling", "color": "#3b82f6"},
            3: {"name": "Eltwise Add / Mul", "color": "#8b5cf6"},
            4: {"name": "Resize", "color": "#ec4899"},
            5: {"name": "Tile / OC Setup", "color": "#64748b"},
        },
    },
    TRK_STALL: {
        "id": TRK_STALL,
        "key": "stall",
        "name": "Compute Stall",
        "group": "compute",
        "short": "STALL",
        "states": {
            1: {"name": "Wait Act Gather", "color": "#f59e0b"},
            2: {"name": "Wait Weight Reload", "color": "#ef4444"},
            3: {"name": "Wait Tile DB", "color": "#dc2626"},
            4: {"name": "Wait Store WB", "color": "#b91c1c"},
        },
    },
    TRK_DMA_RD: {
        "id": TRK_DMA_RD,
        "key": "dma_rd",
        "name": "DMA Read (DDR -> SRAM)",
        "group": "memory",
        "short": "DMA_R",
        "states": {
            1: {"name": "Weight Load", "color": "#3b82f6"},
            2: {"name": "IFM Load", "color": "#14b8a6"},
            3: {"name": "Param Load", "color": "#a855f7"},
            4: {"name": "OFM / AddB Load", "color": "#0ea5e9"},
            5: {"name": "CMDQ Fetch", "color": "#64748b"},
        },
    },
    TRK_DMA_WR: {
        "id": TRK_DMA_WR,
        "key": "dma_wr",
        "name": "DMA Write (SRAM -> DDR)",
        "group": "memory",
        "short": "DMA_W",
        "states": {
            1: {"name": "OFM Store", "color": "#f97316"},
        },
    },
    TRK_DDR_BUS: {
        "id": TRK_DDR_BUS,
        "key": "ddr_bus",
        "name": "DDR Bus Beats",
        "group": "memory",
        "short": "DDR",
        "states": {
            1: {"name": "DDR Read Beat", "color": "#38bdf8"},
            2: {"name": "DDR Write Beat", "color": "#fb923c"},
            3: {"name": "DDR Wait / Latency", "color": "#7f1d1d"},
        },
    },
    TRK_SRAM_IFM: {
        "id": TRK_SRAM_IFM,
        "key": "sram_ifm",
        "name": "IFM SRAM (Part 0)",
        "group": "sram",
        "short": "IFM",
        "states": {
            1: {"name": "Port A (DMA)", "color": "#2dd4bf"},
            2: {"name": "Port B (Compute Rd)", "color": "#10b981"},
            3: {"name": "Port B (Compute Wr)", "color": "#84cc16"},
            4: {"name": "Dual-Port (DMA + Compute)", "color": "#fde047"},
        },
    },
    TRK_SRAM_OFM: {
        "id": TRK_SRAM_OFM,
        "key": "sram_ofm",
        "name": "OFM SRAM (Part 1)",
        "group": "sram",
        "short": "OFM",
        "states": {
            1: {"name": "Port A (DMA)", "color": "#fb923c"},
            2: {"name": "Port B (Rd / Store)", "color": "#f59e0b"},
            3: {"name": "Port B (PPU Wr)", "color": "#22d3ee"},
            4: {"name": "Dual-Port (DMA + PPU)", "color": "#fde047"},
        },
    },
    TRK_SRAM_WGT: {
        "id": TRK_SRAM_WGT,
        "key": "sram_wgt",
        "name": "WGT SRAM (Part 2)",
        "group": "sram",
        "short": "WGT",
        "states": {
            1: {"name": "Port A (DMA Wgt Load)", "color": "#60a5fa"},
            2: {"name": "Port B (Row/DW Rd)", "color": "#818cf8"},
            3: {"name": "Dual-Port Ping-Pong", "color": "#fde047"},
        },
    },
    TRK_SRAM_PARAM: {
        "id": TRK_SRAM_PARAM,
        "key": "sram_param",
        "name": "PARAM SRAM (12 KB)",
        "group": "sram",
        "short": "PRM",
        "states": {
            1: {"name": "Port A (DMA Param Load)", "color": "#c084fc"},
            2: {"name": "Port B (PPU Rd)", "color": "#e879f9"},
            3: {"name": "Dual-Port Ping-Pong", "color": "#fde047"},
        },
    },
}


def schema_payload() -> Dict[str, Any]:
    """Export JSON-serializable schema for the web timeline viewer."""
    return {
        "op_types": {str(k): v for k, v in OP_TYPE_NAMES.items()},
        "op_colors": {str(k): v for k, v in OP_TYPE_COLORS.items()},
        "groups": TRACK_GROUPS,
        "tracks": {str(k): v for k, v in TRACK_DEFS.items()},
    }
