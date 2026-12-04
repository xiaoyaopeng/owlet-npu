"""
Owlet Visual Profiler — Realistic Synthetic Demo Trace Generator.

Generates a cycle-accurate `.owtr` file depicting a representative 6-layer
edge-vision subgraph (Conv3x3 -> DWConv3x3 with WGT Ping-Pong -> PWConv1x1 ->
EltwiseAdd -> Resize2x -> FC), exercising Compute-DMA overlap, dual-port SRAM
concurrency, DDR4 bus latency, and stall attribution.

SPDX-License-Identifier: Apache-2.0
"""

from typing import List, Tuple

from .trace_parser import write_owtr
from .trace_schema import (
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
)


def generate_demo_owtr(out_path: str, dma_bus_width: int = 128, freq_mhz: int = 200) -> None:
    """Create a realistic 6-layer `.owtr` trace for testing and offline demos."""
    bin_cycles = 256
    events: List[Tuple[int, int, int, int, int]] = []
    layers: List[Tuple] = []

    # Layer specs: (op_type, dtype, tiles, wgt_load, ifm_load, prm_load, mac_per_tile, ppu_per_tile, stall_wgt, store_cyc)
    specs = [
        (0, 0, 4, 320,  640,  96, 1800, 160, 140, 480),  # L0 Conv2D 3x3
        (1, 0, 4, 180,  420,  96, 1400, 180,  60, 420),  # L1 DWConv 3x3
        (0, 0, 3, 760,  360, 128, 2200, 200, 320, 380),  # L2 PWConv 1x1 (weight-heavy)
        (4, 0, 2,   0,  520,  64,    0, 620,   0, 460),  # L3 EltwiseAdd
        (5, 0, 2,   0,  320,  48,    0, 540,   0, 520),  # L4 Resize 2x
        (2, 0, 2, 920,  160, 128, 1250, 140, 420, 180),  # L5 FC
    ]

    t = 100
    start_cycle = t

    # Track per-cycle bitmap accumulator for accurate CounterBins
    # First build all events, then materialize CounterBins from exact intervals.
    for seq_id, (op, dt, tiles, w_ld, i_ld, p_ld, mac_t, ppu_t, st_w, st_out) in enumerate(specs):
        # CMDQ descriptor fetch gap (18 cycles)
        events.append((t, 18, TRK_CMDQ_CSR, 1, -1))
        events.append((t, 12, TRK_DMA_RD, 5, -1))
        events.append((t, 10, TRK_DDR_BUS, 1, -1))
        events.append((t + 10, 4, TRK_DDR_BUS, 3, -1))
        t += 22

        ly_start = t
        cur = t

        mac_ops = 0
        mac_act_tot = 0
        comp_tot = 0
        dma_rd_tot = 0
        dma_wr_tot = 0
        overlap_tot = 0
        ddr_rd_b = 0
        ddr_wr_b = 0
        st_act_tot = 0
        st_wgt_tot = 0
        st_db_tot = 0
        st_store_tot = 0
        sr_ifm = sr_ofm = sr_wgt = sr_prm = 0

        # Initial cold DMA loads: WGT -> IFM -> PARAM
        if w_ld > 0:
            events.append((cur, w_ld, TRK_DMA_RD, 1, seq_id))
            events.append((cur, w_ld, TRK_SRAM_WGT, 1, seq_id))
            events.append((cur, int(w_ld * 0.82), TRK_DDR_BUS, 1, seq_id))
            events.append((cur + int(w_ld * 0.82), w_ld - int(w_ld * 0.82), TRK_DDR_BUS, 3, seq_id))
            dma_rd_tot += w_ld
            ddr_rd_b += int(w_ld * 0.82)
            sr_wgt += w_ld
            cur += w_ld

        if i_ld > 0:
            events.append((cur, i_ld, TRK_DMA_RD, 2, seq_id))
            events.append((cur, i_ld, TRK_SRAM_IFM, 1, seq_id))
            events.append((cur, int(i_ld * 0.86), TRK_DDR_BUS, 1, seq_id))
            events.append((cur + int(i_ld * 0.86), i_ld - int(i_ld * 0.86), TRK_DDR_BUS, 3, seq_id))
            dma_rd_tot += i_ld
            ddr_rd_b += int(i_ld * 0.86)
            sr_ifm += i_ld
            cur += i_ld

        if p_ld > 0:
            events.append((cur, p_ld, TRK_DMA_RD, 3, seq_id))
            events.append((cur, p_ld, TRK_SRAM_PARAM, 1, seq_id))
            events.append((cur, int(p_ld * 0.8), TRK_DDR_BUS, 1, seq_id))
            dma_rd_tot += p_ld
            ddr_rd_b += int(p_ld * 0.8)
            sr_prm += p_ld
            cur += p_ld

        # Tiled compute with overlapped DMA prefetch & store
        for ti in range(tiles):
            # Setup
            events.append((cur, 24, TRK_PPU_AUX, 5, seq_id))
            comp_tot += 24
            cur += 24

            if mac_t > 0:
                # Act gather warm-up stall
                g_st = 48
                events.append((cur, g_st, TRK_STALL, 1, seq_id))
                events.append((cur, g_st, TRK_SRAM_IFM, 2, seq_id))
                st_act_tot += g_st
                comp_tot += g_st
                sr_ifm += g_st
                cur += g_st

                # Main MAC burst + overlapped next-tile DMA prefetch (ping-pong!)
                seg_start = cur
                events.append((cur, mac_t, TRK_MAC, 1, seq_id))
                # Dual-port SRAM activity during overlapped prefetch
                pf_len = min(mac_t - 60, i_ld if ti + 1 < tiles else 0)
                if pf_len > 0:
                    events.append((cur + 20, pf_len, TRK_DMA_RD, 2, seq_id))
                    events.append((cur + 20, pf_len, TRK_SRAM_IFM, 4, seq_id))  # Dual-port!
                    events.append((cur + 20, int(pf_len * 0.85), TRK_DDR_BUS, 1, seq_id))
                    dma_rd_tot += pf_len
                    ddr_rd_b += int(pf_len * 0.85)
                    overlap_tot += pf_len
                    sr_ifm += mac_t
                else:
                    events.append((cur, mac_t, TRK_SRAM_IFM, 2, seq_id))
                    sr_ifm += mac_t

                # Weight SRAM ping-pong if weight-heavy
                wpf = min(mac_t - 100, w_ld // 2) if (w_ld > 200 and ti + 1 < tiles) else 0
                if wpf > 0:
                    events.append((cur + 40, wpf, TRK_SRAM_WGT, 3, seq_id))  # Dual-port Ping-Pong!
                else:
                    events.append((cur, mac_t, TRK_SRAM_WGT, 2, seq_id))
                sr_wgt += mac_t

                # Background PPU shadow drain overlapped with tail of MAC
                ppu_ov = min(ppu_t, mac_t // 3)
                events.append((cur + mac_t - ppu_ov, ppu_ov, TRK_PPU_AUX, 1, seq_id))
                events.append((cur + mac_t - ppu_ov, ppu_ov, TRK_SRAM_PARAM, 2, seq_id))
                events.append((cur + mac_t - ppu_ov, ppu_ov, TRK_SRAM_OFM, 3, seq_id))
                sr_prm += ppu_ov
                sr_ofm += ppu_ov

                lanes = 60 if op == 0 else (48 if op == 1 else 56)
                mac_ops += mac_t * lanes
                mac_act_tot += mac_t
                comp_tot += mac_t
                cur = seg_start + mac_t

                # Brief weight reload stall on weight-heavy layers
                if st_w > 0 and ti + 1 < tiles:
                    events.append((cur, st_w, TRK_STALL, 2, seq_id))
                    events.append((cur, st_w, TRK_DMA_RD, 1, seq_id))
                    events.append((cur, st_w, TRK_SRAM_WGT, 1, seq_id))
                    events.append((cur, int(st_w * 0.8), TRK_DDR_BUS, 2 if False else 1, seq_id))
                    st_wgt_tot += st_w
                    dma_rd_tot += st_w
                    ddr_rd_b += int(st_w * 0.8)
                    comp_tot += st_w
                    sr_wgt += st_w
                    cur += st_w
            else:
                # Non-MAC auxiliary op (Add / Resize / Pool)
                aux_st = 3 if op == 4 else (4 if op == 5 else 2)
                events.append((cur, ppu_t, TRK_PPU_AUX, aux_st, seq_id))
                events.append((cur, ppu_t, TRK_SRAM_IFM, 2, seq_id))
                events.append((cur, ppu_t, TRK_SRAM_OFM, 3, seq_id))
                events.append((cur, ppu_t // 2, TRK_SRAM_PARAM, 2, seq_id))
                comp_tot += ppu_t
                sr_ifm += ppu_t
                sr_ofm += ppu_t
                sr_prm += ppu_t // 2
                cur += ppu_t

            # Overlapped Store DMA of previous tile or tail store
            if st_out > 0:
                st_len = st_out // tiles
                if ti + 1 < tiles:
                    # Overlaps into next tile
                    events.append((cur, st_len, TRK_DMA_WR, 1, seq_id))
                    events.append((cur, st_len, TRK_SRAM_OFM, 4, seq_id))
                    events.append((cur, int(st_len * 0.85), TRK_DDR_BUS, 2, seq_id))
                    dma_wr_tot += st_len
                    ddr_wr_b += int(st_len * 0.85)
                    overlap_tot += st_len // 2
                    sr_ofm += st_len
                    # Small DB wait before next tile
                    db_w = 32
                    events.append((cur, db_w, TRK_STALL, 3, seq_id))
                    st_db_tot += db_w
                    cur += db_w
                else:
                    # Final tile store
                    events.append((cur, st_len, TRK_DMA_WR, 1, seq_id))
                    events.append((cur, st_len, TRK_SRAM_OFM, 2, seq_id))
                    events.append((cur, int(st_len * 0.88), TRK_DDR_BUS, 2, seq_id))
                    dma_wr_tot += st_len
                    ddr_wr_b += int(st_len * 0.88)
                    sr_ofm += st_len
                    cur += st_len

        ly_end = cur
        layers.append((
            seq_id, seq_id, op, dt,
            ly_start, ly_end, mac_ops,
            mac_act_tot, comp_tot, dma_rd_tot, dma_wr_tot, overlap_tot,
            ddr_rd_b, ddr_wr_b,
            st_act_tot, st_wgt_tot, st_db_tot, st_store_tot,
            sr_ifm, sr_ofm, sr_wgt, sr_prm,
        ))
        t = ly_end + 12

    end_cycle = t
    num_bins = (end_cycle - start_cycle + bin_cycles - 1) // bin_cycles
    bins_acc = [[0] * 25 for _ in range(num_bins)]
    for bi in range(num_bins):
        bs = start_cycle + bi * bin_cycles
        be = min(end_cycle, bs + bin_cycles)
        bins_acc[bi][0] = bs
        bins_acc[bi][1] = be - bs
        bins_acc[bi][24] = -1

    # Assign layer_seq to each bin
    for ly in layers:
        seq_id, _, _, _, ls, le = ly[:6]
        b0 = max(0, (ls - start_cycle) // bin_cycles)
        b1 = min(num_bins - 1, (le - start_cycle) // bin_cycles)
        for bi in range(b0, b1 + 1):
            if bins_acc[bi][24] < 0:
                bins_acc[bi][24] = seq_id

    # Accumulate RLE events into CounterBins
    for s, d, tid, sid, lseq in events:
        e = s + d
        b0 = max(0, (s - start_cycle) // bin_cycles)
        b1 = min(num_bins - 1, (e - 1 - start_cycle) // bin_cycles)
        for bi in range(b0, b1 + 1):
            bs = bins_acc[bi][0]
            be = bs + bins_acc[bi][1]
            ov = min(e, be) - max(s, bs)
            if ov <= 0:
                continue
            b = bins_acc[bi]
            if tid == TRK_MAC and sid == 1:
                b[3] += ov
                b[2] += ov * 56
            elif tid == TRK_MAC and sid == 2:
                b[4] += ov
            elif tid == TRK_PPU_AUX:
                b[5] += ov
            elif tid == TRK_STALL:
                b[5 + sid] += ov  # 6..9
            elif tid == TRK_DMA_RD:
                idx = 10 + min(3, sid - 1)  # 10..13
                b[idx] += ov
            elif tid == TRK_DMA_WR:
                b[14] += ov
            elif tid == TRK_DDR_BUS:
                b[14 + sid] += ov  # 15..17
            elif tid == TRK_SRAM_IFM:
                b[19] += ov
            elif tid == TRK_SRAM_OFM:
                b[20] += ov
            elif tid == TRK_SRAM_WGT:
                b[21] += ov
            elif tid == TRK_SRAM_PARAM:
                b[22] += ov
            elif tid == TRK_CMDQ_CSR:
                b[23] += ov

    # Estimate per-bin overlap from min(compute, dma)
    for b in bins_acc:
        comp = min(b[1], b[3] + b[5])
        dma = min(b[1], b[10] + b[11] + b[12] + b[13] + b[14])
        b[18] = min(comp, dma)
        for k in range(3, 24):
            b[k] = min(b[k], b[1])

    bins_tuples = [tuple(b) for b in bins_acc]
    write_owtr(
        out_path, dma_bus_width, freq_mhz, bin_cycles,
        start_cycle, end_cycle, layers, bins_tuples, events,
    )
