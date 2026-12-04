// Owlet Visual Profiler — Cycle-Accurate Verilator Hardware Trace Collector
// SPDX-License-Identifier: Apache-2.0
//
// Captures per-cycle activity across Compute (MAC / PPU / Aux / Stalls),
// External Memory (DMA Read / DMA Write / DDR Bus Beats), On-Chip SRAM
// (IFM / OFM / WGT / PARAM dual-port accesses), and Control (Layers / CMDQ / CSR).
//
// Stores two synchronized representations in a compact binary `.owtr` file:
//   1. Exact RLE state intervals (cycle-accurate transitions for zoom-to-cycle inspection)
//   2. Fixed-window counter bins (macro density, bandwidth, MAC lanes, overlap, stalls)

#ifndef OWLET_SOC_TRACE_COLLECTOR_H
#define OWLET_SOC_TRACE_COLLECTOR_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "Vsim.h"
#include "Vsim__Syms.h"

namespace owlet {

// Track IDs (must stay synchronized with profiler/core/trace_schema.py)
enum TrackId : uint8_t {
    TRK_CMDQ_CSR   = 0,  // 1=CMDQ Active, 2=Host CSR Access
    TRK_MAC        = 1,  // 1=MAC Active, 2=MAC Starved (Idle in MAC state)
    TRK_PPU_AUX    = 2,  // 1=PPU/WB, 2=Pool, 3=Add/Mul, 4=Resize, 5=Setup/Cfg
    TRK_STALL      = 3,  // 1=Wait Act, 2=Wait Wgt, 3=Wait Tile DB, 4=Wait Store WB
    TRK_DMA_RD     = 4,  // 1=WGT Load, 2=IFM Load, 3=PARAM Load, 4=OFM/AddB Load, 5=CMDQ Fetch
    TRK_DMA_WR     = 5,  // 1=OFM Store to DDR
    TRK_DDR_BUS    = 6,  // 1=DDR Read Beat, 2=DDR Write Beat, 3=DDR Wait/Latency
    TRK_SRAM_IFM   = 7,  // 1=PortA DMA, 2=PortB Rd, 3=PortB Wr, 4=Dual-Port (DMA+Compute)
    TRK_SRAM_OFM   = 8,  // 1=PortA DMA, 2=PortB Rd, 3=PortB Wr, 4=Dual-Port (DMA+Compute)
    TRK_SRAM_WGT   = 9,  // 1=PortA DMA Wgt, 2=PortB Compute Rd, 3=Dual-Port Ping-Pong
    TRK_SRAM_PARAM = 10, // 1=PortA DMA Param, 2=PortB PPU Rd, 3=Dual-Port Ping-Pong
    NUM_TRACKS     = 11
};

#pragma pack(push, 1)
struct OwtrHeader {
    char     magic[4];      // "OWTR"
    uint32_t version;       // 1
    uint32_t dma_bus_width; // 32 / 64 / 128
    uint32_t freq_mhz;      // default 200
    uint32_t bin_cycles;    // cycles per counter bin (default 1024)
    uint32_t num_tracks;    // NUM_TRACKS
    uint64_t start_cycle;   // first active NPU cycle
    uint64_t end_cycle;     // last active NPU cycle
    uint64_t num_layers;    // LayerSpan records
    uint64_t num_bins;      // CounterBin records
    uint64_t num_events;    // RleEvent records
};

struct LayerSpan {
    uint32_t seq_id;        // sequential invocation index (0, 1, 2, ...)
    uint16_t hw_layer_id;   // CSR/HW layer index
    uint8_t  op_type;       // reg_layer_mode[3:0]
    uint8_t  data_type;     // reg_layer_mode[4] (0=INT8, 1=INT16)
    uint64_t start_cycle;
    uint64_t end_cycle;
    uint64_t mac_ops;       // sum(mac_lanes)
    uint32_t mac_active_cyc;
    uint32_t compute_cyc;
    uint32_t dma_rd_cyc;
    uint32_t dma_wr_cyc;
    uint32_t overlap_cyc;
    uint32_t ddr_rd_beats;
    uint32_t ddr_wr_beats;
    uint32_t stall_act_cyc;
    uint32_t stall_wgt_cyc;
    uint32_t stall_db_cyc;
    uint32_t stall_store_cyc;
    uint32_t sram_ifm_cyc;
    uint32_t sram_ofm_cyc;
    uint32_t sram_wgt_cyc;
    uint32_t sram_param_cyc;
};

struct CounterBin {
    uint64_t start_cycle;
    uint32_t cycles;
    uint32_t mac_lanes_sum; // total MAC lanes fired in this bin
    uint16_t mac_active;
    uint16_t mac_starved;
    uint16_t ppu_aux;
    uint16_t stall_act;
    uint16_t stall_wgt;
    uint16_t stall_db;
    uint16_t stall_store;
    uint16_t dma_rd_wgt;
    uint16_t dma_rd_ifm;
    uint16_t dma_rd_param;
    uint16_t dma_rd_other;
    uint16_t dma_wr;
    uint16_t ddr_rd_beats;
    uint16_t ddr_wr_beats;
    uint16_t ddr_wait;
    uint16_t overlap;
    uint16_t sram_ifm;
    uint16_t sram_ofm;
    uint16_t sram_wgt;
    uint16_t sram_param;
    uint16_t cmdq_csr;
    int16_t  layer_seq;     // active LayerSpan seq_id (-1 if idle)
};

struct RleEvent {
    uint64_t start_cycle;
    uint32_t duration;
    uint8_t  track_id;
    uint8_t  state_id;
    int16_t  layer_seq;
};
#pragma pack(pop)

class SocTraceCollector {
public:
    explicit SocTraceCollector(uint32_t dma_bus_width = 128, uint32_t freq_mhz = 200)
        : dma_bus_width_(dma_bus_width),
          freq_mhz_(freq_mhz),
          bin_cycles_(1024),
          max_events_(4000000),
          detail_start_(0),
          detail_end_(UINT64_MAX),
          started_(false),
          first_cycle_(0),
          last_cycle_(0),
          layer_active_(false),
          curr_layer_seq_(-1),
          bin_valid_(false) {
        const char* p = std::getenv("OWLET_TRACE_OUT");
        out_path_ = p ? std::string(p) : std::string("owlet_trace.owtr");

        if (const char* b = std::getenv("OWLET_TRACE_BIN")) {
            uint32_t v = static_cast<uint32_t>(std::strtoul(b, nullptr, 10));
            if (v >= 64 && v <= 65536) bin_cycles_ = v;
        }
        if (const char* m = std::getenv("OWLET_TRACE_MAX_EVENTS")) {
            uint64_t v = std::strtoull(m, nullptr, 10);
            if (v >= 10000) max_events_ = v;
        }
        if (const char* s = std::getenv("OWLET_TRACE_DETAIL_START")) {
            detail_start_ = std::strtoull(s, nullptr, 10);
        }
        if (const char* e = std::getenv("OWLET_TRACE_DETAIL_END")) {
            detail_end_ = std::strtoull(e, nullptr, 10);
        }

        for (int i = 0; i < NUM_TRACKS; ++i) {
            cur_state_[i] = 0;
            cur_start_[i] = 0;
            cur_layer_[i] = -1;
        }
        std::memset(&cur_bin_, 0, sizeof(cur_bin_));
        cur_bin_.layer_seq = -1;
        std::memset(&cur_layer_span_, 0, sizeof(cur_layer_span_));
        events_.reserve(262144);
        bins_.reserve(16384);
        layers_.reserve(256);
    }

    inline void sample(uint64_t cycle, Vsim* top) {
        const auto* r = top->sim->npu_top;

        const bool hw_busy        = r->hw_busy != 0;
        const bool cmdq_busy      = r->cmdq_busy != 0;
        const bool slv_xfer       = (r->wb_slv_cyc_i != 0) &&
                                    (r->wb_slv_ack_o != 0);
        const bool rd_dma_busy    = r->rd_dma_busy != 0;
        const bool wr_dma_busy    = r->wr_dma_busy != 0;
        const bool compute_active = r->compute_active != 0;

        // Wait until the first real NPU/CMDQ activity (skip BIOS boot silence)
        if (!started_) {
            if (!hw_busy && !cmdq_busy && !rd_dma_busy && !wr_dma_busy) {
                return;
            }
            started_     = true;
            first_cycle_ = cycle;
            reset_bin(cycle);
        }

        const bool any_npu_active = hw_busy || cmdq_busy || rd_dma_busy || wr_dma_busy || compute_active || slv_xfer;
        if (any_npu_active) {
            last_cycle_ = cycle;
        }

        // ─── Layer span tracking ───
        const uint32_t layer_mode = r->reg_layer_mode;
        const uint8_t  op_type    = static_cast<uint8_t>(layer_mode & 0xFu);
        const uint8_t  data_type  = static_cast<uint8_t>((layer_mode >> 4) & 0x1u);
        const uint16_t hw_layer   = static_cast<uint16_t>(r->hw_curr_layer);

        if (hw_busy && !layer_active_) {
            layer_active_   = true;
            curr_layer_seq_ = static_cast<int16_t>(layers_.size());
            std::memset(&cur_layer_span_, 0, sizeof(cur_layer_span_));
            cur_layer_span_.seq_id      = static_cast<uint32_t>(curr_layer_seq_);
            cur_layer_span_.hw_layer_id = hw_layer;
            cur_layer_span_.op_type     = op_type;
            cur_layer_span_.data_type   = data_type;
            cur_layer_span_.start_cycle = cycle;
            cur_layer_span_.end_cycle   = cycle + 1;
        } else if (!hw_busy && layer_active_) {
            cur_layer_span_.end_cycle = cycle;
            layers_.push_back(cur_layer_span_);
            layer_active_   = false;
            curr_layer_seq_ = -1;
        }

        // ─── Read hardware signals ───
        const bool mac_fire   = r->mac_fire != 0;
        const uint32_t mac_l  = static_cast<uint32_t>(r->mac_lanes);
        const bool mac_idle   = r->mac_idle != 0;
        const bool st_is_wb   = r->st_is_wb != 0;
        const bool st_is_pool = r->st_is_pool != 0;
        const bool st_is_add  = r->st_is_add != 0;
        const bool st_is_rsz  = r->st_is_rsz != 0;
        const bool st_is_cfg  = r->st_is_cfg != 0;
        const bool ppu_active = (r->ppu_in_valid != 0) ||
                                (r->ppu_valid_w != 0);
        const bool wt_act     = r->wt_act != 0;
        const bool wt_wgt     = r->wt_wgt != 0;
        const bool wt_db      = r->wt_db != 0;
        const bool wt_store   = r->wt_store != 0;

        const uint8_t dma_sel = static_cast<uint8_t>(r->dma_bank_sel & 0x3u);

        const bool mst_cyc    = r->wb_mst_cyc_o != 0;
        const bool mst_we     = r->wb_mst_we_o != 0;
        const bool mst_ack    = r->wb_mst_ack_i != 0;

        const bool act_a_en   = r->act_a_en != 0;
        const bool act_b_en   = r->act_b_en != 0;
        const bool act_b_we   = r->act_phys0_b_we != 0;
        const bool ofm_a_en   = r->ofm_a_en != 0;
        const bool ofm_b_en   = r->ofm_b_en != 0;
        const bool ofm_b_we   = r->ofm_phys1_b_we != 0;
        const bool wgt_a_en   = r->wgt_a_en != 0;
        const bool wgt_b_en   = r->wgt_b_en != 0;
        const bool param_a_en = r->param_a_en != 0;
        const bool param_b_en = r->param_b_en != 0;

        // ─── Classify per-track states ───
        uint8_t st[NUM_TRACKS] = {0};

        // 0: CMDQ / CSR
        if (cmdq_busy)       st[TRK_CMDQ_CSR] = 1;
        else if (slv_xfer)   st[TRK_CMDQ_CSR] = 2;

        // 1: MAC Engine
        if (hw_busy && mac_fire)                 st[TRK_MAC] = 1;
        else if (compute_active && mac_idle)     st[TRK_MAC] = 2;

        // 2: PPU / Vector / Aux Compute
        if (compute_active) {
            if (ppu_active || st_is_wb) st[TRK_PPU_AUX] = 1;
            else if (st_is_pool)        st[TRK_PPU_AUX] = 2;
            else if (st_is_add)         st[TRK_PPU_AUX] = 3;
            else if (st_is_rsz)         st[TRK_PPU_AUX] = 4;
            else if (st_is_cfg)         st[TRK_PPU_AUX] = 5;
        }

        // 3: Compute Stalls
        if (compute_active) {
            if (wt_store)     st[TRK_STALL] = 4;
            else if (wt_db)   st[TRK_STALL] = 3;
            else if (wt_wgt)  st[TRK_STALL] = 2;
            else if (wt_act)  st[TRK_STALL] = 1;
        }

        // 4: DMA Read (DDR -> SRAM)
        if (rd_dma_busy) {
            if (dma_sel == 0)      st[TRK_DMA_RD] = 1; // WGT
            else if (dma_sel == 1) st[TRK_DMA_RD] = 2; // IFM
            else if (dma_sel == 2) st[TRK_DMA_RD] = 3; // PARAM
            else                   st[TRK_DMA_RD] = 4; // OFM / AddB
        } else if (cmdq_busy && mst_cyc && !mst_we) {
            st[TRK_DMA_RD] = 5; // CMDQ Fetch
        }

        // 5: DMA Write (SRAM -> DDR)
        if (wr_dma_busy) st[TRK_DMA_WR] = 1;

        // 6: DDR Bus Beat
        if (mst_cyc) {
            if (mst_ack) st[TRK_DDR_BUS] = mst_we ? 2 : 1;
            else         st[TRK_DDR_BUS] = 3;
        }

        // 7: IFM SRAM (Partition 0)
        if (act_a_en && act_b_en)    st[TRK_SRAM_IFM] = 4;
        else if (act_a_en)           st[TRK_SRAM_IFM] = 1;
        else if (act_b_en)           st[TRK_SRAM_IFM] = act_b_we ? 3 : 2;

        // 8: OFM SRAM (Partition 1)
        if (ofm_a_en && ofm_b_en)    st[TRK_SRAM_OFM] = 4;
        else if (ofm_a_en)           st[TRK_SRAM_OFM] = 1;
        else if (ofm_b_en)           st[TRK_SRAM_OFM] = ofm_b_we ? 3 : 2;

        // 9: WGT SRAM (Partition 2)
        if (wgt_a_en && wgt_b_en)    st[TRK_SRAM_WGT] = 3;
        else if (wgt_a_en)           st[TRK_SRAM_WGT] = 1;
        else if (wgt_b_en)           st[TRK_SRAM_WGT] = 2;

        // 10: PARAM SRAM
        if (param_a_en && param_b_en) st[TRK_SRAM_PARAM] = 3;
        else if (param_a_en)          st[TRK_SRAM_PARAM] = 1;
        else if (param_b_en)          st[TRK_SRAM_PARAM] = 2;

        const bool dma_any = rd_dma_busy || wr_dma_busy;
        const bool overlap = compute_active && dma_any;

        // ─── Accumulate layer summary counters ───
        if (layer_active_) {
            cur_layer_span_.end_cycle = cycle + 1;
            if (mac_fire) {
                cur_layer_span_.mac_ops += mac_l;
                cur_layer_span_.mac_active_cyc++;
            }
            if (compute_active) cur_layer_span_.compute_cyc++;
            if (rd_dma_busy)    cur_layer_span_.dma_rd_cyc++;
            if (wr_dma_busy)    cur_layer_span_.dma_wr_cyc++;
            if (overlap)        cur_layer_span_.overlap_cyc++;
            if (st[TRK_DDR_BUS] == 1) cur_layer_span_.ddr_rd_beats++;
            if (st[TRK_DDR_BUS] == 2) cur_layer_span_.ddr_wr_beats++;
            if (st[TRK_STALL] == 1)   cur_layer_span_.stall_act_cyc++;
            if (st[TRK_STALL] == 2)   cur_layer_span_.stall_wgt_cyc++;
            if (st[TRK_STALL] == 3)   cur_layer_span_.stall_db_cyc++;
            if (st[TRK_STALL] == 4)   cur_layer_span_.stall_store_cyc++;
            if (st[TRK_SRAM_IFM])     cur_layer_span_.sram_ifm_cyc++;
            if (st[TRK_SRAM_OFM])     cur_layer_span_.sram_ofm_cyc++;
            if (st[TRK_SRAM_WGT])     cur_layer_span_.sram_wgt_cyc++;
            if (st[TRK_SRAM_PARAM])   cur_layer_span_.sram_param_cyc++;
        }

        // ─── Accumulate counter bin ───
        if (bin_valid_ && (cycle - cur_bin_.start_cycle) >= bin_cycles_) {
            bins_.push_back(cur_bin_);
            reset_bin(cycle);
        }
        cur_bin_.cycles++;
        if (cur_bin_.layer_seq < 0 && curr_layer_seq_ >= 0) {
            cur_bin_.layer_seq = curr_layer_seq_;
        }
        if (st[TRK_MAC] == 1) {
            cur_bin_.mac_active++;
            cur_bin_.mac_lanes_sum += mac_l;
        } else if (st[TRK_MAC] == 2) {
            cur_bin_.mac_starved++;
        }
        if (st[TRK_PPU_AUX])      cur_bin_.ppu_aux++;
        if (st[TRK_STALL] == 1)   cur_bin_.stall_act++;
        if (st[TRK_STALL] == 2)   cur_bin_.stall_wgt++;
        if (st[TRK_STALL] == 3)   cur_bin_.stall_db++;
        if (st[TRK_STALL] == 4)   cur_bin_.stall_store++;
        if (st[TRK_DMA_RD] == 1)  cur_bin_.dma_rd_wgt++;
        if (st[TRK_DMA_RD] == 2)  cur_bin_.dma_rd_ifm++;
        if (st[TRK_DMA_RD] == 3)  cur_bin_.dma_rd_param++;
        if (st[TRK_DMA_RD] >= 4)  cur_bin_.dma_rd_other++;
        if (st[TRK_DMA_WR])       cur_bin_.dma_wr++;
        if (st[TRK_DDR_BUS] == 1) cur_bin_.ddr_rd_beats++;
        if (st[TRK_DDR_BUS] == 2) cur_bin_.ddr_wr_beats++;
        if (st[TRK_DDR_BUS] == 3) cur_bin_.ddr_wait++;
        if (overlap)              cur_bin_.overlap++;
        if (st[TRK_SRAM_IFM])     cur_bin_.sram_ifm++;
        if (st[TRK_SRAM_OFM])     cur_bin_.sram_ofm++;
        if (st[TRK_SRAM_WGT])     cur_bin_.sram_wgt++;
        if (st[TRK_SRAM_PARAM])   cur_bin_.sram_param++;
        if (st[TRK_CMDQ_CSR])     cur_bin_.cmdq_csr++;

        // ─── Update RLE intervals ───
        const bool in_detail = (cycle >= detail_start_) && (cycle <= detail_end_);
        for (uint8_t t = 0; t < NUM_TRACKS; ++t) {
            // Always capture macro tracks (CMDQ, DMA_RD, DMA_WR, STALL) even outside
            // fine detail window; high-frequency pulse tracks respect detail window & cap.
            const bool is_macro = (t == TRK_CMDQ_CSR || t == TRK_DMA_RD ||
                                   t == TRK_DMA_WR || t == TRK_STALL);
            const uint8_t ns = (in_detail || is_macro) ? st[t] : 0;
            if (ns != cur_state_[t]) {
                if (cur_state_[t] != 0 && events_.size() < max_events_) {
                    RleEvent ev;
                    ev.start_cycle = cur_start_[t];
                    ev.duration    = static_cast<uint32_t>(cycle - cur_start_[t]);
                    ev.track_id    = t;
                    ev.state_id    = cur_state_[t];
                    ev.layer_seq   = cur_layer_[t];
                    if (ev.duration > 0) events_.push_back(ev);
                }
                cur_state_[t] = ns;
                cur_start_[t] = cycle;
                cur_layer_[t] = curr_layer_seq_;
            }
        }
    }

    void flush_and_save() {
        if (!started_) {
            std::fprintf(stderr, "[OwletProfiler] No NPU activity observed; skipping trace write.\n");
            return;
        }
        const uint64_t end_cyc = last_cycle_ + 1;
        if (layer_active_) {
            cur_layer_span_.end_cycle = end_cyc;
            layers_.push_back(cur_layer_span_);
            layer_active_ = false;
        }
        if (bin_valid_ && cur_bin_.cycles > 0) {
            bins_.push_back(cur_bin_);
            bin_valid_ = false;
        }
        for (uint8_t t = 0; t < NUM_TRACKS; ++t) {
            if (cur_state_[t] != 0 && events_.size() < max_events_) {
                RleEvent ev;
                ev.start_cycle = cur_start_[t];
                ev.duration    = static_cast<uint32_t>(end_cyc - cur_start_[t]);
                ev.track_id    = t;
                ev.state_id    = cur_state_[t];
                ev.layer_seq   = cur_layer_[t];
                if (ev.duration > 0) events_.push_back(ev);
                cur_state_[t] = 0;
            }
        }

        // Trim trailing empty bins after last_cycle_
        while (!bins_.empty() && bins_.back().start_cycle > end_cyc) {
            bins_.pop_back();
        }

        FILE* fp = std::fopen(out_path_.c_str(), "wb");
        if (!fp) {
            std::fprintf(stderr, "[OwletProfiler] ERROR: failed to open %s for writing\n", out_path_.c_str());
            return;
        }

        OwtrHeader hdr;
        std::memcpy(hdr.magic, "OWTR", 4);
        hdr.version       = 1;
        hdr.dma_bus_width = dma_bus_width_;
        hdr.freq_mhz      = freq_mhz_;
        hdr.bin_cycles    = bin_cycles_;
        hdr.num_tracks    = NUM_TRACKS;
        hdr.start_cycle   = first_cycle_;
        hdr.end_cycle     = end_cyc;
        hdr.num_layers    = layers_.size();
        hdr.num_bins      = bins_.size();
        hdr.num_events    = events_.size();

        std::fwrite(&hdr, sizeof(hdr), 1, fp);
        if (!layers_.empty()) std::fwrite(layers_.data(), sizeof(LayerSpan), layers_.size(), fp);
        if (!bins_.empty())   std::fwrite(bins_.data(), sizeof(CounterBin), bins_.size(), fp);
        if (!events_.empty()) std::fwrite(events_.data(), sizeof(RleEvent), events_.size(), fp);
        std::fclose(fp);

        std::printf("[OwletProfiler] Trace saved -> %s | span=%lu cycles (%lu layers, %lu bins, %lu RLE events)\n",
                    out_path_.c_str(),
                    static_cast<unsigned long>(end_cyc - first_cycle_),
                    static_cast<unsigned long>(layers_.size()),
                    static_cast<unsigned long>(bins_.size()),
                    static_cast<unsigned long>(events_.size()));
    }

private:
    void reset_bin(uint64_t cycle) {
        std::memset(&cur_bin_, 0, sizeof(cur_bin_));
        cur_bin_.start_cycle = cycle;
        cur_bin_.layer_seq   = curr_layer_seq_;
        bin_valid_           = true;
    }

    uint32_t dma_bus_width_;
    uint32_t freq_mhz_;
    uint32_t bin_cycles_;
    uint64_t max_events_;
    uint64_t detail_start_;
    uint64_t detail_end_;
    std::string out_path_;

    bool     started_;
    uint64_t first_cycle_;
    uint64_t last_cycle_;

    bool      layer_active_;
    int16_t   curr_layer_seq_;
    LayerSpan cur_layer_span_;

    bool       bin_valid_;
    CounterBin cur_bin_;

    uint8_t  cur_state_[NUM_TRACKS];
    uint64_t cur_start_[NUM_TRACKS];
    int16_t  cur_layer_[NUM_TRACKS];

    std::vector<LayerSpan>  layers_;
    std::vector<CounterBin> bins_;
    std::vector<RleEvent>   events_;
};

}  // namespace owlet

#endif  // OWLET_SOC_TRACE_COLLECTOR_H
