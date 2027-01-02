/*
 * Open-NPU SoC Firmware — Chained Model Inference Test Runner
 *
 * Runs INT8/INT16 coded models (c/e/s) with chained inference:
 * Layer N output → Layer N+1 input (DDR). Supports tiling,
 * per-OC weight reload, fused blocks, skip-connections, Add/Concat.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdint.h>
#include "soc_test_data.h"

/* ═══════════════════════════════════════════════════════════════════
 *  Memory map
 *  ═══════════════════════════════════════════════════════════════════ */
#define MAIN_RAM_BASE   0x40000000UL
#define NPU_BASE_ADDR   0x80000000UL

/* UART (LiteX CSR UART). The DDR PHY and controller occupy the slots the
 * simulation SoC leaves empty, so the board UART sits one bank higher. */
#ifdef FPGA_DEMO
#define UART_RXTX       (*(volatile uint32_t *)0xF0002800UL)
#define UART_TXFULL     (*(volatile uint32_t *)0xF0002804UL)
#define TIMER0_LOAD         (*(volatile uint32_t *)0xF0002000UL)
#define TIMER0_RELOAD       (*(volatile uint32_t *)0xF0002004UL)
#define TIMER0_EN           (*(volatile uint32_t *)0xF0002008UL)
#define TIMER0_UPDATE_VALUE (*(volatile uint32_t *)0xF000200CUL)
#define TIMER0_VALUE        (*(volatile uint32_t *)0xF0002010UL)
#else
#define UART_RXTX       (*(volatile uint32_t *)0xF0001800UL)
#define UART_TXFULL     (*(volatile uint32_t *)0xF0001804UL)
#endif

/* ═══════════════════════════════════════════════════════════════════
 *  NPU register offsets
 *  ═══════════════════════════════════════════════════════════════════ */
#define NPU_REG(off) (*(volatile uint32_t *)(NPU_BASE_ADDR + (off)))

#define REG_CTRL            0x000
#define REG_STATUS          0x004
#define REG_IRQ_EN          0x008
#define REG_IRQ_STATUS      0x00C
#define REG_ERROR_CODE      0x010
#define REG_VERSION         0x014
#define REG_HW_CONFIG       0x018
#define REG_PERF_CYCLES     0x01C
#define REG_PERF_MACS       0x020
#define REG_PERF_DMA        0x034
#define REG_PERF_COMPUTE    0x038
#define REG_PERF_OVERLAP    0x03C
#define REG_ST_MAC          0x1A0
#define REG_ST_WAIT         0x1A4
#define REG_ST_WB           0x1A8
#define REG_ST_POOL         0x1AC
#define REG_ST_ADD          0x1B0
#define REG_ST_RSZ          0x1B4
#define REG_ST_CFG          0x1B8
#define REG_ST_OTH          0x1BC
#define REG_WT_ACT          0x1C0
#define REG_WT_WGT          0x1C4
#define REG_WT_DB           0x1C8
#define REG_MAC_IDLE        0x1CC
#define REG_WT_STORE        0x1D0
#define REG_LAYER_MODE      0x040
#define REG_IN_DIM_HW       0x044
#define REG_IN_DIM_C        0x048
#define REG_OUT_DIM_HW      0x04C
#define REG_OUT_DIM_C       0x050
#define REG_KERNEL_SIZE     0x054
#define REG_STRIDE          0x058
#define REG_PADDING         0x05C
#define REG_POOL_CFG        0x060
#define REG_RESIZE_CFG      0x064
#define REG_DECONV_CFG      0x068
#define REG_CONCAT_CFG      0x06C
#define REG_TILE_CFG        0x070
#define REG_TILE_COUNT      0x074
#define REG_SRAM_BASE       0x078
#define REG_KERNEL_EFF      0x07C
#define REG_KERNEL_VOL      0x080
#define REG_K_DEPTH         0x084
#define REG_IN_HW_ELEMS     0x088
#define REG_IN_TOTAL_WORDS  0x08C
#define REG_TILE_TAIL_HW    0x090
#define REG_TILE_VOL_00     0x094
#define REG_TILE_VOL_01     0x098
#define REG_TILE_VOL_10     0x09C
#define REG_TILE_VOL_11     0x0A0
#define REG_CTRL_LOAD_CFG   0x0A4
#define REG_CTRL_2D_XFER_0  0x0A8
#define REG_CTRL_2D_XFER_1  0x0AC
#define REG_CTRL_IN_STRIDE_B  0x0B0
#define REG_CTRL_OUT_STRIDE_B 0x0B4
#define REG_CTRL_IN_FIRST_Y 0x0B8
#define REG_CTRL_IN_STEP_Y  0x0BC
#define REG_CTRL_IN_FIRST_X 0x0C0
#define REG_CTRL_IN_STEP_X  0x0C4
#define REG_CTRL_OUT_STEP_Y 0x0C8
#define REG_CTRL_OUT_STEP_X 0x0CC
#define REG_CTRL_OUT_ROW_W  0x0D0
#define REG_CTRL_OUT_XFER_0 0x0D4
#define REG_CTRL_OUT_XFER_1 0x0D8
#define REG_POOL_RECIP      0x0E4
#define REG_RSZ_SCALE_H_LO  0x0E8
#define REG_RSZ_SCALE_H_HI  0x0EC
#define REG_RSZ_SCALE_W_LO  0x0F0
#define REG_RSZ_SCALE_W_HI  0x0F4
#define REG_RSZ_TSTEP_H_LO  0x0F8
#define REG_RSZ_TSTEP_H_HI  0x0FC
#define REG_DMA_IN_ADDR     0x100
#define REG_DMA_OUT_ADDR    0x104
#define REG_DMA_WGT_ADDR    0x108
#define REG_DMA_PARAM_ADDR  0x10C
#define REG_DMA_IN_STRIDE   0x110
#define REG_DMA_OUT_STRIDE  0x114
#define REG_DMA_CTRL        0x118
#define REG_DMA_ADD_B_ADDR  0x120
#define REG_DMA_IN_SIZE     0x128
#define REG_DMA_WGT_SIZE    0x12C
#define REG_DMA_OUT_SIZE    0x130
#define REG_DMA_TILE_IN_SIZE 0x134
#define REG_DMA_TILE_OUT_SIZE 0x138
#define REG_DMA_TILE_IN_HW  0x13C
#define REG_DMA_STORE_MODE  0x140
#define REG_DMA_ROW_CFG     0x144
#define REG_DMA_WGT_PER_OC  0x148
#define REG_WGT_LAYOUT      0x14C
#define REG_NEXT_PARAM_ADDR 0x150
#define REG_NEXT_PARAM_CFG  0x154
#define REG_PARAM_BANK_CTRL 0x158
#define REG_NEXT_PARAM_STATUS 0x15C
#define REG_SUPER_CTRL      0x160
#define REG_SUPER_STATUS    0x164
#define REG_RSZ_TSTEP_W_LO  0x168
#define REG_RSZ_TSTEP_W_HI  0x16C
#define REG_RSZ_CSTEP_H_LO  0x170
#define REG_RSZ_CSTEP_H_HI  0x174
#define REG_RSZ_CSTEP_W_LO  0x178
#define REG_RSZ_CSTEP_W_HI  0x17C
#define REG_SUPER_IN_XFER_0 0x1D4
#define REG_SUPER_IN_XFER_1 0x1D8
#define REG_SUPER_IN_ROW_W  0x1DC
#define REG_SUPER_IN_COL_W  0x1E0
#define REG_CMDQ_ADDR       0x1E4
#define REG_CMDQ_CTRL       0x1E8
#define REG_CMDQ_STATUS     0x1EC
#define REG_SUPER_DESC_BASE 0x400
#define REG_POST_CTRL       0x180
#define REG_POST_PARAM_CNT  0x188
#define REG_POST_CLAMP      0x18C

/* Control bits */
#define CTRL_START      (1U << 0)

/* VexRiscv full data-cache writeback + invalidate. The NPU DMA port does not
 * snoop this cache, and JTAG writes DRAM behind it. */
static void flush_cpu_dcache(void) {
#ifdef FPGA_DEMO
    asm volatile(".word 0x500F" ::: "memory");
#else
    (void)0;
#endif
}

static void npu_ctrl_start(void) {
    flush_cpu_dcache();
    NPU_REG(REG_CTRL) = CTRL_START;
}
#define CTRL_SOFT_RST   (1U << 2)
#define CMDQ_START      (1U << 0)
#define CMDQ_STEP_EN    (1U << 1)
#define CMDQ_STATE_RST  (1U << 2)
#define CMDQ_ST_BUSY    (1U << 0)
#define CMDQ_ST_DONE    (1U << 1)
#define CMDQ_ST_ERR     (1U << 2)

/* Status bits */
#define STATUS_BUSY     (1U << 0)
#define STATUS_DONE     (1U << 3)
#define STATUS_ERROR    (1U << 2)
#define IRQ_DONE        (1U << 0)
#define IRQ_ERROR       (1U << 1)
#define IRQ_CMDQ_DONE   (1U << 3)

#define MAX_LAYERS 128

/* Must match soc/firmware/build_main_ram.py OUT_POISON.
 * Workspace DDR outputs are initialized to this, not golden. */
#define OUT_POISON      0xDEADBEEFu

/* sched_ctrl bits (model descriptor, programmed into DMA_CTRL). */
#define SCHED_DB_EN         (1U << 0)
#define SCHED_FUSE_START    (1U << 1)
#define SCHED_FUSE_MID      (1U << 2)
#define SCHED_FUSE_END      (1U << 3)
#define SCHED_FUSE_MASK     (SCHED_FUSE_START | SCHED_FUSE_MID | SCHED_FUSE_END)
#define SCHED_FUSE_STRIP    (1U << 5) /* Firmware-only Conv→Pool strip schedule. */
#define SCHED_NO_AUTO_DB    (1U << 6) /* Firmware-only: keep single-buffer PTS. */
#define SCHED_SUPER_BLOCK   (1U << 7) /* Firmware-only validated super-block schedule. */

/* HW_CONFIG (0x018) [23:16] is the total on-chip SRAM in KB
 * (IFM 32 + OFM 48 + weight 80 + param 12 = 172). Fusion swaps the
 * two activation banks, so the live cap is the smaller one: IFM,
 * 32KB = 8192 words. DB_EN halves that in sram_fuse_reuse.
 * Compile with -DNPU_IFM_KB_OVERRIDE=N to pin the IFM size. */
#ifndef NPU_SPAD_KB_OVERRIDE
#define NPU_SPAD_KB_OVERRIDE 0
#endif
#ifndef NPU_IFM_KB_OVERRIDE
#define NPU_IFM_KB_OVERRIDE 0
#endif
#ifndef NPU_OFM_KB_OVERRIDE
#define NPU_OFM_KB_OVERRIDE 0
#endif
#ifndef NPU_WGT_KB_OVERRIDE
#define NPU_WGT_KB_OVERRIDE 0
#endif
#ifndef NPU_POOL_BANK_KB_OVERRIDE
#define NPU_POOL_BANK_KB_OVERRIDE 0
#endif
#define HW_CFG_ARRAY_SIZE(v) ((v) & 0xFFu)
#define HW_CFG_SPAD_KB(v)    (((v) >> 16) & 0xFFu)
#define HW_CFG_DMA_WIDTH(v)  (32u << (((v) >> 27) & 0x3u))
#define HW_CFG_DMA_AXI4(v)   (((v) >> 29) & 0x1u)
#define NPU_SPAD_KB_DEFAULT  172u
#define NPU_IFM_KB           32u
#define NPU_OFM_KB           64u
#define NPU_WGT_KB           64u
#define NPU_POOL_BANK_KB     32u
#define NPU_POOL_BANK_WORDS  ((NPU_POOL_BANK_KB_OVERRIDE ? (uint32_t)NPU_POOL_BANK_KB_OVERRIDE : (uint32_t)NPU_POOL_BANK_KB) * 256u)
#define NPU_POOL_BANK_BYTES  (NPU_POOL_BANK_WORDS * 4u)

static uint32_t g_spad_kb;
static uint32_t g_act_words;
static uint32_t g_ofm_words;
static uint32_t g_wgt_words;

/* ═══════════════════════════════════════════════════════════════════
 *  UART helpers
 *  ═══════════════════════════════════════════════════════════════════ */
static void uart_putc(char c) {
    while (UART_TXFULL) {}
    UART_RXTX = (uint32_t)c;
}

static void uart_puts(const char *s) {
    while (*s) {
        if (*s == '\n') uart_putc('\r');
        uart_putc(*s++);
    }
}

static void uart_put_hex32(uint32_t v) {
    static const char hex[] = "0123456789ABCDEF";
    for (int i = 28; i >= 0; i -= 4)
        uart_putc(hex[(v >> i) & 0xF]);
}

static void uart_put_dec(int32_t v) {
    if (v < 0) { uart_putc('-'); v = -v; }
    if (v == 0) { uart_putc('0'); return; }
    char buf[12];
    int i = 0;
    while (v > 0) { buf[i++] = '0' + (v % 10); v /= 10; }
    while (--i >= 0) uart_putc(buf[i]);
}

/* ═══════════════════════════════════════════════════════════════════
 *  DCache flush/invalidate (VexRiscv custom instructions)
 *  ═══════════════════════════════════════════════════════════════════ */
static inline void dcache_flush(void) {
    /* Clean D-cache: write-back dirty lines to DDR */
    asm volatile(".word 0x500F" : : : "memory");
}
/* Invalidate cache line containing addr (VexRiscv custom instruction).
 * Use after DMA writes to DDR, before CPU reads. */
static inline void dcache_inval_addr(void *addr) {
    asm volatile(".word 0x003b" : : "r"(addr) : "memory");
}
/* Invalidate a range of DDR addresses (force CPU to re-read from DDR). */
static __attribute__((unused)) void
dcache_inval_range(volatile void *ptr, uint32_t size) {
    /* VexRiscv: use flush (0x500F) which also invalidates clean lines.
     * For NPU output, lines are clean (CPU didn't write), so flush = invalidate. */
    (void)ptr;
    (void)size;
    dcache_flush();
}

#define NPU_WGT_BASE     0x4002C000  /* workspace for wgt (16KB) */
#define NPU_PARAM_BASE   0x40030000  /* workspace for param (16KB) */
#define NPU_INPUT_BASE   0x40034000  /* workspace for input (16KB) */
#define NPU_OUTPUT_BASE  0x40038000  /* workspace for output (16KB) */
#define NPU_ADD_B_BASE   0x4003C000  /* workspace for add_b (16KB) */

/* Provide memcpy to satisfy compiler-generated calls */
__attribute__((noinline))
void *memcpy(void *dst, const void *src, uint32_t n) {
    char *d = (char *)dst;
    const char *s = (const char *)src;
    for (uint32_t i = 0; i < n; i++)
        d[i] = s[i];
    return dst;
}

__attribute__((noinline))
static __attribute__((unused)) void
memcpy_32(uint32_t dst, const uint32_t *src, uint32_t n_words) {
    volatile uint32_t *d = (volatile uint32_t *)dst;
    for (uint32_t i = 0; i < n_words; i++)
        d[i] = src[i];
}

/* ═══════════════════════════════════════════════════════════════════
 *  NPU SRAM geometry (from HW_CONFIG, not a baked-in 192KB)
 *  ═══════════════════════════════════════════════════════════════════ */
static uint32_t npu_act_words_from_spad_kb(uint32_t spad_kb) {
    /* Fusion cap is IFM, not total/4. spad_kb is only the CSR total. */
    (void)spad_kb;
    return (NPU_IFM_KB_OVERRIDE ? (uint32_t)NPU_IFM_KB_OVERRIDE
                                : (uint32_t)NPU_IFM_KB) * 256u;
}

static void npu_hw_probe(void) {
    uint32_t hwcfg = NPU_REG(REG_HW_CONFIG);
    uint32_t spad = NPU_SPAD_KB_OVERRIDE ? (uint32_t)NPU_SPAD_KB_OVERRIDE
                                         : HW_CFG_SPAD_KB(hwcfg);
    if (spad == 0)
        spad = NPU_SPAD_KB_DEFAULT;
    g_spad_kb = spad;
    g_act_words = npu_act_words_from_spad_kb(spad);
    g_ofm_words = (NPU_OFM_KB_OVERRIDE ? (uint32_t)NPU_OFM_KB_OVERRIDE
                                       : (uint32_t)NPU_OFM_KB) * 256u;
    g_wgt_words = (NPU_WGT_KB_OVERRIDE ? (uint32_t)NPU_WGT_KB_OVERRIDE
                                       : (uint32_t)NPU_WGT_KB) * 256u;
}

static uint16_t layer_tile_h(const uint32_t *e) {
    return (uint16_t)(e[19] & 0xFFFFu);
}

static int layer_is_slice_stream(const uint32_t *e) {
    uint32_t op = e[4] & 0xFu;
    if (layer_tile_h(e) != 0u || (e[15] >> 2) <= g_act_words)
        return 0;
    if (op == 3u)
        return ((e[18] >> 20) & 1u) != 0u;
    if (op == 1u) {
        uint32_t in_h = e[6] >> 16, in_w = e[6] & 0xFFFFu;
        uint32_t out_h = e[8] >> 16, out_w = e[8] & 0xFFFFu;
        uint32_t kh = e[10] & 0xFFu, kw = (e[10] >> 8) & 0xFFu;
        return (out_h == 1u && out_w == 1u && kh == in_h && kw == in_w);
    }
    return 0;
}

static uint32_t layer_out_base(const uint32_t *e) {
    /* IFM and OFM are separate physical banks. Conv/DW/Pool/Resize/FC/Add
     * write logical OFM at word 0; slice_stream writes at DW_STREAM_OUT_BASE
     * (g_ofm_words - 1024); Concat scatters after its resident input. */
    if (layer_is_slice_stream(e))
        return g_ofm_words - 1024u;
    if ((e[4] & 0xFu) == 7u) {
        uint32_t w = (e[23] > 0) ? (e[23] / 4u) : (e[15] / 4u);
        return (w + 3u) & ~3u;
    }
    return 0u;
}

static uint32_t layer_in_words(const uint32_t *e) {
    return e[15] / 4u;
}

static uint32_t layer_out_words(const uint32_t *e) {
    return e[17] / 4u;
}

/* 5 x 32KB unified pool (parameterized via NPU_POOL_BANK_WORDS).
 * e[21][11:8] is Partition 0 (IFM) banks and e[21][15:12] is Partition 2 (WGT)
 * banks. 0 keeps the probed default. Partition 1 (OFM) owns the remainder. */
static void layer_pool_words(const uint32_t *e, uint32_t *p0, uint32_t *p1) {
    uint32_t tot = g_act_words + g_ofm_words + g_wgt_words;
    uint32_t bw = NPU_POOL_BANK_WORDS;
    uint32_t n, def_w, def_i, wb, b, eff_wb, act_avail, def_i_clip, eff_ib;
    if (g_wgt_words == 0u || (tot % bw) != 0u || tot < 3u * bw) {
        *p0 = g_act_words;
        *p1 = g_ofm_words;
        return;
    }
    n = tot / bw;
    def_w = g_wgt_words / bw;
    def_i = g_act_words / bw;
    wb = (e[21] >> 12) & 0xFu;
    b = (e[21] >> 8) & 0xFu;
    eff_wb = (wb >= 1u && wb + 2u <= n) ? wb : def_w;
    if (eff_wb >= n) {
        *p0 = g_act_words;
        *p1 = g_ofm_words;
        return;
    }
    act_avail = n - eff_wb;
    def_i_clip = (def_i < act_avail) ? def_i : (act_avail >> 1);
    if (def_i_clip == 0u)
        def_i_clip = 1u;
    eff_ib = (b >= 1u && b < act_avail) ? b : def_i_clip;
    *p0 = eff_ib * bw;
    *p1 = (act_avail - eff_ib) * bw;
}

static uint32_t layer_p0_words(const uint32_t *e) {
    uint32_t p0, p1;
    layer_pool_words(e, &p0, &p1);
    return p0;
}

static uint32_t layer_p1_words(const uint32_t *e) {
    uint32_t p0, p1;
    layer_pool_words(e, &p0, &p1);
    return p1;
}

/* Is it safe to double-buffer this layer's tiles?
 *
 * DB_EN splits Act SRAM in half: the tile being computed plus everything it
 * reads must fit one half, because the other half holds the next tile's
 * prefetch. Add and Concat keep branch B in the same physical bank as branch
 * A, so their footprint is A + B, not just A. Checking only A let a
 * 19x20x32 Add tile (3040 + 3040 words) pass a 3072-word half and stomp the
 * prefetched half, which is what made L5/L8 fail.
 *
 * Returns the A+B words needed in the IFM half, or 0 if the layer cannot
 * use DB_EN at all. */
static int layer_db_ok(const uint32_t *e) {
    uint32_t op = e[4] & 0xFu;
    uint32_t tile_in, need, eb, tile_out, concat_b;

    if (layer_tile_h(e) == 0)          /* untiled: nothing to overlap */
        return 0;
    if (e[19] == 0)                    /* no tile_w either */
        return 0;
    if (g_act_words == 0)
        return 0;
    if (e[21] & SCHED_NO_AUTO_DB)
        return 0;
    /* Group-major layers also require aligned channel-slice bytes for DB_EN. */
    /* Concat scatters into an offset output region and later phases preload
     * that region. Its bank lifetime is not compatible with the current
     * background DB scheduler; keep the proven single-buffer path. */
    if (op == 7u)
        return 0;

    tile_in = e[23] / 4u;              /* tile_in_size is bytes */
    if (tile_in == 0)
        return 0;

    /* Add always has a same-size branch B. Concat phase 0 owns the initial
     * channels and has no carry-over preload; later phases preload a tile
     * with the full output-channel pitch. */
    eb = (e[5] & 1u) ? 2u : 1u;
    if (op == 4u) {
        need = tile_in * 2u;
    } else if (op == 7u && (e[18] & 0xFFFFu) != 0u) {
        concat_b = (uint32_t)(e[19] & 0xFFFFu)
                 * (uint32_t)(e[19] >> 16) * e[9] * eb / 4u;
        need = tile_in + concat_b;
    } else {
        need = tile_in;
    }

    uint32_t p0_words = layer_p0_words(e);
    uint32_t p1_words = layer_p1_words(e);
    if (need > p0_words / 2u)
        return 0;

    /* The output tile must fit the OFM half of this layer's active split. */
    tile_out = (uint32_t)(e[19] & 0xFFFFu) * (uint32_t)(e[19] >> 16)
             * e[9] * eb / 4u;
    if (tile_out == 0)
        tile_out = e[24] / 4u;
    if (tile_out > p1_words / 2u)
        return 0;

    return 1;
}

/* SRAM reuse is only valid when both layers are untiled (RTL skip_act_load
 * requires tile_h==0) AND the tensors fit in the live Partition 0 / Partition 1
 * SRAM under the chain's active role-swap parity (cur_swap == 1 when cur reads
 * p1 and writes p0; cur_swap == 0 when cur reads p0 and writes p1). */
static int sram_fuse_reuse(const uint32_t *prev, const uint32_t *cur,
                           uint32_t prev_idx, int cur_swap) {
    uint32_t ps, cs, act_base, need_in, need_out, p0_cap, p1_cap, in_cap, out_cap;
    int32_t cur_src;
    if (!prev || !cur || g_act_words == 0)
        return 0;
    if (layer_tile_h(prev) != 0 || layer_tile_h(cur) != 0)
        return 0;
    if (layer_is_slice_stream(cur))
        return 0;
    if (layer_is_slice_stream(prev) && (!cur_swap || ((prev[21] & 0xFF00u) != 0u)))
        return 0;
    ps = prev[21];
    cs = cur[21];
    if (cs & (SCHED_SUPER_BLOCK | SCHED_FUSE_STRIP))
        return 0;
    if ((ps & 0xFF00u) != (cs & 0xFF00u))
        return 0;
    cur_src = (int32_t)cur[34];
    if (cur_src >= 0 && cur_src != (int32_t)prev_idx)
        return 0;
    if ((ps & (SCHED_FUSE_START | SCHED_FUSE_MID)) == 0)
        return 0;
    if ((cs & (SCHED_FUSE_MID | SCHED_FUSE_END)) == 0)
        return 0;
    act_base = layer_out_base(prev);
    need_in  = act_base + (((cur[4] & 0xFu) == 4u)
                           ? (2u * layer_in_words(cur))
                           : layer_in_words(cur));
    need_out = layer_out_base(cur) + layer_out_words(cur);
    p0_cap = layer_p0_words(prev);
    p1_cap = layer_p1_words(prev);
    in_cap  = cur_swap ? p1_cap : p0_cap;
    out_cap = cur_swap ? p0_cap : p1_cap;
    if ((cs & SCHED_DB_EN) || (ps & SCHED_DB_EN)) {
        in_cap /= 2u;
        out_cap /= 2u;
    }
    if (need_in > in_cap || need_out > out_cap)
        return 0;
    return 1;
}

/* ═══════════════════════════════════════════════════════════════════
 *  NPU helpers & static delta-CSR pre-bake engine
 *  ═══════════════════════════════════════════════════════════════════ */

/* Scratch main_ram layout in the top 4 MB of the 128 MB main_ram
 * (0x47C00000 .. 0x47FFFFFF), well above BLOB_BASE and MODEL_DDR_BASE:
 *   0x47C00000 .. 0x47FDFFFF : g_baked_stream (3,968 KB = 991,232 words)
 *   0x47FE0000 .. 0x47FEFFFF : g_baked_meta   (64 KB, !PERF_ONLY golden info)
 *   0x47FF0000 .. 0x47FFFFFF : perf_layer_log (64 KB, PERF_HIST counters)
 */
#define BAKED_STREAM_BASE      ((uint32_t *)0x47C00000u)
#define BAKED_STREAM_MAX_WORDS 991232u
#define BAKED_END_SENTINEL     0xFFFFFFFFu

#define BAKE_FLG_SOFT_RST       (1u << 0)
#define BAKE_FLG_DYNAMIC_PBC    (1u << 1)
#define BAKE_FLG_HAS_NEXT_PARAM (1u << 2)
#define BAKE_FLG_SUPER_CLEANUP  (1u << 3)
#define BAKE_FLG_LOGICAL_END    (1u << 4)
#define BAKE_FLG_HIST_ZPAD(n)   (((uint32_t)(n) & 7u) << 6)
#define BAKE_FLG_GET_ZPAD(f)    (((f) >> 6) & 7u)

static int      g_bake_mode;
static int      g_bake_overflow;
static uint32_t g_bake_pos;
static uint32_t g_bake_hdr_pos;
static uint32_t g_bake_run_flags;
static uint32_t g_bake_super_ctrl_pending;
static int      g_bake_has_super_ctrl_pending;
static uint32_t g_shadow_csr[128];
static uint32_t g_shadow_super[4][44];

static __attribute__((unused)) void npu_reset(void) {
    /* CTRL_SOFT_RST is a 1-cycle self-clearing synchronous pulse in npu_csr. */
    NPU_REG(REG_CTRL) = CTRL_SOFT_RST;
    NPU_REG(REG_SUPER_CTRL) = 0;
    NPU_REG(REG_IRQ_STATUS) = 0x7;
    NPU_REG(REG_IRQ_EN) = 0;
}

/* Synchronize hardware CSR registers and software shadow tables to all-zero
 * once at model load / pre-bake time (outside the timed inference window). */
static void npu_reset_and_sync_shadow(void) {
    volatile uint32_t * const npu = (volatile uint32_t *)NPU_BASE_ADDR;
    npu[REG_CTRL >> 2] = CTRL_SOFT_RST;
    npu[REG_SUPER_CTRL >> 2] = 0u;
    for (uint32_t w = (0x040u >> 2); w < (0x200u >> 2); w++) {
        uint32_t off = w << 2;
        if (off == REG_SUPER_CTRL || off == 0x11Cu || off == 0x15Cu
                || off == 0x164u || off == REG_CMDQ_STATUS
                || (off >= 0x1A0u && off <= 0x1D0u))
            continue;
        npu[w] = 0u;
    }
    for (uint32_t s = 0u; s < 4u; s++) {
        uint32_t sc = (s << 8) | ((s == 3u) ? (1u << 3) : 0u);
        npu[REG_SUPER_CTRL >> 2] = sc;
        for (uint32_t i = 0u; i < 44u; i++) {
            npu[(REG_SUPER_DESC_BASE >> 2) + i] = 0u;
            g_shadow_super[s][i] = 0u;
        }
    }
    npu[REG_SUPER_CTRL >> 2] = 0u;
    npu[REG_IRQ_STATUS >> 2] = 0x7u;
    npu[REG_IRQ_EN >> 2] = 0u;
    for (uint32_t w = 0u; w < 128u; w++)
        g_shadow_csr[w] = 0u;
    g_bake_super_ctrl_pending = 0u;
    g_bake_has_super_ctrl_pending = 0;
}

static inline void bake_emit_pair(uint32_t mmio_addr, uint32_t val) {
    if (g_bake_pos + 2u >= BAKED_STREAM_MAX_WORDS) {
        g_bake_overflow = 1;
        return;
    }
    uint32_t *s = BAKED_STREAM_BASE;
    s[g_bake_pos++] = mmio_addr;
    s[g_bake_pos++] = val;
}

static inline void npu_cfg_write(uint32_t off, uint32_t val) {
    if (!g_bake_mode) {
        NPU_REG(off) = val;
        return;
    }
    /* Handled dynamically in 3 ALU ops at dispatch time. */
    if (off == REG_PARAM_BANK_CTRL)
        return;
    if (off == REG_SUPER_CTRL) {
        g_bake_super_ctrl_pending = val;
        g_bake_has_super_ctrl_pending = 1;
        return;
    }
    if (off >= REG_SUPER_DESC_BASE) {
        uint32_t slot = (g_bake_super_ctrl_pending >> 8) & 3u;
        uint32_t idx  = (off - REG_SUPER_DESC_BASE) >> 2;
        if (idx >= 44u || g_shadow_super[slot][idx] == val)
            return;
        if (g_bake_has_super_ctrl_pending
                && g_shadow_csr[REG_SUPER_CTRL >> 2] != g_bake_super_ctrl_pending) {
            g_shadow_csr[REG_SUPER_CTRL >> 2] = g_bake_super_ctrl_pending;
            bake_emit_pair((uint32_t)NPU_BASE_ADDR + REG_SUPER_CTRL,
                           g_bake_super_ctrl_pending);
        }
        g_shadow_super[slot][idx] = val;
        bake_emit_pair((uint32_t)NPU_BASE_ADDR + off, val);
        return;
    }
    {
        uint32_t widx = off >> 2;
        if (widx < 128u) {
            if (g_shadow_csr[widx] == val)
                return;
            g_shadow_csr[widx] = val;
        }
        bake_emit_pair((uint32_t)NPU_BASE_ADDR + off, val);
    }
}

static void bake_begin_hw_run(uint32_t init_flags) {
    if (g_bake_pos + 1u >= BAKED_STREAM_MAX_WORDS) {
        g_bake_overflow = 1;
        return;
    }
    g_bake_hdr_pos = g_bake_pos++;
    g_bake_run_flags = init_flags;
    BAKED_STREAM_BASE[g_bake_hdr_pos] = 0u;
}

static void bake_commit_hw_run(uint32_t extra_flags) {
    if (g_bake_overflow)
        return;
    if (g_bake_has_super_ctrl_pending) {
        if (g_shadow_csr[REG_SUPER_CTRL >> 2] != g_bake_super_ctrl_pending) {
            g_shadow_csr[REG_SUPER_CTRL >> 2] = g_bake_super_ctrl_pending;
            bake_emit_pair((uint32_t)NPU_BASE_ADDR + REG_SUPER_CTRL,
                           g_bake_super_ctrl_pending);
        }
        g_bake_has_super_ctrl_pending = 0;
    }
    uint32_t flags = g_bake_run_flags | extra_flags;
    uint32_t n_pairs = (g_bake_pos - (g_bake_hdr_pos + 1u)) >> 1;
    BAKED_STREAM_BASE[g_bake_hdr_pos] = (n_pairs & 0xFFFFu) | (flags << 16);
    if (flags & BAKE_FLG_SUPER_CLEANUP)
        g_shadow_csr[REG_SUPER_CTRL >> 2] = 0u;
}

static int npu_wait_done(void) {
    volatile uint32_t * const npu = (volatile uint32_t *)NPU_BASE_ADDR;
    uint32_t timeout = 200000000u;  /* 200M poll loops — ample margin with realistic DDR latency */
    while (timeout--) {
        uint32_t irq_st = npu[REG_IRQ_STATUS >> 2];
        /* Capacity guards and engine errors latch IRQ_ERROR in npu_csr. */
        if (irq_st & (IRQ_DONE | IRQ_ERROR))
            return (irq_st & IRQ_ERROR) ? -1 : 0;
    }
    return -2; /* timeout */
}

/*
 * npu_program_layer — program ALL CSRs from 37-word layer_entry_t.
 * Mirrors test_npu_dma_e2e.py:program_layer() CSR sequence.
 *
 * Parameters:
 *   e: pointer to 37-word layer entry
 *   runtime_in_addr: resolved input DDR address (layer 0: from entry[32],
 *                    N>0: producing layer's ddr_out_addr)
 *   runtime_add_b_addr: resolved Add/Concat branch-B DDR address (0 if none)
 *   act_base: SRAM word address to read activations from.
 *             0 for a normal DDR load; previous layer's out_base for
 *             non-tiled FUSE_MID/END (skip_act_load).
 *   dma_ctrl: sched_ctrl with FUSE bits kept only when SRAM reuse is safe.
 */
static void npu_program_layer(const uint32_t *e,
                              uint32_t runtime_in_addr,
                              uint32_t runtime_add_b_addr,
                              uint32_t act_base,
                              uint32_t dma_ctrl,
                              int param_preloaded,
                              uint32_t param_bank,
                              uint32_t next_param_addr,
                              uint32_t next_param_words,
                              uint32_t next_param_bank) {
    /* Preserve every legacy A-E path even after a debugger/earlier test wrote
     * the experimental descriptor window. */
    npu_cfg_write(REG_SUPER_CTRL, 0);
    uint32_t op_type   = e[4];
    uint32_t data_type = e[5];
    uint32_t in_zp     = e[28];

    /* Layer mode: op_type | data_type | in_zp */
    npu_cfg_write(REG_LAYER_MODE, (op_type & 0xF) | ((data_type & 1) << 4)
                                  | ((in_zp & 0xFFFF) << 8));

    /* Dimensions */
    npu_cfg_write(REG_IN_DIM_HW,  e[6]);
    npu_cfg_write(REG_IN_DIM_C,   e[7]);
    npu_cfg_write(REG_OUT_DIM_HW, e[8]);
    npu_cfg_write(REG_OUT_DIM_C,  e[9]);

    /* Kernel + dilation ([31:16]), stride, padding */
    npu_cfg_write(REG_KERNEL_SIZE, e[10]);
    npu_cfg_write(REG_STRIDE,      e[11]);
    npu_cfg_write(REG_PADDING,     e[12]);

    /* Operator-specific config */
    uint32_t cfg_aux = e[18];
    if (op_type == 3)      npu_cfg_write(REG_POOL_CFG,    cfg_aux);
    else if (op_type == 5) npu_cfg_write(REG_RESIZE_CFG,  cfg_aux);
    else if (op_type == 6) npu_cfg_write(REG_DECONV_CFG,  cfg_aux);
    else if (op_type == 7) npu_cfg_write(REG_CONCAT_CFG,  cfg_aux);

    /* Tiling */
    npu_cfg_write(REG_TILE_CFG,   e[19]);  /* tile_h | (tile_w<<16) */
    npu_cfg_write(REG_TILE_COUNT, e[20]);  /* tile_num_h | (tile_num_w<<16) */

    /* OFM is a separate bank, so conv/depthwise/pool write at word 0.
     * The old offset (input tile size) placed the output after the
     * input in a shared SRAM. On a wide layer that offset plus the
     * output tile no longer fits in the OFM half.
     * Add keeps the offset: branch B is loaded after branch A in the IFM. */
    uint32_t out_base = 0;
    if (op_type == 4 || op_type == 7) {
        uint32_t w = (e[23] > 0) ? (e[23] / 4u) : (e[15] / 4u);
        out_base = (w + 3u) & ~3u;
    }
    npu_cfg_write(REG_SRAM_BASE, (out_base << 16) | (act_base & 0xFFFFu));

    /* DMA addresses — runtime-resolved input, metadata for wgt/param/out */
    npu_cfg_write(REG_DMA_IN_ADDR,    runtime_in_addr);
    npu_cfg_write(REG_DMA_OUT_ADDR,   e[31]);
    npu_cfg_write(REG_DMA_WGT_ADDR,   e[29]);
    npu_cfg_write(REG_DMA_PARAM_ADDR, e[30]);

    /* Add/Concat branch B — always write to clear stale value from previous layer */
    npu_cfg_write(REG_DMA_ADD_B_ADDR, (op_type == 4 || op_type == 7) ? runtime_add_b_addr : 0);

    /* DMA sizes */
    npu_cfg_write(REG_DMA_IN_SIZE,  e[15]);
    npu_cfg_write(REG_DMA_WGT_SIZE, e[16]);
    npu_cfg_write(REG_DMA_OUT_SIZE, e[17]);

    /* Per-OC weight reload */
    npu_cfg_write(REG_DMA_WGT_PER_OC, e[26]);

    /* Weight blob layout: the 64-lane row uses K-major dense weights.
     * Must be written every layer so a stale compatibility value cannot
     * select an unsupported legacy layout. */
    npu_cfg_write(REG_WGT_LAYOUT, e[36]);
    npu_cfg_write(REG_NEXT_PARAM_ADDR, next_param_addr);
    npu_cfg_write(REG_NEXT_PARAM_CFG, next_param_words
        ? (0x80000000u | next_param_words) : 0);
    npu_cfg_write(REG_PARAM_BANK_CTRL, (param_bank & 1u)
        | (param_preloaded ? 2u : 0u) | ((next_param_bank & 1u) << 2));

    /* Tiled DB_EN prefetch + PTS 2D DMA */
    npu_cfg_write(REG_DMA_TILE_IN_SIZE, e[23]);
    /* STORE_MODE must be written unconditionally — in a chained run a stale
     * PTS_EN=1 from a previous tiled layer would otherwise divert a non-PTS
     * layer's final store to the S_TILE_STORE path with the wrong source
     * address (output read back as zeros). */
    npu_cfg_write(REG_DMA_STORE_MODE,    e[22]);
    npu_cfg_write(REG_DMA_TILE_OUT_SIZE, e[24]);
    npu_cfg_write(REG_DMA_ROW_CFG,       e[25]);

    /* Strides: in_stride = in_w * in_c * elem_bytes for 2D tiled load (chain mode) */
    {
        uint32_t in_w = e[6] & 0xFFFF;  /* IN_DIM_HW[15:0] = W */
        uint32_t in_c = e[7];
        uint32_t eb = (e[5] & 1) ? 2 : 1;
        /* Set in_stride for tiled layers when input is NHWC (chain mode).
         * Layer 0 input is pre-packed contiguous → in_stride=0 (1D mode).
         * Chain input from previous layer → in_stride=NHWC row width. */
        int is_nhwc_input = (runtime_in_addr != e[32]);  /* not layer-0 packed data */
        uint32_t in_stride_val = (e[19] != 0 && is_nhwc_input) ? (in_w * in_c * eb) : 0;
        npu_cfg_write(REG_DMA_IN_STRIDE, in_stride_val);
    }
    npu_cfg_write(REG_DMA_OUT_STRIDE, 0);

    /* DMA control: keep DB_EN/PTS. Keep FUSE_* only when the caller decided
     * SRAM reuse is safe (dma_ctrl already stripped otherwise). */
    npu_cfg_write(REG_DMA_CTRL, dma_ctrl);

    /* Post-processing */
    npu_cfg_write(REG_POST_CTRL,      e[13]);
    npu_cfg_write(REG_POST_PARAM_CNT, e[14]);
    npu_cfg_write(REG_POST_CLAMP,     e[27]);  /* clamp_max in [15:0] */

    /* Offline precomputed geometry / 2D DMA step / Resize Q40 / AvgPool CSRs */
    {
        uint32_t eb = (data_type & 1u) ? 2u : 1u;
        uint32_t in_h = e[6] >> 16, in_w = e[6] & 0xFFFFu, in_c = e[7];
        uint32_t out_h = e[8] >> 16, out_w = e[8] & 0xFFFFu, out_c = e[9];
        uint32_t kh = e[10] & 0xFFu, kw = (e[10] >> 8) & 0xFFu;
        uint32_t dh = (e[10] >> 16) & 0xFFu, dw = (e[10] >> 24) & 0xFFu;
        uint32_t sh = e[11] & 0xFFu, sw = (e[11] >> 8) & 0xFFu;
        uint32_t pt = e[12] & 0xFFu, pl = (e[12] >> 8) & 0xFFu;
        uint32_t th = e[19] & 0xFFFFu, tw = e[19] >> 16;
        uint32_t nh = e[20] & 0xFFFFu, nw = e[20] >> 16;
        uint32_t kh_eff, kw_eff, ntap, t_sh, t_sw;
        if (!dh) dh = 1u;
        if (!dw) dw = 1u;
        if (op_type == 3u) {
            uint32_t gp = (cfg_aux >> 20) & 1u;
            uint32_t ph = gp ? in_h : ((cfg_aux >> 4) & 0xFu);
            uint32_t pw = gp ? in_w : ((cfg_aux >> 8) & 0xFu);
            t_sh = gp ? in_h : ((cfg_aux >> 12) & 0xFu);
            t_sw = gp ? in_w : ((cfg_aux >> 16) & 0xFu);
            kh_eff = ph; kw_eff = pw; ntap = ph * pw;
        } else {
            kh_eff = kh ? ((kh - 1u) * dh + 1u) : 0u;
            kw_eff = kw ? ((kw - 1u) * dw + 1u) : 0u;
            ntap = kh * kw;
            t_sh = sh; t_sw = sw;
        }
        uint32_t in_hw = in_h * in_w;
        uint32_t in_str = in_w * in_c * eb;
        uint32_t out_str = out_w * out_c * eb;
        uint32_t eff_th = th ? th : out_h, eff_tw = th ? tw : out_w;
        uint32_t eff_nh = (th && nh) ? nh : 1u, eff_nw = (th && nw) ? nw : 1u;
        uint32_t last_th = th ? (out_h - (eff_nh - 1u) * th) : out_h;
        uint32_t last_tw = th ? (out_w - (eff_nw - 1u) * tw) : out_w;
        if (last_th == 0u || last_th > eff_th) last_th = eff_th;
        if (last_tw == 0u || last_tw > eff_tw) last_tw = eff_tw;
        uint32_t vol_ch = (op_type == 4u) ? out_c : ((op_type == 7u) ? in_c : 1u);
        int is_nhwc_in = (runtime_in_addr != e[32]);
        /* Full-width NHWC strip tiles (nw==1) load exact in_w rows without SRAM pad_left
         * columns, keeping DMA start/row addresses 16B-aligned (S4) even when pad_left*in_c*eb%16!=0. */
        uint32_t strip_x_abs = (th != 0u && eff_nw == 1u && is_nhwc_in
                                && op_type != 4u && op_type != 5u
                                && op_type != 6u && op_type != 7u) ? 1u : 0u;
        uint32_t tile_in_h, tile_in_w;
        if (th == 0u) {
            tile_in_h = in_h; tile_in_w = in_w;
        } else if (op_type == 4u || op_type == 7u) {
            tile_in_h = th; tile_in_w = tw;
        } else if (op_type == 5u) {
            uint32_t rsh = (cfg_aux >> 8) & 0xFFu, rsw = (cfg_aux >> 16) & 0xFFu;
            if (!rsh) rsh = 1u;
            if (!rsw) rsw = 1u;
            if (in_h && out_h > in_h * rsh) rsh = (out_h + in_h - 1u) / in_h;
            if (in_w && out_w > in_w * rsw) rsw = (out_w + in_w - 1u) / in_w;
            uint32_t halo = (cfg_aux & 0xFFu) ? 2u : 1u;
            tile_in_h = (th + rsh - 1u) / rsh + halo;
            tile_in_w = (tw + rsw - 1u) / rsw + halo;
        } else {
            tile_in_h = (th - 1u) * t_sh + kh_eff;
            tile_in_w = strip_x_abs ? in_w : ((tw - 1u) * t_sw + kw_eff);
        }
        uint32_t is_ac = (op_type == 4u || op_type == 7u) ? 1u : 0u;
        uint32_t pl_eff = (is_ac || strip_x_abs) ? 0u : pl, pt_eff = is_ac ? 0u : pt;
        uint32_t pad_left_w = (pl_eff * in_c * eb) >> 2;
        uint32_t load_row_w = (tile_in_w * in_c * eb) >> 2;
        uint32_t pad_top_sw = pt_eff * load_row_w;
        uint32_t xfer_0 = 0u, xfer_1 = 0u;
        if (op_type == 5u) {
            uint32_t cih = (in_h < tile_in_h) ? in_h : tile_in_h;
            xfer_0 = (cih * load_row_w) & 0xFFFFu;
        } else {
            uint32_t r0 = (tile_in_h > pt_eff) ? (tile_in_h - pt_eff) : 0u;
            uint32_t c0 = (load_row_w > pad_left_w) ? (load_row_w - pad_left_w) : 0u;
            xfer_0 = (((r0 * load_row_w) & 0xFFFFu) << 16) | ((r0 * c0) & 0xFFFFu);
            xfer_1 = (((tile_in_h * load_row_w) & 0xFFFFu) << 16) | ((tile_in_h * c0) & 0xFFFFu);
        }
        uint32_t sh2d = is_ac ? 1u : t_sh, sw2d = is_ac ? 1u : t_sw;
        uint32_t fy_r = (th * sh2d > pt_eff) ? (th * sh2d - pt_eff) : 0u;
        uint32_t fx_c = (tw * sw2d > pl_eff) ? (tw * sw2d - pl_eff) : 0u;
        uint32_t pad_orw = (eff_tw * out_c * eb) >> 2;
        uint32_t lst_orw = (last_tw * out_c * eb) >> 2;

        npu_cfg_write(REG_KERNEL_EFF,      ((kw_eff & 0xFFFFu) << 16) | (kh_eff & 0xFFFFu));
        npu_cfg_write(REG_KERNEL_VOL,      ((pad_left_w & 0xFFFFu) << 16) | (ntap & 0xFFFFu));
        npu_cfg_write(REG_K_DEPTH,         ntap * in_c);
        npu_cfg_write(REG_IN_HW_ELEMS,     in_hw);
        npu_cfg_write(REG_IN_TOTAL_WORDS,  (in_hw * in_c * eb) >> 2);
        npu_cfg_write(REG_TILE_TAIL_HW,    ((last_tw & 0xFFFFu) << 16) | (last_th & 0xFFFFu));
        npu_cfg_write(REG_TILE_VOL_00,     eff_th * eff_tw * vol_ch);
        npu_cfg_write(REG_TILE_VOL_01,     eff_th * last_tw * vol_ch);
        npu_cfg_write(REG_TILE_VOL_10,     last_th * eff_tw * vol_ch);
        npu_cfg_write(REG_TILE_VOL_11,     last_th * last_tw * vol_ch);
        npu_cfg_write(REG_DMA_TILE_IN_HW,  ((tile_in_h & 0xFFFFu) << 16) | (tile_in_w & 0xFFFFu));
        npu_cfg_write(REG_CTRL_LOAD_CFG,   ((pad_top_sw & 0xFFFFu) << 16) | (load_row_w & 0xFFFFu));
        npu_cfg_write(REG_CTRL_2D_XFER_0,  xfer_0);
        npu_cfg_write(REG_CTRL_2D_XFER_1,  xfer_1);
        npu_cfg_write(REG_CTRL_IN_STRIDE_B,  in_str);
        npu_cfg_write(REG_CTRL_OUT_STRIDE_B, out_str);
        npu_cfg_write(REG_CTRL_IN_FIRST_Y, th ? (fy_r * in_str) : 0u);
        npu_cfg_write(REG_CTRL_IN_STEP_Y,  th ? ((th * sh2d) * in_str) : 0u);
        npu_cfg_write(REG_CTRL_IN_FIRST_X, th ? (fx_c * in_c * eb) : 0u);
        npu_cfg_write(REG_CTRL_IN_STEP_X,  th ? ((tw * sw2d) * in_c * eb) : 0u);
        npu_cfg_write(REG_CTRL_OUT_STEP_Y, th ? (th * out_str) : 0u);
        npu_cfg_write(REG_CTRL_OUT_STEP_X, th ? (tw * out_c * eb) : 0u);
        npu_cfg_write(REG_CTRL_OUT_ROW_W,  ((lst_orw & 0xFFFFu) << 16) | (pad_orw & 0xFFFFu));
        npu_cfg_write(REG_CTRL_OUT_XFER_0, (((eff_th * lst_orw) & 0xFFFFu) << 16) | ((eff_th * pad_orw) & 0xFFFFu));
        npu_cfg_write(REG_CTRL_OUT_XFER_1, (((last_th * lst_orw) & 0xFFFFu) << 16) | ((last_th * pad_orw) & 0xFFFFu));

        if (op_type == 3u && ntap > 0u) {
            uint32_t rcp = 0u;
            switch (ntap) {
                case 1u: case 2u: case 4u: rcp = 0x40000000u; break;
                case 3u:  rcp = 0x55555556u; break;
                case 5u:  rcp = 0x33333333u; break;
                case 6u:  rcp = 0x2AAAAAABu; break;
                case 7u:  rcp = 0x24924925u; break;
                case 8u:  rcp = 0x20000000u; break;
                case 9u:  rcp = 0x1C71C71Cu; break;
                case 10u: rcp = 0x1999999Au; break;
                case 11u: rcp = 0x1745D174u; break;
                case 12u: rcp = 0x15555555u; break;
                case 13u: rcp = 0x13B13B14u; break;
                case 14u: rcp = 0x12492492u; break;
                case 15u: rcp = 0x11111111u; break;
                case 16u: rcp = 0x10000000u; break;
                case 25u: rcp = 0x0A3D70A4u; break;
                case 36u: rcp = 0x071C71C7u; break;
                case 49u: rcp = 0x05405405u; break;
                case 64u: rcp = 0x04000000u; break;
                default: {
                    uint32_t rem = 1u;
                    for (int b = 0; b < 32; b++) {
                        uint32_t rn = rem << 1;
                        uint32_t ge = (rn >= ntap) ? 1u : 0u;
                        rem = ge ? (rn - ntap) : rn;
                        rcp = (rcp << 1) | ge;
                    }
                    break;
                }
            }
            npu_cfg_write(REG_POOL_RECIP, rcp);
        }
        if (op_type == 5u) {
            uint32_t rmode = cfg_aux & 0xFFu;
            uint32_t dh_div = rmode ? (out_h > 1u ? out_h - 1u : 0u) : out_h;
            uint32_t dw_div = rmode ? (out_w > 1u ? out_w - 1u : 0u) : out_w;
            uint64_t rcp_h = 0ULL, rcp_w = 0ULL, c_rcp_h = 0ULL, c_rcp_w = 0ULL;
            if (dh_div) {
                uint32_t rem = 0u; uint64_t q = 0ULL;
                for (int b = 0; b < 40; b++) {
                    uint32_t rn = (rem << 1) | 1u;
                    uint32_t ge = (rn >= dh_div) ? 1u : 0u;
                    rem = ge ? (rn - dh_div) : rn;
                    q = (q << 1) | (uint64_t)ge;
                }
                rcp_h = q + 1ULL;
            }
            if (dw_div) {
                uint32_t rem = 0u; uint64_t q = 0ULL;
                for (int b = 0; b < 40; b++) {
                    uint32_t rn = (rem << 1) | 1u;
                    uint32_t ge = (rn >= dw_div) ? 1u : 0u;
                    rem = ge ? (rn - dw_div) : rn;
                    q = (q << 1) | (uint64_t)ge;
                }
                rcp_w = q + 1ULL;
            }
            if (out_h) {
                if (!rmode) c_rcp_h = rcp_h;
                else {
                    uint32_t rem = 0u; uint64_t q = 0ULL;
                    for (int b = 0; b < 40; b++) {
                        uint32_t rn = (rem << 1) | 1u;
                        uint32_t ge = (rn >= out_h) ? 1u : 0u;
                        rem = ge ? (rn - out_h) : rn;
                        q = (q << 1) | (uint64_t)ge;
                    }
                    c_rcp_h = q + 1ULL;
                }
            }
            if (out_w) {
                if (!rmode) c_rcp_w = rcp_w;
                else {
                    uint32_t rem = 0u; uint64_t q = 0ULL;
                    for (int b = 0; b < 40; b++) {
                        uint32_t rn = (rem << 1) | 1u;
                        uint32_t ge = (rn >= out_w) ? 1u : 0u;
                        rem = ge ? (rn - out_w) : rn;
                        q = (q << 1) | (uint64_t)ge;
                    }
                    c_rcp_w = q + 1ULL;
                }
            }
            uint64_t sc_h = rmode ? ((uint64_t)((in_h - 1u) << 8) * rcp_h) : ((uint64_t)in_h * rcp_h);
            uint64_t sc_w = rmode ? ((uint64_t)((in_w - 1u) << 8) * rcp_w) : ((uint64_t)in_w * rcp_w);
            uint64_t ts_h = (uint64_t)th * sc_h;
            uint64_t ts_w = (uint64_t)tw * sc_w;
            uint64_t cs_h = (uint64_t)(th * in_h) * c_rcp_h;
            uint64_t cs_w = (uint64_t)(tw * in_w) * c_rcp_w;
            npu_cfg_write(REG_RSZ_SCALE_H_LO, (uint32_t)sc_h);
            npu_cfg_write(REG_RSZ_SCALE_H_HI, (uint32_t)(sc_h >> 32));
            npu_cfg_write(REG_RSZ_SCALE_W_LO, (uint32_t)sc_w);
            npu_cfg_write(REG_RSZ_SCALE_W_HI, (uint32_t)(sc_w >> 32));
            npu_cfg_write(REG_RSZ_TSTEP_H_LO, (uint32_t)ts_h);
            npu_cfg_write(REG_RSZ_TSTEP_H_HI, (uint32_t)(ts_h >> 32));
            npu_cfg_write(REG_RSZ_TSTEP_W_LO, (uint32_t)ts_w);
            npu_cfg_write(REG_RSZ_TSTEP_W_HI, (uint32_t)(ts_w >> 32));
            npu_cfg_write(REG_RSZ_CSTEP_H_LO, (uint32_t)cs_h);
            npu_cfg_write(REG_RSZ_CSTEP_H_HI, (uint32_t)(cs_h >> 32));
            npu_cfg_write(REG_RSZ_CSTEP_W_LO, (uint32_t)cs_w);
            npu_cfg_write(REG_RSZ_CSTEP_W_HI, (uint32_t)(cs_w >> 32));
        }
    }
}

static uint32_t layer_param_words(const uint32_t *e) {
    uint32_t op = e[4] & 0xF;
    return (op == 4 || op == 7) ? e[14] : e[14] * 4;
}

static void copy_layer_entry(uint32_t *dst, const uint32_t *src) {
    for (int i = 0; i < LAYER_ENTRY_HDR_WORDS; i++)
        dst[i] = src[i];
}

static void program_super_slot(uint32_t slot, const uint32_t *e,
                               uint32_t runtime_in_addr,
                               uint32_t runtime_out_addr,
                               uint32_t runtime_res_addr,
                               uint32_t out_base_words,
                               uint32_t super_ctrl_flags,
                               uint32_t wgt_base, uint32_t param_base,
                               uint32_t tile_h, uint32_t tile_w,
                               uint32_t tiles_h, uint32_t tiles_w) {
    uint32_t d[44];
    for (uint32_t i = 0; i < 44; i++)
        d[i] = 0;
    d[0] = (e[4] & 0xFu) | ((e[5] & 1u) << 4)
         | ((e[28] & 0xFFFFu) << 8);
    d[1] = e[6];  d[2] = e[7];  d[3] = e[8];  d[4] = e[9];
    d[5] = e[10];
    d[6] = e[11]; d[7] = e[12];
    if ((e[4] & 0xFu) == 3u) d[8] = e[18];
    d[12] = tile_h | (tile_w << 16);
    d[13] = tiles_h | (tiles_w << 16);
    d[14] = (out_base_words & 0xFFFFu) << 16;
    d[15] = runtime_in_addr;
    d[16] = runtime_out_addr;
    d[17] = e[29];
    d[18] = e[30];
    d[19] = slot == 0 ? (e[6] & 0xFFFFu) * e[7] : 0u;
    d[21] = e[21] & 0xFF00u; /* preserve IFM/WGT bank split; no DB_EN/fusion flags */
    d[22] = runtime_res_addr;
    d[24] = e[15];   d[25] = e[16]; d[26] = e[17];
    d[27] = e[23];   d[28] = e[24];
    d[29] = 0;       /* controller owns final PTS store */
    d[30] = e[25];   d[31] = 0;     d[32] = e[36];
    d[36] = 0;       /* no parameter ping/pong */
    d[37] = e[13];   d[38] = e[14]; d[39] = e[27];
    d[42] = wgt_base;
    d[43] = param_base;

    npu_cfg_write(REG_SUPER_CTRL, ((slot & 3u) << 8) | super_ctrl_flags);
    for (uint32_t i = 0; i < 44; i++)
        npu_cfg_write(REG_SUPER_DESC_BASE + i * 4u, d[i]);
}

static int run_super_block(const uint32_t *a, const uint32_t *dw,
                           const uint32_t *pw, const uint32_t *add_e,
                           uint32_t runtime_in_addr,
                           uint32_t runtime_res_addr) {
    uint32_t h = a[6] >> 16;
    uint32_t w = a[6] & 0xFFFFu;
    uint32_t in_c = a[7], mid_c = a[9], out_c = pw[9];
    uint32_t tile_h = a[19] & 0xFFFFu;
    uint32_t tile_w = a[19] >> 16;
    uint32_t tiles_h = a[20] & 0xFFFFu;
    uint32_t tiles_w = a[20] >> 16;
    uint32_t wgt0, wgt1, wgt2, param0, param1, param2, param3;
    uint32_t total_param_words, super_ctrl_flags = 0u, res_buf_words = 0u;
    if ((a[4] & 0xFu) != 0u || (dw[4] & 0xFu) != 1u
            || (pw[4] & 0xFu) != 0u
            || a[5] != 0 || dw[5] != 0 || pw[5] != 0
            || h == 0u || w == 0u
            || tile_h == 0u || tile_w == 0u
            || tiles_h == 0u || tiles_w == 0u
            || in_c == 0u || (in_c & 3u) != 0u
            || mid_c == 0u || (mid_c & 3u) != 0u
            || out_c == 0u || (out_c & 3u) != 0u
            || a[8] != a[6]
            || dw[6] != a[8] || dw[8] != a[8]
            || dw[7] != mid_c || dw[9] != mid_c
            || (a[10] & 0xFFFFu) != 0x0101u
            || (dw[10] & 0xFFFFu) != 0x0303u
            || (pw[10] & 0xFFFFu) != 0x0101u
            || dw[11] != 0x0101u || dw[12] != 0x0101u
            || pw[6] != a[8] || pw[8] != a[8]
            || pw[7] != mid_c)
        return -13;
    if (add_e) {
        if ((add_e[4] & 0xFu) != 4u || add_e[5] != 0u
                || add_e[6] != a[8] || add_e[8] != a[8]
                || add_e[7] != out_c || add_e[9] != out_c
                || runtime_res_addr == 0u)
            return -13;
        super_ctrl_flags |= (1u << 3);
        res_buf_words = (tile_h * tile_w * out_c + 3u) >> 2;
    }

    if (g_bake_mode)
        bake_begin_hw_run(BAKE_FLG_SOFT_RST | BAKE_FLG_SUPER_CLEANUP);
    else
        NPU_REG(REG_CTRL) = CTRL_SOFT_RST;

    /* Offline super-block tile geometry, halo word counts, and 2D byte steps */
    {
        uint32_t last_th = h - (tiles_h - 1u) * tile_h;
        uint32_t last_tw = w - (tiles_w - 1u) * tile_w;
        if (last_th == 0u || last_th > tile_h) last_th = tile_h;
        if (last_tw == 0u || last_tw > tile_w) last_tw = tile_w;
        uint32_t in_str = w * in_c;
        uint32_t out_str = w * out_c;
        uint32_t ch_w = in_c >> 2;
        uint32_t pad_orw = (tile_w * out_c) >> 2;
        uint32_t lst_orw = (last_tw * out_c) >> 2;

        npu_cfg_write(REG_IN_HW_ELEMS,       h * w);
        npu_cfg_write(REG_TILE_TAIL_HW,      ((last_tw & 0xFFFFu) << 16) | (last_th & 0xFFFFu));
        npu_cfg_write(REG_TILE_VOL_00,       tile_h * tile_w);
        npu_cfg_write(REG_TILE_VOL_01,       tile_h * last_tw);
        npu_cfg_write(REG_TILE_VOL_10,       last_th * tile_w);
        npu_cfg_write(REG_TILE_VOL_11,       last_th * last_tw);
        npu_cfg_write(REG_CTRL_IN_STRIDE_B,  in_str);
        npu_cfg_write(REG_CTRL_OUT_STRIDE_B, out_str);
        npu_cfg_write(REG_CTRL_IN_FIRST_Y,   (tile_h - 1u) * in_str);
        npu_cfg_write(REG_CTRL_IN_STEP_Y,    tile_h * in_str);
        npu_cfg_write(REG_CTRL_IN_FIRST_X,   (tile_w - 1u) * in_c);
        npu_cfg_write(REG_CTRL_IN_STEP_X,    tile_w * in_c);
        npu_cfg_write(REG_CTRL_OUT_STEP_Y,   tile_h * out_str);
        npu_cfg_write(REG_CTRL_OUT_STEP_X,   tile_w * out_c);
        npu_cfg_write(REG_CTRL_OUT_ROW_W,    ((lst_orw & 0xFFFFu) << 16) | (pad_orw & 0xFFFFu));
        npu_cfg_write(REG_CTRL_OUT_XFER_0,   (((tile_h * lst_orw) & 0xFFFFu) << 16) | ((tile_h * pad_orw) & 0xFFFFu));
        npu_cfg_write(REG_CTRL_OUT_XFER_1,   (((last_th * lst_orw) & 0xFFFFu) << 16) | ((last_th * pad_orw) & 0xFFFFu));
        npu_cfg_write(REG_SUPER_IN_XFER_0,   (((tile_h * last_tw * ch_w) & 0xFFFFu) << 16) | ((tile_h * tile_w * ch_w) & 0xFFFFu));
        npu_cfg_write(REG_SUPER_IN_XFER_1,   (((last_th * last_tw * ch_w) & 0xFFFFu) << 16) | ((last_th * tile_w * ch_w) & 0xFFFFu));
        npu_cfg_write(REG_SUPER_IN_ROW_W,    (((last_tw * ch_w) & 0xFFFFu) << 16) | ((tile_w * ch_w) & 0xFFFFu));
        npu_cfg_write(REG_SUPER_IN_COL_W,    (((last_th * ch_w) & 0xFFFFu) << 16) | ((tile_h * ch_w) & 0xFFFFu));
    }

    /* Word-addressed, naturally aligned, non-overlapping resident regions. */
    wgt0 = 0;
    wgt1 = wgt0 + ((a[16] + 3u) >> 2);
    wgt2 = wgt1 + ((dw[16] + 3u) >> 2);
    total_param_words = a[14] * 4u + dw[14] * 4u + pw[14] * 4u
                      + (add_e ? add_e[14] : 0u);
    if (total_param_words > 3072u) {
        super_ctrl_flags |= (1u << 4);
        param0 = 0u;
        param1 = 0u;
        param2 = 0u;
        param3 = 0u;
    } else {
        param0 = 0u;
        param1 = param0 + a[14] * 4u;
        param2 = param1 + dw[14] * 4u;
        param3 = param2 + pw[14] * 4u;
    }

    program_super_slot(0, a, runtime_in_addr, 0, 0, 0, super_ctrl_flags,
                       wgt0, param0, tile_h, tile_w, tiles_h, tiles_w);
    program_super_slot(1, dw, 0, 0, 0, 0, super_ctrl_flags,
                       wgt1, param1, tile_h, tile_w, tiles_h, tiles_w);
    program_super_slot(2, pw, 0, add_e ? 0u : pw[31], 0, 0, super_ctrl_flags,
                       wgt2, param2, tile_h, tile_w, tiles_h, tiles_w);
    if (add_e) {
        program_super_slot(3, add_e, 0, add_e[31], runtime_res_addr,
                           res_buf_words, super_ctrl_flags,
                           wgt2, param3, tile_h, tile_w, tiles_h, tiles_w);
    }

    npu_cfg_write(REG_SUPER_CTRL, 1u | super_ctrl_flags); /* request, START slot 0 */
    if (g_bake_mode) {
        bake_commit_hw_run(BAKE_FLG_LOGICAL_END | BAKE_FLG_HIST_ZPAD(add_e ? 3u : 2u));
        return 0;
    }
    NPU_REG(REG_IRQ_STATUS) = 0x7;
    npu_ctrl_start();
    {
        int ret = npu_wait_done();
        NPU_REG(REG_SUPER_CTRL) = 0;
        return ret;
    }
}

/* Execute a large Conv→Pool pair as SRAM-resident full-width strips.
 *
 * Supports both pre-sliced L0 inputs (input_slot != 0) and general zero-copy
 * row-sliced NHWC DDR inputs at any layer index (input_slot == 0).
 */
static int run_conv_pool_strips(const uint32_t *conv_e,
                                const uint32_t *pool_e,
                                uint32_t runtime_in_addr) {
    uint32_t conv[LAYER_ENTRY_HDR_WORDS];
    uint32_t pool[LAYER_ENTRY_HDR_WORDS];
    uint32_t producer_h = conv_e[19] & 0xFFFFu;
    uint32_t producer_w = conv_e[19] >> 16;
    uint32_t strip_count = conv_e[20] & 0xFFFFu;
    uint32_t pool_strip_h = conv_e[20] >> 16;
    uint32_t input_slot = conv_e[23];
    uint32_t conv_in_h = conv_e[6] >> 16;
    uint32_t conv_in_w = conv_e[6] & 0xFFFFu;
    uint32_t conv_in_c = conv_e[7];
    uint32_t conv_out_h = conv_e[8] >> 16;
    uint32_t pool_out_h = pool_e[8] >> 16;
    uint32_t pool_out_w = pool_e[8] & 0xFFFFu;
    uint32_t pool_out_c = pool_e[9];
    uint32_t elem_bytes = (pool_e[5] & 1u) ? 2u : 1u;
    uint32_t pool_cfg = pool_e[18];
    uint32_t pool_kh = (pool_cfg >> 4) & 0xFu;
    uint32_t pool_sh = (pool_cfg >> 12) & 0xFu;
    uint32_t conv_kh = conv_e[10] & 0xFFu;
    uint32_t conv_kw = (conv_e[10] >> 8) & 0xFFu;
    uint32_t conv_dh = (conv_e[10] >> 16) & 0xFFu;
    uint32_t conv_sh = conv_e[11] & 0xFFu;
    uint32_t conv_sw = conv_e[11] >> 8;
    uint32_t conv_pad_top = conv_e[12] & 0xFFu;
    uint32_t conv_pad_left = (conv_e[12] >> 8) & 0xFFu;
    uint32_t pool_pad_top = pool_e[12] & 0xFFu;
    uint32_t pool_pad_left = (pool_e[12] >> 8) & 0xFFu;
    uint32_t kh_eff;

    if (!conv_dh)
        conv_dh = 1u;
    conv_sw &= 0xFFu;
    kh_eff = (conv_kh - 1u) * conv_dh + 1u;

    if (!producer_h || !producer_w || !strip_count || !pool_strip_h
        || !pool_kh || !pool_sh || elem_bytes != 1u)
        return -1;

    if (!g_bake_mode)
        NPU_REG(REG_CTRL) = CTRL_SOFT_RST;

    for (uint32_t s = 0; s < strip_count; s++) {
        uint32_t pool_y = s * pool_strip_h;
        uint32_t valid_pool_h = pool_out_h - pool_y;
        uint32_t valid_pool_in_h;
        uint32_t local_pool_pad;
        uint32_t conv_in_addr;
        if (valid_pool_h > pool_strip_h)
            valid_pool_h = pool_strip_h;

        copy_layer_entry(conv, conv_e);
        if (input_slot != 0u) {
            uint32_t producer_y = pool_y * pool_sh;
            uint32_t local_in_h = (producer_h - 1u) * conv_sh + conv_kh;
            uint32_t local_in_w = (producer_w - 1u) * conv_sw + conv_kw;
            valid_pool_in_h = conv_out_h - producer_y;
            if (valid_pool_in_h > producer_h)
                valid_pool_in_h = producer_h;
            conv_in_addr = runtime_in_addr + s * input_slot;
            conv[6] = local_in_w | (local_in_h << 16);
            conv[8] = producer_w | (producer_h << 16);
            conv[12] = 0;
            conv[15] = input_slot;
            conv[17] = producer_h * producer_w * conv_e[9] * elem_bytes;
            local_pool_pad = pool_e[12];
        } else {
            int32_t cy_min = (int32_t)(pool_y * pool_sh) - (int32_t)pool_pad_top;
            int32_t cy_max = (int32_t)((pool_y + valid_pool_h - 1u) * pool_sh)
                           - (int32_t)pool_pad_top + (int32_t)pool_kh;
            uint32_t prod_y0 = (cy_min < 0) ? 0u : (uint32_t)cy_min;
            uint32_t local_pool_pad_top = (cy_min < 0) ? (uint32_t)(-cy_min) : 0u;
            uint32_t prod_y1 = (cy_max > (int32_t)conv_out_h)
                             ? conv_out_h : (uint32_t)cy_max;
            uint32_t valid_prod_h = prod_y1 - prod_y0;

            int32_t iy_min = (int32_t)(prod_y0 * conv_sh) - (int32_t)conv_pad_top;
            int32_t iy_max = (int32_t)((prod_y0 + valid_prod_h - 1u) * conv_sh)
                           - (int32_t)conv_pad_top + (int32_t)kh_eff;
            uint32_t in_y0 = (iy_min < 0) ? 0u : (uint32_t)iy_min;
            uint32_t local_conv_pad_top = (iy_min < 0) ? (uint32_t)(-iy_min) : 0u;
            uint32_t in_y1 = (iy_max > (int32_t)conv_in_h)
                           ? conv_in_h : (uint32_t)iy_max;
            uint32_t local_conv_in_h = in_y1 - in_y0;
            uint32_t row_bytes = conv_in_w * conv_in_c * elem_bytes;

            conv_in_addr = runtime_in_addr + in_y0 * row_bytes;
            conv[6] = conv_in_w | (local_conv_in_h << 16);
            conv[8] = producer_w | (valid_prod_h << 16);
            conv[12] = local_conv_pad_top | (conv_pad_left << 8);
            conv[15] = (local_conv_in_h * row_bytes + 3u) & ~3u;
            conv[17] = (valid_prod_h * producer_w * conv_e[9] * elem_bytes + 3u) & ~3u;
            valid_pool_in_h = valid_prod_h;
            local_pool_pad = local_pool_pad_top | (pool_pad_left << 8);
        }
        uint32_t strip_banks = conv_e[21] & 0xFF00u;
        conv[19] = 0;
        conv[20] = 0x00010001u;
        conv[21] = SCHED_FUSE_START | strip_banks;
        conv[22] = 0;
        conv[23] = 0;
        conv[24] = 0;
        conv[25] = 0;

        if (g_bake_mode)
            bake_begin_hw_run(s == 0u ? BAKE_FLG_SOFT_RST : 0u);
        else
            NPU_REG(REG_IRQ_STATUS) = 0x7;
        npu_program_layer(conv, conv_in_addr, 0, 0,
                          SCHED_FUSE_START | strip_banks, 0, 0, 0, 0, 0);
        if (g_bake_mode) {
            bake_commit_hw_run(0u);
        } else {
            npu_ctrl_start();
            if (npu_wait_done() != 0)
                return -2;
        }

        copy_layer_entry(pool, pool_e);
        pool[6] = producer_w | (valid_pool_in_h << 16);
        pool[8] = pool_out_w | (valid_pool_h << 16);
        pool[12] = local_pool_pad;
        pool[15] = 0;
        pool[17] = valid_pool_h * pool_out_w * pool_out_c * elem_bytes;
        pool[19] = 0;
        pool[20] = 0x00010001u;
        pool[21] = SCHED_FUSE_END | strip_banks;
        pool[22] = 0;
        pool[23] = 0;
        pool[24] = 0;
        pool[25] = 0;
        pool[31] = pool_e[31]
                 + pool_y * pool_out_w * pool_out_c * elem_bytes;

        if (g_bake_mode)
            bake_begin_hw_run(0u);
        else
            NPU_REG(REG_IRQ_STATUS) = 0x7;
        npu_program_layer(pool, 0, 0, 0, SCHED_FUSE_END | strip_banks,
                          0, 0, 0, 0, 0);
        if (g_bake_mode) {
            bake_commit_hw_run((s + 1u == strip_count)
                ? (BAKE_FLG_LOGICAL_END | BAKE_FLG_HIST_ZPAD(1u)) : 0u);
        } else {
            npu_ctrl_start();
            if (npu_wait_done() != 0)
                return -3;
        }
    }
    return 0;
}

/* Execute a single tiled Conv/DW/Pool layer whose sub-word channel pitch
 * ((in_c * elem_bytes) % 4 != 0) would misalign 2D-DMA column/halo word
 * math, by running full-width untiled NHWC row strips. */
static int need_row_strip_fallback(const uint32_t *e, uint32_t l) {
    uint32_t op = e[4] & 0xFu;
    uint32_t eb = (e[5] & 1u) ? 2u : 1u;
    uint32_t in_c = e[7];
    uint32_t tile_w = e[19] >> 16;
    uint32_t tiles_w = e[20] >> 16;
    uint32_t kw, dw, sw, pad_left, tile_in_w;
    if (l == 0u || layer_tile_h(e) == 0u || tile_w == 0u)
        return 0;
    if (((in_c * eb) & 3u) == 0u)
        return 0;
    if (op != 0u && op != 1u && op != 3u)
        return 0;
    if (e[26] != 0u)
        return 0;
    if (op == 3u) {
        kw = (e[18] >> 8) & 0xFu;
        sw = (e[18] >> 16) & 0xFu;
        dw = 1u;
    } else {
        kw = (e[10] >> 8) & 0xFFu;
        dw = (e[10] >> 24) & 0xFFu;
        if (!dw) dw = 1u;
        sw = (e[11] >> 8) & 0xFFu;
    }
    pad_left = (e[12] >> 8) & 0xFFu;
    tile_in_w = (tile_w - 1u) * sw + (kw - 1u) * dw + 1u;
    if (((tile_in_w * in_c * eb) & 3u) != 0u)
        return 1;
    if (((pad_left * in_c * eb) & 3u) != 0u)
        return 1;
    if (tiles_w > 1u && ((((tile_w * sw - pad_left) * in_c * eb) & 3u) != 0u))
        return 1;
    return 0;
}

static int run_layer_row_strips(const uint32_t *e, uint32_t runtime_in_addr) {
    uint32_t sub[LAYER_ENTRY_HDR_WORDS];
    uint32_t op = e[4] & 0xFu;
    uint32_t eb = (e[5] & 1u) ? 2u : 1u;
    uint32_t in_h = e[6] >> 16;
    uint32_t in_w = e[6] & 0xFFFFu;
    uint32_t in_c = e[7];
    uint32_t out_h = e[8] >> 16;
    uint32_t out_w = e[8] & 0xFFFFu;
    uint32_t out_c = e[9];
    uint32_t kh, dh, sh, pad_top, pad_left, kh_eff;
    uint32_t in_row_bytes = in_w * in_c * eb;
    uint32_t out_row_bytes = out_w * out_c * eb;
    uint32_t pool_words = g_act_words + g_ofm_words + g_wgt_words;
    uint32_t tot_bytes = pool_words * 4u;
    uint32_t strip_h = 0u;
    uint32_t best_banks = 0u;

    if ((in_row_bytes & 3u) != 0u || (out_row_bytes & 3u) != 0u)
        return -1;
    if (op == 3u) {
        kh = (e[18] >> 4) & 0xFu;
        sh = (e[18] >> 12) & 0xFu;
        dh = 1u;
    } else {
        kh = e[10] & 0xFFu;
        dh = (e[10] >> 16) & 0xFFu;
        if (!dh) dh = 1u;
        sh = e[11] & 0xFFu;
    }
    pad_top = e[12] & 0xFFu;
    pad_left = (e[12] >> 8) & 0xFFu;
    kh_eff = (kh - 1u) * dh + 1u;

    {
        uint32_t bb = NPU_POOL_BANK_BYTES;
        uint32_t n_banks = tot_bytes / bb;
        uint32_t def_w = (g_wgt_words * 4u) / bb;
        uint32_t def_i = (g_act_words * 4u) / bb;
        uint32_t wb = (e[21] >> 12) & 0xFu;
        uint32_t eff_wb = (g_wgt_words != 0u && wb >= 1u && wb + 2u <= n_banks)
                        ? wb : def_w;
        uint32_t act_avail = (n_banks > eff_wb) ? (n_banks - eff_wb) : 0u;
        uint32_t def_b = (def_i < act_avail) ? def_i : (act_avail >> 1);
        if (def_b == 0u)
            def_b = 1u;
        for (uint32_t pass = 0u; pass < act_avail; pass++) {
            uint32_t b = (pass == 0u) ? def_b : pass;
            uint32_t code = (b == def_b) ? 0u : b;
            uint32_t ib = (act_avail >= 2u && (tot_bytes % bb) == 0u)
                        ? (b * bb) : (g_act_words * 4u);
            uint32_t ob = (act_avail >= 2u && (tot_bytes % bb) == 0u)
                        ? ((act_avail - b) * bb) : (g_ofm_words * 4u);
            uint32_t sh_cand = 0u;
            if (b == 0u || b >= act_avail)
                continue;
            for (uint32_t cand = 1u; cand <= out_h; cand++) {
                uint32_t need_in_h = (cand - 1u) * sh + kh_eff;
                if (need_in_h > in_h)
                    need_in_h = in_h;
                if (need_in_h * in_row_bytes > ib || cand * out_row_bytes > ob)
                    break;
                sh_cand = cand;
            }
            if (sh_cand > strip_h) {
                uint32_t prog_wb = (eff_wb == def_w) ? 0u : eff_wb;
                strip_h = sh_cand;
                best_banks = (prog_wb << 12) | (code << 8);
            }
        }
    }
    if (strip_h == 0u)
        return -2;

    if (!g_bake_mode)
        NPU_REG(REG_CTRL) = CTRL_SOFT_RST;

    for (uint32_t out_y0 = 0u; out_y0 < out_h; out_y0 += strip_h) {
        uint32_t valid_out_h = out_h - out_y0;
        int32_t iy_min, iy_max;
        uint32_t in_y0, in_y1, local_in_h, local_pad_top;
        if (valid_out_h > strip_h)
            valid_out_h = strip_h;
        iy_min = (int32_t)(out_y0 * sh) - (int32_t)pad_top;
        iy_max = (int32_t)((out_y0 + valid_out_h - 1u) * sh)
               - (int32_t)pad_top + (int32_t)kh_eff;
        in_y0 = (iy_min < 0) ? 0u : (uint32_t)iy_min;
        local_pad_top = (iy_min < 0) ? (uint32_t)(-iy_min) : 0u;
        in_y1 = (iy_max > (int32_t)in_h) ? in_h : (uint32_t)iy_max;
        local_in_h = in_y1 - in_y0;

        copy_layer_entry(sub, e);
        sub[6]  = in_w | (local_in_h << 16);
        sub[8]  = out_w | (valid_out_h << 16);
        sub[12] = local_pad_top | (pad_left << 8);
        sub[15] = local_in_h * in_row_bytes;
        sub[17] = valid_out_h * out_row_bytes;
        sub[19] = 0;
        sub[20] = 0x00010001u;
        sub[21] = best_banks;
        sub[22] = 0;
        sub[23] = 0;
        sub[24] = 0;
        sub[25] = 0;
        sub[31] = e[31] + out_y0 * out_row_bytes;

        if (g_bake_mode)
            bake_begin_hw_run(out_y0 == 0u ? BAKE_FLG_SOFT_RST : 0u);
        else
            NPU_REG(REG_IRQ_STATUS) = 0x7;
        npu_program_layer(sub, runtime_in_addr + in_y0 * in_row_bytes,
                          0, 0, best_banks, 0, 0, 0, 0, 0);
        if (g_bake_mode) {
            bake_commit_hw_run((out_y0 + strip_h >= out_h) ? BAKE_FLG_LOGICAL_END : 0u);
        } else {
            npu_ctrl_start();
            if (npu_wait_done() != 0)
                return -3;
        }
    }
    return 0;
}

#ifdef OFFLINE_TILE
/* Unroll any tiled layer (1D or 2D) into individual untiled single-tile CMDQ
 * packets so HAS_HW_TILING=0 hardware executes full models bit-exact without
 * hardware 2D tiling / DB_EN / PTS / Group-Major state machines. */
static int run_layer_offline_tiles(const uint32_t *e,
                                   uint32_t runtime_in_addr,
                                   uint32_t runtime_add_b_addr) {
    uint32_t sub[LAYER_ENTRY_HDR_WORDS];
    uint32_t op = e[4] & 0xFu;
    uint32_t eb = (e[5] & 1u) ? 2u : 1u;
    uint32_t in_h = e[6] >> 16, in_w = e[6] & 0xFFFFu, in_c = e[7];
    uint32_t out_h = e[8] >> 16, out_w = e[8] & 0xFFFFu, out_c = e[9];
    uint32_t th = e[19] & 0xFFFFu, tw = e[19] >> 16;
    uint32_t nh = e[20] & 0xFFFFu, nw = e[20] >> 16;
    uint32_t kh = 1u, kw = 1u, dh = 1u, dw = 1u, sh = 1u, sw = 1u;
    uint32_t pt = e[12] & 0xFFu, pl = (e[12] >> 8) & 0xFFu;
    uint32_t kh_eff = 1u, kw_eff = 1u;
    uint32_t in_row_bytes  = in_w  * in_c  * eb;
    uint32_t out_row_bytes = out_w * out_c * eb;
    uint32_t banks_only    = e[21] & 0xFF00u;
    int is_nhwc_input      = (runtime_in_addr != e[32]);
    int cache_wgt          = (e[16] != 0u) && (e[26] == 0u);
    int cache_param        = (e[14] != 0u) && (e[14] * 4u <= 3072u);
    uint32_t total_tiles   = nh * nw;
    uint32_t t_idx         = 0u;

    if (op == 3u) {
        kh = (e[18] >> 4) & 0xFu;  kw = (e[18] >> 8) & 0xFu;
        sh = (e[18] >> 12) & 0xFu; sw = (e[18] >> 16) & 0xFu;
        kh_eff = kh; kw_eff = kw;
    } else if (op == 0u || op == 1u) {
        kh = e[10] & 0xFFu; kw = (e[10] >> 8) & 0xFFu;
        dh = (e[10] >> 16) & 0xFFu; dw = (e[10] >> 24) & 0xFFu;
        if (!dh) dh = 1u;
        if (!dw) dw = 1u;
        sh = e[11] & 0xFFu; sw = (e[11] >> 8) & 0xFFu;
        kh_eff = (kh - 1u) * dh + 1u;
        kw_eff = (kw - 1u) * dw + 1u;
    }
    uint32_t packed_in_h = (th - 1u) * sh + kh_eff;
    uint32_t packed_in_w = (tw - 1u) * sw + kw_eff;
    {
        uint32_t max_ih = (op == 4u || op == 7u) ? th : ((packed_in_h < in_h) ? packed_in_h : in_h);
        uint32_t max_iw = (op == 4u || op == 7u) ? tw : ((packed_in_w < in_w) ? packed_in_w : in_w);
        uint32_t need_ifm = max_ih * max_iw * in_c * eb;
        uint32_t need_ofm = th * tw * out_c * eb;
        uint32_t need_wgt = (e[26] != 0u) ? 65536u : e[16];
        uint32_t bb = NPU_POOL_BANK_BYTES;
        uint32_t n_banks = ((g_act_words + g_ofm_words + g_wgt_words) * 4u) / bb;
        uint32_t wb = (need_wgt + bb - 1u) / bb;
        if (wb < 1u) wb = 1u;
        if (wb + 2u > n_banks) wb = n_banks - 2u;
        uint32_t ib = (need_ifm + bb - 1u) / bb;
        if (ib < 1u) ib = 1u;
        if (ib + wb + 1u > n_banks) ib = n_banks - wb - 1u;
        if (op == 4u) need_ifm *= 2u;
        if (need_ifm > ib * bb && (ib + 1u + wb < n_banks)) ib++;
        if (ib * bb >= need_ifm && (n_banks - wb - ib) * bb >= need_ofm)
            banks_only = ((wb & 0xFu) << 12) | ((ib & 0xFu) << 8);
    }

    for (uint32_t ty = 0u; ty < nh; ty++) {
        uint32_t out_y0 = ty * th;
        uint32_t valid_oh = out_h - out_y0;
        if (valid_oh > th) valid_oh = th;
        for (uint32_t tx = 0u; tx < nw; tx++, t_idx++) {
            uint32_t out_x0 = tx * tw;
            uint32_t valid_ow = out_w - out_x0;
            if (valid_ow > tw) valid_ow = tw;

            uint32_t local_in_h, local_in_w, local_pt, local_pl;
            uint32_t tile_in_addr, tile_in_size, tile_in_stride;
            uint32_t tile_add_b = 0u;

            if (!is_nhwc_input) {
                /* Pre-packed layer-0 tiles in DDR already include in_zp padding
                 * rows/cols at the tile borders, so local_pt = local_pl = 0. */
                local_in_h = packed_in_h;
                local_in_w = packed_in_w;
                local_pt   = 0u;
                local_pl   = 0u;
                tile_in_addr   = runtime_in_addr + t_idx * e[23];
                tile_in_size   = e[23];
                tile_in_stride = 0u;
            } else if (op == 4u || op == 7u) {
                local_in_h = valid_oh;
                local_in_w = valid_ow;
                local_pt   = 0u;
                local_pl   = 0u;
                tile_in_addr   = runtime_in_addr + out_y0 * in_row_bytes + out_x0 * in_c * eb;
                tile_in_size   = local_in_h * local_in_w * in_c * eb;
                tile_in_stride = (local_in_w == in_w) ? 0u : in_row_bytes;
                if (runtime_add_b_addr != 0u) {
                    if (op == 7u)
                        tile_add_b = runtime_add_b_addr + out_y0 * out_row_bytes + out_x0 * out_c * eb;
                    else
                        tile_add_b = runtime_add_b_addr + out_y0 * in_row_bytes + out_x0 * in_c * eb;
                }
            } else {
                int32_t iy_min = (int32_t)(out_y0 * sh) - (int32_t)pt;
                int32_t iy_max = (int32_t)((out_y0 + valid_oh - 1u) * sh)
                               - (int32_t)pt + (int32_t)kh_eff;
                int32_t ix_min = (int32_t)(out_x0 * sw) - (int32_t)pl;
                int32_t ix_max = (int32_t)((out_x0 + valid_ow - 1u) * sw)
                               - (int32_t)pl + (int32_t)kw_eff;
                uint32_t in_y0 = (iy_min < 0) ? 0u : (uint32_t)iy_min;
                uint32_t in_y1 = (iy_max > (int32_t)in_h) ? in_h : (uint32_t)iy_max;
                uint32_t in_x0 = (ix_min < 0) ? 0u : (uint32_t)ix_min;
                uint32_t in_x1 = (ix_max > (int32_t)in_w) ? in_w : (uint32_t)ix_max;
                local_pt   = (iy_min < 0) ? (uint32_t)(-iy_min) : 0u;
                local_pl   = (ix_min < 0) ? (uint32_t)(-ix_min) : 0u;
                local_in_h = in_y1 - in_y0;
                local_in_w = in_x1 - in_x0;
                tile_in_addr   = runtime_in_addr + in_y0 * in_row_bytes + in_x0 * in_c * eb;
                tile_in_size   = local_in_h * local_in_w * in_c * eb;
                tile_in_stride = (local_in_w == in_w) ? 0u : in_row_bytes;
            }

            uint32_t tile_out_addr   = e[31] + out_y0 * out_row_bytes + out_x0 * out_c * eb;
            uint32_t tile_out_size   = valid_oh * valid_ow * out_c * eb;
            uint32_t tile_out_stride = (valid_ow == out_w) ? 0u : out_row_bytes;
            int skip_wgt   = (t_idx > 0u) && cache_wgt;
            int skip_param = (t_idx > 0u) && cache_param;

            copy_layer_entry(sub, e);
            sub[6]  = local_in_w | (local_in_h << 16);
            sub[8]  = valid_ow   | (valid_oh   << 16);
            sub[12] = local_pt   | (local_pl   << 8);
            sub[15] = tile_in_size;
            sub[16] = skip_wgt ? 0u : e[16];
            sub[17] = tile_out_size;
            sub[19] = 0u;
            sub[20] = 0x00010001u;
            sub[21] = banks_only;
            sub[22] = 0u;
            sub[23] = 0u;
            sub[24] = 0u;
            sub[25] = 0u;
            sub[31] = tile_out_addr;

            if (g_bake_mode)
                bake_begin_hw_run(t_idx == 0u ? BAKE_FLG_SOFT_RST : 0u);
            else
                NPU_REG(REG_IRQ_STATUS) = 0x7;
            npu_program_layer(sub, tile_in_addr, tile_add_b, 0u, banks_only,
                              skip_param, 0u, 0u, 0u, 0u);
            if (tile_in_stride != 0u)
                npu_cfg_write(REG_DMA_IN_STRIDE, tile_in_stride);
            if (tile_out_stride != 0u)
                npu_cfg_write(REG_DMA_OUT_STRIDE, tile_out_stride);
            if (g_bake_mode) {
                bake_commit_hw_run((t_idx + 1u == total_tiles) ? BAKE_FLG_LOGICAL_END : 0u);
            } else {
                npu_ctrl_start();
                if (npu_wait_done() != 0)
                    return -3;
            }
        }
    }
    return 0;
}
#endif

/* ═══════════════════════════════════════════════════════════════════
 *  Chained model inference
 *  ═══════════════════════════════════════════════════════════════════ */
typedef struct {
    uint32_t blob_base;
    const char *name;
} test_case_t;

#ifdef PERF_ONLY
#ifdef PERF_HIST
/* Per-layer histogram snapshot, printed after PERF_END so the UART traffic
 * does not extend the measured interval. 14 words per logical layer.
 *
 * Reading the counters still costs a few thousand cycles per model, so the
 * snapshot is behind PERF_HIST: a plain PERF_ONLY build measures the
 * production interval untouched, and HIST=1 builds add the breakdown. */
#define PERF_LAYER_MAX 128
/* Place the histogram buffer in the top 64 KB of 128 MB main_ram
 * (0x47FF0000) so CPU 8 KB SRAM stays free for the stack. */
#define perf_layer_log ((uint32_t *)0x47FF0000u)
static int perf_layer_idx;

static void perf_hist_push(int capture) {
    if (perf_layer_idx >= PERF_LAYER_MAX)
        return;
    uint32_t *p = &perf_layer_log[perf_layer_idx * 14];
    if (capture) {
        volatile uint32_t * const npu = (volatile uint32_t *)NPU_BASE_ADDR;
        p[0]  = npu[REG_ST_MAC >> 2];
        p[1]  = npu[REG_ST_WAIT >> 2];
        p[2]  = npu[REG_ST_WB >> 2];
        p[3]  = npu[REG_ST_POOL >> 2];
        p[4]  = npu[REG_ST_ADD >> 2];
        p[5]  = npu[REG_ST_RSZ >> 2];
        p[6]  = npu[REG_ST_CFG >> 2];
        p[7]  = npu[REG_ST_OTH >> 2];
        p[8]  = npu[REG_WT_ACT >> 2];
        p[9]  = npu[REG_WT_WGT >> 2];
        p[10] = npu[REG_WT_DB >> 2];
        p[11] = npu[REG_MAC_IDLE >> 2];
        p[12] = npu[REG_PERF_DMA >> 2];
        p[13] = npu[REG_WT_STORE >> 2];
    } else {
        for (int i = 0; i < 14; i++)
            p[i] = 0;
    }
    perf_layer_idx++;
}
#endif
#else
/* Logical-step golden verification metadata for checked (!PERF_ONLY) builds. */
typedef struct {
    uint8_t         kind;         /* 0=single/row_strip, 1=super, 2=conv_pool_strip */
    uint8_t         has_add;      /* super: 1 if 4-layer, 0 if 3-layer */
    uint8_t         skip_store;   /* single: out_to_sram */
    uint8_t         pad0;
    uint32_t        l_idx;        /* starting layer index */
    const uint32_t *cursor;       /* layer l blob entry */
    const uint32_t *final_cursor; /* super/strip final layer blob entry */
} baked_step_meta_t;

#define g_baked_meta ((baked_step_meta_t *)0x47FE0000u)

static void verify_baked_step(const baked_step_meta_t *m, int *total_err) {
    uint32_t l = m->l_idx;
    if (m->kind == 1u) {
        const uint32_t *final_cursor = m->final_cursor;
        dcache_flush();
        uint32_t n_output = final_cursor[3];
        const uint32_t *golden = final_cursor + LAYER_ENTRY_HDR_WORDS
            + final_cursor[0] + final_cursor[1] + final_cursor[2];
        volatile const uint32_t *out_ptr =
            (volatile const uint32_t *)(uintptr_t)final_cursor[31];
        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < n_output; i++) {
            if (out_ptr[i] != golden[i]) {
                if (mismatches < 10) {
                    uart_puts("  SUPER w[");
                    uart_put_dec(i);
                    uart_puts("]: exp=0x");
                    uart_put_hex32(golden[i]);
                    uart_puts(" got=0x");
                    uart_put_hex32(out_ptr[i]);
                    uart_putc('\n');
                }
                mismatches++;
            }
        }
        if (mismatches) {
            uart_puts("  SUPER FAIL at L");
            uart_put_dec(l);
            uart_puts(": ");
            uart_put_dec(mismatches);
            uart_puts(" mismatches\n");
            *total_err += (int)mismatches;
        } else {
            uart_puts("  SUPER PASS L");
            uart_put_dec(l);
            uart_puts("-L");
            uart_put_dec(l + (m->has_add ? 3u : 2u));
            uart_puts(" (");
            uart_put_dec(n_output);
            uart_puts(" words)\n");
        }
        return;
    }

    if (m->kind == 2u) {
        const uint32_t *pool_cursor = m->final_cursor;
        dcache_flush();
        uint32_t n_output = pool_cursor[3];
        const uint32_t *golden = pool_cursor + LAYER_ENTRY_HDR_WORDS
            + pool_cursor[0] + pool_cursor[1] + pool_cursor[2];
        volatile const uint32_t *out_ptr =
            (volatile const uint32_t *)(uintptr_t)pool_cursor[31];
        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < n_output; i++) {
            if (out_ptr[i] != golden[i]) {
                if (mismatches < 10) {
                    uart_puts("  L");
                    uart_put_dec(l + 1);
                    uart_puts(" fused w[");
                    uart_put_dec(i);
                    uart_puts("]: exp=0x");
                    uart_put_hex32(golden[i]);
                    uart_puts(" got=0x");
                    uart_put_hex32(out_ptr[i]);
                    uart_putc('\n');
                }
                mismatches++;
            }
        }
        if (mismatches) {
            uart_puts("  L");
            uart_put_dec(l);
            uart_puts("->L");
            uart_put_dec(l + 1);
            uart_puts(" STRIP FUSION FAIL: ");
            uart_put_dec(mismatches);
            uart_puts(" mismatches\n");
            *total_err += (int)mismatches;
        } else {
            uart_puts("  L");
            uart_put_dec(l);
            uart_puts(": PASS (Conv output kept in SRAM strips)\n");
            uart_puts("  L");
            uart_put_dec(l + 1);
            uart_puts(": PASS (Conv->Pool strip fusion, ");
            uart_put_dec(n_output);
            uart_puts(" words)\n");
        }
        return;
    }

    {
        const uint32_t *cursor = m->cursor;
        const uint32_t *e = cursor;
        uint32_t op_type = e[4];
        int skip_store = (int)m->skip_store;
        uint32_t perf_npu     = NPU_REG(REG_PERF_CYCLES);
        uint32_t perf_macs    = NPU_REG(REG_PERF_MACS);
        uint32_t perf_dma     = NPU_REG(REG_PERF_DMA);
        uint32_t perf_compute = NPU_REG(REG_PERF_COMPUTE);
        uint32_t perf_overlap = NPU_REG(REG_PERF_OVERLAP);
        uint32_t st_mac       = NPU_REG(REG_ST_MAC);
        uint32_t st_wait      = NPU_REG(REG_ST_WAIT);
        uint32_t st_wb        = NPU_REG(REG_ST_WB);
        uint32_t st_pool      = NPU_REG(REG_ST_POOL);
        uint32_t st_add       = NPU_REG(REG_ST_ADD);
        uint32_t st_rsz       = NPU_REG(REG_ST_RSZ);
        uint32_t st_cfg       = NPU_REG(REG_ST_CFG);
        uint32_t st_oth       = NPU_REG(REG_ST_OTH);

        dcache_flush();

        uint32_t n_output = e[3];
        const uint32_t *golden = cursor + LAYER_ENTRY_HDR_WORDS + e[0] + e[1] + e[2];
        volatile const uint32_t *out_ptr = (volatile const uint32_t *)(uintptr_t)e[31];
        int layer_err = 0;
        int poison_left = 0;

        uart_puts("  PERF_L");
        uart_put_dec(l);
        uart_puts(" npu=");
        uart_put_dec(perf_npu);
        uart_puts(" mac=");
        uart_put_dec(perf_macs);
        uart_puts(" dma=");
        uart_put_dec(perf_dma);
        uart_puts(" comp=");
        uart_put_dec(perf_compute);
        uart_puts(" ovlp=");
        uart_put_dec(perf_overlap);
        uart_puts("\n");
        uart_puts("  STL");
        uart_put_dec(l);
        uart_puts(" mac=");
        uart_put_dec(st_mac);
        uart_puts(" wait=");
        uart_put_dec(st_wait);
        uart_puts(" wb=");
        uart_put_dec(st_wb);
        uart_puts(" pool=");
        uart_put_dec(st_pool);
        uart_puts(" add=");
        uart_put_dec(st_add);
        uart_puts(" rsz=");
        uart_put_dec(st_rsz);
        uart_puts(" cfg=");
        uart_put_dec(st_cfg);
        uart_puts(" oth=");
        uart_put_dec(st_oth);
        uart_puts(" wact=");
        uart_put_dec(NPU_REG(REG_WT_ACT));
        uart_puts(" wwgt=");
        uart_put_dec(NPU_REG(REG_WT_WGT));
        uart_puts(" wdb=");
        uart_put_dec(NPU_REG(REG_WT_DB));
        uart_puts(" midle=");
        uart_put_dec(NPU_REG(REG_MAC_IDLE));
        uart_puts(" wst=");
        uart_put_dec(NPU_REG(REG_WT_STORE));
        uart_puts("\n");
        if (perf_npu == 0) {
            uart_puts("  L");
            uart_put_dec(l);
            uart_puts(": FAIL — npu busy cycles=0 (layer did not run)\n");
            layer_err++;
        }

        if (skip_store) {
            if (layer_err == 0) {
                uart_puts("  L");
                uart_put_dec(l);
                uart_puts(": PASS (SRAM fuse, DDR store skipped)\n");
            } else {
                *total_err += layer_err;
            }
        } else if (n_output == 0) {
            if (layer_err == 0) {
                uart_puts("  L");
                uart_put_dec(l);
                uart_puts(": PASS (empty output buffer, DDR compare omitted)\n");
            }
        } else {
            if (l < 3) {
                uart_puts("  DBG L"); uart_put_dec(l);
                uart_puts(": out_addr=0x");
                uart_put_hex32(e[31]);
                uart_puts("\n");
                for (int dbg = 0; dbg < 5 && dbg < (int)n_output; dbg++) {
                    uart_puts("  w[");
                    uart_put_dec(dbg);
                    uart_puts("] exp=0x");
                    uart_put_hex32(golden[dbg]);
                    uart_puts(" got=0x");
                    uart_put_hex32(out_ptr[dbg]);
                    uart_puts("\n");
                }
            }
            if (op_type == 7) {
                uint32_t c_off  = e[18] & 0xFFFF;
                uint32_t in_c   = e[7];
                uint32_t out_c  = e[9];
                uint32_t eb     = (e[5] & 1) ? 2 : 1;
                uint32_t emask  = (eb == 2) ? 0xFFFF : 0xFF;
                uint32_t total_elems = n_output * 4 / eb;
                uint32_t ch = 0;
                for (uint32_t idx = 0; idx < total_elems; idx++) {
                    if (ch >= c_off && ch < c_off + in_c) {
                        uint32_t w  = (idx * eb) >> 2;
                        uint32_t sh = (idx * eb & 3) << 3;
                        uint32_t ge = (golden[w] >> sh) & emask;
                        uint32_t oe = (out_ptr[w] >> sh) & emask;
                        if (ge != oe) {
                            if (layer_err < 10) {
                                uart_puts("  L");
                                uart_put_dec(l);
                                uart_puts(" elem[");
                                uart_put_dec(idx);
                                uart_puts("]: exp=0x");
                                uart_put_hex32(ge);
                                uart_puts(" got=0x");
                                uart_put_hex32(oe);
                                uart_putc('\n');
                            }
                            layer_err++;
                        }
                    }
                    if (++ch == out_c) ch = 0;
                }
            } else {
                for (uint32_t i = 0; i < n_output; i++) {
                    if (out_ptr[i] == OUT_POISON && golden[i] != OUT_POISON)
                        poison_left++;
                    if (out_ptr[i] != golden[i]) {
                        if (layer_err < 10) {
                            uart_puts("  L");
                            uart_put_dec(l);
                            uart_puts(" w[");
                            uart_put_dec(i);
                            uart_puts("]: exp=0x");
                            uart_put_hex32(golden[i]);
                            uart_puts(" got=0x");
                            uart_put_hex32(out_ptr[i]);
                            uart_putc('\n');
                        }
                        layer_err++;
                    }
                }
            }

            if (poison_left) {
                uart_puts("  L");
                uart_put_dec(l);
                uart_puts(": FAIL — ");
                uart_put_dec(poison_left);
                uart_puts(" poison words not overwritten\n");
            }
            if (layer_err == 0 && poison_left == 0) {
                uart_puts("  L");
                uart_put_dec(l);
                uart_puts(": PASS (");
                uart_put_dec(n_output);
                uart_puts(" words)\n");
            } else {
                uart_puts("  L");
                uart_put_dec(l);
                uart_puts(": FAIL — ");
                uart_put_dec(layer_err);
                uart_puts("/");
                uart_put_dec(n_output);
                uart_puts(" mismatches\n");
                *total_err += layer_err + poison_left;
            }
        }
        if (!skip_store && n_output == 0 && layer_err)
            *total_err += layer_err;
    }
}
#endif

static int run_chained_model(test_case_t *tc) {
    uart_puts("\n  ----------------------------------------\n");
    uart_puts("  Model: ");
    uart_puts(tc->name);
    uart_puts("\n  ----------------------------------------\n");

    if (g_act_words == 0)
        npu_hw_probe();

    /* Drop anything JTAG wrote, and push the command stream out to DRAM
     * before the NPU DMA port reads it. */
    flush_cpu_dcache();

    const uint32_t *blob = (const uint32_t *)(uintptr_t)tc->blob_base;
    uint32_t magic = blob[0];
    uint32_t num_layers = blob[1];

    if (magic != BLOB_MAGIC) {
        uart_puts("  BLOB MAGIC MISMATCH: 0x");
        uart_put_hex32(magic);
        uart_puts("\n  SKIP\n");
        return -1;
    }
    if (num_layers > MAX_LAYERS) {
        uart_puts("  TOO MANY LAYERS: ");
        uart_put_dec(num_layers);
        uart_putc('\n');
        return -1;
    }

    uart_puts("  Layers: ");
    uart_put_dec(num_layers);
    uart_putc('\n');

    /* First pass: layer pointers + skip/residual lookup */
    uint32_t layer_out_addr[MAX_LAYERS];
    const uint32_t *layer_e[MAX_LAYERS];
    const uint32_t *cursor = blob + 3;  /* skip 3-word blob header */

    for (uint32_t l = 0; l < num_layers; l++) {
        const uint32_t *e = cursor;
        layer_e[l] = e;
        layer_out_addr[l] = e[31];  /* ddr_out_addr */

        /* Advance cursor past header + wgt + param + input + output */
        cursor += LAYER_ENTRY_HDR_WORDS;
#ifdef FPGA_DEMO
        /* JTAG deposits only the packed blob. Copy the bytes the NPU DMA
         * reads to the DDR addresses in the header. Golden outputs stay in
         * the blob; copying them into the output workspace would let a
         * missing store compare equal. The following dcache_flush writes
         * this copy back before the DMA port reads it. */
        {
            const uint32_t *payload = cursor;
            if (e[0] && e[29])
                memcpy_32(e[29], payload, e[0]);             /* weights */
            payload += e[0];
            if (e[1] && e[30])
                memcpy_32(e[30], payload, e[1]);             /* params */
            payload += e[1];
            if (e[2] && e[32])
                memcpy_32(e[32], payload, e[2]);             /* layer-0 input */
        }
#endif
        cursor += e[0];  /* n_wgt */
        cursor += e[1];  /* n_param */
        cursor += e[2];  /* n_input */
        cursor += e[3];  /* n_output */
    }

    /* Flush any prior CPU DDR writes once before pre-baking. Keep the baked
     * CSR command stream warm in CPU D-Cache for zero-miss inference dispatch. */
    dcache_flush();
    npu_reset_and_sync_shadow();

    /* ── Model-init pass: pre-bake delta-compressed CSR command stream ── */
    g_bake_mode = 1;
    g_bake_overflow = 0;
    g_bake_pos = 0u;
    int prev_kept_in_sram = 0;
    int chain_swap = 0;
    uint32_t param_half_words = NPU_REG(REG_NEXT_PARAM_STATUS) >> 16;
#ifndef PERF_ONLY
    uint32_t meta_cnt = 0u;
#endif
    cursor = blob + 3;

    for (uint32_t l = 0; l < num_layers; l++) {
        const uint32_t *e = cursor;
        const uint32_t *prev = (l > 0) ? layer_e[l - 1] : 0;
        const uint32_t *next = (l + 1 < num_layers) ? layer_e[l + 1] : 0;

#if !defined(OFFLINE_TILE) && !defined(NO_SUPER_BLOCK)
        if (((e[4] & 0xFu) == 0u) && (e[21] & SCHED_SUPER_BLOCK) && l + 2 < num_layers) {
            const uint32_t *dw_cursor =
                cursor + LAYER_ENTRY_HDR_WORDS + e[0] + e[1] + e[2] + e[3];
            const uint32_t *pw_cursor =
                dw_cursor + LAYER_ENTRY_HDR_WORDS
                + dw_cursor[0] + dw_cursor[1] + dw_cursor[2] + dw_cursor[3];
            const uint32_t *after_pw =
                pw_cursor + LAYER_ENTRY_HDR_WORDS
                + pw_cursor[0] + pw_cursor[1] + pw_cursor[2] + pw_cursor[3];
            int has_add = (l + 3 < num_layers)
                       && ((after_pw[4] & 0xFu) == 4u)
                       && ((after_pw[21] & SCHED_SUPER_BLOCK) != 0u);
            const uint32_t *add_cursor = has_add ? after_pw : 0;
            const uint32_t *final_cursor = has_add ? add_cursor : pw_cursor;
            int32_t in_src = (int32_t)e[34];
            uint32_t runtime_in_addr = (l == 0) ? e[32]
                : ((in_src >= 0 && in_src < (int32_t)num_layers)
                   ? layer_out_addr[in_src] : layer_out_addr[l - 1]);
            uint32_t runtime_res_addr = 0u;
            if (has_add) {
                int32_t res_src = (int32_t)add_cursor[35];
                if (res_src >= 0 && res_src < (int32_t)num_layers)
                    runtime_res_addr = layer_out_addr[res_src];
            }
            int ret = run_super_block(e, dw_cursor, pw_cursor, add_cursor,
                                      runtime_in_addr, runtime_res_addr);
            if (ret != 0) {
                g_bake_mode = 0;
                uart_puts("  SUPER ERROR at L");
                uart_put_dec(l);
                uart_putc(' ');
                uart_put_dec((uint32_t)(-ret));
                uart_putc('\n');
                return -1;
            }
#ifndef PERF_ONLY
            {
                baked_step_meta_t *m = &g_baked_meta[meta_cnt++];
                m->kind = 1u;
                m->has_add = (uint8_t)(has_add ? 1u : 0u);
                m->skip_store = 0u;
                m->pad0 = 0u;
                m->l_idx = l;
                m->cursor = cursor;
                m->final_cursor = final_cursor;
            }
#endif
            prev_kept_in_sram = 0;
            chain_swap = 0;
            cursor = final_cursor + LAYER_ENTRY_HDR_WORDS
                   + final_cursor[0] + final_cursor[1]
                   + final_cursor[2] + final_cursor[3];
            l += has_add ? 3u : 2u;
            continue;
        }
#endif

        if ((e[21] & SCHED_FUSE_STRIP) && next) {
            const uint32_t *pool_cursor =
                cursor + LAYER_ENTRY_HDR_WORDS + e[0] + e[1] + e[2] + e[3];
            int32_t in_src = (int32_t)e[34];
            uint32_t runtime_in_addr = (l == 0) ? e[32]
                : ((in_src >= 0 && in_src < (int32_t)num_layers)
                   ? layer_out_addr[in_src] : layer_out_addr[l - 1]);
            int ret = run_conv_pool_strips(e, next, runtime_in_addr);
            if (ret != 0) {
                g_bake_mode = 0;
                uart_puts("  L");
                uart_put_dec(l);
                uart_puts("->L");
                uart_put_dec(l + 1);
                uart_puts(" STRIP FUSION ERROR ");
                uart_put_dec((uint32_t)(-ret));
                uart_putc('\n');
                return -1;
            }
#ifndef PERF_ONLY
            {
                baked_step_meta_t *m = &g_baked_meta[meta_cnt++];
                m->kind = 2u;
                m->has_add = 0u;
                m->skip_store = 0u;
                m->pad0 = 0u;
                m->l_idx = l;
                m->cursor = cursor;
                m->final_cursor = pool_cursor;
            }
#endif
            prev_kept_in_sram = 0;
            chain_swap = 0;
            cursor = pool_cursor + LAYER_ENTRY_HDR_WORDS
                   + next[0] + next[1] + next[2] + next[3];
            l++;
            continue;
        }

        int in_from_sram = prev_kept_in_sram && (l > 0)
                           && sram_fuse_reuse(prev, e, l - 1, chain_swap ^ 1);
        int cur_swap = in_from_sram ? (chain_swap ^ 1) : 0;
        int out_to_sram  = (next != 0)
                           && ((e[21] & (SCHED_FUSE_START | SCHED_FUSE_MID)) != 0)
                           && layer_tile_h(e) == 0
                           && sram_fuse_reuse(e, next, l, cur_swap ^ 1);
        chain_swap = cur_swap;
        int reuse = in_from_sram;
        uint32_t fuse_bits = 0;
        if (in_from_sram && out_to_sram)        fuse_bits = SCHED_FUSE_MID;
        else if (!in_from_sram && out_to_sram)  fuse_bits = SCHED_FUSE_START;
        else if (in_from_sram && !out_to_sram)  fuse_bits = SCHED_FUSE_END;
        uint32_t dma_ctrl = (e[21] & ~SCHED_FUSE_MASK) | fuse_bits;
        if ((dma_ctrl & SCHED_DB_EN) == 0 && (e[22] & 1u) && layer_db_ok(e))
            dma_ctrl |= SCHED_DB_EN;

        uint32_t op_type = e[4];
        int32_t input_src = (int32_t)e[34];
        int32_t residual_src = (int32_t)e[35];

        uint32_t runtime_in_addr;
        if (l == 0) {
            runtime_in_addr = e[32];
        } else if (op_type == 7 && residual_src >= 0 && residual_src < (int32_t)num_layers) {
            runtime_in_addr = layer_out_addr[residual_src];
        } else if (input_src >= 0 && input_src < (int32_t)num_layers) {
            runtime_in_addr = layer_out_addr[input_src];
        } else {
            runtime_in_addr = layer_out_addr[l - 1];
        }

        uint32_t runtime_add_b_addr = 0;
        if (op_type == 7) {
            uint32_t concat_off = e[18] & 0xFFFF;
            if (concat_off != 0 && l > 0)
                runtime_add_b_addr = layer_out_addr[l - 1];
        } else if (residual_src >= 0 && residual_src < (int32_t)num_layers) {
            runtime_add_b_addr = layer_out_addr[residual_src];
        } else if (e[33] != 0) {
            runtime_add_b_addr = e[33];
        }

#ifdef OFFLINE_TILE
        if (layer_tile_h(e) != 0u) {
            int ret = run_layer_offline_tiles(e, runtime_in_addr, runtime_add_b_addr);
            if (ret != 0) {
                g_bake_mode = 0;
                uart_puts("  L");
                uart_put_dec(l);
                uart_puts(": OFFLINE TILE BAKE ERROR\n");
                return -1;
            }
            prev_kept_in_sram = 0;
            chain_swap = 0;
        } else
#endif
        if (need_row_strip_fallback(e, l)) {
            int ret = run_layer_row_strips(e, runtime_in_addr);
            if (ret != 0) {
                g_bake_mode = 0;
                uart_puts("  L");
                uart_put_dec(l);
                uart_puts(": ROW STRIP BAKE ERROR\n");
                return -1;
            }
            prev_kept_in_sram = 0;
            chain_swap = 0;
        } else {
            uint32_t run_flags = BAKE_FLG_DYNAMIC_PBC | BAKE_FLG_LOGICAL_END;
            if (l > 0 && !reuse)
                run_flags |= BAKE_FLG_SOFT_RST;

            uint32_t act_base = reuse ? layer_out_base(prev) : 0;
            uint32_t next_param_words = 0;
            uint32_t next_param_addr = 0;
            if (next && e[19] == 0
                && ((next[21] & (SCHED_SUPER_BLOCK | SCHED_FUSE_STRIP)) == 0)
                && !need_row_strip_fallback(next, l + 1u)
                && layer_param_words(e) <= param_half_words
                && layer_param_words(next) <= param_half_words) {
                next_param_words = layer_param_words(next);
                next_param_addr = next[30];
            }
            if (next_param_words != 0u)
                run_flags |= BAKE_FLG_HAS_NEXT_PARAM;

            bake_begin_hw_run(run_flags);
            npu_program_layer(e, runtime_in_addr, runtime_add_b_addr, act_base, dma_ctrl,
                              0, 0, next_param_addr, next_param_words, 0);
            bake_commit_hw_run(0u);
            prev_kept_in_sram = out_to_sram;
        }

#ifndef PERF_ONLY
        {
            baked_step_meta_t *m = &g_baked_meta[meta_cnt++];
            m->kind = 0u;
            m->has_add = 0u;
            m->skip_store = (uint8_t)(out_to_sram ? 1u : 0u);
            m->pad0 = 0u;
            m->l_idx = l;
            m->cursor = cursor;
            m->final_cursor = cursor;
        }
#endif
        cursor += LAYER_ENTRY_HDR_WORDS + e[0] + e[1] + e[2] + e[3];
    }

    g_bake_mode = 0;
    if (g_bake_overflow || g_bake_pos >= BAKED_STREAM_MAX_WORDS) {
        uart_puts("  BAKED STREAM OVERFLOW\n");
        return -1;
    }
    BAKED_STREAM_BASE[g_bake_pos] = BAKED_END_SENTINEL;
    /* Ensure the entire baked command buffer and sentinel are flushed from
     * CPU D-Cache to main_ram before npu_cmdq fetches them via DMA. */
    dcache_flush();

    int total_err = 0;
    volatile uint32_t * const npu = (volatile uint32_t *)NPU_BASE_ADDR;
#ifndef PERF_ONLY
    uint32_t meta_idx = 0u;
    npu[REG_IRQ_STATUS >> 2] = 0xFu;
    npu[REG_CMDQ_CTRL >> 2]  = CMDQ_STATE_RST;
    npu[REG_CMDQ_ADDR >> 2]  = (uint32_t)(uintptr_t)BAKED_STREAM_BASE;
    for (;;) {
        uint32_t cur_cmd_addr = npu[REG_CMDQ_ADDR >> 2];
        if (*(const volatile uint32_t *)(uintptr_t)cur_cmd_addr == BAKED_END_SENTINEL)
            break;
        npu[REG_IRQ_STATUS >> 2] = 0xFu;
        npu[REG_CMDQ_CTRL >> 2]  = CMDQ_START | CMDQ_STEP_EN;
        {
            uint32_t timeout = 200000000u;
            int wait_ret = -2;
            while (timeout--) {
                uint32_t cq_st = npu[REG_CMDQ_STATUS >> 2];
                if (cq_st & (CMDQ_ST_DONE | CMDQ_ST_ERR)) {
                    wait_ret = (cq_st & CMDQ_ST_ERR) ? -1 : 0;
                    break;
                }
            }
            if (wait_ret != 0) {
                uart_puts("  NPU CMDQ STEP ");
                uart_puts(wait_ret == -1 ? "ERROR" : "TIMEOUT");
                uart_puts(" (cq_st=0x");
                uart_put_hex32(npu[REG_CMDQ_STATUS >> 2]);
                uart_puts(" status=0x");
                uart_put_hex32(npu[REG_STATUS >> 2]);
                uart_puts(" code=0x");
                uart_put_hex32(npu[REG_ERROR_CODE >> 2]);
                uart_puts(")\n");
                return -1;
            }
        }
        if (meta_idx < meta_cnt)
            verify_baked_step(&g_baked_meta[meta_idx++], &total_err);
    }
#elif !defined(PERF_HIST)
    /* Autonomous full-graph hardware command queue execution:
     * CPU programs CMDQ_ADDR + CMDQ_CTRL once and performs zero CSR writes
     * across the entire neural network until the final layer completes. */
    npu[REG_IRQ_STATUS >> 2] = 0xFu;
    npu[REG_CMDQ_ADDR >> 2]  = (uint32_t)(uintptr_t)BAKED_STREAM_BASE;
    uart_puts("PERF_BEGIN\n");
    npu[REG_CMDQ_CTRL >> 2]  = CMDQ_STATE_RST | CMDQ_START;
    {
        uint32_t timeout = 500000000u;
        int wait_ret = -2;
        while (timeout--) {
            uint32_t cq_st = npu[REG_CMDQ_STATUS >> 2];
            if (cq_st & (CMDQ_ST_DONE | CMDQ_ST_ERR)) {
                wait_ret = (cq_st & CMDQ_ST_ERR) ? -1 : 0;
                break;
            }
        }
        if (wait_ret != 0) {
            uart_puts("  NPU CMDQ ");
            uart_puts(wait_ret == -1 ? "ERROR" : "TIMEOUT");
            uart_puts(" (cq_st=0x");
            uart_put_hex32(npu[REG_CMDQ_STATUS >> 2]);
            uart_puts(" status=0x");
            uart_put_hex32(npu[REG_STATUS >> 2]);
            uart_puts(" code=0x");
            uart_put_hex32(npu[REG_ERROR_CODE >> 2]);
            uart_puts(")\n");
            return -1;
        }
    }
    uart_puts("PERF_END\n");
#else
    /* PERF_HIST diagnostic mode: step layer-by-layer to sample HW counters. */
    uint32_t param_preloaded = 0u;
    uint32_t param_bank = 0u;
    uint32_t cur_pbc = 0u;
    const uint32_t *cmd = BAKED_STREAM_BASE;
    perf_layer_idx = 0;
    uart_puts("PERF_BEGIN\n");

    for (;;) {
        uint32_t hdr = *cmd++;
        if (hdr == BAKED_END_SENTINEL)
            break;

        uint32_t n_pairs = hdr & 0xFFFFu;
        uint32_t flags   = hdr >> 16;

        if (flags & BAKE_FLG_SOFT_RST)
            npu[REG_CTRL >> 2] = CTRL_SOFT_RST;

        if (flags & BAKE_FLG_DYNAMIC_PBC) {
            uint32_t next_bank = param_bank ^ 1u;
            uint32_t pbc = (param_bank & 1u)
                         | (param_preloaded ? 2u : 0u)
                         | (next_bank << 2);
            if (pbc != cur_pbc) {
                cur_pbc = pbc;
                npu[REG_PARAM_BANK_CTRL >> 2] = pbc;
            }
        } else if (cur_pbc != 0u) {
            cur_pbc = 0u;
            npu[REG_PARAM_BANK_CTRL >> 2] = 0u;
        }

        while (n_pairs >= 4u) {
            uint32_t a0 = cmd[0], v0 = cmd[1];
            uint32_t a1 = cmd[2], v1 = cmd[3];
            uint32_t a2 = cmd[4], v2 = cmd[5];
            uint32_t a3 = cmd[6], v3 = cmd[7];
            cmd += 8;
            *(volatile uint32_t *)(uintptr_t)a0 = v0;
            *(volatile uint32_t *)(uintptr_t)a1 = v1;
            *(volatile uint32_t *)(uintptr_t)a2 = v2;
            *(volatile uint32_t *)(uintptr_t)a3 = v3;
            n_pairs -= 4u;
        }
        while (n_pairs--) {
            uint32_t a0 = cmd[0], v0 = cmd[1];
            cmd += 2;
            *(volatile uint32_t *)(uintptr_t)a0 = v0;
        }

        npu[REG_IRQ_STATUS >> 2] = 0x7u;
        npu_ctrl_start();

        {
            uint32_t timeout = 200000000u;
            int wait_ret = -2;
            while (timeout--) {
                uint32_t irq_st = npu[REG_IRQ_STATUS >> 2];
                if (irq_st & (IRQ_DONE | IRQ_ERROR)) {
                    wait_ret = (irq_st & IRQ_ERROR) ? -1 : 0;
                    break;
                }
            }
            if (flags & BAKE_FLG_SUPER_CLEANUP)
                npu[REG_SUPER_CTRL >> 2] = 0u;
            if (wait_ret != 0) {
                uart_puts("  NPU HW RUN ");
                uart_puts(wait_ret == -1 ? "ERROR" : "TIMEOUT");
                uart_puts(" (status=0x");
                uart_put_hex32(npu[REG_STATUS >> 2]);
                uart_puts(" irq=0x");
                uart_put_hex32(npu[REG_IRQ_STATUS >> 2]);
                uart_puts(" code=0x");
                uart_put_hex32(npu[REG_ERROR_CODE >> 2]);
                uart_puts(")\n");
                return -1;
            }
        }

        if (flags & BAKE_FLG_HAS_NEXT_PARAM) {
            param_preloaded = npu[REG_NEXT_PARAM_STATUS >> 2] & 1u;
            param_bank = param_preloaded ? (param_bank ^ 1u) : 0u;
        } else {
            param_preloaded = 0u;
            param_bank = 0u;
        }

        if (flags & BAKE_FLG_LOGICAL_END) {
            uint32_t zpad = BAKE_FLG_GET_ZPAD(flags);
            while (zpad--)
                perf_hist_push(0);
            perf_hist_push(1);
        }
    }

    uart_puts("PERF_END\n");
    /* Now that the measured interval is closed, emit the per-layer
     * histogram. Same fields as the checked build's STL lines. */
    for (int s = 0; s < perf_layer_idx; s++) {
        const uint32_t *p = &perf_layer_log[s * 14];
        uart_puts("STL");
        uart_put_dec((uint32_t)s);
        uart_puts(" mac=");   uart_put_dec(p[0]);
        uart_puts(" wait=");  uart_put_dec(p[1]);
        uart_puts(" wb=");    uart_put_dec(p[2]);
        uart_puts(" pool=");  uart_put_dec(p[3]);
        uart_puts(" add=");   uart_put_dec(p[4]);
        uart_puts(" rsz=");   uart_put_dec(p[5]);
        uart_puts(" cfg=");   uart_put_dec(p[6]);
        uart_puts(" oth=");   uart_put_dec(p[7]);
        uart_puts(" wact=");  uart_put_dec(p[8]);
        uart_puts(" wwgt=");  uart_put_dec(p[9]);
        uart_puts(" wdb=");   uart_put_dec(p[10]);
        uart_puts(" midle="); uart_put_dec(p[11]);
        uart_puts(" dma=");   uart_put_dec(p[12]);
        uart_puts(" wst=");   uart_put_dec(p[13]);
        uart_putc('\n');
    }
#endif
    return total_err;
}

/* ═══════════════════════════════════════════════════════════════════
 *  Main entry point
 *  ═══════════════════════════════════════════════════════════════════ */
void main(void) {
    uart_puts("\n\n");
    uart_puts("========================================\n");
    uart_puts("  Open-NPU SoC — Chained Model Inference\n");
    uart_puts("========================================\n\n");

    /* Read NPU version */
    uart_puts("[INIT] NPU Version: ");
    uint32_t ver = NPU_REG(REG_VERSION);
    uart_put_dec((ver >> 16) & 0xFF); uart_putc('.');
    uart_put_dec((ver >> 8) & 0xFF);  uart_putc('.');
    uart_put_dec(ver & 0xFF);
    uart_putc('\n');

    npu_hw_probe();
    uint32_t hwcfg = NPU_REG(REG_HW_CONFIG);
    uart_puts("      Dense MAC lanes: ");
    uart_put_dec(HW_CFG_ARRAY_SIZE(hwcfg));
    uart_puts(", SPAD ");
    uart_put_dec(g_spad_kb);
    uart_puts("KB, DMA ");
    uart_put_dec(HW_CFG_DMA_WIDTH(hwcfg));
    uart_puts("b ");
    uart_puts(HW_CFG_DMA_AXI4(hwcfg) ? "AXI4" : "WB");
    uart_puts(", HW config: 0x");
    uart_put_hex32(hwcfg);
    uart_putc('\n');

    int global_err = 0;

#ifdef RUN_FC_TEST
#ifndef STANDALONE_LAYER_VAL
#define STANDALONE_LAYER_VAL 24
#endif
    /* Standalone FC test: run L24 only, using workspace mode (no tiling, no DDR chaining) */
    uart_puts("\n[FC TEST] Running standalone layer ");
    uart_put_dec(STANDALONE_LAYER_VAL);
    uart_puts("\n");
    {
        /* Access blob at BLOB_MODEL_BASE */
        volatile const uint32_t *blob_fc = (volatile const uint32_t *)(uintptr_t)BLOB_MODEL_BASE;
        /* Find L24 in blob */
        const uint32_t *cursor_fc = (const uint32_t *)(blob_fc + 3);
        int skip_layers = STANDALONE_LAYER_VAL;
        for (uint32_t l = 0; l < (uint32_t)skip_layers; l++) {
            cursor_fc += LAYER_ENTRY_HDR_WORDS + cursor_fc[0] + cursor_fc[1] + cursor_fc[2] + cursor_fc[3];
        }
        const uint32_t *e24 = cursor_fc;

        /* Debug: print L24 header fields */
        uart_puts("  hdr: op=");
        uart_put_dec(e24[4]);
        uart_puts(" n_wgt=");
        uart_put_dec(e24[0]);
        uart_puts(" n_param=");
        uart_put_dec(e24[1]);
        uart_puts(" n_in=");
        uart_put_dec(e24[2]);
        uart_puts(" n_out=");
        uart_put_dec(e24[3]);
        uart_puts(" post_ctrl=0x");
        uart_put_hex32(e24[13]);
        uart_puts(" param_cnt=");
        uart_put_dec(e24[14]);
        uart_puts(" clamp=0x");
        uart_put_hex32(e24[27]);
        uart_puts("\n");

        /* Always use DDR for wgt/param/output. Copy only input to workspace
         * if it fits, else use DDR. */
        const uint32_t *payload = cursor_fc + LAYER_ENTRY_HDR_WORDS;
        uint32_t in_addr;
        if (e24[2] * 4 <= 16384) {
            memcpy_32(NPU_INPUT_BASE, payload + e24[0] + e24[1], e24[2]);
            in_addr = NPU_INPUT_BASE;
        } else {
            in_addr = e24[32];  /* ddr_in_addr */
        }
        uint32_t wgt_addr = e24[29];    /* ddr_wgt_addr */
        uint32_t param_addr = e24[30];  /* ddr_param_addr */
        uint32_t out_addr = e24[31];    /* ddr_out_addr */
        const uint32_t *golden24 = payload + e24[0] + e24[1] + e24[2];
        dcache_flush();

        /* Debug */
        uart_puts("  DBG: wgt_addr=0x");
        uart_put_hex32(wgt_addr);
        uart_puts(" in[0]=0x");
        uart_put_hex32(*(volatile uint32_t*)in_addr);
        uart_puts(" golden[0]=0x");
        uart_put_hex32(golden24[0]);
        uart_puts("\n");

        /* Program NPU — use full npu_program_layer for tiling support */
        npu_reset();
        npu_program_layer(e24, in_addr, 0, 0, e24[21] & ~SCHED_FUSE_MASK,
                          0, 0, 0, 0, 1);
        /* Override output address */
        NPU_REG(REG_DMA_OUT_ADDR) = out_addr;
        dcache_flush();

        npu_ctrl_start();
        dcache_flush();

        int ret = npu_wait_done();
        if (ret != 0) {
            uart_puts("  FC: ERROR/TIMEOUT\n");
            global_err++;
        } else {
            dcache_flush();
            volatile uint32_t *out = (volatile uint32_t *)out_addr;
            int err = 0;
            uint32_t first_err = e24[3];
            uint32_t last_err = 0;
            for (uint32_t i = 0; i < e24[3]; i++) {
                if (out[i] != golden24[i]) {
                    if (first_err == e24[3]) first_err = i;
                    last_err = i;
                    if (err < 5) {
                        uart_puts("  w[");
                        uart_put_dec(i);
                        uart_puts("] exp=0x");
                        uart_put_hex32(golden24[i]);
                        uart_puts(" got=0x");
                        uart_put_hex32(out[i]);
                        uart_puts("\n");
                    }
                    err++;
                }
            }
            if (err == 0) {
                uart_puts("  FC: PASS (");
                uart_put_dec(e24[3]);
                uart_puts(" words)\n");
            } else {
                uart_puts("  FC: FAIL — ");
                uart_put_dec(err);
                uart_puts(" mismatches, range=[");
                uart_put_dec(first_err);
                uart_puts(", ");
                uart_put_dec(last_err);
                uart_puts("]\n");
                global_err++;
            }
        }
    }
#else
    /* Run selected model (chained inference) */
#if defined(RUN_MODEL_GENERIC)
    test_case_t tc = { BLOB_MODEL_BASE, MODEL_LABEL };
#elif defined(RUN_MODEL_C)
    test_case_t tc = { BLOB_MODEL_BASE, "model_c" };
#elif defined(RUN_MODEL_E)
    test_case_t tc = { BLOB_MODEL_BASE, "model_e" };
#elif defined(RUN_MODEL_S)
    test_case_t tc = { BLOB_MODEL_BASE, "model_s" };
#else
    uart_puts("ERROR: No model selected. Compile with -DRUN_MODEL_GENERIC\n");
    while (1) {}
#endif

#ifdef FPGA_DEMO
    /* BIOS memtest covers only the first 2 MiB. The blob and the NPU
     * workspace sit above that, and the NPU CSR is reached across the
     * sys/npu clock crossing. Check both before waiting on the doorbell. */
    uart_puts("\n[DEMO] npu version ");
    {
        uint32_t ver = NPU_REG(REG_VERSION);
        uart_put_hex32(ver);
        uart_puts(" hw ");
        uart_put_hex32(NPU_REG(REG_HW_CONFIG));
        uart_putc('\n');
        if (ver != 0x00010000u) {
            uart_puts("[DEMO] NPU CSR FAIL\n");
            while (1) {}
        }
    }
    {
        static const uint32_t probe_addr[] = { 0x40820000u, 0x41000000u };
        uint32_t p;
        for (p = 0; p < 2u; p++) {
            volatile uint32_t *cell = (volatile uint32_t *)probe_addr[p];
            uint32_t i;
            for (i = 0; i < 16u; i++)
                cell[i] = 0xA5A50000u ^ (probe_addr[p] + i);
            flush_cpu_dcache();
            for (i = 0; i < 16u; i++) {
                if (cell[i] != (0xA5A50000u ^ (probe_addr[p] + i))) {
                    uart_puts("[DEMO] DDR FAIL at 0x");
                    uart_put_hex32(probe_addr[p]);
                    uart_putc('\n');
                    while (1) {}
                }
            }
        }
        uart_puts("[DEMO] DDR ok above 2MB\n");
    }
    {
        uint32_t magic = *(volatile uint32_t *)BLOB_MODEL_BASE;
        uint32_t tail_addr = BLOB_MODEL_BASE + (BLOB_MODEL_SIZE & ~3u) - 4u;
        uint32_t tail = *(volatile uint32_t *)tail_addr;
        uart_puts("[DEMO] blob magic ");
        uart_put_hex32(magic);
        uart_puts(" tail ");
        uart_put_hex32(tail);
        uart_putc('\n');
        if (magic != BLOB_MAGIC) {
            uart_puts("[DEMO] BLOB FAIL\n");
            while (1) {}
        }
    }
    /* First 64 KiB of DRAM holds this firmware. The doorbell sits just
     * below the blob at 0x40010000 so a new picture can retrigger a run
     * without rebooting into the DDR-training BIOS.
     *   doorbell == 1  : full chained inference + golden verification
     *   doorbell >= 2  : autonomous CMDQ FPS benchmark (1 warmup + N frames) */
    volatile uint32_t *doorbell = (volatile uint32_t *)0x4000F000u;
    uart_puts("[DEMO] blob 0x40010000, doorbell 0x4000F000\n");
    uart_puts("[DEMO] waiting\n");
    for (;;) {
        uint32_t spin;
        flush_cpu_dcache();
        uint32_t cmd = *doorbell;
        if (cmd == 0u) {
            for (spin = 0; spin < 100000u; spin++) {}
            continue;
        }
        if (cmd >= 2u) {
            volatile uint32_t * const npu = (volatile uint32_t *)NPU_BASE_ADDR;
            uint32_t n_frames = cmd;
            uint64_t sum_cmdq = 0u;
            uint64_t sum_total = 0u;
            uint32_t min_cmdq = 0xFFFFFFFFu;
            uint32_t max_cmdq = 0u;
            int bench_err = 0;

            TIMER0_EN = 0u;
            TIMER0_LOAD = 0xFFFFFFFFu;
            TIMER0_RELOAD = 0xFFFFFFFFu;
            TIMER0_EN = 1u;

            for (uint32_t f = 0u; f <= n_frames; f++) {
                TIMER0_UPDATE_VALUE = 1u;
                uint32_t t_tot0 = TIMER0_VALUE;

                npu_reset_and_sync_shadow();
                npu[REG_IRQ_STATUS >> 2] = 0xFu;
                npu[REG_CMDQ_ADDR >> 2]  = (uint32_t)(uintptr_t)BAKED_STREAM_BASE;

                TIMER0_UPDATE_VALUE = 1u;
                uint32_t t_cq0 = TIMER0_VALUE;
                npu[REG_CMDQ_CTRL >> 2]  = CMDQ_STATE_RST | CMDQ_START;

                uint32_t timeout = 500000000u;
                uint32_t cq_st = 0u;
                while (timeout--) {
                    cq_st = npu[REG_CMDQ_STATUS >> 2];
                    if (cq_st & (CMDQ_ST_DONE | CMDQ_ST_ERR))
                        break;
                }
                TIMER0_UPDATE_VALUE = 1u;
                uint32_t t_end = TIMER0_VALUE;

                if (!(cq_st & CMDQ_ST_DONE) || (cq_st & CMDQ_ST_ERR)) {
                    uart_puts("[FPS] CMDQ ERROR/TIMEOUT cq_st=0x");
                    uart_put_hex32(cq_st);
                    uart_puts(" status=0x");
                    uart_put_hex32(npu[REG_STATUS >> 2]);
                    uart_puts(" err=0x");
                    uart_put_hex32(npu[REG_ERROR_CODE >> 2]);
                    uart_putc('\n');
                    bench_err = 1;
                    break;
                }
                if (f > 0u) {
                    uint32_t dt_cq  = t_cq0 - t_end;
                    uint32_t dt_tot = t_tot0 - t_end;
                    sum_cmdq  += (uint64_t)dt_cq;
                    sum_total += (uint64_t)dt_tot;
                    if (dt_cq < min_cmdq) min_cmdq = dt_cq;
                    if (dt_cq > max_cmdq) max_cmdq = dt_cq;
                }
            }
            if (!bench_err) {
                uint32_t avg_cq  = (uint32_t)(sum_cmdq / (uint64_t)n_frames);
                uint32_t avg_tot = (uint32_t)(sum_total / (uint64_t)n_frames);
                /* sys_clk = 100 MHz -> 100,000 ticks/ms; npu_clk = 50 MHz */
                uint32_t ms_x100  = (uint32_t)(((uint64_t)avg_cq * 100u + 50000u) / 100000u);
                uint32_t fps_x100 = (uint32_t)((10000000000ULL + ((uint64_t)avg_cq >> 1)) / (uint64_t)avg_cq);
                uint32_t tms_x100 = (uint32_t)(((uint64_t)avg_tot * 100u + 50000u) / 100000u);
                uint32_t tfps_x100 = (uint32_t)((10000000000ULL + ((uint64_t)avg_tot >> 1)) / (uint64_t)avg_tot);

                uart_puts("\n[FPS] frames=");
                uart_put_dec((int32_t)n_frames);
                uart_puts(" avg_sys_cyc=");
                uart_put_dec((int32_t)avg_cq);
                uart_puts(" min=");
                uart_put_dec((int32_t)min_cmdq);
                uart_puts(" max=");
                uart_put_dec((int32_t)max_cmdq);
                uart_puts("\n[FPS] pure_cmdq=");
                uart_put_dec((int32_t)(ms_x100 / 100u));
                uart_putc('.');
                if ((ms_x100 % 100u) < 10u) uart_putc('0');
                uart_put_dec((int32_t)(ms_x100 % 100u));
                uart_puts(" ms (");
                uart_put_dec((int32_t)(fps_x100 / 100u));
                uart_putc('.');
                if ((fps_x100 % 100u) < 10u) uart_putc('0');
                uart_put_dec((int32_t)(fps_x100 % 100u));
                uart_puts(" FPS @ 50MHz NPU)\n[FPS] with_rst=");
                uart_put_dec((int32_t)(tms_x100 / 100u));
                uart_putc('.');
                if ((tms_x100 % 100u) < 10u) uart_putc('0');
                uart_put_dec((int32_t)(tms_x100 % 100u));
                uart_puts(" ms (");
                uart_put_dec((int32_t)(tfps_x100 / 100u));
                uart_putc('.');
                if ((tfps_x100 % 100u) < 10u) uart_putc('0');
                uart_put_dec((int32_t)(tfps_x100 % 100u));
                uart_puts(" FPS)\n");
            }
            *doorbell = 0u;
            flush_cpu_dcache();
            uart_puts("[DEMO] waiting\n");
            continue;
        }
        global_err = 0;
        int ret = run_chained_model(&tc);
        if (ret < 0) {
            uart_puts("\n  MODEL ABORTED\n");
            global_err++;
        } else if (ret > 0) {
            uart_puts("\n  FAIL — ");
            uart_put_dec(ret);
            uart_puts(" total mismatches\n");
            global_err++;
        } else {
            uart_puts("\n  ALL LAYERS PASSED\n");
        }
        uart_puts("\n========================================\n");
        if (global_err == 0)
            uart_puts("  RESULT: PASS\n");
        else
            uart_puts("  RESULT: FAIL\n");
        uart_puts("========================================\n");
        *doorbell = 0u;
        flush_cpu_dcache();
        uart_puts("[DEMO] waiting\n");
    }
#else
    int ret = run_chained_model(&tc);
    if (ret < 0) {
        uart_puts("\n  MODEL ABORTED\n");
        global_err++;
    } else if (ret > 0) {
        uart_puts("\n  FAIL — ");
        uart_put_dec(ret);
        uart_puts(" total mismatches\n");
        global_err++;
    } else {
#ifdef PERF_ONLY
        uart_puts("\n  INFERENCE COMPLETE (outputs unchecked)\n");
#else
        uart_puts("\n  ALL LAYERS PASSED\n");
#endif
    }
#endif /* FPGA_DEMO */
#endif /* !RUN_FC_TEST */

#ifndef FPGA_DEMO
    /* Final result */
    uart_puts("\n========================================\n");
    if (global_err == 0) {
#ifdef PERF_ONLY
        uart_puts("  RESULT: PASS PERF_ONLY_UNCHECKED\n");
#else
        uart_puts("  RESULT: PASS\n");
#endif
    } else {
        uart_puts("  RESULT: FAIL\n");
    }
    uart_puts("========================================\n");

    while (1) {}
#else
    while (1) {}
#endif
}
