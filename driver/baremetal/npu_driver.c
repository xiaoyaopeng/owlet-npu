/*
 * Open-NPU Baremetal Driver — Implementation
 * npu_driver.c
 *
 * Self-contained: does NOT depend on csim headers.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "npu_driver.h"

typedef char npu_layer_desc_size_must_be_62[
    sizeof(npu_layer_desc_t) == NPU_FIXED_CONFIG_SIZE ? 1 : -1
];
typedef char npu_wgt_layout_offset_must_be_54[
    offsetof(npu_layer_desc_t, wgt_layout) == 54 ? 1 : -1
];

/* ═══════════════════════════════════════════════════════════════════
 *  Static state for IRQ callback
 * ═══════════════════════════════════════════════════════════════════ */
static npu_done_callback_t s_done_cb   = NULL;
static void               *s_done_data = NULL;

/* ═══════════════════════════════════════════════════════════════════
 *  Initialization & info
 * ═══════════════════════════════════════════════════════════════════ */

void npu_init(void)
{
    npu_reset();
}

void npu_reset(void)
{
    /* Software reset — auto-clears */
    npu_reg_write(NPU_REG_CTRL, CTRL_SOFT_RST);

    /* Clear any pending IRQs */
    npu_reg_write(NPU_REG_IRQ_STATUS,
                  IRQ_DONE_EN | IRQ_ERROR_EN | IRQ_DMA_DONE_EN | IRQ_CMDQ_DONE_EN);

    /* Disable all IRQs */
    npu_reg_write(NPU_REG_IRQ_EN, 0);

    s_done_cb   = NULL;
    s_done_data = NULL;
}

npu_version_t npu_get_version(void)
{
    uint32_t v = npu_reg_read(NPU_REG_VERSION);
    npu_version_t ver;
    ver.major = VER_MAJOR(v);
    ver.minor = VER_MINOR(v);
    ver.patch = VER_PATCH(v);
    return ver;
}

void npu_get_hw_config(npu_hw_config_t *cfg)
{
    uint32_t v = npu_reg_read(NPU_REG_HW_CONFIG);
    cfg->array_size  = (uint8_t)HW_CFG_ARRAY_SIZE(v);
    cfg->num_arrays  = (uint8_t)HW_CFG_NUM_ARRAYS(v);
    cfg->dw_channels = (uint8_t)(1U << HW_CFG_DW_CH_LOG2(v));
    cfg->spad_size_kb = (uint16_t)HW_CFG_SPAD_KB(v);
    cfg->has_int16   = (uint8_t)HW_CFG_HAS_INT16(v);
    cfg->has_lut     = (uint8_t)HW_CFG_HAS_LUT(v);
    cfg->has_ipu     = (uint8_t)HW_CFG_HAS_IPU(v);
}

/* ═══════════════════════════════════════════════════════════════════
 *  Single-layer pre-bake & execution
 * ═══════════════════════════════════════════════════════════════════ */

static inline void npu_bake_emit(npu_baked_layer_t *out,
                                 uint32_t *shadow_csr,
                                 uint32_t offset,
                                 uint32_t val)
{
    uint32_t widx = offset >> 2;
    if (shadow_csr != NULL && widx < 128U) {
        if (shadow_csr[widx] == val)
            return;
        shadow_csr[widx] = val;
    }
    if (out->count < NPU_BAKED_MAX_PAIRS) {
        uint32_t idx = out->count++;
        out->mmio_addr[idx] = (uint32_t)NPU_BASE_ADDR + offset;
        out->value[idx]     = val;
    }
}

npu_status_t npu_bake_layer_csr(npu_baked_layer_t *out,
                                uint32_t *shadow_csr,
                                const npu_layer_desc_t *d,
                                uint32_t ddr_in_addr,
                                uint32_t ddr_out_addr,
                                uint32_t ddr_wgt_addr,
                                uint32_t ddr_param_addr,
                                uint32_t dma_in_size,
                                uint32_t dma_wgt_size,
                                uint32_t dma_out_size,
                                uint32_t sram_out_base)
{
    uint32_t wgt_per_group = 0;

    if (out == NULL || d == NULL)
        return NPU_ERR_BAD_MODEL;
    out->count = 0U;

    if (d->wgt_layout == 1 &&
        (d->op_type == NPU_OP_CONV2D || d->op_type == NPU_OP_FC) &&
        dma_wgt_size > 80U * 1024U) {
        uint32_t bpe = (d->data_type == NPU_DTYPE_INT16) ? 2U : 1U;
        uint32_t k_bytes = (uint32_t)d->kernel_h * d->kernel_w
                         * d->in_c * bpe;
        uint32_t group_ch;
        for (group_ch = 64U; group_ch > 1U; group_ch >>= 1)
            if (group_ch * k_bytes <= 80U * 1024U)
                break;
        if (group_ch * k_bytes > 80U * 1024U)
            return NPU_ERR_BAD_MODEL;
        wgt_per_group = (group_ch * k_bytes + 3U) / 4U;
    }

    /* ── Group 1: Layer parameters ── */
    npu_bake_emit(out, shadow_csr, NPU_REG_LAYER_MODE,
                  LAYER_MODE(d->op_type, d->data_type, d->in_zp));

    npu_bake_emit(out, shadow_csr, NPU_REG_IN_DIM_HW,  DIM_HW(d->in_h, d->in_w));
    npu_bake_emit(out, shadow_csr, NPU_REG_IN_DIM_C,   d->in_c);
    npu_bake_emit(out, shadow_csr, NPU_REG_OUT_DIM_HW, DIM_HW(d->out_h, d->out_w));
    npu_bake_emit(out, shadow_csr, NPU_REG_OUT_DIM_C,  d->out_c);

    npu_bake_emit(out, shadow_csr, NPU_REG_KERNEL_SIZE,
                  KERNEL_PACK(d->kernel_h, d->kernel_w,
                              d->dilation_h, d->dilation_w));

    npu_bake_emit(out, shadow_csr, NPU_REG_STRIDE,
                  STRIDE_PACK(d->stride_h, d->stride_w));

    npu_bake_emit(out, shadow_csr, NPU_REG_PADDING,
                  PADDING_PACK(d->pad_top, d->pad_bottom,
                               d->pad_left, d->pad_right));

    /* ── Op-specific registers ── */
    switch (d->op_type) {
    case NPU_OP_POOLING:
        npu_bake_emit(out, shadow_csr, NPU_REG_POOL_CFG,
                      POOL_CFG_PACK(d->pool_mode, d->pool_h, d->pool_w,
                                    d->pool_stride_h, d->pool_stride_w,
                                    d->global_pool));
        break;
    case NPU_OP_RESIZE:
        npu_bake_emit(out, shadow_csr, NPU_REG_RESIZE_CFG,
                      RESIZE_CFG_PACK(d->resize_mode,
                                      d->scale_h, d->scale_w));
        break;
    case NPU_OP_DECONV:
        npu_bake_emit(out, shadow_csr, NPU_REG_DECONV_CFG,
                      DECONV_CFG_PACK(d->insert_h, d->insert_w));
        break;
    case NPU_OP_CONCAT:
        npu_bake_emit(out, shadow_csr, NPU_REG_CONCAT_CFG,
                      CONCAT_CFG_PACK(d->concat_offset, d->concat_total_c));
        break;
    default:
        break;
    }

    /* ── Tiling ── */
    npu_bake_emit(out, shadow_csr, NPU_REG_TILE_CFG,
                  TILE_CFG_PACK(d->tile_h, d->tile_w));
    npu_bake_emit(out, shadow_csr, NPU_REG_TILE_COUNT,
                  TILE_COUNT_PACK(d->tile_num_h, d->tile_num_w));

    /* ── SRAM base ── */
    npu_bake_emit(out, shadow_csr, NPU_REG_SRAM_BASE,
                  SRAM_BASE_PACK(0, sram_out_base));

    /* ── Group 2: DMA configuration ── */
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_IN_ADDR,    ddr_in_addr);
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_OUT_ADDR,   ddr_out_addr);
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_WGT_ADDR,   ddr_wgt_addr);
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_PARAM_ADDR, ddr_param_addr);

    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_IN_SIZE,   dma_in_size);
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_WGT_SIZE,  dma_wgt_size);
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_OUT_SIZE,  dma_out_size);

    {
        uint32_t ctrl = (uint32_t)d->sched_ctrl
                      | DMA_CTRL_IFM_BANKS((d->has_lut >> 4) & 0xF);
        uint32_t wgt_code = ((uint32_t)d->has_lut >> 1) & 7u;
        if (wgt_code)
            ctrl = (ctrl & ~0xF000u) | DMA_CTRL_WGT_BANKS(DMA_CTRL_WGT_FROM_CODE(wgt_code));
        npu_bake_emit(out, shadow_csr, NPU_REG_DMA_CTRL, ctrl);
    }
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_TILE_IN_SIZE, 0);
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_TILE_OUT_SIZE, 0);
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_WGT_PER_OC, wgt_per_group);
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_STORE_MODE, 0);
    npu_bake_emit(out, shadow_csr, NPU_REG_DMA_ROW_CFG, 0);
    npu_bake_emit(out, shadow_csr, NPU_REG_WGT_LAYOUT, d->wgt_layout);

    /* ── Group 3: Post-processing ── */
    npu_bake_emit(out, shadow_csr, NPU_REG_POST_CTRL, d->post_ctrl);
    npu_bake_emit(out, shadow_csr, NPU_REG_POST_PARAM_COUNT, d->param_ch_count);
    npu_bake_emit(out, shadow_csr, NPU_REG_POST_CLAMP,
                  POST_CLAMP_PACK(d->clamp_min, d->clamp_max));

    /* ── Offline precomputed geometry / 2D DMA step / Resize / AvgPool CSRs ── */
    {
        uint32_t eb = (d->data_type == NPU_DTYPE_INT16) ? 2U : 1U;
        uint32_t in_h = d->in_h, in_w = d->in_w, in_c = d->in_c;
        uint32_t out_h = d->out_h, out_w = d->out_w, out_c = d->out_c;
        uint32_t kh = d->kernel_h, kw = d->kernel_w;
        uint32_t dh = d->dilation_h ? d->dilation_h : 1U;
        uint32_t dw = d->dilation_w ? d->dilation_w : 1U;
        uint32_t sh = d->stride_h, sw = d->stride_w;
        uint32_t pt = d->pad_top, pl = d->pad_left;
        uint32_t th = d->tile_h, tw = d->tile_w;
        uint32_t nh = d->tile_num_h, nw = d->tile_num_w;
        uint32_t kh_eff, kw_eff, ntap, t_sh, t_sw;
        if (d->op_type == NPU_OP_POOLING) {
            uint32_t ph = d->global_pool ? in_h : d->pool_h;
            uint32_t pw = d->global_pool ? in_w : d->pool_w;
            t_sh = d->global_pool ? in_h : d->pool_stride_h;
            t_sw = d->global_pool ? in_w : d->pool_stride_w;
            kh_eff = ph; kw_eff = pw; ntap = ph * pw;
        } else {
            kh_eff = kh ? ((kh - 1U) * dh + 1U) : 0U;
            kw_eff = kw ? ((kw - 1U) * dw + 1U) : 0U;
            ntap = kh * kw;
            t_sh = sh; t_sw = sw;
        }
        uint32_t in_hw = in_h * in_w;
        uint32_t in_str = in_w * in_c * eb;
        uint32_t out_str = out_w * out_c * eb;
        uint32_t eff_th = th ? th : out_h, eff_tw = th ? tw : out_w;
        uint32_t eff_nh = (th && nh) ? nh : 1U, eff_nw = (th && nw) ? nw : 1U;
        uint32_t last_th = th ? (out_h - (eff_nh - 1U) * th) : out_h;
        uint32_t last_tw = th ? (out_w - (eff_nw - 1U) * tw) : out_w;
        if (last_th == 0U || last_th > eff_th) last_th = eff_th;
        if (last_tw == 0U || last_tw > eff_tw) last_tw = eff_tw;
        uint32_t vol_ch = (d->op_type == NPU_OP_ELTWISE_ADD) ? out_c
                        : ((d->op_type == NPU_OP_CONCAT) ? in_c : 1U);
        uint32_t tile_in_h, tile_in_w;
        if (th == 0U) {
            tile_in_h = in_h; tile_in_w = in_w;
        } else if (d->op_type == NPU_OP_ELTWISE_ADD || d->op_type == NPU_OP_CONCAT) {
            tile_in_h = th; tile_in_w = tw;
        } else if (d->op_type == NPU_OP_RESIZE) {
            uint32_t rsh = d->scale_h ? d->scale_h : 1U;
            uint32_t rsw = d->scale_w ? d->scale_w : 1U;
            if (in_h && out_h > in_h * rsh) rsh = (out_h + in_h - 1U) / in_h;
            if (in_w && out_w > in_w * rsw) rsw = (out_w + in_w - 1U) / in_w;
            uint32_t halo = d->resize_mode ? 2U : 1U;
            tile_in_h = (th + rsh - 1U) / rsh + halo;
            tile_in_w = (tw + rsw - 1U) / rsw + halo;
        } else {
            tile_in_h = (th - 1U) * t_sh + kh_eff;
            tile_in_w = (tw - 1U) * t_sw + kw_eff;
        }
        uint32_t is_ac = (d->op_type == NPU_OP_ELTWISE_ADD || d->op_type == NPU_OP_CONCAT) ? 1U : 0U;
        uint32_t pl_eff = is_ac ? 0U : pl, pt_eff = is_ac ? 0U : pt;
        uint32_t pad_left_w = (pl_eff * in_c * eb) >> 2;
        uint32_t load_row_w = (tile_in_w * in_c * eb) >> 2;
        uint32_t pad_top_sw = pt_eff * load_row_w;
        uint32_t xfer_0 = 0U, xfer_1 = 0U;
        if (d->op_type == NPU_OP_RESIZE) {
            uint32_t cih = (in_h < tile_in_h) ? in_h : tile_in_h;
            xfer_0 = (cih * load_row_w) & 0xFFFFU;
        } else {
            uint32_t r0 = (tile_in_h > pt_eff) ? (tile_in_h - pt_eff) : 0U;
            uint32_t c0 = (load_row_w > pad_left_w) ? (load_row_w - pad_left_w) : 0U;
            xfer_0 = (((r0 * load_row_w) & 0xFFFFU) << 16) | ((r0 * c0) & 0xFFFFU);
            xfer_1 = (((tile_in_h * load_row_w) & 0xFFFFU) << 16) | ((tile_in_h * c0) & 0xFFFFU);
        }
        uint32_t sh2d = is_ac ? 1U : t_sh, sw2d = is_ac ? 1U : t_sw;
        uint32_t fy_r = (th * sh2d > pt_eff) ? (th * sh2d - pt_eff) : 0U;
        uint32_t fx_c = (tw * sw2d > pl_eff) ? (tw * sw2d - pl_eff) : 0U;
        uint32_t pad_orw = (eff_tw * out_c * eb) >> 2;
        uint32_t lst_orw = (last_tw * out_c * eb) >> 2;

        npu_bake_emit(out, shadow_csr, NPU_REG_KERNEL_EFF,     ((kw_eff & 0xFFFFU) << 16) | (kh_eff & 0xFFFFU));
        npu_bake_emit(out, shadow_csr, NPU_REG_KERNEL_VOL,     ((pad_left_w & 0xFFFFU) << 16) | (ntap & 0xFFFFU));
        npu_bake_emit(out, shadow_csr, NPU_REG_K_DEPTH,        ntap * in_c);
        npu_bake_emit(out, shadow_csr, NPU_REG_IN_HW_ELEMS,    in_hw);
        npu_bake_emit(out, shadow_csr, NPU_REG_IN_TOTAL_WORDS, (in_hw * in_c * eb) >> 2);
        npu_bake_emit(out, shadow_csr, NPU_REG_TILE_TAIL_HW,   ((last_tw & 0xFFFFU) << 16) | (last_th & 0xFFFFU));
        npu_bake_emit(out, shadow_csr, NPU_REG_TILE_VOL_00,    eff_th * eff_tw * vol_ch);
        npu_bake_emit(out, shadow_csr, NPU_REG_TILE_VOL_01,    eff_th * last_tw * vol_ch);
        npu_bake_emit(out, shadow_csr, NPU_REG_TILE_VOL_10,    last_th * eff_tw * vol_ch);
        npu_bake_emit(out, shadow_csr, NPU_REG_TILE_VOL_11,    last_th * last_tw * vol_ch);
        npu_bake_emit(out, shadow_csr, NPU_REG_DMA_TILE_IN_HW, ((tile_in_h & 0xFFFFU) << 16) | (tile_in_w & 0xFFFFU));
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_LOAD_CFG,  ((pad_top_sw & 0xFFFFU) << 16) | (load_row_w & 0xFFFFU));
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_2D_XFER_0, xfer_0);
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_2D_XFER_1, xfer_1);
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_IN_STRIDE_B,  in_str);
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_OUT_STRIDE_B, out_str);
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_IN_FIRST_Y, th ? (fy_r * in_str) : 0U);
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_IN_STEP_Y,  th ? ((th * sh2d) * in_str) : 0U);
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_IN_FIRST_X, th ? (fx_c * in_c * eb) : 0U);
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_IN_STEP_X,  th ? ((tw * sw2d) * in_c * eb) : 0U);
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_OUT_STEP_Y, th ? (th * out_str) : 0U);
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_OUT_STEP_X, th ? (tw * out_c * eb) : 0U);
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_OUT_ROW_W,  ((lst_orw & 0xFFFFU) << 16) | (pad_orw & 0xFFFFU));
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_OUT_XFER_0, (((eff_th * lst_orw) & 0xFFFFU) << 16) | ((eff_th * pad_orw) & 0xFFFFU));
        npu_bake_emit(out, shadow_csr, NPU_REG_CTRL_OUT_XFER_1, (((last_th * lst_orw) & 0xFFFFU) << 16) | ((last_th * pad_orw) & 0xFFFFU));

        if (d->op_type == NPU_OP_POOLING && ntap > 0U) {
            uint32_t rcp = 0U;
            switch (ntap) {
                case 1U: case 2U: case 4U: rcp = 0x40000000U; break;
                case 3U:  rcp = 0x55555556U; break;
                case 5U:  rcp = 0x33333333U; break;
                case 6U:  rcp = 0x2AAAAAABU; break;
                case 7U:  rcp = 0x24924925U; break;
                case 8U:  rcp = 0x20000000U; break;
                case 9U:  rcp = 0x1C71C71CU; break;
                case 10U: rcp = 0x1999999AU; break;
                case 11U: rcp = 0x1745D174U; break;
                case 12U: rcp = 0x15555555U; break;
                case 13U: rcp = 0x13B13B14U; break;
                case 14U: rcp = 0x12492492U; break;
                case 15U: rcp = 0x11111111U; break;
                case 16U: rcp = 0x10000000U; break;
                case 25U: rcp = 0x0A3D70A4U; break;
                case 36U: rcp = 0x071C71C7U; break;
                case 49U: rcp = 0x05405405U; break;
                case 64U: rcp = 0x04000000U; break;
                default: {
                    uint32_t rem = 1U;
                    for (int b = 0; b < 32; b++) {
                        uint32_t rn = rem << 1;
                        uint32_t ge = (rn >= ntap) ? 1U : 0U;
                        rem = ge ? (rn - ntap) : rn;
                        rcp = (rcp << 1) | ge;
                    }
                    break;
                }
            }
            npu_bake_emit(out, shadow_csr, NPU_REG_POOL_RECIP, rcp);
        }
        if (d->op_type == NPU_OP_RESIZE) {
            uint32_t rmode = d->resize_mode;
            uint32_t dh_div = rmode ? (out_h > 1U ? out_h - 1U : 0U) : out_h;
            uint32_t dw_div = rmode ? (out_w > 1U ? out_w - 1U : 0U) : out_w;
            uint64_t rcp_h = 0ULL, rcp_w = 0ULL, c_rcp_h = 0ULL, c_rcp_w = 0ULL;
            if (dh_div) {
                uint32_t rem = 0U; uint64_t q = 0ULL;
                for (int b = 0; b < 40; b++) {
                    uint32_t rn = (rem << 1) | 1U;
                    uint32_t ge = (rn >= dh_div) ? 1U : 0U;
                    rem = ge ? (rn - dh_div) : rn;
                    q = (q << 1) | (uint64_t)ge;
                }
                rcp_h = q + 1ULL;
            }
            if (dw_div) {
                uint32_t rem = 0U; uint64_t q = 0ULL;
                for (int b = 0; b < 40; b++) {
                    uint32_t rn = (rem << 1) | 1U;
                    uint32_t ge = (rn >= dw_div) ? 1U : 0U;
                    rem = ge ? (rn - dw_div) : rn;
                    q = (q << 1) | (uint64_t)ge;
                }
                rcp_w = q + 1ULL;
            }
            if (out_h) {
                if (!rmode) c_rcp_h = rcp_h;
                else {
                    uint32_t rem = 0U; uint64_t q = 0ULL;
                    for (int b = 0; b < 40; b++) {
                        uint32_t rn = (rem << 1) | 1U;
                        uint32_t ge = (rn >= out_h) ? 1U : 0U;
                        rem = ge ? (rn - out_h) : rn;
                        q = (q << 1) | (uint64_t)ge;
                    }
                    c_rcp_h = q + 1ULL;
                }
            }
            if (out_w) {
                if (!rmode) c_rcp_w = rcp_w;
                else {
                    uint32_t rem = 0U; uint64_t q = 0ULL;
                    for (int b = 0; b < 40; b++) {
                        uint32_t rn = (rem << 1) | 1U;
                        uint32_t ge = (rn >= out_w) ? 1U : 0U;
                        rem = ge ? (rn - out_w) : rn;
                        q = (q << 1) | (uint64_t)ge;
                    }
                    c_rcp_w = q + 1ULL;
                }
            }
            uint64_t sc_h = rmode ? ((uint64_t)((in_h - 1U) << 8) * rcp_h) : ((uint64_t)in_h * rcp_h);
            uint64_t sc_w = rmode ? ((uint64_t)((in_w - 1U) << 8) * rcp_w) : ((uint64_t)in_w * rcp_w);
            uint64_t ts_h = (uint64_t)th * sc_h;
            uint64_t ts_w = (uint64_t)tw * sc_w;
            uint64_t cs_h = (uint64_t)(th * in_h) * c_rcp_h;
            uint64_t cs_w = (uint64_t)(tw * in_w) * c_rcp_w;
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_SCALE_H_LO, (uint32_t)sc_h);
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_SCALE_H_HI, (uint32_t)(sc_h >> 32));
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_SCALE_W_LO, (uint32_t)sc_w);
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_SCALE_W_HI, (uint32_t)(sc_w >> 32));
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_TSTEP_H_LO, (uint32_t)ts_h);
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_TSTEP_H_HI, (uint32_t)(ts_h >> 32));
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_TSTEP_W_LO, (uint32_t)ts_w);
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_TSTEP_W_HI, (uint32_t)(ts_w >> 32));
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_CSTEP_H_LO, (uint32_t)cs_h);
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_CSTEP_H_HI, (uint32_t)(cs_h >> 32));
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_CSTEP_W_LO, (uint32_t)cs_w);
            npu_bake_emit(out, shadow_csr, NPU_REG_RSZ_CSTEP_W_HI, (uint32_t)(cs_w >> 32));
        }
    }

    return NPU_OK;
}

void npu_apply_baked_layer(const npu_baked_layer_t *baked)
{
    uint32_t i = 0U;
    uint32_t n = baked->count;
    while (i + 4U <= n) {
        uint32_t a0 = baked->mmio_addr[i],      v0 = baked->value[i];
        uint32_t a1 = baked->mmio_addr[i + 1U], v1 = baked->value[i + 1U];
        uint32_t a2 = baked->mmio_addr[i + 2U], v2 = baked->value[i + 2U];
        uint32_t a3 = baked->mmio_addr[i + 3U], v3 = baked->value[i + 3U];
        *(volatile uint32_t *)(uintptr_t)a0 = v0;
        *(volatile uint32_t *)(uintptr_t)a1 = v1;
        *(volatile uint32_t *)(uintptr_t)a2 = v2;
        *(volatile uint32_t *)(uintptr_t)a3 = v3;
        i += 4U;
    }
    while (i < n) {
        *(volatile uint32_t *)(uintptr_t)baked->mmio_addr[i] = baked->value[i];
        i++;
    }
}

npu_status_t npu_dispatch_baked_layer(const npu_baked_layer_t *baked,
                                      int soft_reset)
{
    volatile uint32_t * const npu = (volatile uint32_t *)(uintptr_t)NPU_BASE_ADDR;
    if (baked == NULL)
        return NPU_ERR_BAD_MODEL;
    if (soft_reset)
        npu[NPU_REG_CTRL >> 2] = CTRL_SOFT_RST;
    else if (npu[NPU_REG_STATUS >> 2] & STATUS_BUSY)
        return NPU_ERR_BUSY;
    npu_apply_baked_layer(baked);
    npu[NPU_REG_IRQ_STATUS >> 2] = IRQ_DONE_EN | IRQ_ERROR_EN | IRQ_DMA_DONE_EN;
    npu[NPU_REG_CTRL >> 2] = CTRL_START;
    return NPU_OK;
}

npu_status_t npu_program_layer(const npu_layer_desc_t *d,
                               uint32_t ddr_in_addr,
                               uint32_t ddr_out_addr,
                               uint32_t ddr_wgt_addr,
                               uint32_t ddr_param_addr,
                               uint32_t dma_in_size,
                               uint32_t dma_wgt_size,
                               uint32_t dma_out_size,
                               uint32_t sram_out_base)
{
    npu_baked_layer_t baked;
    npu_status_t st;

    if (npu_reg_read(NPU_REG_STATUS) & STATUS_BUSY)
        return NPU_ERR_BUSY;

    st = npu_bake_layer_csr(&baked, NULL, d,
                            ddr_in_addr, ddr_out_addr,
                            ddr_wgt_addr, ddr_param_addr,
                            dma_in_size, dma_wgt_size,
                            dma_out_size, sram_out_base);
    if (st != NPU_OK)
        return st;

    npu_apply_baked_layer(&baked);
    return NPU_OK;
}

npu_status_t npu_start(void)
{
    if (npu_reg_read(NPU_REG_STATUS) & STATUS_BUSY)
        return NPU_ERR_BUSY;
    npu_reg_write(NPU_REG_IRQ_STATUS,
                  IRQ_DONE_EN | IRQ_ERROR_EN | IRQ_DMA_DONE_EN);
    npu_reg_write(NPU_REG_CTRL, CTRL_START);
    return NPU_OK;
}

npu_status_t npu_wait_done_poll(uint32_t timeout_cycles)
{
    for (uint32_t i = 0; i < timeout_cycles; i++) {
        uint32_t irq = npu_reg_read(NPU_REG_IRQ_STATUS);
        if (irq & IRQ_ERROR_EN) {
            npu_reg_write(NPU_REG_IRQ_STATUS, irq);
            return NPU_ERR_HW_ERROR;
        }
        if (irq & IRQ_DONE_EN) {
            npu_reg_write(NPU_REG_IRQ_STATUS, irq);
            return NPU_OK;
        }
    }
    return NPU_ERR_TIMEOUT;
}

/* ═══════════════════════════════════════════════════════════════════
 *  IRQ control
 * ═══════════════════════════════════════════════════════════════════ */

void npu_irq_enable(uint32_t mask)
{
    uint32_t cur = npu_reg_read(NPU_REG_IRQ_EN);
    npu_reg_write(NPU_REG_IRQ_EN, cur | mask);
}

void npu_irq_disable(uint32_t mask)
{
    uint32_t cur = npu_reg_read(NPU_REG_IRQ_EN);
    npu_reg_write(NPU_REG_IRQ_EN, cur & ~mask);
}

uint32_t npu_irq_status(void)
{
    return npu_reg_read(NPU_REG_IRQ_STATUS);
}

void npu_irq_clear(uint32_t mask)
{
    npu_reg_write(NPU_REG_IRQ_STATUS, mask);
}

void npu_set_done_callback(npu_done_callback_t cb, void *user_data)
{
    s_done_cb   = cb;
    s_done_data = user_data;
}

void npu_irq_handler(void)
{
    uint32_t st = npu_reg_read(NPU_REG_IRQ_STATUS);

    /* Clear all pending IRQs (W1C) */
    npu_reg_write(NPU_REG_IRQ_STATUS, st);

    /* Invoke user callback if registered */
    if (s_done_cb != NULL)
        s_done_cb(st, s_done_data);
}

/* ═══════════════════════════════════════════════════════════════════
 *  Performance counters
 * ═══════════════════════════════════════════════════════════════════ */

uint32_t npu_get_cycle_count(void)
{
    return npu_reg_read(NPU_REG_PERF_CNT);
}

uint32_t npu_get_mac_count(void)
{
    return npu_reg_read(NPU_REG_MAC_CNT);
}

/* ═══════════════════════════════════════════════════════════════════
 *  NPU1 model binary parsing helpers
 * ═══════════════════════════════════════════════════════════════════ */

/* Little-endian byte access helpers */
static inline uint16_t rd16(const uint8_t *p)
{
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t rd32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/*
 * Compute total variable-length data after the 62-byte fixed_config.
 */
static uint32_t layer_var_size(const npu_layer_desc_t *d)
{
    uint32_t size = 0;
    size += (uint32_t)d->param_ch_count * NPU_PERCHANNEL_PARAM_SIZE;
    if (d->has_add)
        size += NPU_ADD_PARAM_SIZE;
    if (d->has_lut & 0x1u)
        size += 256 + 512;  /* lut_i8(256) + lut_i16(512) */
    return size;
}

/*
 * Compute weight size for a given layer (depends on op type).
 */
static uint32_t layer_weight_size(const npu_layer_desc_t *d)
{
    uint32_t bpe = (d->data_type == NPU_DTYPE_INT16) ? 2 : 1;
    switch (d->op_type) {
    case NPU_OP_CONV2D:
    case NPU_OP_FC:
    case NPU_OP_DECONV:
        return (uint32_t)d->out_c * d->in_c * d->kernel_h * d->kernel_w * bpe;
    case NPU_OP_DW_CONV:
        return (uint32_t)d->in_c * d->kernel_h * d->kernel_w * bpe;
    default:
        return 0;  /* Pooling, Add, Resize, Concat have no weights */
    }
}

/* ═══════════════════════════════════════════════════════════════════
 *  Model execution (NPU1 binary format)
 * ═══════════════════════════════════════════════════════════════════ */

npu_status_t npu_run_model(const void *model_bin,
                           uint32_t ext_mem_base,
                           uint32_t io_buf_base)
{
    const uint8_t *base = (const uint8_t *)model_bin;

    /* The DMA sees the model at ext_mem_base; model_bin is the CPU mapping of
     * those same bytes and is used only for parsing descriptors. */
    if (model_bin == NULL || ext_mem_base == 0)
        return NPU_ERR_BAD_MODEL;

    /* Validate header */
    const npu_model_header_t *hdr = (const npu_model_header_t *)base;
    if (hdr->magic != NPU_MODEL_MAGIC)
        return NPU_ERR_BAD_MODEL;

    uint32_t num_layers  = hdr->num_layers;
    uint32_t weight_off  = hdr->weight_offset;

    /* Descriptor cursor (right after 16-byte header) */
    const uint8_t *desc_ptr = base + 16;

    /* Weight cursor (within model binary, memory-mapped) */
    const uint8_t *wgt_ptr = base + weight_off;

    /*
     * I/O buffer management:
     *   - Ping-pong between two halves of io_buf_base.
     *   - Layer 0 reads from io_buf_base (user pre-loads input there).
     *   - Each subsequent layer reads from previous layer's output.
     *   - Final layer output ends up at one of the two buffers.
     */
    uint32_t buf_a = io_buf_base;
    uint32_t buf_b = io_buf_base + 512 * 1024;  /* 512 KB stride */
    uint32_t cur_in  = buf_a;
    uint32_t cur_out;
    int use_a = 0;  /* first output goes to buf_b */

    for (uint32_t i = 0; i < num_layers; i++) {
        /* The fixed config is directly castable (packed struct) */
        const npu_layer_desc_t *d = (const npu_layer_desc_t *)desc_ptr;

        /* NPU1 does not carry the extra DMA geometry needed by the current
         * tiled/DB/fused hardware path. Refuse those models instead of
         * silently programming an incomplete sequence. */
        if (d->wgt_layout > 1 || d->sched_ctrl != 0 ||
            d->tile_h != 0 || d->tile_w != 0 ||
            (d->has_lut & 0x1u) || d->input_src != -1 ||
            d->residual_src >= 0 ||
            d->op_type == NPU_OP_ELTWISE_ADD ||
            d->op_type == NPU_OP_CONCAT)
            return NPU_ERR_BAD_MODEL;

        /* Compute sizes */
        uint32_t bpe = (d->data_type == NPU_DTYPE_INT16) ? 2 : 1;
        uint64_t in_size64 = (uint64_t)d->in_h * d->in_w * d->in_c * bpe;
        uint64_t out_size64 = (uint64_t)d->out_h * d->out_w * d->out_c * bpe;
        if (in_size64 > UINT32_MAX || out_size64 > UINT32_MAX)
            return NPU_ERR_BAD_MODEL;
        uint32_t in_size  = (uint32_t)in_size64;
        uint32_t out_size = (uint32_t)out_size64;
        uint32_t wgt_size = layer_weight_size(d);

        /* Output buffer */
        cur_out = use_a ? buf_a : buf_b;

        /* Param address (per-channel params follow fixed config in binary) */
        uint32_t param_addr = 0;
        if (d->param_ch_count > 0)
            param_addr = ext_mem_base
                       + (uint32_t)(desc_ptr + NPU_FIXED_CONFIG_SIZE - base);

        /* SRAM out_base: simple heuristic — place output after input */
        uint32_t n_in_words = in_size / 4;
        if (in_size % 4) n_in_words++;

        /* Program CSR registers */
        npu_status_t st;
        st = npu_program_layer(d,
                               cur_in,              /* ddr_in_addr */
                               cur_out,             /* ddr_out_addr */
                               ext_mem_base + (uint32_t)(wgt_ptr - base),
                               param_addr,          /* ddr_param_addr */
                               in_size,             /* dma_in_size */
                               wgt_size,            /* dma_wgt_size */
                               out_size,            /* dma_out_size */
                               n_in_words);         /* sram_out_base */
        if (st != NPU_OK)
            return st;

        /* Start and wait */
        st = npu_start();
        if (st != NPU_OK)
            return st;

        st = npu_wait_done_poll(0xFFFFFFFFU);
        if (st != NPU_OK)
            return st;

        /* Advance pointers */
        cur_in = cur_out;
        use_a = !use_a;

        /* Advance weight cursor */
        wgt_ptr += wgt_size;

        /* Advance descriptor cursor past fixed + variable data */
        uint32_t var_size = layer_var_size(d);
        desc_ptr += NPU_FIXED_CONFIG_SIZE + var_size;
    }

    return NPU_OK;
}

/* ═══════════════════════════════════════════════════════════════════
 *  Autonomous Hardware Command Queue (CMDQ) Execution
 * ═══════════════════════════════════════════════════════════════════ */

void npu_cmdq_start(uint32_t stream_phys_addr, int step_logical)
{
    npu_reg_write(NPU_REG_IRQ_STATUS,
                  IRQ_DONE_EN | IRQ_ERROR_EN | IRQ_DMA_DONE_EN | IRQ_CMDQ_DONE_EN);
    npu_reg_write(NPU_REG_CMDQ_ADDR, stream_phys_addr);
    npu_reg_write(NPU_REG_CMDQ_CTRL,
                  CMDQ_CTRL_START | (step_logical ? CMDQ_CTRL_STEP_LOGICAL : CMDQ_CTRL_STATE_RST));
}

npu_status_t npu_cmdq_wait_poll(uint32_t timeout_cycles)
{
    while (timeout_cycles--) {
        uint32_t st = npu_reg_read(NPU_REG_CMDQ_STATUS);
        if (st & CMDQ_STATUS_ERROR)
            return NPU_ERR_HW_FAULT;
        if (st & CMDQ_STATUS_DONE)
            return NPU_OK;
    }
    return NPU_ERR_TIMEOUT;
}

npu_status_t npu_run_cmdq(uint32_t stream_phys_addr, uint32_t timeout_cycles)
{
    npu_cmdq_start(stream_phys_addr, 0);
    return npu_cmdq_wait_poll(timeout_cycles);
}

