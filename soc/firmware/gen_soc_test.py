#!/usr/bin/env python3
"""
Generate SoC firmware test data for chained model inference.

Reads golden .npy files and metadata.json for coded models (e.g. model_c/e),
produces:
  - test_data.bin     — binary blob with 37-word layer_entry_t headers
  - soc_test_data.h   — C header with blob format and model base address

Chained inference: Layer N output in DDR becomes Layer N+1 input.
Only layer 0 has inline input data; all layers have golden output for verification.

Usage:
  python3 gen_soc_test.py --model model_e_int8
  python3 gen_soc_test.py --model model_c_int16

SPDX-License-Identifier: Apache-2.0
"""

import json
import os
import re
import struct
import sys
import argparse
import numpy as np

# ── Paths ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SOC_DIR = os.path.dirname(SCRIPT_DIR)
PROJECT_ROOT = os.path.dirname(SOC_DIR)
GOLDEN_DIR = os.environ.get(
    'NPU_GOLDEN_DIR',
    os.path.join(PROJECT_ROOT, 'rtl', 'tb', 'golden', 'golden_dma_e2e'))

OUTPUT_DIR = SCRIPT_DIR
BLOB_FILE = os.path.join(OUTPUT_DIR, 'test_data.bin')
HEADER_FILE = os.path.join(OUTPUT_DIR, 'soc_test_data.h')

# ── Memory map ──
MAIN_RAM_BASE = 0x40000000
BLOB_BASE = 0x40010000      # blob header + layer entries + inline data at 64KB offset
MODEL_DDR_BASE = 0x40200000  # model DDR data (wgt/param/in/out) at 2MB offset
DDR_REMAP_OFFSET = MODEL_DDR_BASE - 0x30000000  # metadata 0x30000000 → 0x40200000

# ── Binary blob format ──
MAGIC = 0x4E505532  # "NPU2"
LAYER_ENTRY_HDR_WORDS = 37
LAYER_ENTRY_HDR_SIZE = LAYER_ENTRY_HDR_WORDS * 4  # 148 bytes

# Default geometry is the 5 x 32KB unified pool: 32KB IFM + 64KB OFM + 64KB WGT.
IFM_KB = int(os.environ.get('NPU_IFM_KB', '32'))
OFM_KB = int(os.environ.get('NPU_OFM_KB', '64'))
WGT_KB = int(os.environ.get('NPU_WGT_KB', '64'))
POOL_BANK_KB = int(os.environ.get('NPU_POOL_BANK_KB', '32'))
PARAM_KB = int(os.environ.get('NPU_PARAM_KB', '12'))
WGT_SRAM_BYTES = WGT_KB * 1024
ROW_LANES = 64
IFM_DEPTH_WORDS = IFM_KB * 256
WGT_ALIGN_64B = int(os.environ.get('NPU_WGT_ALIGN_64B', '1')) != 0
CH_ALIGN_4B   = int(os.environ.get('NPU_CH_ALIGN_4B', '1')) != 0
DMA_ALIGN_16B = int(os.environ.get('NPU_DMA_ALIGN_16B', '1')) != 0
_PROFILE = None


def pack_u32(v):
    """Pack uint32 to little-endian bytes."""
    return struct.pack('<I', v & 0xFFFFFFFF)


def load_model_golden(model_name):
    """Load model INT16 golden data from .npy files."""
    d = os.path.join(GOLDEN_DIR, model_name)
    with open(os.path.join(d, 'metadata.json')) as f:
        meta = json.load(f)
    data = []
    for i in range(len(meta)):
        prefix = f'layer_{i:02d}'
        entry = {
            'wgt': np.load(os.path.join(d, f'{prefix}_wgt.npy')),
            'param': np.load(os.path.join(d, f'{prefix}_param.npy')),
            'input': np.load(os.path.join(d, f'{prefix}_input.npy')),
            'output': np.load(os.path.join(d, f'{prefix}_output.npy')),
        }
        # Check for input_b (Add layers)
        input_b_path = os.path.join(d, f'{prefix}_input_b.npy')
        if os.path.exists(input_b_path):
            entry['input_b'] = np.load(input_b_path)
        fuse_input_path = os.path.join(d, f'{prefix}_fuse_input.npy')
        if os.path.exists(fuse_input_path):
            entry['fuse_input'] = np.load(fuse_input_path)
        data.append(entry)
    return meta, data


def _profile():
    """HWConfig matching the firmware's probed IFM/OFM/WGT sizes and DMA width."""
    global _PROFILE
    if _PROFILE is None:
        sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tools'))
        from hw_config import HWConfig
        bus_bits = int(os.environ.get('NPU_DMA_BUS_WIDTH', '32'))
        el_act = os.environ.get('NPU_ELASTIC_ACT', '1') != '0'
        el_wgt = os.environ.get('NPU_ELASTIC_WGT', '1') != '0'
        _PROFILE = HWConfig(
            act_bank_size=IFM_KB * 1024,
            ofm_bank_size=OFM_KB * 1024,
            weight_buf_size=WGT_KB * 1024,
            pool_bank_size=POOL_BANK_KB * 1024,
            param_sram_size=PARAM_KB * 1024,
            param_sram_max_ch=(PARAM_KB * 1024) // 16,
            ext_bw_bytes=max(4, bus_bits // 8),
            elastic_act_pool=el_act,
            elastic_wgt_pool=el_wgt)
    return _PROFILE


def _pool_aligned():
    return _profile()._pool_aligned()


def _wgt_code_of(m):
    if m is not None and 'wgt_banks' in m and m['wgt_banks'] is not None:
        return int(m['wgt_banks']) & 0xF
    if m is None:
        return 0
    return (int(m.get('sched_ctrl', 0)) >> 12) & 0xF


def _ifm_code_of(m):
    if m is not None and 'ifm_banks' in m and m['ifm_banks'] is not None:
        return int(m['ifm_banks']) & 0xF
    if m is None:
        return 0
    return (int(m.get('sched_ctrl', 0)) >> 8) & 0xF


def _act_pool_splits(wgt_banks_code=0):
    if _pool_aligned():
        return _profile().act_pool_splits(int(wgt_banks_code))
    tot_kb = IFM_KB + OFM_KB
    if tot_kb == 80 and int(wgt_banks_code) in (0, 5):
        return [
            (0, IFM_KB * 1024, OFM_KB * 1024),
            (1, 16 * 1024, 64 * 1024),
            (3, 48 * 1024, 32 * 1024),
            (4, 64 * 1024, 16 * 1024),
        ]
    return [(0, IFM_KB * 1024, OFM_KB * 1024)]


def _resolve_wgt_bytes(m):
    if _pool_aligned():
        return _profile().resolve_wgt_bytes(_wgt_code_of(m))
    return WGT_SRAM_BYTES


def _resolve_split_bytes(m):
    if _pool_aligned():
        ib, ob, _wb = _profile().resolve_pool_banks(_ifm_code_of(m), _wgt_code_of(m))
        return ib, ob
    b = _ifm_code_of(m)
    tot_kb = IFM_KB + OFM_KB
    if tot_kb == 80 and 1 <= b <= 4:
        return b * 16384, (5 - b) * 16384
    return IFM_KB * 1024, OFM_KB * 1024


def _stamp_banks(m, ifm=None, wgt=None, clear_mask=0, set_bits=0):
    """Write IFM/WGT bank codes into sched_ctrl[15:8] without dropping the other."""
    sc = int(m.get('sched_ctrl', 0)) & ~int(clear_mask)
    if ifm is not None:
        sc = (sc & ~0x0F00) | ((int(ifm) & 0xF) << 8)
        m['ifm_banks'] = int(ifm) & 0xF
    if wgt is not None:
        sc = (sc & ~0xF000) | ((int(wgt) & 0xF) << 12)
        m['wgt_banks'] = int(wgt) & 0xF
    m['sched_ctrl'] = sc | int(set_bits)


def enable_conv_pool_strip_fusion(meta, data):
    """Mark L0→L1 for firmware strip-major SRAM fusion."""
    if len(meta) < 2 or 'fuse_input' not in data[0]:
        return False
    conv, pool = meta[0], meta[1]
    if (conv.get('op_type') != 0 or pool.get('op_type') != 3
            or conv.get('out_w') != pool.get('in_w')
            or conv.get('out_c') != pool.get('in_c')):
        raise RuntimeError("layer_00_fuse_input exists but L0→L1 is not Conv→Pool")

    pool_cfg = pool.get('pool_cfg', 0)
    pool_h = (pool_cfg >> 4) & 0xF
    pool_sh = (pool_cfg >> 12) & 0xF
    elem_bytes = 2 if conv.get('data_type', 0) else 1
    chosen = None
    for b_code, ib, ob in _act_pool_splits():
        psh_cand = 0
        for candidate in range(1, pool['out_h'] + 1):
            candidate_producer_h = (candidate - 1) * pool_sh + pool_h
            producer_bytes = (candidate_producer_h * conv['out_w']
                              * conv['out_c'] * elem_bytes)
            pool_out_bytes = (candidate * pool['out_w']
                              * pool['out_c'] * elem_bytes)
            conv_in_h = ((candidate_producer_h - 1) * conv['stride_h']
                         + conv['kernel_h'])
            conv_in_w = ((conv['out_w'] - 1) * conv['stride_w']
                         + conv['kernel_w'])
            conv_in_bytes = conv_in_h * conv_in_w * conv['in_c'] * elem_bytes
            # Strip L0 runs FUSE_START (IFM=ib, OFM=ob), L1 runs FUSE_END with role swap (IFM=ob, OFM=ib)
            if (producer_bytes > ob or pool_out_bytes > ib
                    or conv_in_bytes > ib):
                break
            psh_cand = candidate
        if psh_cand == 0:
            continue
        prod_h = (psh_cand - 1) * pool_sh + pool_h
        prod_w = conv['out_w']
        scnt = (pool['out_h'] + psh_cand - 1) // psh_cand
        if len(data[0]['fuse_input']) * 4 % scnt != 0:
            continue
        sbytes = len(data[0]['fuse_input']) * 4 // scnt
        lin_h = (prod_h - 1) * conv['stride_h'] + conv['kernel_h']
        lin_w = (prod_w - 1) * conv['stride_w'] + conv['kernel_w']
        exp_slot = ((lin_h * lin_w * conv['in_c'] * elem_bytes + 3) // 4) * 4
        if sbytes == exp_slot:
            chosen = (b_code, psh_cand, prod_h, prod_w, scnt, sbytes)
            break

    if chosen is None:
        raise RuntimeError("L0→L1 fuse_input does not match any legal Conv→Pool strip split")
    best_b, pool_strip_h, producer_h, producer_w, strip_count, slot_bytes = chosen

    data[0]['input'] = data[0]['fuse_input']
    wb = _wgt_code_of(conv)
    _stamp_banks(conv, ifm=best_b, wgt=wb, set_bits=(1 << 5))
    _stamp_banks(pool, ifm=best_b, wgt=wb)
    # In strip mode these descriptor fields are consumed by firmware, not RTL.
    conv['tile_h'] = producer_h
    conv['tile_w'] = producer_w
    conv['tile_num_h'] = strip_count
    conv['tile_num_w'] = pool_strip_h
    conv['tile_in_size'] = slot_bytes
    print(f"  L0→L1 strip fusion: {strip_count} strips, "
          f"producer={producer_h}x{producer_w}, pool_h={pool_strip_h}, "
          f"input_slot={slot_bytes}B (banks={best_b})")
    return True


def _conv_mac_passes(oh, ow, th, tw, grp):
    rp = max(1, ROW_LANES // max(1, grp))
    if th <= 0 or tw <= 0:
        return (oh * ow + rp - 1) // rp
    nh = (oh + th - 1) // th
    nw = (ow + tw - 1) // tw
    total = 0
    for ty in range(nh):
        hc = min(th, oh - ty * th)
        for tx in range(nw):
            wc = min(tw, ow - tx * tw)
            total += (hc * wc + rp - 1) // rp
    return total


def untile_sram_resident_layers(meta, standalone_layer=-1):
    """Untile layers whose full input and output tensors fit an elastic IFM/OFM split.

    Checked-in legacy metadata spatially tiled layers under fixed 32KB/48KB banks
    or whenever weights exceeded 80 KB. With the 5x16KB (80 KB) elastic pool and
    dual-bank weight+param ping-pong, layers whose activations fit on-chip run in
    a single untiled pass with zero halo or tile-major weight reloads.
    """
    changed = []
    max_param_ch = (PARAM_KB * 1024) // 16
    eff_bw = max(2.0, _profile().ext_bw_bytes * 0.55)
    for i, m in enumerate(meta):
        op = m.get('op_type')
        if i == 0 or i == standalone_layer or op not in (0, 1, 3, 4, 5):
            continue
        if m.get('tile_h', 0) == 0 or (m.get('sched_ctrl', 0) & 0xAE):
            continue
        if op != 0 and (m.get('store_mode', 0) & 2):
            continue
        eb = 2 if m.get('data_type', 0) else 1
        if op not in (0, 1) and m.get('out_c', 0) > max_param_ch:
            continue
        if op == 1:
            if (m['out_h'] == 1 and m['out_w'] == 1
                    and m['kernel_h'] == m['in_h'] and m['kernel_w'] == m['in_w']):
                continue
            if m['in_c'] * m['kernel_h'] * m['kernel_w'] * eb > _resolve_wgt_bytes(m):
                continue
        if op == 3 and ((m.get('pool_cfg', 0) >> 20) & 1):
            continue
        if op == 4 and (m['out_h'] * m['out_w'] * m['out_c'] > 65535):
            continue
        raw_in = m['in_h'] * m['in_w'] * m['in_c'] * eb
        aligned_in = ((raw_in + 3) // 4) * 4
        need_in = (2 * aligned_in) if op == 4 else raw_in
        full_out = m['out_h'] * m['out_w'] * m['out_c'] * eb
        if op == 0:
            raw_wgt = m['out_c'] * m['kernel_h'] * m['kernel_w'] * m['in_c'] * eb
        elif op == 1:
            raw_wgt = m['in_c'] * m['kernel_h'] * m['kernel_w'] * eb
        else:
            raw_wgt = 0
        op_name = {0: 'conv', 1: 'dw', 3: 'pool', 4: 'add', 5: 'resize'}[op]
        cur_wb = _wgt_code_of(m)
        if _pool_aligned() and cur_wb == 0:
            wb_cands = _profile().candidate_wgt_banks(raw_wgt, op_name)
        else:
            wb_cands = [cur_wb]
        picked_b = None
        picked_w = cur_wb
        for wb in wb_cands:
            wgt_cap = _profile().resolve_wgt_bytes(wb) if _pool_aligned() else WGT_SRAM_BYTES
            if raw_wgt > wgt_cap:
                if op != 0 or wgt_cap < WGT_SRAM_BYTES:
                    continue
                kd = m['kernel_h'] * m['kernel_w'] * m['in_c']
                cur_grp = _row_group_channels(kd, eb, wgt_cap)
                if cur_grp <= 0:
                    continue
                oc = m['out_c']
                oh, ow = m['out_h'], m['out_w']
                th, tw = m['tile_h'], m['tile_w']
                ntiles = max(1, m.get('tile_num_h', 1)) * max(1, m.get('tile_num_w', 1))
                u_half = _row_group_channels(kd, eb, wgt_cap // 2)
                lanes_goal = (ROW_LANES // 2) if eb == 2 else ROW_LANES
                u_grp = (u_half if (0 < u_half < cur_grp and u_half < oc
                                    and oh * ow * u_half >= lanes_goal)
                         else cur_grp)
                u_grps = (oc + u_grp - 1) // u_grp
                u_mac = _conv_mac_passes(oh, ow, 0, 0, u_grp) * u_grps * kd
                u_wpp = (u_grp * kd * eb <= wgt_cap // 2)
                u_stall = (0 if u_wpp else (u_grps - 1) * (u_grp * kd * eb) / eff_bw)
                c_grps = (oc + cur_grp - 1) // cur_grp
                c_mac = _conv_mac_passes(oh, ow, th, tw, cur_grp) * c_grps * kd
                c_wpp = (cur_grp * kd * eb <= wgt_cap // 2)
                if m.get('store_mode', 0) & 2:
                    c_stall = ((0 if c_wpp else (c_grps - 1) * (cur_grp * kd * eb) / eff_bw)
                               + (c_grps - 1) * (raw_in / max(1, ntiles)) / eff_bw)
                else:
                    c_stall = ((ntiles - 1) * (raw_wgt / eff_bw)
                               + (0 if c_wpp else (c_grps - 1) * (cur_grp * kd * eb) / eff_bw))
                if u_mac + u_stall > c_mac + c_stall:
                    continue
            for b_code, ib, ob in _act_pool_splits(wb):
                if need_in <= ib and full_out <= ob:
                    picked_b = b_code
                    picked_w = wb
                    break
            if picked_b is not None:
                break
        if picked_b is not None:
            old = (m['tile_h'], m['tile_w'])
            m['tile_h'] = 0
            m['tile_w'] = 0
            m['tile_num_h'] = 0
            m['tile_num_w'] = 0
            m['tile_in_size'] = 0
            m['tile_out_size'] = 0
            m['dma_in_size'] = aligned_in
            m['dma_out_size'] = ((full_out + 3) // 4) * 4
            m['row_cfg'] = 0
            m['store_mode'] = 0
            _stamp_banks(m, ifm=picked_b, wgt=picked_w, clear_mask=0x11)
            changed.append((i, old, f"b={picked_b}/w={picked_w}"))
    if changed:
        print(f"  Untiled SRAM-resident layers: {changed}")
    return changed


def retile_oversize_untiled_adds(meta):
    """Fit or split untiled Add tensors using the elastic IFM/OFM pool."""
    changed = []
    splits = _act_pool_splits()
    for i, m in enumerate(meta):
        if m.get('op_type') != 4 or m.get('tile_h', 0) != 0:
            continue
        eb = 2 if m.get('data_type', 0) else 1
        full_words = (m['in_h'] * m['in_w'] * m['in_c'] * eb + 3) // 4
        out_bytes = m['out_h'] * m['out_w'] * m['out_c'] * eb
        elems = m['out_h'] * m['out_w'] * m['out_c']
        cur_ib, cur_ob = _resolve_split_bytes(m)
        if 2 * full_words * 4 <= cur_ib and out_bytes <= cur_ob and elems <= 65535:
            continue
        untiled_b = None
        untiled_wb = 0
        if elems <= 65535 and not (m.get('sched_ctrl', 0) & 0xAE):
            wgt_try = [0]
            if _pool_aligned():
                wgt_try = _profile().candidate_wgt_banks(0, 'add')
            for wb in wgt_try:
                for b_code, ib, ob in _act_pool_splits(wb):
                    if 2 * full_words * 4 <= ib and out_bytes <= ob:
                        untiled_b = b_code
                        untiled_wb = wb
                        break
                if untiled_b is not None:
                    break
        if untiled_b is not None:
            _stamp_banks(m, ifm=untiled_b, wgt=untiled_wb)
            changed.append((i, 'untiled', f"b={untiled_b}/w={untiled_wb}"))
            continue
        row_words = (m['in_w'] * m['in_c'] * eb + 3) // 4
        best_th = 0
        best_b = 0
        best_wb = 0
        wgt_try_tiled = _profile().candidate_wgt_banks(0, 'add') if _pool_aligned() else [0]
        for wb in wgt_try_tiled:
            for b_code, ib, ob in _act_pool_splits(wb):
                th_ifm = (ib // 8) // (2 * row_words)
                th_ofm = (ob // 8) // row_words
                cand_th = min(m['out_h'], th_ifm, th_ofm)
                if cand_th > best_th:
                    best_th = cand_th
                    best_b = b_code
                    best_wb = wb
        tile_h = best_th
        if tile_h == 0:
            raise RuntimeError(f"L{i} Add one row cannot fit DB IFM/OFM half")
        m['tile_h'] = tile_h
        m['tile_w'] = m['out_w']
        m['tile_num_h'] = (m['out_h'] + tile_h - 1) // tile_h
        m['tile_num_w'] = 1
        m['tile_in_size'] = tile_h * row_words * 4
        m['tile_out_size'] = tile_h * row_words * 4
        m['row_cfg'] = (tile_h << 16) | row_words
        m['store_mode'] = 1
        _stamp_banks(m, ifm=best_b, wgt=best_wb, clear_mask=0x20, set_bits=(1 << 4))
        changed.append((i, tile_h, m['out_w'], f"b={best_b}/w={best_wb}"))
    if changed:
        print(f"  Adjusted oversized Add layers: {changed}")
    return changed


def retile_for_double_buffer(meta, model_name):
    """Optimize tiled layers with the 10-bank IFM/OFM/WGT split and DB_EN."""
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tools'))
    from tiling import compute_tiling, estimate_tile_sched_cycles
    profile = _profile()

    op_names = {0: 'conv', 1: 'dw', 2: 'fc', 3: 'pool',
                4: 'add', 5: 'resize', 6: 'deconv', 7: 'concat'}
    super_member = set()
    idx_s = 0
    while idx_s < len(meta):
        if meta[idx_s].get('op_type') == 0 and (meta[idx_s].get('sched_ctrl', 0) & (1 << 7)):
            if (idx_s + 3 < len(meta)
                    and meta[idx_s + 3].get('op_type') == 4
                    and (meta[idx_s + 3].get('sched_ctrl', 0) & (1 << 7))):
                super_member.update((idx_s, idx_s + 1, idx_s + 2, idx_s + 3))
                idx_s += 4
            else:
                super_member.update((idx_s, idx_s + 1, idx_s + 2))
                idx_s += 3
        else:
            idx_s += 1
    changed = []
    for i, m in enumerate(meta):
        if i == 0 or i in super_member or m.get('tile_h', 0) == 0:
            continue
        op = m.get('op_type')
        if op not in (0, 1, 4):
            continue
        if m.get('wgt_per_oc_words', 0) != 0 or (m.get('store_mode', 0) & 2):
            continue
        if op not in (0, 1) and m.get('out_c', 0) > (PARAM_KB * 1024) // 16:
            continue
        eb = 2 if m.get('data_type', 0) else 1
        cur_ib, cur_ob = _resolve_split_bytes(m)
        need_bytes = m.get('tile_in_size', 0) * (2 if op == 4 else 1)
        limit_bytes = cur_ib // 2
        tile_out_bytes = (m.get('tile_h', 0) * m.get('tile_w', 0)
                          * m.get('out_c', 0) * eb)
        ofm_limit_bytes = cur_ob // 2
        cur_db_invalid = (need_bytes > limit_bytes or tile_out_bytes > ofm_limit_bytes)
        dh = max(1, m.get('dilation_h', 1))
        dw = max(1, m.get('dilation_w', 1))
        kh_eff = (m['kernel_h'] - 1) * dh + 1
        kw_eff = (m['kernel_w'] - 1) * dw + 1
        raw_wgt_b = (m['out_c'] * m['kernel_h'] * m['kernel_w'] * m['in_c'] * eb if op == 0
                     else (m['in_c'] * m['kernel_h'] * m['kernel_w'] * eb if op == 1 else 0))
        try:
            tile = compute_tiling(
                op_type=op_names[op],
                in_h=m['in_h'], in_w=m['in_w'], in_c=m['in_c'],
                out_h=m['out_h'], out_w=m['out_w'], out_c=m['out_c'],
                kernel_h=m['kernel_h'], kernel_w=m['kernel_w'],
                stride_h=m['stride_h'], stride_w=m['stride_w'],
                dilation_h=dh, dilation_w=dw,
                elem_size=eb, double_buffer=True, profile=profile)
        except ValueError:
            continue
        th, tw = tile['tile_h'], tile['tile_w']
        if th == 0 or tw == 0:
            continue
        new_ntiles = tile['tile_num_h'] * tile['tile_num_w']
        b_code = tile.get('ifm_banks', 0)
        w_code = tile.get('wgt_banks', 0)
        new_ib, new_ob, new_wb = profile.resolve_pool_banks(b_code, w_code)
        if raw_wgt_b > new_wb:
            continue
        est_cur = estimate_tile_sched_cycles(
            op_names[op], m['in_h'], m['in_w'], m['in_c'],
            m['out_h'], m['out_w'], m['out_c'],
            m['kernel_h'], m['kernel_w'], kh_eff, kw_eff,
            m['stride_h'], m['stride_w'], eb,
            m['tile_h'], m['tile_w'],
            max(1, m.get('tile_num_h', 1)), max(1, m.get('tile_num_w', 1)),
            raw_wgt_b, 1, 64, not cur_db_invalid, profile=profile,
        )
        est_db = estimate_tile_sched_cycles(
            op_names[op], m['in_h'], m['in_w'], m['in_c'],
            m['out_h'], m['out_w'], m['out_c'],
            m['kernel_h'], m['kernel_w'], kh_eff, kw_eff,
            m['stride_h'], m['stride_w'], eb,
            th, tw, tile['tile_num_h'], tile['tile_num_w'],
            raw_wgt_b, 1, 64, True, profile=profile,
        )
        if cur_db_invalid:
            if est_db + 192 >= int(est_cur * 0.95):
                continue
        else:
            if est_db + max(192, int(est_cur * 0.05)) >= est_cur:
                continue
        in_th = (th - 1) * m['stride_h'] + kh_eff
        in_tw = (tw - 1) * m['stride_w'] + kw_eff
        in_words = (in_th * in_tw * m['in_c'] * eb + 3) // 4
        out_words = (th * tw * m['out_c'] * eb + 3) // 4
        if in_words * 4 * (2 if op == 4 else 1) > new_ib // 2 or out_words * 4 > new_ob // 2:
            continue
        old = (m['tile_h'], m['tile_w'])
        m['tile_h'], m['tile_w'] = th, tw
        m['tile_num_h'] = tile['tile_num_h']
        m['tile_num_w'] = tile['tile_num_w']
        m['tile_in_size'] = in_words * 4
        m['dma_in_size'] = in_words * 4 * new_ntiles
        m['tile_out_size'] = out_words * 4
        m['row_cfg'] = (th << 16) | ((tw * m['out_c'] * eb + 3) // 4)
        m['store_mode'] = 1
        _stamp_banks(m, ifm=b_code, wgt=w_code, clear_mask=0x40, set_bits=(1 << 4))
        changed.append((i, old, (th, tw), f"b={b_code}/w={w_code}"))
    if changed:
        print(f"  {model_name} DB/elastic re-tiles: {changed}")


def optimize_group_major_db(meta, model_name):
    """Jointly optimize (tile_h, tile_w, ifm_banks, wgt_pp) on multi-tile group-major convs."""
    profile = _profile()
    eff_bw = max(2.0, profile.ext_bw_bytes * 0.55)

    def _eval(oh, ow, ic, oc, kh_e, kw_e, sh, sw, kd, eb, wcap, grp, th, tw, db_flag):
        rp = max(1, ROW_LANES // max(1, grp))
        grps = (oc + grp - 1) // grp
        nh = (oh + th - 1) // th
        nw = (ow + tw - 1) // tw
        nt = nh * nw
        mac_passes = 0
        total_in_b = 0
        intra_unhidden = 0.0
        t0_in_b = (((min(th, oh) - 1) * sh + kh_e)
                   * ((min(tw, ow) - 1) * sw + kw_e) * ic * eb)
        for ty in range(nh):
            hc = min(th, oh - ty * th)
            ihc = (hc - 1) * sh + kh_e
            for tx in range(nw):
                wc = min(tw, ow - tx * tw)
                iwc = (wc - 1) * sw + kw_e
                p = (hc * wc + rp - 1) // rp
                mac_passes += p
                ib_t = ihc * iwc * ic * eb
                total_in_b += ib_t
                if not (ty == 0 and tx == 0):
                    ld_c = ib_t / eff_bw + 80.0
                    mc_c = p * kd
                    intra_unhidden += max(0.0, ld_c - mc_c) if db_flag else ld_c
        mac_cyc = mac_passes * grps * kd
        wgt_pp = (grp * kd * eb <= wcap // 2)
        wgt_stall = 0.0 if wgt_pp else (grps - 1) * (grp * kd * eb) / eff_bw
        t0_stall = (grps - 1) * (t0_in_b / eff_bw + 100.0) + (t0_in_b / eff_bw)
        ovh = nt * grps * (55.0 if db_flag else 90.0) + (total_in_b * grps) / (eff_bw * 32.0)
        return mac_cyc + wgt_stall + t0_stall + grps * intra_unhidden + ovh

    changed = []
    for i, m in enumerate(meta):
        if i == 0 or m.get('op_type') != 0 or m.get('tile_h', 0) == 0:
            continue
        if (m.get('sched_ctrl', 0) & 0xAE) or not (m.get('store_mode', 0) & 2):
            continue
        nt0 = max(1, m.get('tile_num_h', 1)) * max(1, m.get('tile_num_w', 1))
        if nt0 <= 1 or m.get('wgt_per_oc_words', 0) == 0:
            continue
        eb = 2 if m.get('data_type', 0) else 1
        ic, oc = m['in_c'], m['out_c']
        oh, ow = m['out_h'], m['out_w']
        kh, kw = m['kernel_h'], m['kernel_w']
        sh, sw = m['stride_h'], m['stride_w']
        dh, dw = max(1, m.get('dilation_h', 1)), max(1, m.get('dilation_w', 1))
        kh_e, kw_e = (kh - 1) * dh + 1, (kw - 1) * dw + 1
        kd = kh * kw * ic
        wcap = _resolve_wgt_bytes(m)
        if oc * kd * eb <= wcap:
            continue
        cur_grp = m.get('_wgt_lanes') or _row_group_channels(kd, eb, wcap)
        if cur_grp <= 0:
            continue
        cur_ib, cur_ob = _resolve_split_bytes(m)
        cur_th, cur_tw = m['tile_h'], m['tile_w']
        cur_in_b = m.get('tile_in_size', 0)
        cur_out_b = ((cur_th * cur_tw * oc * eb + 3) // 4) * 4
        cur_db = (not (m.get('sched_ctrl', 0) & 0x40)
                  and cur_in_b <= cur_ib // 2 and cur_out_b <= cur_ob // 2)
        cur_sc = _eval(oh, ow, ic, oc, kh_e, kw_e, sh, sw, kd, eb, wcap,
                       cur_grp, cur_th, cur_tw, cur_db)

        h_grp = _row_group_channels(kd, eb, wcap // 2)
        lanes_goal = (ROW_LANES // 2) if eb == 2 else ROW_LANES
        cands = [cur_grp]
        if 0 < h_grp < cur_grp and h_grp < oc and (h_grp * eb) % 4 == 0:
            cands.append(h_grp)

        wb = _wgt_code_of(m)
        best = None
        for cg in cands:
            for b_code, ib, ob in _act_pool_splits(wb):
                for th in range(1, oh + 1):
                    in_th = (th - 1) * sh + kh_e
                    for tw in range(1, ow + 1):
                        if th == oh and tw == ow:
                            continue
                        if cg == h_grp and th * tw * cg < lanes_goal:
                            continue
                        in_tw = (tw - 1) * sw + kw_e
                        in_b = ((in_th * in_tw * ic * eb + 3) // 4) * 4
                        out_b = ((th * tw * oc * eb + 3) // 4) * 4
                        if in_b > ib // 2 or out_b > ob // 2:
                            continue
                        sc = _eval(oh, ow, ic, oc, kh_e, kw_e, sh, sw, kd, eb,
                                   wcap, cg, th, tw, True)
                        nh = (oh + th - 1) // th
                        nw = (ow + tw - 1) // tw
                        key = (sc, 0 if b_code == 0 else 1, nh * nw, -(th * tw))
                        if best is None or key < best[0]:
                            best = (key, sc, cg, b_code, th, tw, nh, nw, in_b, out_b)
        if best is None or best[1] + 2000.0 >= cur_sc:
            continue
        _, _, cg, b_code, th, tw, nh, nw, in_b, out_b = best
        old = (cur_th, cur_tw)
        m['tile_h'], m['tile_w'] = th, tw
        m['tile_num_h'], m['tile_num_w'] = nh, nw
        m['tile_in_size'] = in_b
        m['dma_in_size'] = in_b * nh * nw
        m['tile_out_size'] = out_b
        m['row_cfg'] = (th << 16) | ((tw * oc * eb + 3) // 4)
        m['store_mode'] = m.get('store_mode', 0) | 3
        _stamp_banks(m, ifm=b_code, wgt=wb, clear_mask=0x40, set_bits=0x11)
        if cg != cur_grp:
            m['_gm_force_half_wgt'] = True
            m.pop('_wgt_aligned_cap', None)
        changed.append((i, old, (th, tw), f"b={b_code}/w={wb}/grp={cg}"))
    if changed:
        print(f"  {model_name} GM DB+wgt_pp re-tiles: {changed}")


def retile_isolated_untiled_for_db(meta, model_name):
    """Re-tile isolated untiled layers (not in any cross-layer SRAM chain)
    when DB_EN=1 pipelining beats serialized single-buffer execution."""
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tools'))
    from tiling import compute_tiling, estimate_tile_sched_cycles
    profile = _profile()
    op_names = {0: 'conv', 1: 'dw', 4: 'add'}
    fuse_any_mask = 0x02 | 0x04 | 0x08 | 0x20 | 0x80
    changed = []
    for i, m in enumerate(meta):
        if i == 0 or m.get('tile_h', 0) > 0 or (m.get('sched_ctrl', 0) & fuse_any_mask):
            continue
        op = m.get('op_type')
        if op not in (0, 1, 4) or m.get('wgt_per_oc_words', 0) != 0:
            continue
        if m.get('out_h', 1) * m.get('out_w', 1) <= 1:
            continue
        if op not in (0, 1) and m.get('out_c', 0) > (PARAM_KB * 1024) // 16:
            continue
        if (op == 1 and m['out_h'] == 1 and m['out_w'] == 1
                and m['kernel_h'] == m['in_h'] and m['kernel_w'] == m['in_w']):
            continue
        eb = 2 if m.get('data_type', 0) else 1
        dh = max(1, m.get('dilation_h', 1))
        dw = max(1, m.get('dilation_w', 1))
        kh_eff = (m['kernel_h'] - 1) * dh + 1
        kw_eff = (m['kernel_w'] - 1) * dw + 1
        raw_wgt_b = (m['out_c'] * m['kernel_h'] * m['kernel_w'] * m['in_c'] * eb if op == 0
                     else (m['in_c'] * m['kernel_h'] * m['kernel_w'] * eb if op == 1 else 0))
        if raw_wgt_b > _resolve_wgt_bytes(m):
            continue
        est_untiled = estimate_tile_sched_cycles(
            op_names[op], m['in_h'], m['in_w'], m['in_c'],
            m['out_h'], m['out_w'], m['out_c'],
            m['kernel_h'], m['kernel_w'], kh_eff, kw_eff,
            m['stride_h'], m['stride_w'], eb,
            0, 0, 0, 0, raw_wgt_b, 1, 64, False, profile=profile,
        )
        try:
            tile = compute_tiling(
                op_type=op_names[op],
                in_h=m['in_h'], in_w=m['in_w'], in_c=m['in_c'],
                out_h=m['out_h'], out_w=m['out_w'], out_c=m['out_c'],
                kernel_h=m['kernel_h'], kernel_w=m['kernel_w'],
                stride_h=m['stride_h'], stride_w=m['stride_w'],
                dilation_h=dh, dilation_w=dw,
                elem_size=eb, double_buffer=True, profile=profile,
                allow_untiled=False)
        except ValueError:
            continue
        th, tw = tile['tile_h'], tile['tile_w']
        if th <= 0 or tw <= 0:
            continue
        b_code = tile.get('ifm_banks', 0)
        w_code = tile.get('wgt_banks', 0)
        new_ib, new_ob, new_wb = profile.resolve_pool_banks(b_code, w_code)
        if raw_wgt_b > new_wb:
            continue
        in_th = (th - 1) * m['stride_h'] + kh_eff
        in_tw = (tw - 1) * m['stride_w'] + kw_eff
        in_words = (in_th * in_tw * m['in_c'] * eb + 3) // 4
        out_words = (th * tw * m['out_c'] * eb + 3) // 4
        if in_words * 4 * (2 if op == 4 else 1) > new_ib // 2 or out_words * 4 > new_ob // 2:
            continue
        est_db = estimate_tile_sched_cycles(
            op_names[op], m['in_h'], m['in_w'], m['in_c'],
            m['out_h'], m['out_w'], m['out_c'],
            m['kernel_h'], m['kernel_w'], kh_eff, kw_eff,
            m['stride_h'], m['stride_w'], eb,
            th, tw, tile['tile_num_h'], tile['tile_num_w'],
            raw_wgt_b, 1, 64, True, profile=profile,
        )
        if est_db + 256 < int(est_untiled * 0.94):
            ntiles = tile['tile_num_h'] * tile['tile_num_w']
            m['tile_h'], m['tile_w'] = th, tw
            m['tile_num_h'] = tile['tile_num_h']
            m['tile_num_w'] = tile['tile_num_w']
            m['tile_in_size'] = in_words * 4
            m['dma_in_size'] = in_words * 4 * ntiles
            m['tile_out_size'] = out_words * 4
            m['row_cfg'] = (th << 16) | ((tw * m['out_c'] * eb + 3) // 4)
            m['store_mode'] = 1
            _stamp_banks(m, ifm=b_code, wgt=w_code, clear_mask=0x40, set_bits=(1 << 4))
            changed.append((i, (th, tw), f"{tile['tile_num_h']}x{tile['tile_num_w']}",
                            f"b={b_code}/w={w_code}"))
    if changed:
        print(f"  {model_name} isolated-untiled -> DB re-tiles: {changed}")


def strip_pre_applied_fusions(meta, data):
    """Undo converter-stamped cross-layer fusion flags so --no-fuse runs every
    layer independently with valid per-tile store and L0 input packing.
    """
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tools', 'internal'))
    from bin2golden import LayerConfig, pack_input_to_words

    if meta and (meta[0].get('sched_ctrl', 0) & (1 << 5)) and meta[0].get('tile_h', 0) > 0:
        m0 = meta[0]
        eb0 = 2 if m0.get('data_type', 0) else 1
        dt0 = np.int16 if eb0 == 2 else np.int8
        n_elem = m0['in_h'] * m0['in_w'] * m0['in_c']
        raw_nhwc = data[0]['input'].view(dt0)[:n_elem].reshape(
            m0['in_h'], m0['in_w'], m0['in_c'])
        lc0 = LayerConfig()
        for k in ('op_type', 'data_type', 'in_h', 'in_w', 'in_c',
                  'out_h', 'out_w', 'out_c', 'kernel_h', 'kernel_w',
                  'dilation_h', 'dilation_w', 'stride_h', 'stride_w',
                  'pad_top', 'pad_left', 'tile_h', 'tile_w',
                  'tile_num_h', 'tile_num_w', 'in_zp', 'pool_cfg'):
            if k == 'pool_cfg':
                p = m0.get('pool_cfg', 0)
                lc0.pool_mode = p & 0x3
                lc0.pool_h = (p >> 4) & 0xF
                lc0.pool_w = (p >> 8) & 0xF
                lc0.pool_stride_h = (p >> 12) & 0xF
                lc0.pool_stride_w = (p >> 16) & 0xF
            elif k in m0:
                setattr(lc0, k, m0[k])
        lc0.sched_ctrl = 0x10
        data[0]['input'] = pack_input_to_words(raw_nhwc, lc0)
        m0['n_input_words'] = len(data[0]['input'])

    for i, m in enumerate(meta):
        m['sched_ctrl'] = m.get('sched_ctrl', 0) & ~0xAE
        th, tw = m.get('tile_h', 0), m.get('tile_w', 0)
        if th > 0 and tw > 0:
            eb = 2 if m.get('data_type', 0) else 1
            op = m.get('op_type', 0)
            if op == 3:
                p = m.get('pool_cfg', 0)
                kh, kw = (p >> 4) & 0xF, (p >> 8) & 0xF
                sh, sw = max(1, (p >> 12) & 0xF), max(1, (p >> 16) & 0xF)
                dh, dw = 1, 1
            elif op in (4, 5, 7):
                kh, kw, sh, sw, dh, dw = 1, 1, 1, 1, 1, 1
            else:
                kh, kw = m.get('kernel_h', 1), m.get('kernel_w', 1)
                sh, sw = max(1, m.get('stride_h', 1)), max(1, m.get('stride_w', 1))
                dh, dw = max(1, m.get('dilation_h', 1)), max(1, m.get('dilation_w', 1))
            in_th = (th - 1) * sh + (kh - 1) * dh + 1
            in_tw = (tw - 1) * sw + (kw - 1) * dw + 1
            in_words = (in_th * in_tw * m['in_c'] * eb + 3) // 4
            out_words = (th * tw * m['out_c'] * eb + 3) // 4
            nt = max(1, m.get('tile_num_h', 1)) * max(1, m.get('tile_num_w', 1))
            m['tile_in_size'] = in_words * 4
            m['dma_in_size'] = in_words * 4 * nt
            m['tile_out_size'] = out_words * 4
            m['row_cfg'] = (th << 16) | ((tw * m['out_c'] * eb + 3) // 4)
            m['store_mode'] = m.get('store_mode', 0) | 1
            m['sched_ctrl'] |= (1 << 4)


def strip_pre_applied_fusions(meta, data):
    """Undo converter-stamped cross-layer fusion flags so --no-fuse runs every
    layer independently with valid per-tile store and L0 input packing.
    """
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tools', 'internal'))
    from bin2golden import LayerConfig, pack_input_to_words

    if meta and (meta[0].get('sched_ctrl', 0) & (1 << 5)) and meta[0].get('tile_h', 0) > 0:
        m0 = meta[0]
        eb0 = 2 if m0.get('data_type', 0) else 1
        dt0 = np.int16 if eb0 == 2 else np.int8
        n_elem = m0['in_h'] * m0['in_w'] * m0['in_c']
        raw_nhwc = data[0]['input'].view(dt0)[:n_elem].reshape(
            m0['in_h'], m0['in_w'], m0['in_c'])
        lc0 = LayerConfig()
        for k in ('op_type', 'data_type', 'in_h', 'in_w', 'in_c',
                  'out_h', 'out_w', 'out_c', 'kernel_h', 'kernel_w',
                  'dilation_h', 'dilation_w', 'stride_h', 'stride_w',
                  'pad_top', 'pad_left', 'tile_h', 'tile_w',
                  'tile_num_h', 'tile_num_w', 'in_zp', 'pool_cfg'):
            if k == 'pool_cfg':
                p = m0.get('pool_cfg', 0)
                lc0.pool_mode = p & 0x3
                lc0.pool_h = (p >> 4) & 0xF
                lc0.pool_w = (p >> 8) & 0xF
                lc0.pool_stride_h = (p >> 12) & 0xF
                lc0.pool_stride_w = (p >> 16) & 0xF
            elif k in m0:
                setattr(lc0, k, m0[k])
        lc0.sched_ctrl = 0x10
        data[0]['input'] = pack_input_to_words(raw_nhwc, lc0)
        m0['n_input_words'] = len(data[0]['input'])

    for i, m in enumerate(meta):
        m['sched_ctrl'] = m.get('sched_ctrl', 0) & ~0xAE
        th, tw = m.get('tile_h', 0), m.get('tile_w', 0)
        if th > 0 and tw > 0:
            eb = 2 if m.get('data_type', 0) else 1
            op = m.get('op_type', 0)
            if op == 3:
                p = m.get('pool_cfg', 0)
                kh, kw = (p >> 4) & 0xF, (p >> 8) & 0xF
                sh, sw = max(1, (p >> 12) & 0xF), max(1, (p >> 16) & 0xF)
                dh, dw = 1, 1
            elif op in (4, 5, 7):
                kh, kw, sh, sw, dh, dw = 1, 1, 1, 1, 1, 1
            else:
                kh, kw = m.get('kernel_h', 1), m.get('kernel_w', 1)
                sh, sw = max(1, m.get('stride_h', 1)), max(1, m.get('stride_w', 1))
                dh, dw = max(1, m.get('dilation_h', 1)), max(1, m.get('dilation_w', 1))
            in_th = (th - 1) * sh + (kh - 1) * dh + 1
            in_tw = (tw - 1) * sw + (kw - 1) * dw + 1
            in_words = (in_th * in_tw * m['in_c'] * eb + 3) // 4
            out_words = (th * tw * m['out_c'] * eb + 3) // 4
            nt = max(1, m.get('tile_num_h', 1)) * max(1, m.get('tile_num_w', 1))
            m['tile_in_size'] = in_words * 4
            m['dma_in_size'] = in_words * 4 * nt
            m['tile_out_size'] = out_words * 4
            m['row_cfg'] = (th << 16) | ((tw * m['out_c'] * eb + 3) // 4)
            m['store_mode'] = m.get('store_mode', 0) | 1
            m['sched_ctrl'] |= (1 << 4)


def apply_general_fusions(meta, data, model_name):
    """Apply general cross-layer fusions (idempotent with converter output,
    while upgrading legacy checked-in golden metadata automatically).
    """
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tools'))
    from hw_config import HWConfig
    from layer_fusion import (
        apply_super_block_fusion,
        apply_conv_pool_strip_fusion,
        apply_untiled_sram_fusion,
    )

    profile = HWConfig(
        act_bank_size=IFM_KB * 1024,
        ofm_bank_size=OFM_KB * 1024,
        weight_buf_size=WGT_KB * 1024,
        pool_bank_size=POOL_BANK_KB * 1024,
        param_sram_size=PARAM_KB * 1024,
        param_sram_max_ch=(PARAM_KB * 1024) // 16,
    )

    # 1. Legacy L0 pre-sliced fuse_input.npy path (if present in golden dir)
    enable_conv_pool_strip_fusion(meta, data)

    # 2. General tiled INT8 Conv1x1 -> DW3x3 -> Conv1x1 super-blocks
    super_marked = apply_super_block_fusion(
        meta, profile=profile, dma_align_16b=DMA_ALIGN_16B)
    if super_marked:
        print(f"  {model_name} super-blocks: {super_marked}")

    # 3. General NHWC Conv -> Pool strip fusion (protect L0 if its input .npy
    # was pre-tiled without fuse_input.npy on a legacy golden)
    saved_l0_sched = None
    if meta and 'fuse_input' not in data[0]:
        eb0 = 2 if meta[0].get('data_type', 0) else 1
        full_l0_words = (meta[0]['in_h'] * meta[0]['in_w'] * meta[0]['in_c'] * eb0 + 3) // 4
        if len(data[0]['input']) != full_l0_words:
            # Temporarily mark L0 ineligible for direct NHWC slicing
            saved_l0_sched = meta[0].get('sched_ctrl', 0)
            meta[0]['sched_ctrl'] = (saved_l0_sched & ~0x20) | 0x80
    strip_marked = apply_conv_pool_strip_fusion(
        meta, profile=profile, stamp_firmware_fields=True)
    if saved_l0_sched is not None:
        meta[0]['sched_ctrl'] = saved_l0_sched & ~0x20
    if strip_marked:
        print(f"  {model_name} NHWC conv-pool strips: {strip_marked}")

    # 4. General arbitrary-length untiled SRAM chain fusion
    sram_chains = apply_untiled_sram_fusion(meta, profile=profile)
    if sram_chains:
        print(f"  {model_name} untiled SRAM chains: {sram_chains}")


def remap_ddr(addr):
    """Remap metadata DDR address (0x30XXXXXX) to SoC main RAM.

    MODEL_DDR_BASE is set dynamically in main() so the DDR scatter region
    starts AFTER the end of the blob. Otherwise the blob's inline payload
    (which includes the golden outputs firmware compares against) and the
    DDR regions overlap: build_main_ram.py writes both into the same
    main_ram array, and at runtime the NPU's output DMA overwrites the
    golden data the firmware needs.
    """
    if addr == 0:
        return 0
    return (addr & 0x0FFFFFFF) + MODEL_DDR_BASE


def _dw_stream(m):
    """Match npu_ctrl dw_stream: global depthwise whose activation overflows IFM."""
    return (m['op_type'] == 1 and m.get('tile_h', 0) == 0
            and m['kernel_h'] == m['in_h'] and m['kernel_w'] == m['in_w']
            and m['out_h'] == 1 and m['out_w'] == 1
            and (m.get('dma_in_size', 0) >> 2) > IFM_DEPTH_WORDS)


def _words_to_bytes(wgt):
    return np.ascontiguousarray(wgt, dtype=np.uint32).tobytes()


def _bytes_to_words(blob):
    if len(blob) % 4:
        blob = blob + bytes(4 - (len(blob) % 4))
    return np.frombuffer(blob, dtype=np.uint32).copy()


def _row_group_channels(k_depth, elem_bytes, cap_bytes=None):
    """Widest power-of-two OC group whose full K vector fits cap_bytes."""
    if cap_bytes is None:
        cap_bytes = WGT_SRAM_BYTES
    for channels in (64, 32, 16, 8, 4, 2, 1):
        if channels * k_depth * elem_bytes <= cap_bytes:
            return channels
    return 0


def _try_half_wgt_pingpong(m, k_depth, es, cur_group_ch, wgt_bytes=None):
    """Return a narrower OC group that fits half the weight partition.

    Never shrink group_ch on multi-tile group-major layers (store_mode & 2 and
    num_tiles > 1), where OC groups are the outer loop: halving group_ch there
    would double the number of full-feature-map input tile reloads from DDR.
    """
    if m.get('op_type') != 0:
        return 0
    ntiles = max(1, m.get('tile_num_h', 1)) * max(1, m.get('tile_num_w', 1))
    if (m.get('tile_h', 0) > 0 and (m.get('store_mode', 0) & 2)
            and ntiles > 1 and not m.get('_gm_force_half_wgt')):
        return 0
    if wgt_bytes is None:
        wgt_bytes = _resolve_wgt_bytes(m)
    half_cap = wgt_bytes // 2
    half_ch = _row_group_channels(k_depth, es, cap_bytes=half_cap)
    if half_ch <= 0 or half_ch >= cur_group_ch or half_ch >= m['out_c']:
        return 0
    th, tw = m.get('tile_h', 0), m.get('tile_w', 0)
    min_tpx = (th * tw) if th > 0 else (m['out_h'] * m['out_w'])
    lanes_goal = (ROW_LANES // 2) if es == 2 else ROW_LANES
    if min_tpx * half_ch < lanes_goal:
        return 0
    if (m.get('store_mode', 0) & 2) and ((half_ch * es) % 4 != 0):
        return 0
    return half_ch


def assign_elastic_wgt_banks(meta):
    """Grow WGT banks when 96..128KB widens the resident group or holds the blob.

    Always verifies that the layer's activation tensors/tiles fit in the
    remaining (10 - wb) banks before shrinking the activation pool.
    """
    if not _pool_aligned():
        return []
    prof = _profile()
    changed = []
    for i, m in enumerate(meta):
        op = m.get('op_type')
        if op not in (0, 2) or _wgt_code_of(m) not in (0, 5):
            continue
        if m.get('sched_ctrl', 0) & 0xAE:
            continue
        es = 2 if m.get('data_type', 0) else 1
        kh = m.get('kernel_h', 1) or 1
        kw = m.get('kernel_w', 1) or 1
        ic = m.get('in_c', 0)
        oc = m.get('out_c', 0)
        k_elems = ic if op == 2 else kh * kw * ic
        if k_elems <= 0 or oc <= 0:
            continue
        raw = oc * k_elems * es
        base_cap = prof.resolve_wgt_bytes(0)
        base_grp = _row_group_channels(k_elems, es, base_cap)
        best = 0
        best_ib = _ifm_code_of(m)
        best_grp = base_grp
        best_fit = raw <= base_cap
        best_clear_db = False
        op_name = 'fc' if op == 2 else 'conv'
        for wb in prof.candidate_wgt_banks(raw, op_name):
            if wb == 0:
                continue
            cap = prof.resolve_wgt_bytes(wb)
            grp = _row_group_channels(k_elems, es, cap)
            fits = raw <= cap
            if not ((fits and not best_fit) or (fits == best_fit and grp > best_grp)):
                continue
            # Verify activation fit in the remaining (10 - wb) banks
            picked_ib = None
            clear_db = False
            if m.get('tile_h', 0) == 0:
                need_in = ((m['in_h'] * m['in_w'] * ic * es + 3) // 4) * 4
                need_out = ((m['out_h'] * m['out_w'] * oc * es + 3) // 4) * 4
                for ib_code, ib, ob in _act_pool_splits(wb):
                    if need_in <= ib and need_out <= ob:
                        picked_ib = ib_code
                        break
            else:
                th, tw = m['tile_h'], m['tile_w']
                dh = max(1, m.get('dilation_h', 1))
                dw = max(1, m.get('dilation_w', 1))
                in_th = (th - 1) * m['stride_h'] + (kh - 1) * dh + 1
                in_tw = (tw - 1) * m['stride_w'] + (kw - 1) * dw + 1
                need_in = max(m.get('tile_in_size', 0), ((in_th * in_tw * ic * es + 3) // 4) * 4)
                # Hardware E5 guard (npu_ctrl.v) always validates full tile_out_size
                # (all out_c channels) against the active OFM partition capacity.
                need_out = ((th * tw * oc * es + 3) // 4) * 4
                for ib_code, ib, ob in _act_pool_splits(wb):
                    if need_in <= ib and need_out <= ob:
                        picked_ib = ib_code
                        if (m.get('sched_ctrl', 0) & 1) and (need_in > ib // 2 or need_out > ob // 2):
                            clear_db = True
                        break
            if picked_ib is None:
                continue
            best, best_ib, best_grp, best_fit, best_clear_db = wb, picked_ib, grp, fits, clear_db
        if best:
            _stamp_banks(m, ifm=best_ib, wgt=best, clear_mask=(1 if best_clear_db else 0))
            if best_fit:
                m['wgt_per_oc_words'] = 0
                if m.get('store_mode', 0) & 2:
                    m['store_mode'] &= ~2
            changed.append((i, f"b={best_ib}/w={best}"))
    if changed:
        print(f"  Elastic WGT banks: {changed}")
    return changed


def _wgt_group_bytes_64(k_elems, nch, es):
    raw = nch * es
    slot = 128 if raw > 64 else (64 if raw > 32 else (32 if raw > 16 else (16 if raw > 8 else 8)))
    return ((k_elems * slot + 63) // 64) * 64


def _wgt_total_bytes_a64(oc, k_elems, es, grp):
    total = 0
    for g in range(0, oc, grp):
        gw = min(grp, oc - g)
        total += _wgt_group_bytes_64(k_elems, gw, es)
    return total


def _reconstruct_nhwc_from_pretiled(raw_in, m, es, dtype):
    """Recover exact flat [IH, IW, IC] NHWC tensor from pre-tiled L0 input slots."""
    ih, iw, ic = m['in_h'], m['in_w'], m['in_c']
    th, tw = m.get('tile_h', 0), m.get('tile_w', 0)
    nh, nw = m.get('tile_num_h', 0), m.get('tile_num_w', 0)
    kh = m.get('kernel_h', 1) or 1
    kw = m.get('kernel_w', 1) or 1
    dh = m.get('dilation_h', 1) or 1
    dw = m.get('dilation_w', 1) or 1
    sh = m.get('stride_h', 1) or 1
    sw = m.get('stride_w', 1) or 1
    pt = m.get('pad_top', 0)
    pl = m.get('pad_left', 0)
    kh_e = (kh - 1) * dh + 1
    kw_e = (kw - 1) * dw + 1
    tih = (th - 1) * sh + kh_e
    tiw = (tw - 1) * sw + kw_e
    slot_raw = tih * tiw * ic * es
    slot = ((slot_raw + 3) // 4) * 4
    if th <= 0 or nh <= 0 or nw <= 0 or len(raw_in) != nh * nw * slot:
        return None
    img = np.zeros((ih, iw, ic), dtype=dtype)
    for ty in range(nh):
        y0 = ty * th * sh - pt
        dy0 = max(0, -y0)
        dy1 = min(tih, ih - y0)
        if dy0 >= dy1:
            continue
        for tx in range(nw):
            x0 = tx * tw * sw - pl
            dx0 = max(0, -x0)
            dx1 = min(tiw, iw - x0)
            if dx0 >= dx1:
                continue
            base = (ty * nw + tx) * slot
            sl = np.frombuffer(raw_in[base:base + slot_raw], dtype=dtype).reshape(tih, tiw, ic)
            img[y0 + dy0:y0 + dy1, x0 + dx0:x0 + dx1, :] = sl[dy0:dy1, dx0:dx1, :]
    return img


def align_channels_4b(meta, data):
    """S2 (CH_ALIGN_4B=1): pad Layer 0 input channels (e.g. RGB 3 -> 4) with zeros.

    Zero-padding both input tensor channel 3 and Conv/FC weight channel 3 keeps
    all layer outputs 100% bit-exact (including non-zero in_zp).
    Handles both flat NHWC and pre-tiled L0 golden inputs cleanly.
    """
    if not CH_ALIGN_4B or not meta:
        return
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tools'))
    from model_packer import (
        conv_weights_from_blob, conv_weights_to_blob,
        WGT_LAYOUT_OC_MAJOR, WGT_LAYOUT_K_MAJOR,
    )
    m = meta[0]
    d = data[0]
    es = 2 if m.get('data_type', 0) == 1 else 1
    dtype = np.int16 if es == 2 else np.int8
    ic = m['in_c']
    if (ic * es) % 4 == 0:
        return
    new_ic = (((ic * es) + 3) // 4) * 4 // es
    ih, iw = m['in_h'], m['in_w']
    # Reconstruct flat NHWC [IH, IW, IC] whether golden input is flat or pre-tiled
    raw_in = _words_to_bytes(d['input'])
    in_expect = ih * iw * ic * es
    if len(raw_in) == ((in_expect + 3) // 4) * 4:
        arr = np.frombuffer(raw_in[:in_expect], dtype=dtype).reshape(ih, iw, ic)
        was_pretiled = False
    else:
        arr = _reconstruct_nhwc_from_pretiled(raw_in, m, es, dtype)
        if arr is None:
            raise RuntimeError(
                f"S2 L0: cannot reconstruct {ih}x{iw}x{ic} NHWC from {len(raw_in)}B input")
        was_pretiled = True
    pad_arr = np.zeros((ih, iw, new_ic), dtype=dtype)
    pad_arr[:, :, :ic] = arr
    d['input'] = _bytes_to_words(pad_arr.tobytes())
    m['_s2_nhwc_in'] = pad_arr
    m['_s2_was_pretiled'] = was_pretiled
    # Drop legacy 3-channel pre-sliced fuse_input; apply_conv_pool_strip_fusion
    # will directly slice the 4-channel NHWC d['input'] instead.
    d.pop('fuse_input', None)
    m['sched_ctrl'] = m.get('sched_ctrl', 0) & ~0x20
    # Pad Conv/FC weights [OC, KH, KW, IC] -> [OC, KH, KW, new_ic]
    op = m['op_type']
    if op in (0, 2) and len(d['wgt']) > 0:
        kh = m.get('kernel_h', 1) or 1
        kw = m.get('kernel_w', 1) or 1
        oc = m['out_c']
        k_old = ic if op == 2 else kh * kw * ic
        w_expect = oc * k_old * es
        raw_w = _words_to_bytes(d['wgt'])
        if m.get('wgt_layout', 0) == WGT_LAYOUT_K_MAJOR:
            wpo = int(m.get('_orig_wpo', m.get('wgt_per_oc_words', 0)))
            if wpo & 0x80000000:
                old_grp = ROW_LANES
            elif wpo:
                old_grp = ((wpo & 0x3FFFFFFF) * 4) // (k_old * es)
            else:
                old_grp = _row_group_channels(k_old, es, m.get('_orig_wgt_cap', WGT_SRAM_BYTES))
            w = conv_weights_from_blob(raw_w[:w_expect], WGT_LAYOUT_K_MAJOR,
                                       oc, kh, kw, ic, dtype, lanes=old_grp)
        else:
            w = conv_weights_from_blob(raw_w[:w_expect], WGT_LAYOUT_OC_MAJOR,
                                       oc, kh, kw, ic, dtype)
        w_pad = np.zeros((oc, kh, kw, new_ic), dtype=dtype)
        w_pad[:, :, :, :ic] = w
        d['wgt'] = _bytes_to_words(conv_weights_to_blob(w_pad, WGT_LAYOUT_OC_MAJOR))
        m['wgt_layout'] = WGT_LAYOUT_OC_MAJOR
        m['wgt_per_oc_words'] = 0
        m['_orig_wpo'] = 0
        m['dma_wgt_size'] = len(d['wgt']) * 4
        m.pop('_wgt_lanes', None)
        m.pop('_wgt_aligned_cap', None)
        m.pop('_wgt_aligned_64b', None)
    m['in_c'] = new_ic
    m['dma_in_size'] = ih * iw * new_ic * es
    if m.get('tile_h', 0) > 0:
        sh = m.get('stride_h', 1) or 1
        sw = m.get('stride_w', 1) or 1
        kh = m.get('kernel_h', 1) or 1
        kw = m.get('kernel_w', 1) or 1
        dh = m.get('dilation_h', 1) or 1
        dw = m.get('dilation_w', 1) or 1
        kh_e = (kh - 1) * dh + 1
        kw_e = (kw - 1) * dw + 1
        in_th = (m['tile_h'] - 1) * sh + kh_e
        in_tw = (m['tile_w'] - 1) * sw + kw_e
        slot_align = 16 if DMA_ALIGN_16B else 4
        m['tile_in_h'] = in_th
        m['tile_in_w'] = in_tw
        m['tile_in_size'] = ((in_th * in_tw * new_ic * es + slot_align - 1) // slot_align) * slot_align
    else:
        cur_ib, cur_ob = _resolve_split_bytes(m)
        if m['dma_in_size'] > cur_ib:
            profile = _profile()
            out_b = m['out_h'] * m['out_w'] * m['out_c'] * es
            wgt_b = len(d.get('wgt', [])) * 4
            fit_split = None
            for wb in profile.candidate_wgt_banks(wgt_b, 'conv' if op == 0 else 'dw'):
                wbc = profile.resolve_wgt_bytes(wb)
                if wgt_b > wbc:
                    continue
                for b_code, ib, ob in profile.act_pool_splits(wb):
                    if m['dma_in_size'] <= ib and out_b <= ob:
                        fit_split = (b_code, wb)
                        break
                if fit_split is not None:
                    break
            if fit_split is not None:
                _stamp_banks(m, ifm=fit_split[0], wgt=fit_split[1])
            else:
                from tiling import compute_tiling
                op_name = {0: 'conv', 1: 'dw', 3: 'pool', 4: 'add', 5: 'resize'}.get(op, 'conv')
                dh = max(1, m.get('dilation_h', 1))
                dw = max(1, m.get('dilation_w', 1))
                tile = None
                keep_db = True
                for try_db in (True, False):
                    try:
                        cand = compute_tiling(
                            op_type=op_name,
                            in_h=ih, in_w=iw, in_c=new_ic,
                            out_h=m['out_h'], out_w=m['out_w'], out_c=m['out_c'],
                            kernel_h=m.get('kernel_h', 1) or 1,
                            kernel_w=m.get('kernel_w', 1) or 1,
                            stride_h=m.get('stride_h', 1) or 1,
                            stride_w=m.get('stride_w', 1) or 1,
                            dilation_h=dh, dilation_w=dw,
                            elem_size=es, double_buffer=try_db, profile=profile)
                        if cand['tile_h'] > 0 and cand['tile_w'] > 0:
                            tile = cand
                            keep_db = try_db
                            break
                    except ValueError:
                        continue
                if tile is not None:
                    th, tw = tile['tile_h'], tile['tile_w']
                    sh = m.get('stride_h', 1) or 1
                    sw = m.get('stride_w', 1) or 1
                    kh_e = ((m.get('kernel_h', 1) or 1) - 1) * dh + 1
                    kw_e = ((m.get('kernel_w', 1) or 1) - 1) * dw + 1
                    in_th = (th - 1) * sh + kh_e
                    in_tw = (tw - 1) * sw + kw_e
                    slot_align = 16 if DMA_ALIGN_16B else 4
                    m['tile_h'], m['tile_w'] = th, tw
                    m['tile_num_h'], m['tile_num_w'] = tile['tile_num_h'], tile['tile_num_w']
                    m['tile_in_h'], m['tile_in_w'] = in_th, in_tw
                    m['tile_in_size'] = ((in_th * in_tw * new_ic * es + slot_align - 1) // slot_align) * slot_align
                    m['tile_out_size'] = ((th * tw * m['out_c'] * es + 3) // 4) * 4
                    m['row_cfg'] = (th << 16) | ((tw * m['out_c'] * es + 3) // 4)
                    m['store_mode'] = 1 if keep_db else 0
                    _stamp_banks(m, ifm=tile.get('ifm_banks', 0), wgt=tile.get('wgt_banks', 0),
                                 clear_mask=0x40, set_bits=(1 << 4) if keep_db else 0)
    print(f"  S2 L0 input channel pad: in_c {ic} -> {new_ic} (pretiled={was_pretiled})")


def repack_layer0_pretiled_input(meta, data):
    """If L0 is standalone-tiled (not strip-fused), re-slice padded NHWC into 1D tile slots."""
    if not meta or '_s2_nhwc_in' not in meta[0]:
        return
    m = meta[0]
    d = data[0]
    # Strip-fused L0 consumes flat NHWC directly in firmware.
    if (m.get('sched_ctrl', 0) & 0x20) != 0:
        return
    th = m.get('tile_h', 0)
    if th <= 0:
        return
    img = m['_s2_nhwc_in']
    ih, iw, ic = img.shape
    es = img.dtype.itemsize
    tw = m.get('tile_w', m['out_w'])
    nh = m.get('tile_num_h', (m['out_h'] + th - 1) // th)
    nw = m.get('tile_num_w', (m['out_w'] + tw - 1) // tw)
    kh = m.get('kernel_h', 1) or 1
    kw = m.get('kernel_w', 1) or 1
    dh = m.get('dilation_h', 1) or 1
    dw = m.get('dilation_w', 1) or 1
    sh = m.get('stride_h', 1) or 1
    sw = m.get('stride_w', 1) or 1
    pt = m.get('pad_top', 0)
    pl = m.get('pad_left', 0)
    zp = m.get('in_zp', 0)
    kh_e = (kh - 1) * dh + 1
    kw_e = (kw - 1) * dw + 1
    tih = (th - 1) * sh + kh_e
    tiw = (tw - 1) * sw + kw_e
    slot_align = 16 if DMA_ALIGN_16B else 4
    slot_raw = tih * tiw * ic * es
    slot_bytes = ((slot_raw + slot_align - 1) // slot_align) * slot_align
    out_buf = bytearray(nh * nw * slot_bytes)
    for ty in range(nh):
        y0 = ty * th * sh - pt
        dy0 = max(0, -y0)
        dy1 = min(tih, ih - y0)
        for tx in range(nw):
            x0 = tx * tw * sw - pl
            dx0 = max(0, -x0)
            dx1 = min(tiw, iw - x0)
            sl = np.full((tih, tiw, ic), zp, dtype=img.dtype)
            if dy0 < dy1 and dx0 < dx1:
                sl[dy0:dy1, dx0:dx1, :] = img[y0 + dy0:y0 + dy1, x0 + dx0:x0 + dx1, :]
            base = (ty * nw + tx) * slot_bytes
            out_buf[base:base + slot_raw] = sl.tobytes()
    d['input'] = _bytes_to_words(bytes(out_buf))
    m['tile_in_h'] = tih
    m['tile_in_w'] = tiw
    m['tile_in_size'] = slot_bytes
    print(f"  S2 L0 re-tiled input: {nh}x{nw} slots of {tih}x{tiw}x{ic} ({slot_bytes}B/slot)")


def enforce_sram_fit(meta, model_name):
    """Ensure every layer (tiled or untiled) fits active IFM/OFM capacity."""
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tools'))
    from tiling import compute_tiling
    profile = _profile()
    op_names = {0: 'conv', 1: 'dw', 3: 'pool', 4: 'add'}
    fixed = []
    for i, m in enumerate(meta):
        th = m.get('tile_h', 0)
        if (m.get('sched_ctrl', 0) & 0xA0) != 0:
            continue
        if (m.get('dma_ctrl', 0) & 0xE) != 0:
            continue
        op = m.get('op_type')
        if op not in op_names:
            continue
        eb = 2 if m.get('data_type', 0) == 1 else 1
        if th <= 0:
            # Skip global DW/Pool streaming (streams channel slices directly from DDR)
            if op == 1 and m.get('kernel_h', 0) == m['in_h'] and m.get('kernel_w', 0) == m['in_w']:
                continue
            if op == 3 and ((m.get('pool_cfg', 0) >> 20) & 1):
                continue
            in_b = ((m['in_h'] * m['in_w'] * m['in_c'] * eb + 3) // 4) * 4 * (2 if op == 4 else 1)
            out_b = ((m['out_h'] * m['out_w'] * m['out_c'] * eb + 3) // 4) * 4
            cur_ib, cur_ob = _resolve_split_bytes(m)
            if in_b <= cur_ib and out_b <= cur_ob:
                continue
            wgt_b = (m['out_c'] * (m.get('kernel_h', 1) or 1) * (m.get('kernel_w', 1) or 1) * m['in_c'] * eb if op == 0
                     else (m['in_c'] * (m.get('kernel_h', 1) or 1) * (m.get('kernel_w', 1) or 1) * eb if op == 1 else 0))
            cur_wb = _wgt_code_of(m)
            wb_cands = [cur_wb] if (m.get('wgt_per_oc_words', 0) != 0 and cur_wb > 0) else profile.candidate_wgt_banks(wgt_b, op_names[op])
            found_u = None
            for wb in wb_cands:
                wbc = profile.resolve_wgt_bytes(wb)
                if m.get('wgt_per_oc_words', 0) == 0 and wgt_b > wbc:
                    continue
                for b_code, ib, ob in profile.act_pool_splits(wb):
                    if in_b <= ib and out_b <= ob:
                        found_u = (b_code, wb)
                        break
                if found_u is not None:
                    break
            if found_u is not None:
                _stamp_banks(m, ifm=found_u[0], wgt=found_u[1])
                fixed.append((i, f"untiled split b={found_u[0]}/w={found_u[1]}"))
                continue
            # Fall through to tiling if untiled cannot fit any bank split
            if op == 3:
                pcfg = m.get('pool_cfg', 0)
                kh_e = (pcfg >> 4) & 0xF or 1
                kw_e = (pcfg >> 8) & 0xF or 1
                sh = (pcfg >> 12) & 0xF or 1
                sw = (pcfg >> 16) & 0xF or 1
                dh = dw = 1
            else:
                dh = max(1, m.get('dilation_h', 1))
                dw = max(1, m.get('dilation_w', 1))
                kh_e = ((m.get('kernel_h', 1) or 1) - 1) * dh + 1
                kw_e = ((m.get('kernel_w', 1) or 1) - 1) * dw + 1
                sh = m.get('stride_h', 1) or 1
                sw = m.get('stride_w', 1) or 1
            tw = m['out_w']
        else:
            tw = m.get('tile_w', m['out_w'])
            if op == 3:
                pcfg = m.get('pool_cfg', 0)
                kh_e = (pcfg >> 4) & 0xF or 1
                kw_e = (pcfg >> 8) & 0xF or 1
                sh = (pcfg >> 12) & 0xF or 1
                sw = (pcfg >> 16) & 0xF or 1
                dh = dw = 1
            else:
                dh = max(1, m.get('dilation_h', 1))
                dw = max(1, m.get('dilation_w', 1))
                kh_e = ((m.get('kernel_h', 1) or 1) - 1) * dh + 1
                kw_e = ((m.get('kernel_w', 1) or 1) - 1) * dw + 1
                sh = m.get('stride_h', 1) or 1
                sw = m.get('stride_w', 1) or 1
            in_th = th if op == 4 else ((th - 1) * sh + kh_e)
            in_tw = tw if op == 4 else ((tw - 1) * sw + kw_e)
            in_b = ((in_th * in_tw * m['in_c'] * eb + 3) // 4) * 4 * (2 if op == 4 else 1)
            out_b = ((th * tw * m['out_c'] * eb + 3) // 4) * 4
            cur_ib, cur_ob = _resolve_split_bytes(m)
            db_on = bool((m.get('sched_ctrl', 0) & 0x10) or (m.get('store_mode', 0) & 1)) and ((m.get('sched_ctrl', 0) & 0x40) == 0)
            ib_lim = (cur_ib // 2) if db_on else cur_ib
            ob_lim = (cur_ob // 2) if db_on else cur_ob
            if in_b <= ib_lim and out_b <= ob_lim:
                continue
            # 1. Try keeping current tile with a better elastic (ifm_banks, wgt_banks) split
            wgt_b = (m['out_c'] * (m.get('kernel_h', 1) or 1) * (m.get('kernel_w', 1) or 1) * m['in_c'] * eb if op == 0
                     else (m['in_c'] * (m.get('kernel_h', 1) or 1) * (m.get('kernel_w', 1) or 1) * eb if op == 1 else 0))
            cur_wb = _wgt_code_of(m)
            wb_cands = [cur_wb] if (m.get('wgt_per_oc_words', 0) != 0 and cur_wb > 0) else profile.candidate_wgt_banks(wgt_b, op_names[op])
            found_split = None
            for try_db in ([True, False] if db_on else [False]):
                for wb in wb_cands:
                    wbc = profile.resolve_wgt_bytes(wb)
                    if m.get('wgt_per_oc_words', 0) == 0 and wgt_b > wbc:
                        continue
                    for b_code, ib, ob in profile.act_pool_splits(wb):
                        if in_b <= (ib // 2 if try_db else ib) and out_b <= (ob // 2 if try_db else ob):
                            found_split = (b_code, wb, try_db)
                            break
                    if found_split is not None:
                        break
                if found_split is not None:
                    break
            if found_split is not None:
                b_code, wb, keep_db = found_split
                _stamp_banks(m, ifm=b_code, wgt=wb,
                             clear_mask=0x40 if keep_db else 0x10,
                             set_bits=(1 << 4) if keep_db else 0x40)
                m['tile_in_size'] = in_b // (2 if op == 4 else 1)
                m['tile_out_size'] = out_b
                fixed.append((i, f"split b={b_code}/w={wb}/db={int(keep_db)}"))
                continue
        # 2. Re-tile with compute_tiling (DB first, then single-buffer fallback)
        if i == 0 and '_s2_nhwc_in' not in m:
            continue
        for try_db in (True, False):
            try:
                tile = compute_tiling(
                    op_type=op_names[op],
                    in_h=m['in_h'], in_w=m['in_w'], in_c=m['in_c'],
                    out_h=m['out_h'], out_w=m['out_w'], out_c=m['out_c'],
                    kernel_h=kh_e if op == 3 else (m.get('kernel_h', 1) or 1),
                    kernel_w=kw_e if op == 3 else (m.get('kernel_w', 1) or 1),
                    stride_h=sh, stride_w=sw,
                    dilation_h=dh, dilation_w=dw,
                    elem_size=eb, double_buffer=try_db, profile=profile)
            except ValueError:
                continue
            nth, ntw = tile['tile_h'], tile['tile_w']
            if nth <= 0 or ntw <= 0:
                continue
            b_code = tile.get('ifm_banks', 0)
            wb = tile.get('wgt_banks', 0)
            new_ib, new_ob, new_wb = profile.resolve_pool_banks(b_code, wb)
            if m.get('wgt_per_oc_words', 0) == 0 and wgt_b > new_wb:
                continue
            nin_th = nth if op == 4 else ((nth - 1) * sh + kh_e)
            nin_tw = ntw if op == 4 else ((ntw - 1) * sw + kw_e)
            nin_b = ((nin_th * nin_tw * m['in_c'] * eb + 3) // 4) * 4
            nout_b = ((nth * ntw * m['out_c'] * eb + 3) // 4) * 4
            if nin_b * (2 if op == 4 else 1) > (new_ib // 2 if try_db else new_ib):
                continue
            if nout_b > (new_ob // 2 if try_db else new_ob):
                continue
            m['tile_h'], m['tile_w'] = nth, ntw
            m['tile_num_h'], m['tile_num_w'] = tile['tile_num_h'], tile['tile_num_w']
            m['tile_in_h'], m['tile_in_w'] = nin_th, nin_tw
            m['tile_in_size'] = nin_b
            m['tile_out_size'] = nout_b
            m['row_cfg'] = (nth << 16) | ((ntw * m['out_c'] * eb + 3) // 4)
            m['store_mode'] = (m.get('store_mode', 0) & ~1) | (1 if try_db else 0)
            _stamp_banks(m, ifm=b_code, wgt=wb,
                         clear_mask=0x40 if try_db else 0x10,
                         set_bits=(1 << 4) if try_db else 0x40)
            fixed.append((i, f"{th}x{tw}->{nth}x{ntw} b={b_code}/w={wb}/db={int(try_db)}"))
            break
    if fixed:
        print(f"  {model_name} SRAM-fit repairs: {fixed}")


def align_tiles_dma_16b(meta):
    """S4 (DMA_ALIGN_16B=1): ensure every tiled layer's DMA row/tile transfers are 16B aligned."""
    if not DMA_ALIGN_16B:
        return
    for i, m in enumerate(meta):
        th = m.get('tile_h', 0)
        if th <= 0:
            continue
        if (m.get('dma_ctrl', 0) & 0xE) != 0:
            continue
        if (m.get('sched_ctrl', 0) & 0xA0) != 0:
            continue
        op = m['op_type']
        eb = 2 if m.get('data_type', 0) == 1 else 1
        ih, iw, ic = m['in_h'], m['in_w'], m['in_c']
        oh, ow, oc = m['out_h'], m['out_w'], m['out_c']
        tw = m.get('tile_w', ow)
        kh = m.get('kernel_h', 1) or 1
        kw = m.get('kernel_w', 1) or 1
        dh = m.get('dilation_h', 1) or 1
        dw = m.get('dilation_w', 1) or 1
        kh_e = (kh - 1) * dh + 1
        kw_e = (kw - 1) * dw + 1
        sh = m.get('stride_h', 1) or 1
        sw = m.get('stride_w', 1) or 1
        pl = m.get('pad_left', 0)
        pt = m.get('pad_top', 0)
        in_row_b = iw * ic * eb
        out_row_b = ow * oc * eb

        def _tile_ok(cand_th, cand_tw):
            ntw = (ow + cand_tw - 1) // cand_tw
            nth = (oh + cand_th - 1) // cand_th
            if (nth - 1) * cand_th >= oh or (ntw - 1) * cand_tw >= ow:
                return False
            last_tw = ow - (ntw - 1) * cand_tw
            if ntw > 1:
                if (out_row_b & 15) or ((cand_tw * oc * eb) & 15) or ((last_tw * oc * eb) & 15):
                    return False
                if op == 4:
                    if (in_row_b & 15) or ((cand_tw * ic * eb) & 15) or ((last_tw * ic * eb) & 15):
                        return False
                else:
                    in_tw = min(iw, (cand_tw - 1) * sw + kw_e)
                    in_tw_last = min(iw, (last_tw - 1) * sw + kw_e)
                    step_x = cand_tw * sw
                    if ((in_row_b & 15) or ((in_tw * ic * eb) & 15)
                            or ((in_tw_last * ic * eb) & 15)
                            or ((step_x * ic * eb) & 15)
                            or ((pl * ic * eb) & 15)):
                        return False
                return True
            # Strip tiling (ntw == 1): 1D contiguous per tile
            if ((cand_th * out_row_b) & 15):
                return False
            if op == 4:
                if ((cand_th * in_row_b) & 15):
                    return False
            else:
                if (((cand_th * sh) * in_row_b) & 15) or ((pt * in_row_b) & 15):
                    return False
            return True

        is_l0_pretiled = (i == 0 and '_s2_nhwc_in' in m and (m.get('sched_ctrl', 0) & 0x20) == 0)
        if not is_l0_pretiled and _tile_ok(th, tw):
            continue
        if is_l0_pretiled:
            tih0 = (th - 1) * sh + kh_e
            tiw0 = (tw - 1) * sw + kw_e
            slot0 = ((tih0 * tiw0 * ic * eb + 15) // 16) * 16
            ifm_cap0, ofm_cap0 = _resolve_split_bytes(m)
            db0 = bool((m.get('store_mode', 0) & 1) or (m.get('sched_ctrl', 0) & 0x10))
            in_lim0 = (ifm_cap0 // 2) if db0 else ifm_cap0
            out_lim0 = (ofm_cap0 // 2) if db0 else ofm_cap0
            ntw0 = (ow + tw - 1) // tw
            last_tw0 = ow - (ntw0 - 1) * tw
            out_ok0 = ((not (out_row_b & 15) and not ((tw * oc * eb) & 15) and not ((last_tw0 * oc * eb) & 15))
                       if ntw0 > 1 else (not ((th * out_row_b) & 15)))
            if out_ok0 and slot0 <= in_lim0 and (th * tw * oc * eb) <= out_lim0:
                continue

        ifm_cap, ofm_cap = _resolve_split_bytes(m)
        db_en = bool((m.get('store_mode', 0) & 1) or (m.get('sched_ctrl', 0) & 0x10))
        is_add = (op == 4)
        best = None
        for try_db in ([True, False] if db_en else [False]):
            in_lim = (ifm_cap // 2) if try_db else ifm_cap
            out_lim = (ofm_cap // 2) if try_db else ofm_cap
            if is_add:
                in_lim //= 2
            # Prefer strip tiling (cand_tw = ow) first, then aligned cand_tw
            tw_cands = [ow] + [c for c in range(ow - 1, 0, -1)]
            for cand_tw in tw_cands:
                ntw = (ow + cand_tw - 1) // cand_tw
                if (ntw - 1) * cand_tw >= ow:
                    continue
                in_tw = (cand_tw if is_add
                         else (((cand_tw - 1) * sw + kw_e) if is_l0_pretiled
                               else min(iw, (cand_tw - 1) * sw + kw_e)))
                # Find largest cand_th fitting SRAM and 16B alignment
                for cand_th in range(oh, 0, -1):
                    if is_l0_pretiled:
                        nth = (oh + cand_th - 1) // cand_th
                        if (nth - 1) * cand_th >= oh:
                            continue
                        last_tw = ow - (ntw - 1) * cand_tw
                        if ntw > 1:
                            if (out_row_b & 15) or ((cand_tw * oc * eb) & 15) or ((last_tw * oc * eb) & 15):
                                continue
                        else:
                            if ((cand_th * out_row_b) & 15):
                                continue
                    elif not _tile_ok(cand_th, cand_tw):
                        continue
                    in_th = (cand_th if is_add
                             else (((cand_th - 1) * sh + kh_e) if is_l0_pretiled
                                   else min(ih, (cand_th - 1) * sh + kh_e)))
                    in_align = 16 if is_l0_pretiled else 4
                    in_b = ((in_th * in_tw * ic * eb + in_align - 1) // in_align) * in_align
                    out_b = ((cand_th * cand_tw * oc * eb + 3) // 4) * 4
                    if in_b <= in_lim and out_b <= out_lim:
                        nth = (oh + cand_th - 1) // cand_th
                        cost = (0 if try_db else 1, 0 if ntw == 1 else 1, nth * ntw, -cand_th * cand_tw)
                        if best is None or cost < best[0]:
                            best = (cost, cand_th, cand_tw, nth, ntw, in_th, in_tw, in_b, out_b, try_db)
                        break
                if best is not None and best[0][0] == 0 and best[0][1] == 0:
                    break
            if best is not None and best[0][0] == 0:
                break
        if best is None:
            raise RuntimeError(f"S4 L{i}: cannot find 16B-aligned tile for {ih}x{iw}x{ic}->{oh}x{ow}x{oc}")
        _, nth_h, ntw_w, num_h, num_w, in_th, in_tw, in_b, out_b, keep_db = best
        m['tile_h'] = nth_h
        m['tile_w'] = ntw_w
        m['tile_num_h'] = num_h
        m['tile_num_w'] = num_w
        m['tile_in_h'] = in_th
        m['tile_in_w'] = in_tw
        m['tile_in_size'] = in_b
        m['tile_out_size'] = out_b
        m['row_cfg'] = (nth_h << 16) | ((ntw_w * oc * eb + 3) // 4)
        if not keep_db:
            m['store_mode'] = m.get('store_mode', 0) & ~1
            m['sched_ctrl'] = m.get('sched_ctrl', 0) & ~0x10
        print(f"  S4 L{i} tile {th}x{tw} -> {nth_h}x{ntw_w} ({num_h}x{num_w}, db={int(keep_db)})")


def _kmajor_plan(m, cap, k_elems, es, old_grp, wpo):
    """Return (target_lanes, wpo, kslice, half_ch) for the active weight cap."""
    oc = m['out_c']
    new_grp = _row_group_channels(k_elems, es, cap)
    expect = (_wgt_total_bytes_a64(oc, k_elems, es, new_grp)
              if (WGT_ALIGN_64B and new_grp > 0) else (oc * k_elems * es))
    one_px = ((m.get('tile_h', 0) * m.get('tile_w', 0) <= 1)
              if m.get('tile_h', 0) > 0
              else (m.get('out_h', 1) * m.get('out_w', 1) <= 1))
    kslice = (expect > cap and one_px and 0 < new_grp <= ROW_LANES
              and (ROW_LANES * k_elems * es > cap // 2))
    half_ch = 0 if (expect <= cap or kslice) else _try_half_wgt_pingpong(
        m, k_elems, es, new_grp, cap)
    target = ROW_LANES if kslice else (half_ch if half_ch else new_grp)
    if target <= 0:
        return 0, 0, False, 0
    group_bytes = (_wgt_group_bytes_64(k_elems, target, es)
                   if WGT_ALIGN_64B else (target * k_elems * es))
    total_target = (_wgt_total_bytes_a64(oc, k_elems, es, target)
                    if WGT_ALIGN_64B else (oc * k_elems * es))
    if total_target <= cap and not kslice and half_ch == 0:
        new_wpo = 0
    else:
        new_wpo = group_bytes // 4
        if kslice:
            new_wpo |= 0x80000000
        elif half_ch:
            new_wpo |= 0x40000000
    return target, new_wpo, kslice, half_ch


def _realign_one_kmajor(i, m, d, conv_from, conv_to, layout_k):
    """Repack one K-major conv/FC blob to the layer's current weight cap."""
    op = m['op_type']
    if op not in (0, 2):
        return
    es = 2 if m.get('data_type', 0) == 1 else 1
    dtype = np.int16 if es == 2 else np.int8
    cap = _resolve_wgt_bytes(m)
    already_a64 = bool(m.get('_wgt_aligned_64b', False))
    if (m.get('_wgt_aligned_cap') == cap and m.get('_wgt_lanes')
            and (already_a64 == WGT_ALIGN_64B)):
        return
    wpo = int(m.get('wgt_per_oc_words', 0))
    kh = m.get('kernel_h', 1) or 1
    kw = m.get('kernel_w', 1) or 1
    ic = m['in_c']
    oc = m['out_c']
    k_elems = ic if op == 2 else kh * kw * ic
    kd_bytes = k_elems * es
    expect = oc * kd_bytes
    if kd_bytes <= 0:
        return
    blob_wpo = wpo if m.get('_wgt_lanes') else int(m.get('_orig_wpo', wpo))
    if m.get('_wgt_lanes'):
        old_grp = int(m['_wgt_lanes'])
    elif blob_wpo & 0x80000000:
        old_grp = ROW_LANES
    elif blob_wpo:
        group_bytes = (blob_wpo & 0x3FFFFFFF) * 4
        if group_bytes % kd_bytes != 0:
            return
        old_grp = group_bytes // kd_bytes
    else:
        orig_cap = max(m.get('_orig_wgt_cap', WGT_SRAM_BYTES), expect)
        old_grp = _row_group_channels(k_elems, es, orig_cap)
    if old_grp <= 0:
        raise RuntimeError(
            f"L{i} K-major group cannot be recovered for a {kd_bytes}B channel")
    target, new_wpo, _kslice, _half = _kmajor_plan(m, cap, k_elems, es, old_grp, wpo)
    if target <= 0:
        raise RuntimeError(
            f"L{i} one output channel ({kd_bytes}B) does not fit the {cap}B weight partition")
    if target == old_grp and wpo == new_wpo and (already_a64 == WGT_ALIGN_64B):
        if new_wpo and not WGT_ALIGN_64B:
            groups = (oc + old_grp - 1) // old_grp
            need_words = (groups * old_grp * kd_bytes + 3) // 4
            if len(d['wgt']) < need_words:
                d['wgt'] = np.pad(d['wgt'], (0, need_words - len(d['wgt'])), mode='constant')
        elif (not WGT_ALIGN_64B) and len(d['wgt']) * 4 > expect:
            raw = _words_to_bytes(d['wgt'])
            d['wgt'] = _bytes_to_words(raw[:expect])
        m['wgt_per_oc_words'] = new_wpo
        m['dma_wgt_size'] = len(d['wgt']) * 4
        if new_wpo == 0 and (m.get('store_mode', 0) & 2):
            m['store_mode'] &= ~2
        m['_wgt_lanes'] = target
        m['_wgt_aligned_cap'] = cap
        m['_wgt_aligned_64b'] = WGT_ALIGN_64B
        return
    raw = _words_to_bytes(d['wgt'])
    src_expect = (_wgt_total_bytes_a64(oc, k_elems, es, old_grp)
                  if already_a64 else expect)
    if len(raw) < src_expect:
        raise RuntimeError(f"L{i} K-major blob {len(raw)}B < {src_expect}B")
    weights = conv_from(
        raw[:src_expect], layout_k, oc, kh, kw, ic, dtype,
        lanes=old_grp, align_64b=already_a64)
    blob = conv_to(weights, layout_k, lanes=target, align_64b=WGT_ALIGN_64B)
    if WGT_ALIGN_64B:
        packed = blob
    else:
        if len(blob) != expect:
            raise RuntimeError(f"L{i} K-major repack {len(blob)} != {expect}")
        if new_wpo == 0:
            packed = blob
        else:
            groups = (oc + target - 1) // target
            packed = blob + bytes(groups * target * kd_bytes - len(blob))
    d['wgt'] = _bytes_to_words(packed)
    m['wgt_per_oc_words'] = new_wpo
    m['dma_wgt_size'] = len(d['wgt']) * 4
    if new_wpo == 0 and (m.get('store_mode', 0) & 2):
        m['store_mode'] &= ~2
    m['_wgt_lanes'] = target
    m['_wgt_aligned_cap'] = cap
    m['_wgt_aligned_64b'] = WGT_ALIGN_64B
    print(f"  L{i} WGT realign grp {old_grp}->{target} cap={cap} wpo={new_wpo}"
          f"{' S1-64B' if WGT_ALIGN_64B else ''}")


def realign_kmajor_weights(meta, data):
    """Make every K-major conv/FC blob match its final wgt_banks."""
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tools'))
    from model_packer import (
        conv_weights_from_blob, conv_weights_to_blob,
        dw_weights_from_blob, dw_weights_to_blob, WGT_LAYOUT_K_MAJOR,
    )
    for i, (m, d) in enumerate(zip(meta, data)):
        if m.get('wgt_layout', 0) != WGT_LAYOUT_K_MAJOR or len(d.get('wgt', [])) == 0:
            continue
        if m['op_type'] == 1:
            if WGT_ALIGN_64B and not m.get('_wgt_aligned_64b', False):
                es = 2 if m.get('data_type', 0) == 1 else 1
                dtype = np.int16 if es == 2 else np.int8
                kh, kw, oc = m['kernel_h'], m['kernel_w'], m['out_c']
                raw = _words_to_bytes(d['wgt'])
                expect = oc * kh * kw * es
                weights = dw_weights_from_blob(
                    raw[:expect], WGT_LAYOUT_K_MAJOR, oc, kh, kw, dtype, align_64b=False)
                blob = dw_weights_to_blob(
                    weights, WGT_LAYOUT_K_MAJOR, align_64b=True, lanes=ROW_LANES)
                d['wgt'] = _bytes_to_words(blob)
                m['dma_wgt_size'] = len(d['wgt']) * 4
                m['wgt_per_oc_words'] = 0
                m['_wgt_aligned_64b'] = True
            continue
        _realign_one_kmajor(
            i, m, d, conv_weights_from_blob, conv_weights_to_blob,
            WGT_LAYOUT_K_MAJOR)


def prepare_row_weights(meta, data):
    """Rewrite OC-major conv, FC, and depthwise blobs into the 64-lane layout.

    Checked-in goldens omit wgt_layout. The row reads K-major, one 64-channel
    group at a time when the whole layer does not fit the weight SRAM.
    FC is a 1x1 conv on that row. Global-pool depthwise stays on the
    streaming engine and keeps its bytes.
    """
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tools'))
    from model_packer import (
        conv_weights_from_blob, conv_weights_to_blob,
        dw_weights_from_blob, dw_weights_to_blob,
        WGT_LAYOUT_OC_MAJOR, WGT_LAYOUT_K_MAJOR,
    )
    for i, (m, d) in enumerate(zip(meta, data)):
        op = m['op_type']
        if op not in (0, 1, 2) or len(d['wgt']) == 0:
            continue
        if m.get('wgt_layout', 0) == WGT_LAYOUT_K_MAJOR:
            # Already K-major. Realign the group width to this layer's weight
            # partition; do not treat the blob as OC-major.
            if op != 1:
                _realign_one_kmajor(
                    i, m, d, conv_weights_from_blob, conv_weights_to_blob,
                    WGT_LAYOUT_K_MAJOR)
            elif WGT_ALIGN_64B and not m.get('_wgt_aligned_64b', False):
                es = 2 if m.get('data_type', 0) == 1 else 1
                dtype = np.int16 if es == 2 else np.int8
                kh, kw, oc = m['kernel_h'], m['kernel_w'], m['out_c']
                raw = _words_to_bytes(d['wgt'])
                expect = oc * kh * kw * es
                weights = dw_weights_from_blob(
                    raw[:expect], WGT_LAYOUT_K_MAJOR, oc, kh, kw, dtype, align_64b=False)
                blob = dw_weights_to_blob(
                    weights, WGT_LAYOUT_K_MAJOR, align_64b=True, lanes=ROW_LANES)
                d['wgt'] = _bytes_to_words(blob)
                m['dma_wgt_size'] = len(d['wgt']) * 4
                m['wgt_per_oc_words'] = 0
                m['_wgt_aligned_64b'] = True
            continue
        es = 2 if m.get('data_type', 0) == 1 else 1
        dtype = np.int16 if es == 2 else np.int8
        kh, kw = m['kernel_h'], m['kernel_w']
        ic, oc = m['in_c'], m['out_c']
        raw = _words_to_bytes(d['wgt'])
        cap = _resolve_wgt_bytes(m)
        if op != 1:
            expect = oc * kh * kw * ic * es
            if len(raw) != expect:
                raise RuntimeError(f"L{i} weight bytes {len(raw)} != {expect}")
            k_depth = kh * kw * ic
            auto_group_ch = _row_group_channels(k_depth, es, cap)
            if auto_group_ch == 0:
                raise RuntimeError(
                    f"L{i} one output channel ({k_depth * es}B) does not fit "
                    f"the {cap}B weight partition")
            one_px = ((m.get('tile_h', 0) * m.get('tile_w', 0) <= 1)
                      if m.get('tile_h', 0) > 0
                      else (m.get('out_h', 1) * m.get('out_w', 1) <= 1))
            total_auto = (_wgt_total_bytes_a64(oc, k_depth, es, auto_group_ch)
                          if WGT_ALIGN_64B else len(raw))
            kslice = (total_auto > cap
                      and one_px
                      and 0 < auto_group_ch <= ROW_LANES
                      and (ROW_LANES * k_depth * es > cap // 2))
            half_ch = (0 if (total_auto <= cap or kslice)
                       else _try_half_wgt_pingpong(m, k_depth, es, auto_group_ch, cap))
            group_ch = ROW_LANES if kslice else (half_ch if half_ch > 0 else auto_group_ch)
            weights = conv_weights_from_blob(
                raw, WGT_LAYOUT_OC_MAJOR, oc, kh, kw, ic, dtype)
            blob = conv_weights_to_blob(
                weights, WGT_LAYOUT_K_MAJOR, lanes=group_ch, align_64b=WGT_ALIGN_64B)
            group_bytes = (_wgt_group_bytes_64(k_depth, group_ch, es)
                           if WGT_ALIGN_64B else (group_ch * k_depth * es))
        else:
            expect = oc * kh * kw * es
            if len(raw) != expect:
                raise RuntimeError(f"L{i} dw weight bytes {len(raw)} != {expect}")
            weights = dw_weights_from_blob(
                raw, WGT_LAYOUT_OC_MAJOR, oc, kh, kw, dtype)
            blob = dw_weights_to_blob(
                weights, WGT_LAYOUT_K_MAJOR, align_64b=WGT_ALIGN_64B, lanes=ROW_LANES)
            group_ch = ROW_LANES
            group_bytes = (_wgt_group_bytes_64(kh * kw, ROW_LANES, es)
                           if WGT_ALIGN_64B else (ROW_LANES * kh * kw * es))
            if len(blob) > cap:
                raise RuntimeError(
                    f"L{i} depthwise blob {len(blob)}B does not fit the {cap}B weight partition")
        if (not WGT_ALIGN_64B) and len(blob) != expect:
            raise RuntimeError(f"L{i} transposed to {len(blob)} != {expect}")
        if len(blob) <= cap and not (op != 1 and (kslice or half_ch > 0)):
            packed = blob
            wpo = 0
        else:
            if WGT_ALIGN_64B:
                packed = blob
            else:
                groups = (oc + group_ch - 1) // group_ch
                padded = groups * group_bytes
                packed = blob + bytes(padded - len(blob))
            wpo = group_bytes // 4
            if op != 1 and kslice:
                wpo |= 0x80000000
            elif op == 0 and half_ch > 0:
                wpo |= 0x40000000
        d['wgt'] = _bytes_to_words(packed)
        m['wgt_layout'] = 1
        m['wgt_per_oc_words'] = wpo
        m['dma_wgt_size'] = len(d['wgt']) * 4
        if wpo == 0 and (m.get('store_mode', 0) & 2):
            m['store_mode'] &= ~2
        if op != 1:
            m['_wgt_lanes'] = group_ch
            m['_wgt_aligned_cap'] = cap
        m['_wgt_aligned_64b'] = WGT_ALIGN_64B
        if wpo or group_bytes > cap:
            print(f"  L{i} op={op} K-major wpo={wpo} words={len(d['wgt'])} "
                  f"group_ch={group_ch} group={group_bytes}B"
                  f"{' K-sliced' if op != 1 and kslice else ''}")


def build_chained_blob(meta, data, standalone_layer=-1):
    """Build binary blob bytes for chained model inference.

    Each layer has 37-word header + wgt + param + input(L0 only) + golden output.
    DDR addresses are remapped from 0x30XXXXXX to 0x40XXXXXX.
    """
    # ─── Re-allocate DDR regions non-overlapping ───
    # The packer (bin2golden.generate_golden + generator Add patching) can leave
    # a layer's OUT region overlapping the NEXT layer's WGT region (e.g. an Add
    # layer's out vs next Conv wgt overlap → next layer loads corrupted weights).
    # The metadata's relative spacing is only safe for standalone (single-layer)
    # use; chained inference needs each layer's regions to be disjoint because a
    # layer's runtime output DMA must not clobber another layer's weights/params.
    # Recompute each region sequentially from MODEL_DDR_BASE with 4KB alignment.
    # ddr_add_b is NOT allocated: the firmware always resolves it at runtime to a
    # producing layer's OUT region (layer_out_addr[residual_src] / concat l-1).
    ALIGN = 4096
    def _align(v):
        return (v + ALIGN - 1) & ~(ALIGN - 1)
    alloc = []  # per-layer (ddr_in, ddr_wgt, ddr_param, ddr_out)
    cur = MODEL_DDR_BASE
    for i, (m, d) in enumerate(zip(meta, data)):
        n_wgt = len(d['wgt']); n_param = len(d['param'])
        n_in  = len(d['input']) if (i == 0 or i == standalone_layer) else 0
        n_out = len(d['output'])
        dma_out = m.get('dma_out_size', 0)
        # Fused intermediates may have empty golden npy but still need a
        # runtime OUT buffer so the next tiled layer can 2D-load them.
        out_bytes = max(n_out * 4, dma_out)
        ddr_in = ddr_wgt = ddr_param = ddr_out = 0
        if n_in > 0:
            ddr_in = cur; cur += _align(n_in * 4)
        if n_wgt > 0:
            ddr_wgt = cur; cur += _align(n_wgt * 4)
        if n_param > 0:
            ddr_param = cur; cur += _align(n_param * 4)
        if out_bytes > 0:
            ddr_out = cur; cur += _align(out_bytes)
        alloc.append((ddr_in, ddr_wgt, ddr_param, ddr_out))

    buf = bytearray()
    buf += pack_u32(MAGIC)
    buf += pack_u32(len(meta))
    buf += pack_u32(1)  # version

    for i, (m, d) in enumerate(zip(meta, data)):
        # Build 37-word header
        wgt = d['wgt']
        param = d['param']
        inp = d['input']
        out = d['output']

        n_wgt = len(wgt)
        n_param = len(param)
        n_input = len(inp) if (i == 0 or i == standalone_layer) else 0
        n_output = len(out)

        # Use the re-allocated non-overlapping DDR addresses
        ddr_in, ddr_wgt, ddr_param, ddr_out = alloc[i]
        # ddr_add_b: firmware overrides with the producing layer's OUT region.
        # Keep the metadata remap only as a harmless fallback (never used for
        # Add/Concat where residual_src/l-1 is always valid).
        ddr_add_b = remap_ddr(m.get('ddr_add_b_addr', 0))

        # Pack fields
        # RTL decodes W from [15:0] and H from [31:16].
        in_hw = m['in_w'] | (m['in_h'] << 16)
        out_hw = m['out_w'] | (m['out_h'] << 16)
        dh = m.get('dilation_h', 1)
        dw = m.get('dilation_w', 1)
        kernel_dil = (m['kernel_h'] | (m['kernel_w'] << 8)
                      | (0 if (dh == 1 and dw == 1) else ((dh << 16) | (dw << 24))))
        stride = m['stride_h'] | (m['stride_w'] << 8)
        padding = m.get('pad_top', 0) | (m.get('pad_left', 0) << 8)

        tile_cfg = m.get('tile_h', 0) | (m.get('tile_w', 0) << 16)
        tile_count = m.get('tile_num_h', 1) | (m.get('tile_num_w', 1) << 16)
        sched_ctrl = m.get('sched_ctrl', 0)
        if 'ifm_banks' in m:
            sched_ctrl = (sched_ctrl & ~0x0F00) | ((int(m['ifm_banks']) & 0xF) << 8)
        if 'wgt_banks' in m:
            sched_ctrl = (sched_ctrl & ~0xF000) | ((int(m['wgt_banks']) & 0xF) << 12)
        store_mode = m.get('store_mode', 0)
        tile_in_size = m.get('tile_in_size', 0)
        tile_out_size = m.get('tile_out_size', 0)
        row_cfg = m.get('row_cfg', 0)
        wgt_per_oc = m.get('wgt_per_oc_words', 0)
        clamp_max = m.get('clamp_max', 32767)
        in_zp = m.get('in_zp', 0)
        input_src = m.get('input_src', -1)
        residual_src = m.get('residual_src', -1)
        # prepare_row_weights sets this for conv and depthwise. A missing
        # key stays 0 (pool, add, concat, and the streaming depthwise engine).
        wgt_layout = m.get('wgt_layout', 0)

        # cfg_aux: operator-specific config
        cfg_aux = 0
        if m['op_type'] == 3:  # Pool
            cfg_aux = m.get('pool_cfg', 0)
        elif m['op_type'] == 5:  # Resize
            cfg_aux = m.get('resize_cfg', 0)
        elif m['op_type'] == 6:  # Deconv
            cfg_aux = m.get('deconv_cfg', 0)
        elif m['op_type'] == 7:  # Concat
            cfg_aux = m.get('concat_cfg', 0)

        # Write 37-word header
        hdr = [
            n_wgt,              # [0]
            n_param,            # [1]
            n_input,            # [2]
            n_output,           # [3]
            m['op_type'],       # [4]
            m.get('data_type', 1),  # [5]
            in_hw,              # [6]
            m['in_c'],          # [7]
            out_hw,             # [8]
            m['out_c'],         # [9]
            kernel_dil,         # [10]
            stride,             # [11]
            padding,            # [12]
            m.get('post_ctrl', 0),  # [13]
            m.get('dma_param_count', 0),  # [14]
            m.get('dma_in_size', 0),      # [15]
            m.get('dma_wgt_size', 0),     # [16]
            m.get('dma_out_size', 0),     # [17]
            cfg_aux,            # [18]
            tile_cfg,           # [19]
            tile_count,         # [20]
            sched_ctrl,         # [21]
            store_mode,         # [22]
            tile_in_size,       # [23]
            tile_out_size,      # [24]
            row_cfg,            # [25]
            wgt_per_oc,         # [26]
            clamp_max,          # [27]
            in_zp,              # [28]
            ddr_wgt,            # [29]
            ddr_param,          # [30]
            ddr_out,            # [31]
            ddr_in,             # [32]
            ddr_add_b,          # [33]
            input_src & 0xFFFFFFFF,   # [34] -1 → 0xFFFFFFFF
            residual_src & 0xFFFFFFFF,  # [35] -1 → 0xFFFFFFFF
            wgt_layout,         # [36] 0=OC-major, 1=K-major (64-lane row)
        ]
        for w in hdr:
            buf += pack_u32(w)

        # Payload: wgt + param + input(L0 only) + golden output
        for w in wgt:
            buf += pack_u32(int(w))
        for w in param:
            buf += pack_u32(int(w))
        if i == 0 or i == standalone_layer:
            for w in inp:
                buf += pack_u32(int(w))
        for w in out:
            buf += pack_u32(int(w))

    return bytes(buf)


def generate_header(model_name, blob_size):
    """Generate soc_test_data.h C header."""
    blob_base = BLOB_BASE

    with open(HEADER_FILE, 'w') as f:
        f.write("/* Auto-generated by gen_soc_test.py — do not edit */\n")
        f.write("#ifndef SOC_TEST_DATA_H\n")
        f.write("#define SOC_TEST_DATA_H\n")
        f.write("#include <stdint.h>\n\n")

        f.write(f"/* Model: {model_name} */\n")
        f.write(f"#define BLOB_MODEL_BASE  0x{blob_base:08X}\n")
        f.write(f"#define BLOB_MODEL_SIZE  {blob_size}\n\n")

        f.write("/* Per-layer blob entry header (37 uint32 words = 148 bytes) */\n")
        f.write("typedef struct {\n")
        f.write("    uint32_t n_wgt;            /* [0]  */\n")
        f.write("    uint32_t n_param;          /* [1]  */\n")
        f.write("    uint32_t n_input;          /* [2]  */\n")
        f.write("    uint32_t n_output;         /* [3]  */\n")
        f.write("    uint32_t op_type;          /* [4]  */\n")
        f.write("    uint32_t data_type;        /* [5]  */\n")
        f.write("    uint32_t in_hw;            /* [6]  */\n")
        f.write("    uint32_t in_c;             /* [7]  */\n")
        f.write("    uint32_t out_hw;           /* [8]  */\n")
        f.write("    uint32_t out_c;            /* [9]  */\n")
        f.write("    uint32_t kernel_dil;       /* [10] */\n")
        f.write("    uint32_t stride;           /* [11] */\n")
        f.write("    uint32_t padding;          /* [12] */\n")
        f.write("    uint32_t post_ctrl;        /* [13] */\n")
        f.write("    uint32_t param_count;      /* [14] */\n")
        f.write("    uint32_t dma_in_size;      /* [15] */\n")
        f.write("    uint32_t dma_wgt_size;     /* [16] */\n")
        f.write("    uint32_t dma_out_size;     /* [17] */\n")
        f.write("    uint32_t cfg_aux;          /* [18] */\n")
        f.write("    uint32_t tile_cfg;         /* [19] */\n")
        f.write("    uint32_t tile_count;       /* [20] */\n")
        f.write("    uint32_t sched_ctrl;       /* [21] */\n")
        f.write("    uint32_t store_mode;       /* [22] */\n")
        f.write("    uint32_t tile_in_size;     /* [23] */\n")
        f.write("    uint32_t tile_out_size;    /* [24] */\n")
        f.write("    uint32_t row_cfg;          /* [25] */\n")
        f.write("    uint32_t wgt_per_oc_words; /* [26] */\n")
        f.write("    uint32_t clamp_max;        /* [27] */\n")
        f.write("    uint32_t in_zp;            /* [28] */\n")
        f.write("    uint32_t ddr_wgt_addr;     /* [29] */\n")
        f.write("    uint32_t ddr_param_addr;   /* [30] */\n")
        f.write("    uint32_t ddr_out_addr;     /* [31] */\n")
        f.write("    uint32_t ddr_in_addr;      /* [32] */\n")
        f.write("    uint32_t ddr_add_b_addr;   /* [33] */\n")
        f.write("    int32_t  input_src;        /* [34] -1=chain, N=skip */\n")
        f.write("    int32_t  residual_src;     /* [35] -1=none, N=branch B */\n")
        f.write("    uint32_t wgt_layout;       /* [36] 0=OC-major, 1=K-major */\n")
        f.write("} __attribute__((packed)) layer_entry_t;\n\n")

        f.write(f"#define LAYER_ENTRY_HDR_SIZE  {LAYER_ENTRY_HDR_SIZE}\n")
        f.write(f"#define LAYER_ENTRY_HDR_WORDS {LAYER_ENTRY_HDR_WORDS}\n\n")

        f.write("/* Blob header */\n")
        f.write("#define BLOB_MAGIC 0x4E505532\n")
        f.write("#define BLOB_OFF_MAGIC   0\n")
        f.write("#define BLOB_OFF_LAYERS  4\n")
        f.write("#define BLOB_OFF_VERSION 8\n")
        f.write("#define BLOB_OFF_DATA    12\n\n")

        f.write("#endif /* SOC_TEST_DATA_H */\n")

    print(f"Generated {HEADER_FILE}")


def self_test():
    """Check the binary ABI without requiring model golden files."""
    meta = [{
        'op_type': 0, 'data_type': 1,
        'in_h': 0x1234, 'in_w': 0x5678, 'in_c': 3,
        'out_h': 0x2345, 'out_w': 0x6789, 'out_c': 5,
        'kernel_h': 3, 'kernel_w': 5,
        'stride_h': 1, 'stride_w': 2,
        'pad_top': 3, 'pad_left': 4,
        'post_ctrl': 0x11223344, 'sched_ctrl': 0x55667788,
        'wgt_layout': 1,
    }]
    data = [{
        'wgt': [0xA1], 'param': [0xB2],
        'input': [0xC3], 'output': [0xD4],
    }]
    blob = build_chained_blob(meta, data)
    assert len(blob) == 12 + 37 * 4 + 4 * 4
    magic, layers, version = struct.unpack_from('<III', blob, 0)
    assert (magic, layers, version) == (MAGIC, 1, 1)
    hdr = struct.unpack_from('<37I', blob, 12)
    assert hdr[6] == 0x12345678       # H in high 16, W in low 16
    assert hdr[8] == 0x23456789
    assert hdr[10] == 0x00000503
    assert hdr[11] == 0x00000201
    assert hdr[12] == 0x00000403
    assert hdr[13] == 0x11223344
    assert hdr[21] == 0x55667788
    assert hdr[36] == 1
    assert struct.unpack_from('<4I', blob, 12 + 37 * 4) == (
        0xA1, 0xB2, 0xC3, 0xD4)
    meta[0].pop('wgt_layout')
    blob = build_chained_blob(meta, data)
    hdr = struct.unpack_from('<37I', blob, 12)
    assert hdr[36] == 0
    # A tile may fit the IFM half but overflow the OFM half. It must still be
    # re-tiled, otherwise firmware rejects DB_EN and silently runs serially.
    db_meta = [{'op_type': 3, 'tile_h': 0}, {
        'op_type': 0, 'data_type': 0,
        'in_h': 112, 'in_w': 112, 'in_c': 8,
        'out_h': 112, 'out_w': 112, 'out_c': 48,
        'kernel_h': 1, 'kernel_w': 1,
        'stride_h': 1, 'stride_w': 1,
        'tile_h': 32, 'tile_w': 32,
        'tile_num_h': 4, 'tile_num_w': 4,
        'tile_in_size': 32 * 32 * 8,
        'tile_out_size': 32 * 32 * 48,
        'sched_ctrl': 1 << 4, 'store_mode': 1,
    }]
    retile_for_double_buffer(db_meta, 'model_test')
    _, resolved_ofm = _resolve_split_bytes(db_meta[1])
    assert db_meta[1]['tile_h'] * db_meta[1]['tile_w'] * 48 <= resolved_ofm // 2
    assert (db_meta[1]['tile_h'], db_meta[1]['tile_w']) != (32, 32)
    print('gen_soc_test self-test: PASS')


def main():
    parser = argparse.ArgumentParser(description='Generate SoC test data for chained model inference')
    mode = parser.add_mutually_exclusive_group(required=True)
    def model_name(value):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value) or '..' in value:
            raise argparse.ArgumentTypeError(
                'model must be a safe directory name (letters, digits, _, -, .)')
        return value

    mode.add_argument('--model', type=model_name,
                      help='Golden model directory name under NPU_GOLDEN_DIR (e.g. mobilenetv2_int8)')
    mode.add_argument('--self-test', action='store_true',
                      help='Validate the 37-word binary ABI and exit')
    parser.add_argument('--standalone-layer', type=int, default=-1,
                        help='Also pack input data for this layer (for standalone testing)')
    parser.add_argument('--enable-super-block', action='store_true',
                        help='Compatibility flag (general super-block fusion is enabled by default)')
    parser.add_argument('--no-fuse', action='store_true',
                        help='Disable cross-layer fusions (run all layers independently)')
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    print(f"Loading golden data for {args.model}...")
    meta, data = load_model_golden(args.model)
    print(f"  {len(meta)} layers loaded")
    for m_init in meta:
        m_init['_orig_wgt_cap'] = _resolve_wgt_bytes(m_init)
        m_init['_orig_wpo'] = int(m_init.get('wgt_per_oc_words', 0))
    if args.no_fuse or args.standalone_layer >= 0:
        strip_pre_applied_fusions(meta, data)
    align_channels_4b(meta, data)
    assign_elastic_wgt_banks(meta)
    untile_sram_resident_layers(meta, args.standalone_layer)
    prepare_row_weights(meta, data)
    retile_oversize_untiled_adds(meta)
    if args.model.startswith('model_'):
        retile_for_double_buffer(meta, args.model)
        optimize_group_major_db(meta, args.model)
    if args.standalone_layer < 0 and not args.no_fuse:
        apply_general_fusions(meta, data, args.model)
    if args.standalone_layer < 0 and args.model.startswith('model_'):
        retile_isolated_untiled_for_db(meta, args.model)
    enforce_sram_fit(meta, args.model)
    align_tiles_dma_16b(meta)
    repack_layer0_pretiled_input(meta, data)
    realign_kmajor_weights(meta, data)

    # Check which layers have valid golden data
    valid = sum(1 for d in data if len(d['output']) > 0)
    print(f"  {valid}/{len(meta)} layers have golden output")

    # Filter to only layers with golden data
    # (fused block intermediates may not have golden output)
    # For chained inference, we need ALL layers — skip those without output
    # Actually, we need all layers for chaining, but can only verify those with output
    # For now, include all layers; firmware will skip verification for empty output

    print(f"Building chained blob...")
    blob = build_chained_blob(meta, data, args.standalone_layer)
    print(f"  Blob size: {len(blob)} bytes ({len(blob)/1024/1024:.1f} MB)")

    # ─── Place DDR scatter region AFTER the blob ───
    # The blob (headers + inline wgt/param/input/golden) lives at BLOB_BASE.
    # The DDR regions must not overlap it, or build_main_ram.py's scatter and
    # the NPU's runtime output DMA will clobber the golden data.
    # Blob size does not depend on DDR addresses, so we can size it first,
    # then rebuild the blob with the corrected MODEL_DDR_BASE.
    global MODEL_DDR_BASE
    blob_end = BLOB_BASE + len(blob)
    ddr_base_needed = (blob_end + 0xFFFFF) & ~0xFFFFF  # round up to 1MB
    if ddr_base_needed > MODEL_DDR_BASE:
        print(f"  Blob ends at 0x{blob_end:08X}, moving DDR base "
              f"0x{MODEL_DDR_BASE:08X} → 0x{ddr_base_needed:08X}")
        MODEL_DDR_BASE = ddr_base_needed
        blob = build_chained_blob(meta, data, args.standalone_layer)

    with open(BLOB_FILE, 'wb') as f:
        f.write(blob)
    print(f"Written {BLOB_FILE}")

    generate_header(args.model, len(blob))

    # Print DDR usage summary
    ddr_addrs = []
    for m in meta:
        for k in ['ddr_in_addr', 'ddr_out_addr', 'ddr_wgt_addr', 'ddr_param_addr', 'ddr_add_b_addr']:
            v = m.get(k, 0)
            if v > 0:
                ddr_addrs.append(remap_ddr(v))
    if ddr_addrs:
        print(f"  DDR range: 0x{min(ddr_addrs):08X} - 0x{max(ddr_addrs):08X} "
              f"({(max(ddr_addrs)-min(ddr_addrs))/1024/1024:.1f} MB)")


if __name__ == '__main__':
    main()
