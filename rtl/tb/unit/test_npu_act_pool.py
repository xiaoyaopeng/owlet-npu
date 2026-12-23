"""Unit tests for npu_act_pool (5 x 32 KB unified IFM / OFM / Weight SRAM pool)."""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

BANK_WORDS = 8192
NUM_BANKS = 5


async def init_dut(dut, p0_banks=1, wgt_banks=2):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.p0_banks.value = p0_banks
    dut.wgt_banks.value = wgt_banks
    dut.p0_a_en.value = 0
    dut.p0_a_we.value = 0
    dut.p0_a_addr.value = 0
    dut.p0_a_wdata.value = 0
    dut.p0_b_en.value = 0
    dut.p0_b_we.value = 0
    dut.p0_b_addr.value = 0
    dut.p0_b_wdata.value = 0
    dut.p0_b_wmask.value = 0
    dut.p0_b_wdata_wide.value = 0
    dut.p1_a_en.value = 0
    dut.p1_a_we.value = 0
    dut.p1_a_addr.value = 0
    dut.p1_a_wdata.value = 0
    dut.p1_b_en.value = 0
    dut.p1_b_we.value = 0
    dut.p1_b_addr.value = 0
    dut.p1_b_wdata.value = 0
    dut.p1_b_wmask.value = 0
    dut.p1_b_wdata_wide.value = 0
    dut.p2_a_en.value = 0
    dut.p2_a_we.value = 0
    dut.p2_a_addr.value = 0
    dut.p2_a_wdata.value = 0
    dut.p2_b_en.value = 0
    dut.p2_b_addr.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def p0_write_a(dut, addr, word):
    dut.p0_a_en.value = 1
    dut.p0_a_we.value = 1
    dut.p0_a_addr.value = addr
    dut.p0_a_wdata.value = word & 0xFFFFFFFF
    await RisingEdge(dut.clk)
    dut.p0_a_en.value = 0
    dut.p0_a_we.value = 0


async def p1_write_a(dut, addr, word):
    dut.p1_a_en.value = 1
    dut.p1_a_we.value = 1
    dut.p1_a_addr.value = addr
    dut.p1_a_wdata.value = word & 0xFFFFFFFF
    await RisingEdge(dut.clk)
    dut.p1_a_en.value = 0
    dut.p1_a_we.value = 0


async def p2_write_a(dut, addr, word):
    dut.p2_a_en.value = 1
    dut.p2_a_we.value = 1
    dut.p2_a_addr.value = addr
    dut.p2_a_wdata.value = word & 0xFFFFFFFF
    await RisingEdge(dut.clk)
    dut.p2_a_en.value = 0
    dut.p2_a_we.value = 0


async def p0_read_b_wide(dut, addr):
    dut.p0_b_en.value = 1
    dut.p0_b_we.value = 0
    dut.p0_b_wmask.value = 0
    dut.p0_b_addr.value = addr
    await RisingEdge(dut.clk)
    dut.p0_b_en.value = 0
    await RisingEdge(dut.clk)
    raw = int(dut.p0_b_rdata.value)
    return [(raw >> (32 * i)) & 0xFFFFFFFF for i in range(16)]


async def p1_read_b_wide(dut, addr):
    dut.p1_b_en.value = 1
    dut.p1_b_we.value = 0
    dut.p1_b_wmask.value = 0
    dut.p1_b_addr.value = addr
    await RisingEdge(dut.clk)
    dut.p1_b_en.value = 0
    await RisingEdge(dut.clk)
    raw = int(dut.p1_b_rdata.value)
    return [(raw >> (32 * i)) & 0xFFFFFFFF for i in range(16)]


async def p2_read_b_wide(dut, addr):
    dut.p2_b_en.value = 1
    dut.p2_b_addr.value = addr
    await RisingEdge(dut.clk)
    dut.p2_b_en.value = 0
    await RisingEdge(dut.clk)
    raw = int(dut.p2_b_rdata.value)
    return [(raw >> (32 * i)) & 0xFFFFFFFF for i in range(16)]


@cocotb.test()
async def test_all_dynamic_splits_and_isolation(dut):
    """Verify all 6 dynamic 3-way splits across 5 banks and strict p0/p1/p2 isolation."""
    await init_dut(dut, p0_banks=1, wgt_banks=2)

    combos = [
        (1, 2),  # default 32K + 64K + 64K
        (2, 2),  # heavy IFM 64K + 32K + 64K
        (1, 1),  # max OFM 32K + 96K + 32K
        (2, 1),  # balanced shallow 64K + 64K + 32K
        (3, 1),  # max IFM 96K + 32K + 32K
        (1, 3),  # max WGT 32K + 32K + 96K
    ]
    for idx, (p0_b, wgt_b) in enumerate(combos):
        p1_b = NUM_BANKS - p0_b - wgt_b
        dut.p0_banks.value = p0_b
        dut.wgt_banks.value = wgt_b
        await RisingEdge(dut.clk)

        p0_pts = [0, p0_b * BANK_WORDS - 1]
        p1_pts = [0, p1_b * BANK_WORDS - 1]
        p2_pts = [0, wgt_b * BANK_WORDS - 1]

        for a in p0_pts:
            await p0_write_a(dut, a, 0xA0000000 | (idx << 20) | a)
        for a in p1_pts:
            await p1_write_a(dut, a, 0xB0000000 | (idx << 20) | a)
        for a in p2_pts:
            await p2_write_a(dut, a, 0xC0000000 | (idx << 20) | a)

        for a in p0_pts:
            got = (await p0_read_b_wide(dut, a))[0]
            exp = 0xA0000000 | (idx << 20) | a
            assert got == exp, f"combo={p0_b}/{p1_b}/{wgt_b} p0[{a}]: got 0x{got:08X} exp 0x{exp:08X}"

        for a in p1_pts:
            got = (await p1_read_b_wide(dut, a))[0]
            exp = 0xB0000000 | (idx << 20) | a
            assert got == exp, f"combo={p0_b}/{p1_b}/{wgt_b} p1[{a}]: got 0x{got:08X} exp 0x{exp:08X}"

        for a in p2_pts:
            got = (await p2_read_b_wide(dut, a))[0]
            exp = 0xC0000000 | (idx << 20) | a
            assert got == exp, f"combo={p0_b}/{p1_b}/{wgt_b} p2[{a}]: got 0x{got:08X} exp 0x{exp:08X}"


@cocotb.test()
async def test_cross_bank_512b_straddle_rw(dut):
    """Verify simultaneous 512-bit straddle accesses across p0, p1, and p2."""
    # p0=2 (banks 0..1), p1=2 (banks 2..3), p2=1 (bank 4) for p0/p1 straddle;
    # first test p0=2, p1=1, p2=2 (p0 bank0->1, p2 bank3->4), then p0=1, p1=2, p2=2 (p1 bank1->2, p2 bank3->4).
    await init_dut(dut, p0_banks=2, wgt_banks=2)

    base0 = BANK_WORDS - 7
    words0 = [0x11000000 + i for i in range(16)]
    wide0 = sum((w & 0xFFFFFFFF) << (32 * i) for i, w in enumerate(words0))

    # Populate p2 straddling bank3->bank4 at logical offset BANK_WORDS-5 (5 head in bank3, 11 tail in bank4)
    base2_wgt = BANK_WORDS - 5
    words2_wgt = [0x33000000 + i for i in range(16)]
    for i, w in enumerate(words2_wgt):
        await p2_write_a(dut, base2_wgt + i, w)

    # Issue SIMULTANEOUS straddled 512-bit wide write on p0 + 512-bit straddled read on p2
    dut.p0_b_en.value = 1
    dut.p0_b_we.value = 1
    dut.p0_b_addr.value = base0
    dut.p0_b_wmask.value = (1 << 64) - 1
    dut.p0_b_wdata_wide.value = wide0

    dut.p2_b_en.value = 1
    dut.p2_b_addr.value = base2_wgt

    await RisingEdge(dut.clk)
    dut.p0_b_en.value = 0
    dut.p0_b_we.value = 0
    dut.p0_b_wmask.value = 0
    dut.p2_b_en.value = 0

    await RisingEdge(dut.clk)
    raw_p2 = int(dut.p2_b_rdata.value)
    got_p2 = [(raw_p2 >> (32 * i)) & 0xFFFFFFFF for i in range(16)]
    assert got_p2 == words2_wgt, f"p2 straddle read mismatch: {got_p2} != {words2_wgt}"

    got0 = await p0_read_b_wide(dut, base0)
    assert got0 == words0, f"p0 straddle mismatch: {got0} != {words0}"

    # Now switch to p0=1 (bank0), p1=2 (banks 1..2), p2=2 (banks 3..4) and test p1 straddle bank1->bank2
    dut.p0_banks.value = 1
    dut.wgt_banks.value = 2
    await RisingEdge(dut.clk)

    base1 = BANK_WORDS - 13
    words1 = [0x22000000 + i for i in range(16)]
    wide1 = sum((w & 0xFFFFFFFF) << (32 * i) for i, w in enumerate(words1))

    dut.p1_b_en.value = 1
    dut.p1_b_we.value = 1
    dut.p1_b_addr.value = base1
    dut.p1_b_wmask.value = (1 << 64) - 1
    dut.p1_b_wdata_wide.value = wide1
    await RisingEdge(dut.clk)
    dut.p1_b_en.value = 0
    dut.p1_b_we.value = 0
    dut.p1_b_wmask.value = 0

    got1 = await p1_read_b_wide(dut, base1)
    assert got1 == words1, f"p1 straddle mismatch: {got1} != {words1}"

    # Partial byte-mask straddle update on p0 bank1->bank2 (p0=3, p1=1, p2=1) at 2*BANK_WORDS - 2
    dut.p0_banks.value = 3
    dut.wgt_banks.value = 1
    await RisingEdge(dut.clk)
    base2 = 2 * BANK_WORDS - 2
    for i in range(16):
        await p0_write_a(dut, base2 + i, 0xDEAD0000 | i)
    patch_words = [0x55AA0000 | i for i in range(16)]
    patch_wide = sum(w << (32 * i) for i, w in enumerate(patch_words))
    odd_mask = sum(0xF << (4 * i) for i in range(16) if (i % 2) == 1)

    dut.p0_b_en.value = 1
    dut.p0_b_we.value = 1
    dut.p0_b_addr.value = base2
    dut.p0_b_wmask.value = odd_mask
    dut.p0_b_wdata_wide.value = patch_wide
    await RisingEdge(dut.clk)
    dut.p0_b_en.value = 0
    dut.p0_b_we.value = 0
    dut.p0_b_wmask.value = 0

    got2 = await p0_read_b_wide(dut, base2)
    for i in range(16):
        exp = (0x55AA0000 | i) if (i % 2) == 1 else (0xDEAD0000 | i)
        assert got2[i] == exp, f"word {i}: got 0x{got2[i]:08X} exp 0x{exp:08X}"
