#!/usr/bin/env python3
"""
Write the DDR-resident firmware, the model blob, and the run doorbell
over JTAGBone.

Start the bridge first, from soc/fpga_zc706, after the bitstream is loaded and
the BIOS prompt is up on the JTAG console. The USB JTAG port must be free:

    litex_server --jtag --jtag-config openocd_zc706.cfg --jtag-chain 1

Then, in another shell:

    python3 load_ddr.py ../firmware/firmware.bin ../firmware/test_data.bin

Addresses:
    0x40000000  firmware (linker_fpga.ld)
    0x40010000  blob produced by gen_soc_test.py
    0x4000F000  doorbell; 1 starts a run, firmware clears it when done
"""

import argparse
import sys
import time

from litex.tools.litex_client import RemoteClient

FW_ADDR = 0x40000000
BLOB_ADDR = 0x40010000
DOORBELL_ADDR = 0x4000F000


def write_bytes(bus, addr, data, burst_words=128, fence_bytes=64 * 1024):
    if len(data) % 4:
        data += bytes(4 - (len(data) % 4))
    total = len(data)
    next_report = 0
    next_fence = fence_bytes
    t0 = time.time()
    step = burst_words * 4
    for off in range(0, total, step):
        chunk = data[off:off + step]
        words = [
            int.from_bytes(chunk[i:i + 4], "little")
            for i in range(0, len(chunk), 4)
        ]
        bus.write(addr + off, words)
        done = off + len(chunk)
        if done >= next_fence or done == total:
            # Read back the last written word to fence queued JTAG writes.
            last_word_addr = addr + done - 4
            got = bus.read(last_word_addr)
            if got != words[-1]:
                raise RuntimeError(
                    f"DDR fence mismatch @ 0x{last_word_addr:08X}: "
                    f"got 0x{got:08X}, expected 0x{words[-1]:08X}"
                )
            next_fence = done + fence_bytes
        if done >= next_report or done == total:
            dt = max(time.time() - t0, 1e-3)
            rate_kbs = done / dt / 1024.0
            eta = (total - done) / max(done / dt, 1.0)
            print(
                f"  {done/1e6:.2f} / {total/1e6:.2f} MB  ({rate_kbs:.1f} KiB/s, ETA {eta:.0f}s)",
                flush=True,
            )
            next_report = done + 256 * 1024
    print(f"  done: {total/1e6:.2f} MB in {time.time() - t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Load an Owlet NPU blob into ZC706 DDR over JTAG")
    parser.add_argument("firmware", help="firmware.bin linked at 0x40000000")
    parser.add_argument("blob", help="test_data.bin from gen_soc_test.py")
    parser.add_argument("--csr-csv", default="build/xilinx_zc706/csr.csv")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", default=1234, type=int)
    parser.add_argument("--blob-only", action="store_true",
                        help="Skip writing firmware (use when firmware is already running)")
    parser.add_argument("--no-doorbell", action="store_true",
                        help="Write the images but do not start a run")
    args = parser.parse_args()

    fw = open(args.firmware, "rb").read()
    blob = open(args.blob, "rb").read()
    if len(fw) > 0xF000:
        sys.exit(f"firmware is {len(fw)} bytes; the DDR window before the blob is 60 KiB")
    if int.from_bytes(blob[:4], "little") != 0x4E505532:
        sys.exit("blob does not start with the NPU magic")

    bus = RemoteClient(host=args.host, port=args.port, csr_csv=args.csr_csv)
    bus.open()
    bus.socket.settimeout(60.0)
    try:
        if not args.blob_only:
            print(f"firmware -> 0x{FW_ADDR:08X} ({len(fw)} bytes)", flush=True)
            write_bytes(bus, FW_ADDR, fw)
        print(f"blob     -> 0x{BLOB_ADDR:08X} ({len(blob)} bytes)", flush=True)
        write_bytes(bus, BLOB_ADDR, blob)
        fw0 = bus.read(FW_ADDR)
        exp_fw0 = int.from_bytes(fw[:4], "little")
        blob0 = bus.read(BLOB_ADDR)
        last_off = (len(blob) - 4) & ~3
        blob_end = bus.read(BLOB_ADDR + last_off)
        exp_end = int.from_bytes(blob[last_off:last_off + 4], "little")
        if fw0 != exp_fw0 or blob0 != 0x4E505532 or blob_end != exp_end:
            sys.exit(
                f"DDR readback mismatch: fw0=0x{fw0:08X} (exp 0x{exp_fw0:08X}), "
                f"blob0=0x{blob0:08X} (exp 0x4E505532), "
                f"blob_end=0x{blob_end:08X} (exp 0x{exp_end:08X})"
            )
        print(f"verify   -> OK (fw0=0x{fw0:08X}, magic=0x{blob0:08X}, tail=0x{blob_end:08X})", flush=True)
        if not args.no_doorbell:
            bus.write(DOORBELL_ADDR, 1)
            print(f"doorbell -> 0x{DOORBELL_ADDR:08X} = 1", flush=True)
    finally:
        bus.close()
    if not args.blob_only:
        print("On the JTAG console, after the BIOS prompt: boot 0x40000000")


if __name__ == "__main__":
    main()
