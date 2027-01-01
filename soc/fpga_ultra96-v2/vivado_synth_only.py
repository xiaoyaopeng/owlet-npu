#!/usr/bin/env python3
"""Cut a LiteX Vivado project tcl down to synthesis.

Writes ``<name>_synth_only.tcl`` beside the input. The script stops after
``write_checkpoint`` of the post-synthesis design. Placement, routing and
bitstream generation stay in the original tcl for a later step.

Paths inside this repository are rewritten relative to the gateware
directory so the script does not embed a machine-specific prefix.
"""

import os
import sys


def _repo_root(gateware_dir):
    # soc/fpga_ultra96-v2/build/<platform>/gateware -> repository root
    return os.path.abspath(os.path.join(gateware_dir, "..", "..", "..", "..", ".."))


def _relativize(line, repo, gateware_dir):
    start = line.find("{")
    end = line.rfind("}")
    if start < 0 or end <= start:
        return line
    path = line[start + 1:end]
    if not os.path.isabs(path) or not path.startswith(repo + os.sep):
        return line
    rel = os.path.relpath(path, gateware_dir).replace(os.sep, "/")
    return line[:start + 1] + rel + line[end:]


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: vivado_synth_only.py <gateware.tcl>")
    src = os.path.abspath(sys.argv[1])
    gateware_dir = os.path.dirname(src)
    repo = _repo_root(gateware_dir)
    stem = os.path.splitext(os.path.basename(src))[0]
    lines = open(src, encoding="utf-8").read().splitlines()

    out = []
    found = False
    marker = f"write_checkpoint -force {stem}_synth.dcp"
    for line in lines:
        rewritten = _relativize(line, repo, gateware_dir)
        out.append(rewritten)
        if rewritten.strip() == marker:
            out.append("")
            out.append("# Synthesis only. Placement and routing are a later step.")
            out.append("quit")
            found = True
            break
    if not found:
        sys.exit(f"synthesis checkpoint line not found in {src}")

    dst = os.path.join(gateware_dir, stem + "_synth_only.tcl")
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print(dst)


if __name__ == "__main__":
    main()
