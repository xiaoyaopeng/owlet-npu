#!/usr/bin/env python3
"""Build Ultra96-V2 FSBL and PMUFW from the PS handoff XSA.

SPDX-License-Identifier: Apache-2.0
"""

import argparse
import os
import shutil
import subprocess
import sys


def run(cmd, cwd=None, env=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd, env=env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xsa", required=True)
    parser.add_argument("--sdt-dir", required=True)
    parser.add_argument("--esw-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo", required=True, help="embeddedsw repository path")
    args = parser.parse_args()

    xsa = os.path.abspath(args.xsa)
    sdt_dir = os.path.abspath(args.sdt_dir)
    esw_dir = os.path.abspath(args.esw_dir)
    out_dir = os.path.abspath(args.out_dir)
    repo = os.path.abspath(args.repo)

    if not os.path.isfile(xsa):
        raise SystemExit(f"missing XSA: {xsa}")
    if not os.path.isdir(repo):
        raise SystemExit(f"missing embeddedsw repo: {repo}")

    for tool in ("sdtgen", "empyro"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} is not on PATH")

    if os.path.isdir(sdt_dir):
        shutil.rmtree(sdt_dir)
    if os.path.isdir(esw_dir):
        shutil.rmtree(esw_dir)
    os.makedirs(sdt_dir, exist_ok=True)
    os.makedirs(esw_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    env = os.environ.copy()
    env["ESW_REPO"] = repo

    run(["sdtgen", "-xsa", xsa, "-dir", sdt_dir, "-zocl", "disable"])
    sdt = os.path.join(sdt_dir, "system-top.dts")
    if not os.path.isfile(sdt):
        raise SystemExit(f"sdtgen did not produce {sdt}")

    run(["empyro", "repo", "-st", repo], cwd=esw_dir, env=env)

    fsbl_bsp = os.path.join(esw_dir, "fsbl_bsp")
    fsbl_app = os.path.join(esw_dir, "fsbl_app")
    run([
        "empyro", "create_bsp",
        "-w", fsbl_bsp, "-s", sdt, "-p", "psu_cortexa53_0",
        "-t", "zynqmp_fsbl", "-m", "64-bit",
    ], cwd=esw_dir, env=env)
    run([
        "empyro", "create_app",
        "-d", fsbl_bsp, "-t", "zynqmp_fsbl", "-w", fsbl_app, "-n", "zynqmp_fsbl",
    ], cwd=esw_dir, env=env)
    run(["empyro", "build_app", "-w", fsbl_app], cwd=esw_dir, env=env)

    pmu_bsp = os.path.join(esw_dir, "pmu_bsp")
    pmu_app = os.path.join(esw_dir, "pmu_app")
    run([
        "empyro", "create_bsp",
        "-w", pmu_bsp, "-s", sdt, "-p", "psu_pmu_0", "-t", "zynqmp_pmufw",
    ], cwd=esw_dir, env=env)
    run([
        "empyro", "create_app",
        "-d", pmu_bsp, "-t", "zynqmp_pmufw", "-w", pmu_app, "-n", "zynqmp_pmufw",
    ], cwd=esw_dir, env=env)
    run(["empyro", "build_app", "-w", pmu_app], cwd=esw_dir, env=env)

    fsbl_elf = os.path.join(fsbl_app, "build", "zynqmp_fsbl.elf")
    pmufw_elf = os.path.join(pmu_app, "build", "zynqmp_pmufw.elf")
    psu_init = os.path.join(sdt_dir, "psu_init.tcl")
    for path in (fsbl_elf, pmufw_elf, psu_init):
        if not os.path.isfile(path):
            raise SystemExit(f"missing boot artifact: {path}")

    shutil.copy2(fsbl_elf, os.path.join(out_dir, "fsbl.elf"))
    shutil.copy2(pmufw_elf, os.path.join(out_dir, "pmufw.elf"))
    shutil.copy2(psu_init, os.path.join(out_dir, "psu_init.tcl"))
    print(f"FSBL  {fsbl_elf}")
    print(f"PMUFW {pmufw_elf}")


if __name__ == "__main__":
    sys.exit(main())
