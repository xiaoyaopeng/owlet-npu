#!/usr/bin/env python3
"""
Owlet Visual Profiler — CLI Entrypoint.

Builds interactive NVIDIA Visual Profiler (nvvp) / Nsight Systems style
hardware timelines from cycle-accurate Verilator SoC `.owtr` traces, exports
Perfetto / Chrome Trace JSON, generates standalone self-contained HTML reports,
and optionally serves the viewer over HTTP.

Examples:
  # Convert a Verilator SoC hardware trace to a standalone HTML viewer
  python3 profiler/owlet_profiler.py build \
      --trace soc/sim/owlet_trace.owtr \
      --meta rtl/tb/golden/golden_dma_e2e/model_s_int8/metadata.json \
      --title "MobileNetV2 INT8 (128-bit DDR4)" \
      --html mobilenetv2_profile.html \
      --perfetto mobilenetv2.perfetto.json

  # Generate a self-contained demo profile without running RTL simulation
  python3 profiler/owlet_profiler.py demo --html owlet_demo_profile.html

  # Start a local web server to view a trace interactively
  python3 profiler/owlet_profiler.py serve --trace soc/sim/owlet_trace.owtr --port 8765

SPDX-License-Identifier: Apache-2.0
"""

import argparse
import functools
import http.server
import json
import os
import re
import socketserver
import sys
import tempfile
from typing import Any, Dict, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from core.demo_synth import generate_demo_owtr
from core.perfetto_export import export_perfetto_json
from core.trace_parser import parse_owtr


VIEWER_DIR = os.path.join(SCRIPT_DIR, "viewer")


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_standalone_html(trace: Dict[str, Any], out_html: str) -> int:
    """Bundle viewer HTML + CSS + JS + trace JSON into a single offline HTML file."""
    html = _read_text(os.path.join(VIEWER_DIR, "index.html"))
    css  = _read_text(os.path.join(VIEWER_DIR, "styles.css"))
    js1  = _read_text(os.path.join(VIEWER_DIR, "timeline_canvas.js"))
    js2  = _read_text(os.path.join(VIEWER_DIR, "stats_panel.js"))

    # Escape </script> safely inside embedded JSON
    trace_json = json.dumps(trace, separators=(",", ":")).replace("</", "<\\/")

    html = re.sub(
        r"<!--INLINE_CSS-->.*?<!--/INLINE_CSS-->",
        lambda _: f"<style>\n{css}\n</style>",
        html,
        flags=re.S,
    )
    html = re.sub(
        r"<!--INLINE_TRACE_DATA-->.*?<!--/INLINE_TRACE_DATA-->",
        lambda _: f"<script>window.__OWLET_EMBEDDED_TRACE__ = {trace_json};</script>",
        html,
        flags=re.S,
    )
    html = re.sub(
        r"<!--INLINE_JS-->.*?<!--/INLINE_JS-->",
        lambda _: f"<script>\n{js1}\n</script>\n<script>\n{js2}\n</script>",
        html,
        flags=re.S,
    )

    out_dir = os.path.dirname(os.path.abspath(out_html))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return os.path.getsize(out_html)


def print_summary(trace: Dict[str, Any]) -> None:
    """Print concise CLI summary matching the visual profiler KPI cards."""
    m = trace["meta"]
    s = trace["summary"]
    freq = m["freq_mhz"]
    span = max(1, m["total_cycles"])
    ms = span / (freq * 1000.0)
    dma_rd_cyc = s["dma_rd_wgt"] + s["dma_rd_ifm"] + s["dma_rd_param"] + s["dma_rd_other"]
    stall_cyc = s["stall_act"] + s["stall_wgt"] + s["stall_db"] + s["stall_store"]

    print(f"=== Owlet Visual Profiler Summary: {m['title']} ===")
    print(f"  Span       : {span:,} cycles ({ms:.3f} ms @ {freq} MHz) | {m['num_layers']} layers | {m['dma_bus_width']}-bit DDR")
    print(f"  MAC Util   : {s['mac_util_pct']:.2f}% of 64-lane peak | Active: {100.0*s['mac_active']/span:.1f}% | MACs: {s['mac_ops']:,}")
    print(f"  DMA & Bus  : DMA Rd {100.0*dma_rd_cyc/span:.1f}% | DMA Wr {100.0*s['dma_wr']/span:.1f}% | Overlap: {s['overlap_pct']:.1f}%")
    print(f"  DDR Traffic: Rd {s['ddr_rd_bytes']/1024:.1f} KB, Wr {s['ddr_wr_bytes']/1024:.1f} KB | Avg BW: {s['avg_bw_gbps']:.2f} / {s['peak_bw_gbps']:.2f} GB/s")
    print(f"  Stalls     : Total {100.0*stall_cyc/span:.1f}% (Act {100.0*s['stall_act']/span:.1f}%, Wgt {100.0*s['stall_wgt']/span:.1f}%, DB {100.0*s['stall_db']/span:.1f}%, Store {100.0*s['stall_store']/span:.1f}%)")
    print(f"  4-Bank SRAM: IFM {100.0*s['sram_ifm']/span:.1f}% | OFM {100.0*s['sram_ofm']/span:.1f}% | WGT {100.0*s['sram_wgt']/span:.1f}% | PARAM {100.0*s['sram_param']/span:.1f}%")

    top_layers = sorted(trace["layers"], key=lambda x: x["dur"], reverse=True)[:5]
    if top_layers:
        print("  Top Layers :")
        for ly in top_layers:
            share = 100.0 * ly["dur"] / span
            mutil = 100.0 * ly["mac_ops"] / max(1.0, 64.0 * ly["dur"])
            ov = 100.0 * ly["overlap_cyc"] / max(1, ly["dur"])
            print(f"    {ly['label']:24s} {ly['dur']:10,d} cyc ({share:5.1f}%) | MAC {mutil:5.1f}% | Overlap {ov:5.1f}%")


def parse_window_arg(win: Optional[str]) -> Optional[Tuple[int, int]]:
    if not win:
        return None
    parts = win.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid --window '{win}', expected START:END (in relative cycles)")
    return (int(parts[0]), int(parts[1]))


def cmd_build(args: argparse.Namespace) -> int:
    win = parse_window_arg(args.window)
    trace = parse_owtr(
        args.trace,
        meta_path=args.meta,
        title=args.title,
        max_events_per_track=args.max_events,
        cycle_window=win,
        gap_merge=args.gap_merge,
    )
    print_summary(trace)

    if args.html:
        sz = build_standalone_html(trace, args.html)
        print(f"  Wrote standalone HTML -> {args.html} ({sz / 1024:.1f} KB)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(trace, f, separators=(",", ":"))
        print(f"  Wrote viewer JSON     -> {args.json} ({os.path.getsize(args.json) / 1024:.1f} KB)")
    if args.perfetto:
        n_ev = export_perfetto_json(trace, args.perfetto)
        print(f"  Wrote Perfetto JSON   -> {args.perfetto} ({n_ev:,} events, {os.path.getsize(args.perfetto) / 1024:.1f} KB)")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory() as td:
        owtr = args.owtr or os.path.join(td, "owlet_demo.owtr")
        generate_demo_owtr(owtr, dma_bus_width=args.dma_bus_width, freq_mhz=args.freq_mhz)
        trace = parse_owtr(owtr, title="Owlet NPU Synthetic 6-Layer Demo (128-bit DDR4)")
        print_summary(trace)
        if args.html:
            sz = build_standalone_html(trace, args.html)
            print(f"  Wrote standalone HTML -> {args.html} ({sz / 1024:.1f} KB)")
        if args.perfetto:
            n_ev = export_perfetto_json(trace, args.perfetto)
            print(f"  Wrote Perfetto JSON   -> {args.perfetto} ({n_ev:,} events)")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    win = parse_window_arg(args.window)
    trace = parse_owtr(
        args.trace,
        meta_path=args.meta,
        title=args.title,
        max_events_per_track=args.max_events,
        cycle_window=win,
        gap_merge=args.gap_merge,
    )
    print_summary(trace)

    with tempfile.TemporaryDirectory() as td:
        html_path = os.path.join(td, "index.html")
        build_standalone_html(trace, html_path)
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=td)
        socketserver.TCPServer.allow_reuse_address = True
        with socketserver.TCPServer((args.host, args.port), handler) as httpd:
            print(f"\n[Owlet Visual Profiler] Serving at http://{args.host}:{args.port}/ (Ctrl+C to stop)")
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                print("\nStopped.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="owlet_profiler.py",
        description="Owlet Visual Profiler — NVVP-style hardware timeline profiler",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Parse .owtr hardware trace and build HTML / JSON / Perfetto outputs")
    p_build.add_argument("--trace", required=True, help="Input binary .owtr trace captured from Verilator SoC")
    p_build.add_argument("--meta", default=None, help="Optional metadata.json for layer tensor shapes/names")
    p_build.add_argument("--title", default=None, help="Report title shown in viewer toolbar")
    p_build.add_argument("--html", default="owlet_profile.html", help="Output standalone offline HTML path")
    p_build.add_argument("--json", default=None, help="Optional viewer JSON output path")
    p_build.add_argument("--perfetto", default=None, help="Optional Perfetto / Chrome Trace JSON output path")
    p_build.add_argument("--window", default=None, help="Optional relative cycle window START:END for cycle-exact zoom")
    p_build.add_argument("--max-events", type=int, default=25000, help="Max RLE events per track in HTML/JSON (default 25000)")
    p_build.add_argument("--gap-merge", type=int, default=0, help="Coalesce same-state micro-gaps <= N cycles (default 0)")
    p_build.set_defaults(func=cmd_build)

    p_demo = sub.add_parser("demo", help="Generate a synthetic 6-layer demo trace & standalone HTML report")
    p_demo.add_argument("--html", default="owlet_demo_profile.html", help="Output standalone HTML path")
    p_demo.add_argument("--perfetto", default=None, help="Optional Perfetto JSON output path")
    p_demo.add_argument("--owtr", default=None, help="Optional output path to keep generated .owtr binary")
    p_demo.add_argument("--dma-bus-width", type=int, default=128, choices=[32, 64, 128])
    p_demo.add_argument("--freq-mhz", type=int, default=200)
    p_demo.set_defaults(func=cmd_demo)

    p_serve = sub.add_parser("serve", help="Start a local HTTP server to view an .owtr trace in browser")
    p_serve.add_argument("--trace", required=True, help="Input binary .owtr trace")
    p_serve.add_argument("--meta", default=None, help="Optional metadata.json")
    p_serve.add_argument("--title", default=None, help="Report title")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--window", default=None)
    p_serve.add_argument("--max-events", type=int, default=25000)
    p_serve.add_argument("--gap-merge", type=int, default=0)
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
