#!/usr/bin/env python3
"""
Unit tests for Owlet Visual Profiler (binary .owtr roundtrip, RLE coalescing,
cycle window slicing, Perfetto export, and standalone HTML bundling).

SPDX-License-Identifier: Apache-2.0
"""

import json
import os
import sys
import tempfile
import unittest

PROFILER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROFILER_DIR not in sys.path:
    sys.path.insert(0, PROFILER_DIR)

from core.demo_synth import generate_demo_owtr
from core.perfetto_export import export_perfetto_json
from core.trace_parser import parse_owtr, _merge_rle_track, _cap_track_events
from core.trace_schema import TRK_MAC, TRK_DMA_RD, TRK_SRAM_WGT
from owlet_profiler import build_standalone_html


class TestOwletProfiler(unittest.TestCase):
    def test_rle_merge_and_cap(self):
        evs = [(10, 5, 1, 0), (16, 4, 1, 0), (30, 5, 1, 0), (35, 5, 2, 0)]
        merged = _merge_rle_track(evs, gap_merge=1)
        self.assertEqual(merged, [(10, 10, 1, 0), (30, 5, 1, 0), (35, 5, 2, 0)])

        many = [(i * 4, 2, 1, 0) for i in range(500)]
        capped, gap, truncated, exact_end = _cap_track_events(many, max_per_track=50)
        self.assertEqual(len(capped), 50)
        self.assertTrue(truncated)
        self.assertLessEqual(gap, 1)
        self.assertEqual(capped[0][0], 0)
        self.assertEqual(exact_end, capped[-1][0] + capped[-1][1])

    def test_demo_roundtrip_html_and_perfetto(self):
        with tempfile.TemporaryDirectory() as td:
            owtr = os.path.join(td, "demo.owtr")
            html = os.path.join(td, "demo.html")
            perf = os.path.join(td, "demo.perfetto.json")

            generate_demo_owtr(owtr, dma_bus_width=128, freq_mhz=200)
            self.assertTrue(os.path.isfile(owtr))

            trace = parse_owtr(owtr, title="UnitTest Demo")
            self.assertEqual(trace["meta"]["num_layers"], 6)
            self.assertGreater(trace["meta"]["total_cycles"], 10000)
            self.assertGreater(trace["summary"]["mac_ops"], 0)
            self.assertGreater(trace["summary"]["overlap"], 0)
            self.assertGreater(len(trace["tracks"][str(TRK_MAC)]), 0)
            self.assertGreater(len(trace["tracks"][str(TRK_DMA_RD)]), 0)
            self.assertGreater(len(trace["tracks"][str(TRK_SRAM_WGT)]), 0)

            # Sub-window slicing
            win_trace = parse_owtr(owtr, cycle_window=(500, 4500))
            self.assertEqual(win_trace["meta"]["total_cycles"], 4000)
            self.assertGreaterEqual(len(win_trace["layers"]), 1)

            # Standalone HTML bundling
            sz = build_standalone_html(trace, html)
            self.assertGreater(sz, 15000)
            with open(html, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("window.__OWLET_EMBEDDED_TRACE__ =", content)
            self.assertIn("OwletTimeline", content)
            self.assertNotIn("<!--INLINE_CSS-->", content)
            self.assertNotIn("<!--INLINE_JS-->", content)

            # Perfetto JSON export
            n_ev = export_perfetto_json(trace, perf)
            self.assertGreater(n_ev, 50)
            with open(perf, "r", encoding="utf-8") as f:
                pdata = json.load(f)
            self.assertIn("traceEvents", pdata)
            self.assertEqual(len(pdata["traceEvents"]), n_ev)


if __name__ == "__main__":
    unittest.main()
