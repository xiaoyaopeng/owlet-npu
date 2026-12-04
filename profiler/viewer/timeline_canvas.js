/**
 * Owlet Visual Profiler — High-Performance Interactive Timeline Canvas Engine
 *
 * Implements NVIDIA Visual Profiler (nvvp) / Nsight Systems style multi-track
 * hardware timeline visualization with:
 *   - Collapsible swimlane groups (Control, Compute, External DMA/DDR, 4-Bank SRAM)
 *   - Smooth cursor-anchored zoom from full network (10^7+ cycles) down to 1 clock cycle
 *   - Panning, Shift-drag range measurement, double-click layer zoom, and global minimap
 *   - Automatic LOD switching: CounterBin density heatmaps at macro scale -> exact RLE blocks on zoom
 *   - Continuous counter tracks (MAC Utilization %, DDR Read/Write Bandwidth GB/s)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

(function (global) {
  "use strict";

  const LABEL_W = 230;
  const RULER_H = 28;
  const GROUP_H = 22;
  const TRACK_H = 24;
  const LAYER_TRACK_H = 28;
  const COUNTER_H = 38;
  const MIN_SPAN = 16; // minimum visible window = 16 clock cycles

  function fmtCycles(c) {
    if (c >= 1e6) return (c / 1e6).toFixed(2) + "M";
    if (c >= 1e3) return (c / 1e3).toFixed(1) + "k";
    return Math.round(c).toString();
  }

  function fmtTimeUs(cycles, freqMhz) {
    const us = cycles / freqMhz;
    if (us >= 1000) return (us / 1000).toFixed(3) + " ms";
    if (us >= 1) return us.toFixed(2) + " us";
    return (us * 1000).toFixed(1) + " ns";
  }

  function fmtNum(n) {
    return Math.round(n).toLocaleString("en-US");
  }

  function niceStep(rawStep) {
    const pow = Math.pow(10, Math.floor(Math.log10(Math.max(1e-9, rawStep))));
    const norm = rawStep / pow;
    if (norm <= 1) return pow;
    if (norm <= 2) return 2 * pow;
    if (norm <= 5) return 5 * pow;
    return 10 * pow;
  }

  // Binary search: first index i where arr[i * stride] + arr[i * stride + 1] > target
  function lowerBoundEvents(flat, target) {
    let lo = 0;
    let hi = (flat.length / 4) | 0;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      const end = flat[mid * 4] + flat[mid * 4 + 1];
      if (end <= target) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  function lowerBoundBins(tArr, durArr, target) {
    let lo = 0;
    let hi = tArr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (tArr[mid] + durArr[mid] <= target) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  class OwletTimeline {
    constructor(canvas, minimapCanvas, tooltipEl, callbacks) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.mini = minimapCanvas;
      this.mctx = minimapCanvas.getContext("2d");
      this.tooltip = tooltipEl;
      this.cb = callbacks || {};

      this.trace = null;
      this.freqMhz = 200;
      this.viewStart = 0;
      this.viewEnd = 1000;
      this.totalStart = 0;
      this.totalEnd = 1000;
      this.scrollY = 0;
      this.contentHeight = 400;

      this.collapsedGroups = new Set();
      this.rows = []; // flattened visible row descriptors

      this.mode = "pan"; // "pan" | "measure"
      this.selection = null; // { start, end }
      this.selectedEvent = null;
      this.hovered = null;
      this.mouseX = -1;
      this.mouseY = -1;

      this.dragging = false;
      this.dragKind = null; // "pan" | "measure" | "minimap"
      this.dragStartX = 0;
      this.dragAnchorStart = 0;
      this.dragAnchorEnd = 0;
      this.dragMoved = false;

      this._bindEvents();
      this._resizeObserver = new ResizeObserver(() => this.resize());
      this._resizeObserver.observe(this.canvas.parentElement);
    }

    setTrace(trace) {
      this.trace = trace;
      this.freqMhz = (trace.meta && trace.meta.freq_mhz) || 200;
      this.totalStart = trace.meta.start_cycle || 0;
      this.totalEnd = Math.max(this.totalStart + 100, trace.meta.end_cycle || trace.meta.total_cycles || 1000);
      this.viewStart = this.totalStart;
      this.viewEnd = this.totalEnd;
      this.scrollY = 0;
      this.selection = null;
      this.selectedEvent = null;
      this._rebuildRows();
      this.resize();
      if (this.cb.onViewChange) this.cb.onViewChange(this.viewStart, this.viewEnd);
      if (this.cb.onSelectionChange) this.cb.onSelectionChange(null, null);
    }

    setFreqMhz(mhz) {
      this.freqMhz = mhz;
      this.render();
      if (this.cb.onViewChange) this.cb.onViewChange(this.viewStart, this.viewEnd);
    }

    setMode(mode) {
      this.mode = mode;
      this.canvas.classList.toggle("measuring", mode === "measure");
    }

    fitAll() {
      this.setView(this.totalStart, this.totalEnd);
    }

    zoomBy(factor, anchorFrac) {
      const span = this.viewEnd - this.viewStart;
      const frac = anchorFrac == null ? 0.5 : Math.max(0, Math.min(1, anchorFrac));
      const anchor = this.viewStart + span * frac;
      const totalSpan = this.totalEnd - this.totalStart;
      const newSpan = Math.max(MIN_SPAN, Math.min(totalSpan, span * factor));
      let ns = anchor - newSpan * frac;
      let ne = ns + newSpan;
      if (ns < this.totalStart) {
        ns = this.totalStart;
        ne = ns + newSpan;
      }
      if (ne > this.totalEnd) {
        ne = this.totalEnd;
        ns = Math.max(this.totalStart, ne - newSpan);
      }
      this.setView(ns, ne);
    }

    panByFrac(frac) {
      const span = this.viewEnd - this.viewStart;
      const delta = span * frac;
      let ns = this.viewStart + delta;
      let ne = this.viewEnd + delta;
      if (ns < this.totalStart) {
        ns = this.totalStart;
        ne = ns + span;
      }
      if (ne > this.totalEnd) {
        ne = this.totalEnd;
        ns = Math.max(this.totalStart, ne - span);
      }
      this.setView(ns, ne);
    }

    focusRange(start, end, padFrac) {
      const pf = padFrac == null ? 0.08 : padFrac;
      const dur = Math.max(MIN_SPAN, end - start);
      const pad = dur * pf;
      const ns = Math.max(this.totalStart, start - pad);
      const ne = Math.min(this.totalEnd, end + pad);
      this.setView(ns, ne);
      this.selection = { start, end };
      this.render();
      if (this.cb.onSelectionChange) this.cb.onSelectionChange(this.selection, this.selectedEvent);
    }

    clearSelection() {
      this.selection = null;
      this.selectedEvent = null;
      this.render();
      if (this.cb.onSelectionChange) this.cb.onSelectionChange(null, null);
    }

    setView(ns, ne) {
      this.viewStart = Math.max(this.totalStart, ns);
      this.viewEnd = Math.min(this.totalEnd, Math.max(this.viewStart + MIN_SPAN, ne));
      this.render();
      if (this.cb.onViewChange) this.cb.onViewChange(this.viewStart, this.viewEnd);
    }

    _rebuildRows() {
      this.rows = [];
      if (!this.trace) return;
      const schema = this.trace.schema;
      let y = 0;
      for (const grp of schema.groups) {
        const collapsed = this.collapsedGroups.has(grp.id);
        this.rows.push({ kind: "group", id: grp.id, name: grp.name, color: grp.color, collapsed, y, h: GROUP_H });
        y += GROUP_H;
        if (collapsed) continue;
        for (const item of grp.tracks) {
          if (item === "layers") {
            this.rows.push({ kind: "layers", id: "layers", name: "Layers / Operators", y, h: LAYER_TRACK_H });
            y += LAYER_TRACK_H;
          } else if (item === "counter_mac") {
            this.rows.push({ kind: "counter_mac", id: "counter_mac", name: "MAC Utilization (%)", y, h: COUNTER_H });
            y += COUNTER_H;
          } else if (item === "counter_ddr") {
            this.rows.push({ kind: "counter_ddr", id: "counter_ddr", name: "DDR Bandwidth (GB/s)", y, h: COUNTER_H });
            y += COUNTER_H;
          } else {
            const tdef = schema.tracks[String(item)];
            if (tdef) {
              this.rows.push({ kind: "track", trackId: item, tdef, name: tdef.name, y, h: TRACK_H });
              y += TRACK_H;
            }
          }
        }
      }
      this.contentHeight = y + 12;
      this._clampScroll();
    }

    _clampScroll() {
      const viewH = Math.max(100, this.canvas.clientHeight - RULER_H);
      const maxScroll = Math.max(0, this.contentHeight - viewH);
      this.scrollY = Math.max(0, Math.min(maxScroll, this.scrollY));
      this._updateScrollbar(viewH, maxScroll);
    }

    _updateScrollbar(viewH, maxScroll) {
      const thumb = document.getElementById("vscroll-thumb");
      if (!thumb) return;
      if (maxScroll <= 0) {
        thumb.style.display = "none";
        return;
      }
      thumb.style.display = "block";
      const ratio = viewH / this.contentHeight;
      const thumbH = Math.max(24, viewH * ratio);
      const top = (this.scrollY / maxScroll) * (viewH - thumbH);
      thumb.style.height = thumbH + "px";
      thumb.style.top = top + "px";
    }

    resize() {
      const dpr = window.devicePixelRatio || 1;
      const w = this.canvas.parentElement.clientWidth;
      const h = this.canvas.parentElement.clientHeight;
      this.canvas.width = Math.max(1, Math.floor(w * dpr));
      this.canvas.height = Math.max(1, Math.floor(h * dpr));
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const mw = this.mini.clientWidth;
      const mh = this.mini.clientHeight;
      this.mini.width = Math.max(1, Math.floor(mw * dpr));
      this.mini.height = Math.max(1, Math.floor(mh * dpr));
      this.mctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      this._clampScroll();
      this.render();
    }

    _xToCycle(x) {
      const plotW = Math.max(1, this.canvas.clientWidth - LABEL_W);
      const frac = (x - LABEL_W) / plotW;
      return this.viewStart + frac * (this.viewEnd - this.viewStart);
    }

    _cycleToX(cyc) {
      const plotW = Math.max(1, this.canvas.clientWidth - LABEL_W);
      return LABEL_W + ((cyc - this.viewStart) / (this.viewEnd - this.viewStart)) * plotW;
    }

    _hitRow(y) {
      if (y < RULER_H) return null;
      const cy = y - RULER_H + this.scrollY;
      for (const r of this.rows) {
        if (cy >= r.y && cy < r.y + r.h) return r;
      }
      return null;
    }

    _hitTest(x, y) {
      if (!this.trace || x < LABEL_W || y < RULER_H) return null;
      const row = this._hitRow(y);
      if (!row || row.kind === "group") return null;
      const cyc = this._xToCycle(x);

      if (row.kind === "layers") {
        for (const ly of this.trace.layers) {
          if (cyc >= ly.start && cyc <= ly.start + ly.dur) {
            return { kind: "layer", row, layer: ly };
          }
        }
        return null;
      }

      if (row.kind === "counter_mac" || row.kind === "counter_ddr") {
        const bins = this.trace.bins;
        const idx = lowerBoundBins(bins.t, bins.dur, cyc);
        if (idx < bins.t.length && cyc >= bins.t[idx] && cyc <= bins.t[idx] + bins.dur[idx]) {
          return { kind: row.kind, row, binIdx: idx };
        }
        return null;
      }

      if (row.kind === "track") {
        const flat = this.trace.tracks[String(row.trackId)] || [];
        const plotW = Math.max(1, this.canvas.clientWidth - LABEL_W);
        const tolCyc = ((this.viewEnd - this.viewStart) / plotW) * 3.0;
        let idx = lowerBoundEvents(flat, cyc - tolCyc);
        let best = null;
        for (let k = idx; k < (flat.length / 4) && k < idx + 8; k++) {
          const s = flat[k * 4];
          const d = flat[k * 4 + 1];
          const st = flat[k * 4 + 2];
          const lseq = flat[k * 4 + 3];
          if (s > cyc + tolCyc) break;
          if (cyc >= s - tolCyc && cyc <= s + d + tolCyc) {
            best = { kind: "event", row, start: s, dur: d, stateId: st, layerSeq: lseq };
            if (cyc >= s && cyc <= s + d) break;
          }
        }
        if (best) return best;

        // Fallback to bin summary hover when zoomed out
        const bins = this.trace.bins;
        const bi = lowerBoundBins(bins.t, bins.dur, cyc);
        if (bi < bins.t.length && cyc >= bins.t[bi] && cyc <= bins.t[bi] + bins.dur[bi]) {
          return { kind: "bin_track", row, binIdx: bi };
        }
      }
      return null;
    }

    _updateTooltip(hit, clientX, clientY) {
      if (!hit || !this.trace) {
        this.tooltip.style.display = "none";
        return;
      }
      let html = "";
      const f = this.freqMhz;
      if (hit.kind === "layer") {
        const ly = hit.layer;
        const col = this.trace.schema.op_colors[String(ly.op_type)] || "#38bdf8";
        const macPct = (100 * ly.mac_ops / Math.max(1, 64 * ly.dur)).toFixed(1);
        const ovPct = (100 * ly.overlap_cyc / Math.max(1, ly.dur)).toFixed(1);
        html = `
          <div class="tt-head"><span class="tt-swatch" style="background:${col}"></span>${ly.label} [${ly.dtype}]</div>
          ${ly.shape ? `<div class="tt-row"><span class="tt-k">Shape</span><span class="tt-v">${ly.shape}</span></div>` : ""}
          <div class="tt-row"><span class="tt-k">Range</span><span class="tt-v">${fmtNum(ly.start)} .. ${fmtNum(ly.start + ly.dur)} cyc</span></div>
          <div class="tt-row"><span class="tt-k">Duration</span><span class="tt-v">${fmtNum(ly.dur)} cyc (${fmtTimeUs(ly.dur, f)})</span></div>
          <div class="tt-row"><span class="tt-k">MAC Util / Overlap</span><span class="tt-v">${macPct}% / ${ovPct}%</span></div>
          <div class="tt-row"><span class="tt-k">DDR Rd / Wr</span><span class="tt-v">${(ly.ddr_rd_bytes/1024).toFixed(1)} KB / ${(ly.ddr_wr_bytes/1024).toFixed(1)} KB</span></div>
          <div style="color:#8b949e;font-size:10px;margin-top:4px;">Double-click to zoom to layer</div>`;
      } else if (hit.kind === "event") {
        const stInfo = (hit.row.tdef.states[hit.stateId]) || { name: "State " + hit.stateId, color: "#94a3b8" };
        const ly = hit.layerSeq >= 0 && hit.layerSeq < this.trace.layers.length ? this.trace.layers[hit.layerSeq] : null;
        html = `
          <div class="tt-head"><span class="tt-swatch" style="background:${stInfo.color}"></span>${hit.row.name}: ${stInfo.name}</div>
          ${ly ? `<div class="tt-row"><span class="tt-k">Layer</span><span class="tt-v">${ly.label}</span></div>` : ""}
          <div class="tt-row"><span class="tt-k">Start</span><span class="tt-v">${fmtNum(hit.start)} cyc (${fmtTimeUs(hit.start, f)})</span></div>
          <div class="tt-row"><span class="tt-k">Duration</span><span class="tt-v">${fmtNum(hit.dur)} cyc (${fmtTimeUs(hit.dur, f)})</span></div>`;
      } else if (hit.kind === "counter_mac") {
        const b = this.trace.bins;
        const i = hit.binIdx;
        const cyc = Math.max(1, b.dur[i]);
        const util = (100 * b.mac_lanes[i] / (64 * cyc)).toFixed(1);
        const act = (100 * b.mac_act[i] / cyc).toFixed(1);
        const ov = (100 * b.overlap[i] / cyc).toFixed(1);
        html = `
          <div class="tt-head"><span class="tt-swatch" style="background:#22c55e"></span>MAC Utilization Window</div>
          <div class="tt-row"><span class="tt-k">Cycle</span><span class="tt-v">${fmtNum(b.t[i])} (+${cyc})</span></div>
          <div class="tt-row"><span class="tt-k">Peak-64 MAC Util</span><span class="tt-v">${util}%</span></div>
          <div class="tt-row"><span class="tt-k">MAC Active / Overlap</span><span class="tt-v">${act}% / ${ov}%</span></div>`;
      } else if (hit.kind === "counter_ddr") {
        const b = this.trace.bins;
        const i = hit.binIdx;
        const cyc = Math.max(1, b.dur[i]);
        const bpb = (this.trace.meta.dma_bus_width || 128) / 8;
        const rdG = ((b.ddr_rd[i] * bpb * f) / (cyc * 1000)).toFixed(2);
        const wrG = ((b.ddr_wr[i] * bpb * f) / (cyc * 1000)).toFixed(2);
        const wtP = (100 * b.ddr_wait[i] / cyc).toFixed(1);
        html = `
          <div class="tt-head"><span class="tt-swatch" style="background:#38bdf8"></span>DDR Bandwidth Window</div>
          <div class="tt-row"><span class="tt-k">Cycle</span><span class="tt-v">${fmtNum(b.t[i])} (+${cyc})</span></div>
          <div class="tt-row"><span class="tt-k">Read / Write BW</span><span class="tt-v">${rdG} / ${wrG} GB/s</span></div>
          <div class="tt-row"><span class="tt-k">Bus Wait Cycles</span><span class="tt-v">${wtP}%</span></div>`;
      } else if (hit.kind === "bin_track") {
        const b = this.trace.bins;
        const i = hit.binIdx;
        const cyc = Math.max(1, b.dur[i]);
        const pct = this._binDensityForTrack(hit.row.trackId, i);
        html = `
          <div class="tt-head"><span class="tt-swatch" style="background:#64748b"></span>${hit.row.name} (Aggregated)</div>
          <div class="tt-row"><span class="tt-k">Window</span><span class="tt-v">${fmtNum(b.t[i])} .. ${fmtNum(b.t[i] + cyc)} cyc</span></div>
          <div class="tt-row"><span class="tt-k">Activity Density</span><span class="tt-v">${(pct * 100).toFixed(1)}%</span></div>
          <div style="color:#8b949e;font-size:10px;margin-top:4px;">Scroll wheel to zoom in for exact cycles</div>`;
      }

      this.tooltip.innerHTML = html;
      this.tooltip.style.display = "block";
      const tw = this.tooltip.offsetWidth;
      const th = this.tooltip.offsetHeight;
      let left = clientX + 14;
      let top = clientY + 14;
      if (left + tw > window.innerWidth - 8) left = clientX - tw - 12;
      if (top + th > window.innerHeight - 8) top = clientY - th - 12;
      this.tooltip.style.left = Math.max(6, left) + "px";
      this.tooltip.style.top = Math.max(6, top) + "px";
    }

    _binDensityForTrack(tid, i) {
      const b = this.trace.bins;
      const cyc = Math.max(1, b.dur[i]);
      switch (tid) {
        case 0: return b.cmdq[i] / cyc;
        case 1: return (b.mac_act[i] + b.mac_idle[i]) / cyc;
        case 2: return b.ppu[i] / cyc;
        case 3: return (b.st_act[i] + b.st_wgt[i] + b.st_db[i] + b.st_store[i]) / cyc;
        case 4: return (b.dma_wgt[i] + b.dma_ifm[i] + b.dma_prm[i] + b.dma_oth[i]) / cyc;
        case 5: return b.dma_wr[i] / cyc;
        case 6: return (b.ddr_rd[i] + b.ddr_wr[i] + b.ddr_wait[i]) / cyc;
        case 7: return b.s_ifm[i] / cyc;
        case 8: return b.s_ofm[i] / cyc;
        case 9: return b.s_wgt[i] / cyc;
        case 10: return b.s_prm[i] / cyc;
        default: return 0;
      }
    }

    _binDominantColor(tid, i) {
      const b = this.trace.bins;
      const tdef = this.trace.schema.tracks[String(tid)];
      if (!tdef) return "#64748b";
      if (tid === 1) return b.mac_act[i] >= b.mac_idle[i] ? tdef.states[1].color : tdef.states[2].color;
      if (tid === 3) {
        const vals = [b.st_act[i], b.st_wgt[i], b.st_db[i], b.st_store[i]];
        let best = 0;
        for (let k = 1; k < 4; k++) if (vals[k] > vals[best]) best = k;
        return tdef.states[best + 1].color;
      }
      if (tid === 4) {
        const vals = [b.dma_wgt[i], b.dma_ifm[i], b.dma_prm[i], b.dma_oth[i]];
        let best = 0;
        for (let k = 1; k < 4; k++) if (vals[k] > vals[best]) best = k;
        return tdef.states[best + 1].color;
      }
      if (tid === 6) {
        if (b.ddr_rd[i] >= b.ddr_wr[i] && b.ddr_rd[i] >= b.ddr_wait[i]) return tdef.states[1].color;
        if (b.ddr_wr[i] >= b.ddr_wait[i]) return tdef.states[2].color;
        return tdef.states[3].color;
      }
      const firstKey = Object.keys(tdef.states)[0];
      return tdef.states[firstKey].color;
    }

    render() {
      if (!this.trace) return;
      this._renderMain();
      this._renderMinimap();
    }

    _renderMinimap() {
      const ctx = this.mctx;
      const w = this.mini.clientWidth;
      const h = this.mini.clientHeight;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#0b0f15";
      ctx.fillRect(0, 0, w, h);

      const bins = this.trace.bins;
      const n = bins.t.length;
      const span = Math.max(1, this.totalEnd - this.totalStart);
      if (n > 0) {
        for (let i = 0; i < n; i++) {
          const x0 = ((bins.t[i] - this.totalStart) / span) * w;
          const x1 = ((bins.t[i] + bins.dur[i] - this.totalStart) / span) * w;
          const bw = Math.max(1, x1 - x0);
          const cyc = Math.max(1, bins.dur[i]);
          const macFrac = Math.min(1, bins.mac_lanes[i] / (64 * cyc));
          const dmaFrac = Math.min(1, (bins.dma_wgt[i] + bins.dma_ifm[i] + bins.dma_prm[i] + bins.dma_wr[i]) / cyc);

          if (macFrac > 0.01) {
            const mh = macFrac * (h * 0.48);
            ctx.fillStyle = "rgba(34, 197, 94, 0.75)";
            ctx.fillRect(x0, h * 0.5 - mh, bw, mh);
          }
          if (dmaFrac > 0.01) {
            const dh = dmaFrac * (h * 0.45);
            ctx.fillStyle = "rgba(56, 189, 248, 0.7)";
            ctx.fillRect(x0, h * 0.5, bw, dh);
          }
        }
      }

      // Draw current viewport highlight box
      const vx0 = ((this.viewStart - this.totalStart) / span) * w;
      const vx1 = ((this.viewEnd - this.totalStart) / span) * w;
      ctx.fillStyle = "rgba(0, 0, 0, 0.55)";
      ctx.fillRect(0, 0, vx0, h);
      ctx.fillRect(vx1, 0, w - vx1, h);

      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(vx0 + 0.5, 1, Math.max(4, vx1 - vx0), h - 2);
    }

    _renderMain() {
      const ctx = this.ctx;
      const W = this.canvas.clientWidth;
      const H = this.canvas.clientHeight;
      const plotW = Math.max(1, W - LABEL_W);
      const span = this.viewEnd - this.viewStart;
      const pxPerCyc = plotW / span;

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "#0d1117";
      ctx.fillRect(0, 0, W, H);

      // ─── 1. Time Ruler & Vertical Grid ───
      ctx.fillStyle = "#161b22";
      ctx.fillRect(0, 0, W, RULER_H);
      ctx.strokeStyle = "#30363d";
      ctx.beginPath();
      ctx.moveTo(0, RULER_H - 0.5);
      ctx.lineTo(W, RULER_H - 0.5);
      ctx.stroke();

      // Header label area
      ctx.fillStyle = "#8b949e";
      ctx.font = "600 10.5px " + getComputedStyle(document.body).fontFamily;
      ctx.fillText("HARDWARE TRACKS", 10, 17);

      const targetTicks = Math.max(4, Math.floor(plotW / 120));
      const step = niceStep(span / targetTicks);
      const firstTick = Math.ceil(this.viewStart / step) * step;

      ctx.font = "10px ui-monospace, monospace";
      for (let t = firstTick; t <= this.viewEnd; t += step) {
        const x = Math.round(LABEL_W + (t - this.viewStart) * pxPerCyc) + 0.5;
        if (x < LABEL_W || x > W) continue;
        // Grid line across rows
        ctx.strokeStyle = "rgba(48, 54, 61, 0.45)";
        ctx.beginPath();
        ctx.moveTo(x, RULER_H);
        ctx.lineTo(x, H);
        ctx.stroke();
        // Tick mark
        ctx.strokeStyle = "#6e7681";
        ctx.beginPath();
        ctx.moveTo(x, RULER_H - 6);
        ctx.lineTo(x, RULER_H);
        ctx.stroke();
        // Label: cycles + time
        ctx.fillStyle = "#c9d1d9";
        ctx.fillText(fmtCycles(t) + "c", x + 3, 11);
        ctx.fillStyle = "#8b949e";
        ctx.fillText(fmtTimeUs(t, this.freqMhz), x + 3, 23);
      }

      // ─── 2. Rows (clipped below ruler) ───
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, RULER_H, W, H - RULER_H);
      ctx.clip();

      const bins = this.trace.bins;
      const binCycles = this.trace.meta.bin_cycles || 1024;
      const useMacroBins = (bins.t.length > 0) && (binCycles * pxPerCyc < 1.8);

      for (const row of this.rows) {
        const ry = RULER_H + row.y - this.scrollY;
        if (ry + row.h < RULER_H || ry > H) continue;

        if (row.kind === "group") {
          ctx.fillStyle = "#161b22";
          ctx.fillRect(0, ry, W, row.h);
          ctx.fillStyle = row.color;
          ctx.fillRect(0, ry, 3, row.h);
          ctx.strokeStyle = "#21262d";
          ctx.beginPath();
          ctx.moveTo(0, ry + row.h - 0.5);
          ctx.lineTo(W, ry + row.h - 0.5);
          ctx.stroke();

          ctx.fillStyle = "#e6edf3";
          ctx.font = "600 11px -apple-system, sans-serif";
          const arrow = row.collapsed ? "▸ " : "▾ ";
          ctx.fillText(arrow + row.name, 10, ry + 15);
          continue;
        }

        // Row background zebra / divider
        ctx.fillStyle = "#11161d";
        ctx.fillRect(0, ry, LABEL_W, row.h);
        ctx.strokeStyle = "#1f242c";
        ctx.beginPath();
        ctx.moveTo(0, ry + row.h - 0.5);
        ctx.lineTo(W, ry + row.h - 0.5);
        ctx.stroke();

        // Row label
        ctx.fillStyle = "#c9d1d9";
        ctx.font = "11px -apple-system, sans-serif";
        ctx.fillText(row.name, 14, ry + Math.floor(row.h * 0.64));

        // Plot content clipped to plot area
        ctx.save();
        ctx.beginPath();
        ctx.rect(LABEL_W, ry, plotW, row.h);
        ctx.clip();

        if (row.kind === "layers") {
          this._drawLayersRow(ctx, ry, row.h, pxPerCyc);
        } else if (row.kind === "counter_mac") {
          this._drawCounterMac(ctx, ry, row.h, pxPerCyc);
        } else if (row.kind === "counter_ddr") {
          this._drawCounterDdr(ctx, ry, row.h, pxPerCyc);
        } else if (row.kind === "track") {
          const flat = this.trace.tracks[String(row.trackId)] || [];
          const tmeta = (this.trace.meta.track_stats && this.trace.meta.track_stats[String(row.trackId)]) || {};
          const exactEnd = tmeta.truncated ? (tmeta.exact_end_cycle || 0) : this.totalEnd;
          // At macro zoom, always use lossless CounterBins (accurate duty cycle height).
          // When zoomed in, draw exact RLE blocks up to exactEnd and CounterBins beyond.
          if (useMacroBins && flat.length / 4 >= 2000) {
            this._drawTrackDensityBins(ctx, row, ry, row.h, pxPerCyc, this.viewStart, this.viewEnd);
          } else {
            if (this.viewStart < exactEnd) {
              this._drawTrackEvents(ctx, row, flat, ry, row.h, pxPerCyc);
            }
            if (tmeta.truncated && this.viewEnd > exactEnd) {
              this._drawTrackDensityBins(ctx, row, ry, row.h, pxPerCyc, Math.max(this.viewStart, exactEnd), this.viewEnd);
              ctx.fillStyle = "rgba(139,148,158,0.55)";
              ctx.font = "9px ui-monospace, monospace";
              const sx = Math.max(LABEL_W + 4, this._cycleToX(exactEnd) + 4);
              if (sx < W - 80) ctx.fillText("bin-summary (use --window for 1c RLE)", sx, ry + 10);
            }
          }
        }
        ctx.restore();
      }

      // ─── 3. Selection Overlay ───
      if (this.selection) {
        const sx0 = Math.max(LABEL_W, this._cycleToX(this.selection.start));
        const sx1 = Math.min(W, this._cycleToX(this.selection.end));
        if (sx1 > sx0) {
          ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
          ctx.fillRect(sx0, RULER_H, sx1 - sx0, H - RULER_H);
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(sx0 + 0.5, RULER_H);
          ctx.lineTo(sx0 + 0.5, H);
          ctx.moveTo(sx1 + 0.5, RULER_H);
          ctx.lineTo(sx1 + 0.5, H);
          ctx.stroke();
        }
      }

      // ─── 4. Crosshair Guide Line ───
      if (this.mouseX >= LABEL_W && this.mouseY >= RULER_H) {
        const mx = Math.round(this.mouseX) + 0.5;
        ctx.strokeStyle = "rgba(230, 237, 243, 0.25)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(mx, RULER_H);
        ctx.lineTo(mx, H);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      ctx.restore();

      // Label / Plot vertical separator
      ctx.strokeStyle = "#30363d";
      ctx.beginPath();
      ctx.moveTo(LABEL_W + 0.5, 0);
      ctx.lineTo(LABEL_W + 0.5, H);
      ctx.stroke();

      // Selection duration badge on ruler
      if (this.selection) {
        const dur = this.selection.end - this.selection.start;
        const sx0 = Math.max(LABEL_W, this._cycleToX(this.selection.start));
        const sx1 = Math.min(W, this._cycleToX(this.selection.end));
        if (sx1 > sx0 + 2) {
          const text = `Δ ${fmtNum(dur)} cyc (${fmtTimeUs(dur, this.freqMhz)})`;
          ctx.font = "600 10px ui-monospace, monospace";
          const tw = ctx.measureText(text).width + 10;
          const bx = Math.max(LABEL_W + 4, Math.min(W - tw - 4, (sx0 + sx1 - tw) / 2));
          ctx.fillStyle = "#0369a1";
          ctx.fillRect(bx, 4, tw, 18);
          ctx.fillStyle = "#f0f9ff";
          ctx.fillText(text, bx + 5, 16);
        }
      }
    }

    _drawLayersRow(ctx, ry, h, pxPerCyc) {
      const layers = this.trace.layers;
      const opColors = this.trace.schema.op_colors;
      const padY = 3;
      const bh = h - padY * 2;
      ctx.font = "600 10.5px ui-monospace, monospace";
      for (let i = 0; i < layers.length; i++) {
        const ly = layers[i];
        if (ly.start + ly.dur < this.viewStart) continue;
        if (ly.start > this.viewEnd) break;
        const x0 = LABEL_W + (ly.start - this.viewStart) * pxPerCyc;
        const w = Math.max(1.5, ly.dur * pxPerCyc);
        ctx.fillStyle = opColors[String(ly.op_type)] || "#4c78a8";
        ctx.fillRect(x0, ry + padY, w, bh);
        if (w >= 4) {
          ctx.strokeStyle = "rgba(13, 17, 23, 0.7)";
          ctx.lineWidth = 1;
          ctx.strokeRect(x0 + 0.5, ry + padY + 0.5, w - 1, bh - 1);
        }
        if (w >= 34) {
          ctx.fillStyle = "#f8fafc";
          const maxChars = Math.floor((w - 8) / 6.3);
          const lbl = ly.label.length > maxChars ? ly.label.slice(0, Math.max(2, maxChars - 1)) + "…" : ly.label;
          ctx.fillText(lbl, x0 + 4, ry + padY + 14);
        }
      }
    }

    _drawTrackEvents(ctx, row, flat, ry, h, pxPerCyc) {
      const states = row.tdef.states;
      const padY = 3;
      const bh = h - padY * 2;
      const n = (flat.length / 4) | 0;
      let i = lowerBoundEvents(flat, this.viewStart);
      ctx.font = "10px ui-monospace, monospace";
      let lastPx = -9999;
      let lastColor = "";
      for (; i < n; i++) {
        const s = flat[i * 4];
        if (s > this.viewEnd) break;
        const d = flat[i * 4 + 1];
        const st = flat[i * 4 + 2];
        const x0 = LABEL_W + (s - this.viewStart) * pxPerCyc;
        const rawW = d * pxPerCyc;
        const stInfo = states[st];
        const col = stInfo ? stInfo.color : "#64748b";
        // Coalesce sub-pixel draws of the same color to keep 60fps
        const px = Math.floor(x0);
        if (rawW < 1.2 && px === lastPx && col === lastColor) continue;
        lastPx = px;
        lastColor = col;

        const w = Math.max(1.2, rawW);
        ctx.fillStyle = col;
        ctx.fillRect(x0, ry + padY, w, bh);
        if (w >= 44 && stInfo) {
          ctx.fillStyle = "#0b0f15";
          const maxChars = Math.floor((w - 6) / 6.1);
          const nm = stInfo.name.length > maxChars ? stInfo.name.slice(0, maxChars - 1) + "…" : stInfo.name;
          ctx.fillText(nm, x0 + 3, ry + padY + 12);
        }
      }
    }

    _drawTrackDensityBins(ctx, row, ry, h, pxPerCyc, clipStart, clipEnd) {
      const b = this.trace.bins;
      const n = b.t.length;
      const padY = 3;
      const maxH = h - padY * 2;
      const cStart = clipStart == null ? this.viewStart : clipStart;
      const cEnd = clipEnd == null ? this.viewEnd : clipEnd;
      let i = lowerBoundBins(b.t, b.dur, cStart);
      for (; i < n; i++) {
        const s = b.t[i];
        if (s > cEnd) break;
        const dens = this._binDensityForTrack(row.trackId, i);
        if (dens <= 0.002) continue;
        const x0 = LABEL_W + (s - this.viewStart) * pxPerCyc;
        const w = Math.max(1.2, b.dur[i] * pxPerCyc);
        const col = this._binDominantColor(row.trackId, i);
        const bh = Math.max(1.5, Math.min(1, dens) * maxH);
        ctx.globalAlpha = 0.45 + 0.55 * Math.min(1, dens);
        ctx.fillStyle = col;
        ctx.fillRect(x0, ry + h - padY - bh, w, bh);
      }
      ctx.globalAlpha = 1.0;
    }

    _drawCounterMac(ctx, ry, h, pxPerCyc) {
      const b = this.trace.bins;
      const n = b.t.length;
      if (n === 0) return;
      const padT = 4, padB = 3;
      const plotH = h - padT - padB;
      // 50% and 100% guides
      ctx.strokeStyle = "rgba(139,148,158,0.18)";
      ctx.beginPath();
      ctx.moveTo(LABEL_W, ry + padT + plotH * 0.5);
      ctx.lineTo(this.canvas.clientWidth, ry + padT + plotH * 0.5);
      ctx.stroke();

      let i = lowerBoundBins(b.t, b.dur, this.viewStart);
      for (; i < n; i++) {
        const s = b.t[i];
        if (s > this.viewEnd) break;
        const cyc = Math.max(1, b.dur[i]);
        const frac = Math.min(1, b.mac_lanes[i] / (64 * cyc));
        if (frac <= 0.002) continue;
        const x0 = LABEL_W + (s - this.viewStart) * pxPerCyc;
        const w = Math.max(1.2, cyc * pxPerCyc);
        const bh = frac * plotH;
        ctx.fillStyle = "rgba(34, 197, 94, 0.72)";
        ctx.fillRect(x0, ry + h - padB - bh, w, bh);
      }
      ctx.fillStyle = "#8b949e";
      ctx.font = "9px ui-monospace, monospace";
      ctx.fillText("100%", LABEL_W + 4, ry + 11);
    }

    _drawCounterDdr(ctx, ry, h, pxPerCyc) {
      const b = this.trace.bins;
      const n = b.t.length;
      if (n === 0) return;
      const padT = 4, padB = 3;
      const plotH = h - padT - padB;
      const bpb = (this.trace.meta.dma_bus_width || 128) / 8;
      const peakGbps = (bpb * this.freqMhz) / 1000.0;

      let i = lowerBoundBins(b.t, b.dur, this.viewStart);
      for (; i < n; i++) {
        const s = b.t[i];
        if (s > this.viewEnd) break;
        const cyc = Math.max(1, b.dur[i]);
        const rdFrac = Math.min(1, b.ddr_rd[i] / cyc);
        const wrFrac = Math.min(1 - rdFrac, b.ddr_wr[i] / cyc);
        const x0 = LABEL_W + (s - this.viewStart) * pxPerCyc;
        const w = Math.max(1.2, cyc * pxPerCyc);
        const rdH = rdFrac * plotH;
        const wrH = wrFrac * plotH;
        if (rdH > 0.2) {
          ctx.fillStyle = "rgba(56, 189, 248, 0.78)";
          ctx.fillRect(x0, ry + h - padB - rdH, w, rdH);
        }
        if (wrH > 0.2) {
          ctx.fillStyle = "rgba(251, 146, 60, 0.85)";
          ctx.fillRect(x0, ry + h - padB - rdH - wrH, w, wrH);
        }
      }
      ctx.fillStyle = "#8b949e";
      ctx.font = "9px ui-monospace, monospace";
      ctx.fillText(peakGbps.toFixed(1) + " GB/s peak", LABEL_W + 4, ry + 11);
    }

    _bindEvents() {
      this.canvas.addEventListener("wheel", (e) => {
        if (!this.trace) return;
        e.preventDefault();
        const rect = this.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        if (x < LABEL_W || e.altKey) {
          // Vertical scroll over labels or with Alt
          this.scrollY += e.deltaY;
          this._clampScroll();
          this.render();
          return;
        }
        const plotW = Math.max(1, this.canvas.clientWidth - LABEL_W);
        const frac = Math.max(0, Math.min(1, (x - LABEL_W) / plotW));
        const factor = e.deltaY < 0 ? 0.78 : 1.28;
        this.zoomBy(factor, frac);
      }, { passive: false });

      this.canvas.addEventListener("mousedown", (e) => {
        if (!this.trace || e.button !== 0) return;
        const rect = this.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;

        // Clicking group header toggles collapse
        if (x < LABEL_W || (y >= RULER_H && this._hitRow(y)?.kind === "group")) {
          const row = this._hitRow(y);
          if (row && row.kind === "group") {
            if (this.collapsedGroups.has(row.id)) this.collapsedGroups.delete(row.id);
            else this.collapsedGroups.add(row.id);
            this._rebuildRows();
            this.render();
            return;
          }
        }
        if (x < LABEL_W) return;

        this.dragging = true;
        this.dragMoved = false;
        this.dragStartX = x;
        this.dragAnchorStart = this.viewStart;
        this.dragAnchorEnd = this.viewEnd;

        if (e.shiftKey || this.mode === "measure") {
          this.dragKind = "measure";
          const c = this._xToCycle(x);
          this.selection = { start: c, end: c };
        } else {
          this.dragKind = "pan";
          this.canvas.classList.add("panning");
        }
      });

      window.addEventListener("mousemove", (e) => {
        if (!this.trace) return;
        const rect = this.canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;

        if (this.dragging) {
          const dx = x - this.dragStartX;
          if (Math.abs(dx) > 3) this.dragMoved = true;
          if (this.dragKind === "pan") {
            const plotW = Math.max(1, this.canvas.clientWidth - LABEL_W);
            const span = this.dragAnchorEnd - this.dragAnchorStart;
            const dCyc = -(dx / plotW) * span;
            let ns = this.dragAnchorStart + dCyc;
            let ne = this.dragAnchorEnd + dCyc;
            if (ns < this.totalStart) { ns = this.totalStart; ne = ns + span; }
            if (ne > this.totalEnd) { ne = this.totalEnd; ns = Math.max(this.totalStart, ne - span); }
            this.setView(ns, ne);
          } else if (this.dragKind === "measure") {
            const c0 = this._xToCycle(this.dragStartX);
            const c1 = Math.max(this.totalStart, Math.min(this.totalEnd, this._xToCycle(x)));
            this.selection = { start: Math.min(c0, c1), end: Math.max(c0, c1) };
            this.render();
            if (this.cb.onSelectionChange) this.cb.onSelectionChange(this.selection, this.selectedEvent);
          } else if (this.dragKind === "minimap") {
            this._panFromMinimap(e.clientX);
          }
          this.tooltip.style.display = "none";
          return;
        }

        if (x >= 0 && x <= rect.width && y >= 0 && y <= rect.height) {
          this.mouseX = x;
          this.mouseY = y;
          const hit = this._hitTest(x, y);
          this.hovered = hit;
          this._updateTooltip(hit, e.clientX, e.clientY);
          this.render();
        } else {
          this.mouseX = -1;
          this.mouseY = -1;
          this.tooltip.style.display = "none";
        }
      });

      window.addEventListener("mouseup", (e) => {
        if (!this.dragging) return;
        const wasMeasure = this.dragKind === "measure";
        const moved = this.dragMoved;
        this.dragging = false;
        this.dragKind = null;
        this.canvas.classList.remove("panning");

        if (wasMeasure && !moved) {
          this.selection = null;
        }
        if (!moved) {
          const rect = this.canvas.getBoundingClientRect();
          const hit = this._hitTest(e.clientX - rect.left, e.clientY - rect.top);
          if (hit) {
            this.selectedEvent = hit;
            if (hit.kind === "layer") {
              this.selection = { start: hit.layer.start, end: hit.layer.start + hit.layer.dur };
            }
            if (this.cb.onSelectionChange) this.cb.onSelectionChange(this.selection, this.selectedEvent);
          }
        }
        this.render();
      });

      this.canvas.addEventListener("dblclick", (e) => {
        if (!this.trace) return;
        const rect = this.canvas.getBoundingClientRect();
        const hit = this._hitTest(e.clientX - rect.left, e.clientY - rect.top);
        if (hit && hit.kind === "layer") {
          this.focusRange(hit.layer.start, hit.layer.start + hit.layer.dur, 0.08);
        } else if (hit && hit.kind === "event") {
          this.focusRange(hit.start, hit.start + hit.dur, 1.5);
        }
      });

      // Minimap drag navigation
      this.mini.addEventListener("mousedown", (e) => {
        if (!this.trace) return;
        this.dragging = true;
        this.dragKind = "minimap";
        this._panFromMinimap(e.clientX);
      });

      // Keyboard navigation (NVVP / Perfetto style)
      window.addEventListener("keydown", (e) => {
        if (!this.trace || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
        if (e.key === "w" || e.key === "W" || e.key === "=" || e.key === "+") this.zoomBy(0.7, 0.5);
        else if (e.key === "s" || e.key === "S" || e.key === "-") this.zoomBy(1.4, 0.5);
        else if (e.key === "a" || e.key === "A" || e.key === "ArrowLeft") this.panByFrac(-0.2);
        else if (e.key === "d" || e.key === "D" || e.key === "ArrowRight") this.panByFrac(0.2);
        else if (e.key === "f" || e.key === "F" || e.key === "0") this.fitAll();
        else if (e.key === "Escape") this.clearSelection();
      });
    }

    _panFromMinimap(clientX) {
      const rect = this.mini.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
      const center = this.totalStart + frac * (this.totalEnd - this.totalStart);
      const span = this.viewEnd - this.viewStart;
      let ns = center - span * 0.5;
      let ne = center + span * 0.5;
      if (ns < this.totalStart) { ns = this.totalStart; ne = ns + span; }
      if (ne > this.totalEnd) { ne = this.totalEnd; ns = Math.max(this.totalStart, ne - span); }
      this.setView(ns, ne);
    }
  }

  global.OwletTimeline = OwletTimeline;
  global.OwletFmt = { fmtCycles, fmtTimeUs, fmtNum };
})(window);
