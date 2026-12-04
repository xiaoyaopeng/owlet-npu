/**
 * Owlet Visual Profiler — Bottom NVVP-Style Properties, Summary & Layer Table Panel
 *
 * Dynamically aggregates metrics over either the full trace or any user-selected
 * time window [start, end], displaying:
 *   - KPI cards (Duration, MAC Util%, Compute-DMA Overlap%, DDR Bandwidth, Stalls)
 *   - Breakdown bars (Compute vs DMA vs Overlap, Stall Attribution, 4-Bank SRAM)
 *   - Sortable, searchable Layer Table (click a row to focus timeline on that layer)
 *   - Track/State Color Legend & Keyboard Shortcuts
 *
 * SPDX-License-Identifier: Apache-2.0
 */

(function (global) {
  "use strict";

  const { fmtNum, fmtTimeUs } = global.OwletFmt;

  function aggregateRange(trace, range) {
    const bins = trace.bins;
    const totalStart = trace.meta.start_cycle || 0;
    const totalEnd = trace.meta.end_cycle || trace.meta.total_cycles || 1;
    const r0 = range ? Math.max(totalStart, range.start) : totalStart;
    const r1 = range ? Math.min(totalEnd, range.end) : totalEnd;
    const span = Math.max(1, r1 - r0);

    const acc = {
      span,
      cycles: 0,
      mac_ops: 0,
      mac_act: 0,
      mac_idle: 0,
      ppu: 0,
      st_act: 0,
      st_wgt: 0,
      st_db: 0,
      st_store: 0,
      dma_wgt: 0,
      dma_ifm: 0,
      dma_prm: 0,
      dma_oth: 0,
      dma_wr: 0,
      ddr_rd: 0,
      ddr_wr: 0,
      ddr_wait: 0,
      overlap: 0,
      s_ifm: 0,
      s_ofm: 0,
      s_wgt: 0,
      s_prm: 0,
      cmdq: 0,
    };

    const n = bins.t.length;
    for (let i = 0; i < n; i++) {
      const bs = bins.t[i];
      const bd = Math.max(1, bins.dur[i]);
      const be = bs + bd;
      if (be <= r0) continue;
      if (bs >= r1) break;
      const ov = Math.min(be, r1) - Math.max(bs, r0);
      if (ov <= 0) continue;
      const w = ov / bd;
      acc.cycles += ov;
      acc.mac_ops += bins.mac_lanes[i] * w;
      acc.mac_act += bins.mac_act[i] * w;
      acc.mac_idle += bins.mac_idle[i] * w;
      acc.ppu += bins.ppu[i] * w;
      acc.st_act += bins.st_act[i] * w;
      acc.st_wgt += bins.st_wgt[i] * w;
      acc.st_db += bins.st_db[i] * w;
      acc.st_store += bins.st_store[i] * w;
      acc.dma_wgt += bins.dma_wgt[i] * w;
      acc.dma_ifm += bins.dma_ifm[i] * w;
      acc.dma_prm += bins.dma_prm[i] * w;
      acc.dma_oth += bins.dma_oth[i] * w;
      acc.dma_wr += bins.dma_wr[i] * w;
      acc.ddr_rd += bins.ddr_rd[i] * w;
      acc.ddr_wr += bins.ddr_wr[i] * w;
      acc.ddr_wait += bins.ddr_wait[i] * w;
      acc.overlap += bins.overlap[i] * w;
      acc.s_ifm += bins.s_ifm[i] * w;
      acc.s_ofm += bins.s_ofm[i] * w;
      acc.s_wgt += bins.s_wgt[i] * w;
      acc.s_prm += bins.s_prm[i] * w;
      acc.cmdq += bins.cmdq[i] * w;
    }
    return acc;
  }

  function barRow(label, pct, color, valText) {
    const p = Math.max(0, Math.min(100, pct));
    return `
      <div class="bar-row">
        <div class="bar-lbl" title="${label}">${label}</div>
        <div class="bar-bg"><div class="bar-fill" style="width:${p.toFixed(1)}%;background:${color}"></div></div>
        <div class="bar-val">${valText}</div>
      </div>`;
  }

  class OwletStatsPanel {
    constructor(bodyEl, scopeBadgeEl, onLayerClick) {
      this.bodyEl = bodyEl;
      this.scopeBadgeEl = scopeBadgeEl;
      this.onLayerClick = onLayerClick;
      this.trace = null;
      this.freqMhz = 200;
      this.activeTab = "summary"; // "summary" | "layers" | "legend"
      this.selection = null;
      this.selectedEvent = null;
      this.sortKey = "seq_id";
      this.sortAsc = true;
      this.searchText = "";
      this.selectedLayerSeq = -1;
    }

    setTrace(trace) {
      this.trace = trace;
      this.freqMhz = (trace.meta && trace.meta.freq_mhz) || 200;
      this.selection = null;
      this.selectedEvent = null;
      this.selectedLayerSeq = -1;
      this.render();
    }

    setFreqMhz(mhz) {
      this.freqMhz = mhz;
      this.render();
    }

    setTab(tab) {
      this.activeTab = tab;
      this.render();
    }

    setSelection(selection, selectedEvent) {
      this.selection = selection;
      this.selectedEvent = selectedEvent;
      if (selectedEvent && selectedEvent.kind === "layer") {
        this.selectedLayerSeq = selectedEvent.layer.seq_id;
      }
      this.render();
    }

    render() {
      if (!this.trace) {
        this.bodyEl.innerHTML = `<div style="color:#8b949e;padding:12px;">No trace loaded. Use "Load Trace JSON" or run owlet_profiler.py.</div>`;
        return;
      }
      if (this.selection) {
        const d = this.selection.end - this.selection.start;
        this.scopeBadgeEl.textContent = `Selection: ${fmtNum(this.selection.start)}..${fmtNum(this.selection.end)} (${fmtNum(d)} cyc / ${fmtTimeUs(d, this.freqMhz)})`;
      } else {
        const d = this.trace.meta.total_cycles;
        this.scopeBadgeEl.textContent = `Full Trace: ${fmtNum(d)} cyc (${fmtTimeUs(d, this.freqMhz)})`;
      }

      if (this.activeTab === "summary") this._renderSummary();
      else if (this.activeTab === "layers") this._renderLayers();
      else if (this.activeTab === "legend") this._renderLegend();
    }

    _renderSummary() {
      const a = aggregateRange(this.trace, this.selection);
      const den = Math.max(1, a.cycles || a.span);
      const f = this.freqMhz;
      const bpb = (this.trace.meta.dma_bus_width || 128) / 8;

      const macUtil = (100 * a.mac_ops) / (64 * den);
      const macActPct = (100 * a.mac_act) / den;
      const dmaRdCyc = a.dma_wgt + a.dma_ifm + a.dma_prm + a.dma_oth;
      const dmaRdPct = (100 * dmaRdCyc) / den;
      const dmaWrPct = (100 * a.dma_wr) / den;
      const overlapPct = (100 * a.overlap) / den;
      const totalStall = a.st_act + a.st_wgt + a.st_db + a.st_store;
      const stallPct = (100 * totalStall) / den;

      const rdBytes = a.ddr_rd * bpb;
      const wrBytes = a.ddr_wr * bpb;
      const avgBw = ((rdBytes + wrBytes) * f) / (den * 1000.0);
      const peakBw = (bpb * f) / 1000.0;

      let eventBanner = "";
      if (this.selectedEvent) {
        const ev = this.selectedEvent;
        if (ev.kind === "layer") {
          const ly = ev.layer;
          eventBanner = `<div class="sub-panel" style="margin-bottom:8px;border-color:#38bdf8;">
            <h4>Selected Layer: ${ly.label} [${ly.dtype}] ${ly.shape ? "— " + ly.shape : ""}</h4>
            <div style="font-family:var(--font-mono);font-size:11px;color:#c9d1d9;">
              Span: ${fmtNum(ly.start)} .. ${fmtNum(ly.start + ly.dur)} (${fmtNum(ly.dur)} cyc / ${fmtTimeUs(ly.dur, f)}) |
              MAC Ops: ${fmtNum(ly.mac_ops)} |
              DDR Rd: ${(ly.ddr_rd_bytes/1024).toFixed(1)} KB, Wr: ${(ly.ddr_wr_bytes/1024).toFixed(1)} KB |
              Overlap: ${(100 * ly.overlap_cyc / Math.max(1, ly.dur)).toFixed(1)}%
            </div>
          </div>`;
        } else if (ev.kind === "event") {
          const st = ev.row.tdef.states[ev.stateId] || { name: "State " + ev.stateId };
          eventBanner = `<div class="sub-panel" style="margin-bottom:8px;border-color:#38bdf8;">
            <h4>Selected Event: ${ev.row.name} -> ${st.name}</h4>
            <div style="font-family:var(--font-mono);font-size:11px;color:#c9d1d9;">
              Start: ${fmtNum(ev.start)} cyc (${fmtTimeUs(ev.start, f)}) |
              Duration: ${fmtNum(ev.dur)} cyc (${fmtTimeUs(ev.dur, f)})
            </div>
          </div>`;
        }
      }

      this.bodyEl.innerHTML = `
        ${eventBanner}
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Window Duration</div>
            <div class="kpi-value">${fmtTimeUs(a.span, f)}</div>
            <div class="kpi-sub">${fmtNum(a.span)} cycles @ ${f} MHz</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">64-Lane MAC Util</div>
            <div class="kpi-value" style="color:#22c55e;">${macUtil.toFixed(1)}%</div>
            <div class="kpi-sub">Active ${macActPct.toFixed(1)}% | ${fmtNum(a.mac_ops)} MACs</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Compute-DMA Overlap</div>
            <div class="kpi-value" style="color:#38bdf8;">${overlapPct.toFixed(1)}%</div>
            <div class="kpi-sub">${fmtNum(a.overlap)} overlapped cycles</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Avg DDR Bandwidth</div>
            <div class="kpi-value" style="color:#fb923c;">${avgBw.toFixed(2)} GB/s</div>
            <div class="kpi-sub">${(100 * avgBw / peakBw).toFixed(1)}% of ${peakBw.toFixed(1)} GB/s (${bpb * 8}b)</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">External Traffic</div>
            <div class="kpi-value">${((rdBytes + wrBytes) / (1024 * 1024)).toFixed(2)} MB</div>
            <div class="kpi-sub">Rd ${(rdBytes / 1024).toFixed(0)} KB / Wr ${(wrBytes / 1024).toFixed(0)} KB</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Compute Stall</div>
            <div class="kpi-value" style="color:${stallPct > 15 ? "#ef4444" : "#eab308"};">${stallPct.toFixed(1)}%</div>
            <div class="kpi-sub">${fmtNum(totalStall)} stall cycles</div>
          </div>
        </div>
        <div class="panels-3">
          <div class="sub-panel">
            <h4>Compute & External DMA Activity</h4>
            ${barRow("MAC Active", macActPct, "#22c55e", macActPct.toFixed(1) + "%")}
            ${barRow("PPU / Aux Ops", (100 * a.ppu) / den, "#06b6d4", ((100 * a.ppu) / den).toFixed(1) + "%")}
            ${barRow("DMA Read (Wgt/IFM/Prm)", dmaRdPct, "#3b82f6", dmaRdPct.toFixed(1) + "%")}
            ${barRow("DMA Write (OFM Store)", dmaWrPct, "#f97316", dmaWrPct.toFixed(1) + "%")}
            ${barRow("Compute + DMA Overlap", overlapPct, "#38bdf8", overlapPct.toFixed(1) + "%")}
          </div>
          <div class="sub-panel">
            <h4>Stall & Memory Wait Attribution</h4>
            ${barRow("Wait Act Gather", (100 * a.st_act) / den, "#f59e0b", ((100 * a.st_act) / den).toFixed(1) + "%")}
            ${barRow("Wait Weight Reload", (100 * a.st_wgt) / den, "#ef4444", ((100 * a.st_wgt) / den).toFixed(1) + "%")}
            ${barRow("Wait Tile DB", (100 * a.st_db) / den, "#dc2626", ((100 * a.st_db) / den).toFixed(1) + "%")}
            ${barRow("Wait Store WB", (100 * a.st_store) / den, "#b91c1c", ((100 * a.st_store) / den).toFixed(1) + "%")}
            ${barRow("DDR Bus Wait", (100 * a.ddr_wait) / den, "#7f1d1d", ((100 * a.ddr_wait) / den).toFixed(1) + "%")}
          </div>
          <div class="sub-panel">
            <h4>On-Chip 4-Bank SRAM Duty Cycle</h4>
            ${barRow("IFM SRAM (Part 0)", (100 * a.s_ifm) / den, "#10b981", ((100 * a.s_ifm) / den).toFixed(1) + "%")}
            ${barRow("OFM SRAM (Part 1)", (100 * a.s_ofm) / den, "#22d3ee", ((100 * a.s_ofm) / den).toFixed(1) + "%")}
            ${barRow("WGT SRAM (Part 2)", (100 * a.s_wgt) / den, "#818cf8", ((100 * a.s_wgt) / den).toFixed(1) + "%")}
            ${barRow("PARAM SRAM (12 KB)", (100 * a.s_prm) / den, "#c084fc", ((100 * a.s_prm) / den).toFixed(1) + "%")}
            ${barRow("CMDQ / Host CSR", (100 * a.cmdq) / den, "#94a3b8", ((100 * a.cmdq) / den).toFixed(1) + "%")}
          </div>
        </div>`;
    }

    _renderLayers() {
      const totalCyc = Math.max(1, this.trace.meta.total_cycles);
      const f = this.freqMhz;
      const q = this.searchText.trim().toLowerCase();

      const rows = this.trace.layers.map((ly) => {
        const dur = Math.max(1, ly.dur);
        const macUtil = (100 * ly.mac_ops) / (64 * dur);
        const overlapPct = (100 * ly.overlap_cyc) / dur;
        const stallTot = ly.stall_act + ly.stall_wgt + ly.stall_db + ly.stall_store;
        const stallPct = (100 * stallTot) / dur;
        const dmaTot = ly.ddr_rd_bytes + ly.ddr_wr_bytes;
        return { ...ly, macUtil, overlapPct, stallPct, dmaTot, sharePct: (100 * dur) / totalCyc };
      }).filter((r) => !q || r.label.toLowerCase().includes(q) || (r.shape && r.shape.toLowerCase().includes(q)));

      rows.sort((a, b) => {
        const va = a[this.sortKey];
        const vb = b[this.sortKey];
        if (typeof va === "string") return this.sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
        return this.sortAsc ? va - vb : vb - va;
      });

      const th = (key, title, isNum) => {
        const arrow = this.sortKey === key ? (this.sortAsc ? " ▲" : " ▼") : "";
        return `<th class="${isNum ? "num" : ""}" data-sort="${key}">${title}${arrow}</th>`;
      };

      const trHtml = rows.map((r) => `
        <tr data-seq="${r.seq_id}" class="${r.seq_id === this.selectedLayerSeq ? "selected" : ""}">
          <td>${r.label}</td>
          <td>${r.dtype}</td>
          <td style="color:#8b949e;">${r.shape || "-"}</td>
          <td class="num">${fmtNum(r.dur)}</td>
          <td class="num">${fmtTimeUs(r.dur, f)}</td>
          <td class="num">${r.sharePct.toFixed(1)}%</td>
          <td class="num" style="color:${r.macUtil >= 50 ? "#22c55e" : "#c9d1d9"};">${r.macUtil.toFixed(1)}%</td>
          <td class="num">${r.overlapPct.toFixed(1)}%</td>
          <td class="num">${(r.ddr_rd_bytes / 1024).toFixed(1)} / ${(r.ddr_wr_bytes / 1024).toFixed(1)} KB</td>
          <td class="num" style="color:${r.stallPct > 15 ? "#ef4444" : "#8b949e"};">${r.stallPct.toFixed(1)}%</td>
        </tr>`).join("");

      this.bodyEl.innerHTML = `
        <div class="table-tools">
          <input id="layer-search" class="table-search" placeholder="Filter layers (e.g. DWConv, L12, 256)..." value="${this.searchText}">
          <span style="color:#8b949e;font-size:11px;">Showing ${rows.length} / ${this.trace.layers.length} layers — click a row to zoom timeline</span>
        </div>
        <table class="data-table">
          <thead>
            <tr>
              ${th("seq_id", "Layer", false)}
              ${th("dtype", "Type", false)}
              <th>Shape</th>
              ${th("dur", "Cycles", true)}
              ${th("dur", "Latency", true)}
              ${th("sharePct", "% Total", true)}
              ${th("macUtil", "MAC Util", true)}
              ${th("overlapPct", "Overlap", true)}
              ${th("dmaTot", "DDR Rd / Wr", true)}
              ${th("stallPct", "Stall%", true)}
            </tr>
          </thead>
          <tbody>${trHtml}</tbody>
        </table>`;

      const inp = document.getElementById("layer-search");
      if (inp) {
        inp.addEventListener("input", (e) => {
          this.searchText = e.target.value;
          this._renderLayers();
          const inp2 = document.getElementById("layer-search");
          if (inp2) { inp2.focus(); inp2.setSelectionRange(inp2.value.length, inp2.value.length); }
        });
      }
      this.bodyEl.querySelectorAll("th[data-sort]").forEach((el) => {
        el.addEventListener("click", () => {
          const k = el.getAttribute("data-sort");
          if (this.sortKey === k) this.sortAsc = !this.sortAsc;
          else { this.sortKey = k; this.sortAsc = (k === "seq_id"); }
          this._renderLayers();
        });
      });
      this.bodyEl.querySelectorAll("tbody tr[data-seq]").forEach((tr) => {
        tr.addEventListener("click", () => {
          const seq = parseInt(tr.getAttribute("data-seq"), 10);
          const ly = this.trace.layers.find((x) => x.seq_id === seq);
          if (ly) {
            this.selectedLayerSeq = seq;
            if (this.onLayerClick) this.onLayerClick(ly);
          }
        });
      });
    }

    _renderLegend() {
      const tracks = this.trace.schema.tracks;
      const cards = Object.keys(tracks).map((k) => {
        const t = tracks[k];
        const items = Object.keys(t.states).map((sk) => {
          const s = t.states[sk];
          return `<div class="legend-item"><span class="tt-swatch" style="background:${s.color}"></span>${s.name}</div>`;
        }).join("");
        return `<div class="legend-card"><h4>${t.name}</h4>${items}</div>`;
      }).join("");

      const shortcuts = `
        <div class="legend-card">
          <h4>Controls & Shortcuts</h4>
          <div class="legend-item"><span class="kbd">Wheel</span> Zoom timeline around cursor (down to 1 cycle)</div>
          <div class="legend-item"><span class="kbd">Drag</span> Pan left / right (or drag top Minimap)</div>
          <div class="legend-item"><span class="kbd">Shift+Drag</span> Measure interval & aggregate stats</div>
          <div class="legend-item"><span class="kbd">Dbl-Click</span> Zoom to clicked layer or event</div>
          <div class="legend-item"><span class="kbd">W</span>/<span class="kbd">S</span> Zoom in/out, <span class="kbd">A</span>/<span class="kbd">D</span> Pan, <span class="kbd">F</span> Fit All, <span class="kbd">Esc</span> Clear</div>
        </div>`;

      this.bodyEl.innerHTML = `<div class="legend-grid">${shortcuts}${cards}</div>`;
    }
  }

  global.OwletStatsPanel = OwletStatsPanel;
})(window);
