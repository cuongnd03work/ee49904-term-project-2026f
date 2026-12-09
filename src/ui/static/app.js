/* 100% Offline Split-Inference Workbench Frontend */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const STATE = {
    catalog: null,
    data: null,
    t: 0,
    playing: false,
    timer: null,
    customCsv: null,
    customName: null,
    officialResults: null,
  };

  const SPLIT_COLORS = [
    "#38bdf8", // input
    "#60a5fa", // stage 1
    "#22c55e", // stage 2
    "#f59e0b", // stage 3
    "#2dd4bf", // stage 4
    "#a78bfa", // stage 5
    "#fb7185", // all_local
  ];

  const BD_COLORS = {
    dev: "#38bdf8",
    ser: "#60a5fa",
    transfer: "#f59e0b",
    rtt_part: "#a78bfa",
    deser: "#2dd4bf",
    remote: "#22c55e",
    local_finish: "#ef4444",
    sw_cost: "#fb7185",
  };

  async function apiGet(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(await r.text());
    return r.json();
  }

  async function apiPost(url, body) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || "Request failed");
    return j;
  }

  function setStatus(msg, isError = false) {
    const el = $("statusPill");
    el.textContent = msg;
    el.style.color = isError ? "var(--red)" : "var(--teal)";
  }

  // ---- Init & Catalog ----
  async function init() {
    setStatus("Loading catalog...");
    STATE.catalog = await apiGet("/api/catalog");
    populateTraceSelect(STATE.catalog.traces);
    bindEvents();
    await runExperiment();
    await refreshOfficialResults();
  }

  function populateTraceSelect(traces) {
    const sel = $("selTrace");
    sel.innerHTML = "";
    const byMode = {};
    for (const tr of traces) {
      (byMode[tr.mode] = byMode[tr.mode] || []).push(tr);
    }
    for (const mode of Object.keys(byMode).sort()) {
      const grp = document.createElement("optgroup");
      grp.label = mode.toUpperCase();
      for (const tr of byMode[mode]) {
        const opt = document.createElement("option");
        opt.value = tr.name;
        opt.textContent = `${tr.name} (${tr.steps} steps, med ${tr.bw_med} Mb/s)`;
        if (tr.name === "report_car_0008.csv") opt.selected = true;
        grp.appendChild(opt);
      }
      sel.appendChild(grp);
    }
  }

  function bindEvents() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $("tab-" + btn.dataset.tab).classList.add("active");
        if (STATE.data) renderAllCharts();
      });
    });

    $("btnRun").addEventListener("click", () => runExperiment());
    $("selPrimary").addEventListener("change", () => renderAtStep(STATE.t));
    $("selCompare").addEventListener("change", () => renderAtStep(STATE.t));

    $("btnPlay").addEventListener("click", togglePlay);
    $("btnPrev").addEventListener("click", () => { pause(); setStep(STATE.t - 1); });
    $("btnNext").addEventListener("click", () => { pause(); setStep(STATE.t + 1); });
    $("btnReset").addEventListener("click", () => { pause(); setStep(0); });
    $("selHz").addEventListener("change", () => { if (STATE.playing) { pause(); play(); } });
    $("scrubber").addEventListener("input", (e) => { pause(); setStep(parseInt(e.target.value, 10)); });

    $("fileCustomCsv").addEventListener("change", async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      STATE.customCsv = await f.text();
      STATE.customName = f.name;
      $("customTraceBadge").textContent = `Custom CSV loaded: ${f.name}`;
      $("customTraceBadge").classList.remove("hidden");
      $("btnClearCustom").classList.remove("hidden");
      await runExperiment();
    });

    $("btnClearCustom").addEventListener("click", async () => {
      STATE.customCsv = null;
      STATE.customName = null;
      $("fileCustomCsv").value = "";
      $("customTraceBadge").classList.add("hidden");
      $("btnClearCustom").classList.add("hidden");
      await runExperiment();
    });

    $("btnRefreshRes").addEventListener("click", refreshOfficialResults);
    $("selResLayout").addEventListener("change", refreshOfficialResults);
    $("selFoldPolicy").addEventListener("change", renderFoldRankTable);

    // Clickable chart scrubbers
    for (const cid of ["chartBw", "chartCut", "chartLat"]) {
      $(cid).addEventListener("click", (ev) => {
        if (!STATE.data) return;
        const rect = ev.target.getBoundingClientRect();
        const padL = cid === "chartCut" ? 94 : 54;
        const padR = 14;
        const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left - padL) / (rect.width - padL - padR)));
        const idx = Math.round(frac * (STATE.data.meta.steps - 1));
        pause();
        setStep(idx);
      });
    }

    window.addEventListener("resize", () => { if (STATE.data) renderAllCharts(); });
  }

  // ---- Run Backend Evaluation ----
  async function runExperiment() {
    pause();
    setStatus("Running...");
    try {
      const payload = {
        model: $("selModel").value,
        layout: $("selLayout").value,
        trace_name: $("selTrace").value,
        rtt_ms: parseFloat($("inpRtt").value),
        ds: parseFloat($("inpDs").value),
        ts: parseFloat($("inpTs").value),
        switch_cost_ms: parseFloat($("inpSw").value),
        exp_tmo_w: parseFloat($("inpW").value),
        drop_row0: true,
        timeout_on: $("chkTimeout").checked,
        timeout_local_finish: $("chkLocalFinish").checked,
        custom_csv: STATE.customCsv,
        custom_name: STATE.customName,
      };
      const t0 = performance.now();
      STATE.data = await apiPost("/api/run", payload);
      const dt = (performance.now() - t0).toFixed(0);
      STATE.t = 0;
      $("scrubber").max = Math.max(0, STATE.data.meta.steps - 1);
      $("scrubber").value = "0";
      renderMetadata();
      renderScorecardTab();
      renderAtStep(0);
      setStatus(`Done in ${dt} ms · ${STATE.data.meta.trace_name}`);
    } catch (err) {
      setStatus(`Error: ${err.message}`, true);
    }
  }

  function renderMetadata() {
    const m = STATE.data.meta;
    $("metaState").textContent = m.state_source;
    $("metaLocal").textContent = `${m.all_local_ms} ms`;
    $("metaTmo").textContent = m.timeout_on ? `${m.timeout_ms} ms` : "OFF";
    $("metaBfTrain").textContent = m.best_fixed_train_cut;
    $("metaBfHind").textContent = m.best_fixed_hindsight_cut;
  }

  // ---- Playback Controls ----
  function play() {
    if (!STATE.data) return;
    STATE.playing = true;
    $("btnPlay").textContent = "Pause";
    const hz = parseInt($("selHz").value, 10) || 4;
    STATE.timer = setInterval(() => {
      if (STATE.t >= STATE.data.meta.steps - 1) {
        setStep(0);
      } else {
        setStep(STATE.t + 1);
      }
    }, Math.round(1000 / hz));
  }

  function pause() {
    STATE.playing = false;
    $("btnPlay").textContent = "Play";
    if (STATE.timer) { clearInterval(STATE.timer); STATE.timer = null; }
  }

  function togglePlay() {
    if (STATE.playing) pause(); else play();
  }

  function setStep(idx) {
    if (!STATE.data) return;
    const maxIdx = Math.max(0, STATE.data.meta.steps - 1);
    STATE.t = Math.max(0, Math.min(maxIdx, idx));
    $("scrubber").value = String(STATE.t);
    renderAtStep(STATE.t);
  }

  // ---- Tab 1 Rendering ----
  function renderAtStep(t) {
    if (!STATE.data) return;
    const m = STATE.data.meta;
    const prim = $("selPrimary").value;
    const cmp = $("selCompare").value;
    $("stepReadout").textContent = `t = ${t} / ${m.steps - 1}`;
    $("bdStepIdx").textContent = String(t);
    $("bdPolLabel").textContent = prim;
    $("bdCmpLabel").textContent = cmp;

    renderKpiStrip(prim, cmp);
    renderPipelineLanes(prim, cmp, t);
    renderBreakdown(prim, cmp, t);
    renderAllCharts();
  }

  function renderKpiStrip(prim, cmp) {
    const s = STATE.data.scorecard[prim];
    const c = STATE.data.scorecard[cmp];
    const gainCls = s.gain_vs_bf_train_pct >= 0 ? "pos" : "neg";
    const missCls = s.deadline_miss_pct <= c.deadline_miss_pct ? "pos" : "warn";
    const items = [
      { lbl: `${prim} Mean`, val: `${s.mean_ms.toFixed(1)} ms`, sub: `vs ${cmp}: ${c.mean_ms.toFixed(1)} ms` },
      { lbl: "Gain vs BF(train)", val: `${s.gain_vs_bf_train_pct >= 0 ? "+" : ""}${s.gain_vs_bf_train_pct.toFixed(2)}%`, cls: gainCls, sub: `BF cut: ${STATE.data.meta.best_fixed_train_cut}` },
      { lbl: "p99 Tail Latency", val: `${s.p99_ms.toFixed(1)} ms`, sub: `p95: ${s.p95_ms.toFixed(1)} ms` },
      { lbl: "Deadline Miss", val: `${s.deadline_miss_pct.toFixed(2)}%`, cls: missCls, sub: `Timeouts: ${s.timeout_pct.toFixed(2)}%` },
      { lbl: "Switches / 100", val: `${s.switch_per_100.toFixed(2)}`, sub: `Probes: ${s.probes}` },
      { lbl: "Decision Time", val: `${s.decide_us_mean.toFixed(2)} µs`, sub: `Regime det: ${s.detected_pct.toFixed(1)}%` },
    ];
    $("kpiStrip").innerHTML = items.map((x) => `
      <div class="kpi">
        <div class="k-lbl">${x.lbl}</div>
        <div class="k-val ${x.cls || ""}">${x.val}</div>
        <div class="k-sub">${x.sub}</div>
      </div>
    `).join("");
  }

  function renderPipelineLanes(prim, cmp, t) {
    const m = STATE.data.meta;
    const stages = m.stage_names;
    const splits = m.split_order;
    const lanePolicies = [prim, cmp];

    const html = lanePolicies.map((pol, laneIdx) => {
      const st = STATE.data.timelines[pol][t];
      const cutIdx = splits.indexOf(st.cut); // 0=input, 1..len-2=intermediate, len-1=all_local
      const payloadKb = (m.splits_bytes[st.cut] / 1024).toFixed(1);
      const tags = [
        `<span class="tag tag-cut">cut: ${st.cut} (${payloadKb} KB)</span>`,
        st.is_probe ? `<span class="tag tag-probe">PROBE</span>` : "",
        st.timed_out ? `<span class="tag tag-tmo">TIMEOUT + LOCAL FINISH</span>` : "",
      ].join(" ");

      let blocks = "";
      // Divider 0 = input cut (before stage 0)
      const divCls = (idx) => {
        if (idx !== cutIdx) return "cut-divider";
        if (st.timed_out) return "cut-divider active-tmo";
        if (st.is_probe) return "cut-divider active-probe";
        return "cut-divider active";
      };

      blocks += `<div class="${divCls(0)}" title="input"></div>`;
      for (let i = 0; i < stages.length; i++) {
        const isDevice = cutIdx === splits.length - 1 || i < cutIdx;
        blocks += `<div class="stage-box ${isDevice ? "stage-dev" : "stage-srv"}">${stages[i]}</div>`;
        blocks += `<div class="${divCls(i + 1)}" title="${splits[i + 1] || "all_local"}"></div>`;
      }

      return `
        <div class="lane">
          <div class="lane-header">
            <div class="lane-title">
              <span>${laneIdx === 0 ? "Primary" : "Compare"}: <code>${pol}</code></span>
              ${tags}
            </div>
            <div class="mono">BW: <strong>${st.bw.toFixed(2)} Mb/s</strong> · Latency: <strong>${st.lat.toFixed(1)} ms</strong></div>
          </div>
          <div class="stage-row">${blocks}</div>
        </div>
      `;
    }).join("");

    $("pipelineContainer").innerHTML = html;
  }

  function renderBreakdown(prim, cmp, t) {
    const s1 = STATE.data.timelines[prim][t];
    const s2 = STATE.data.timelines[cmp][t];
    const maxLat = Math.max(s1.lat, s2.lat, 1);
    $("bdSummaryText").textContent = `BW=${s1.bw.toFixed(2)} Mb/s · RTT=${s1.rtt.toFixed(0)} ms · Δ=${(s1.lat - s2.lat >= 0 ? "+" : "") + (s1.lat - s2.lat).toFixed(1)} ms`;

    const partsOrder = ["dev", "ser", "transfer", "rtt_part", "deser", "remote", "local_finish", "sw_cost"];
    const labels = { dev: "dev", ser: "ser", transfer: "tx", rtt_part: "rtt", deser: "des", remote: "rem", local_finish: "loc_fin", sw_cost: "sw" };

    const rowHtml = (name, s) => {
      const segs = partsOrder
        .filter((k) => s[k] > 0.05)
        .map((k) => {
          const pct = (s[k] / maxLat) * 100;
          const lbl = pct > 9 ? `${labels[k]} ${s[k].toFixed(0)}` : "";
          return `<div class="bd-seg" style="width:${pct.toFixed(2)}%;background:${BD_COLORS[k]}" title="${labels[k]}: ${s[k].toFixed(2)} ms">${lbl}</div>`;
        }).join("");
      return `
        <div class="bd-row">
          <div class="mono small">${name}</div>
          <div class="bd-bar">${segs}</div>
          <div class="mono" style="text-align:right">${s.lat.toFixed(1)} ms</div>
        </div>
      `;
    };

    $("breakdownContainer").innerHTML = rowHtml(prim, s1) + rowHtml(cmp, s2);
  }

  // ---- Canvas Charts ----
  function prepCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    if (!canvas.dataset.logicalH) {
      canvas.dataset.logicalH = String(parseInt(canvas.getAttribute("height"), 10) || 150);
    }
    const h = parseInt(canvas.dataset.logicalH, 10) || 150;
    const w = canvas.clientWidth || 720;
    canvas.style.height = `${h}px`;
    const bw = Math.round(w * dpr);
    const bh = Math.round(h * dpr);
    if (canvas.width !== bw) canvas.width = bw;
    if (canvas.height !== bh) canvas.height = bh;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function renderAllCharts() {
    if (!STATE.data) return;
    renderBwChart();
    renderCutChart();
    renderLatChart();
    renderCdfChart();
  }

  function drawCursor(ctx, x, padT, plotH) {
    ctx.save();
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.restore();
  }

  function renderBwChart() {
    const { ctx, w, h } = prepCanvas($("chartBw"));
    const steps = STATE.data.timelines.oracle;
    const n = steps.length;
    const padL = 54, padR = 14, padT = 12, padB = 22;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxBw = Math.max(10, ...steps.map((s) => s.bw)) * 1.08;
    const xOf = (i) => padL + (i / Math.max(1, n - 1)) * pw;
    const yOf = (v) => padT + ph - (v / maxBw) * ph;

    // Grid & Y labels
    ctx.strokeStyle = "#1f293b";
    ctx.fillStyle = "#93a1b8";
    ctx.font = "10.5px ui-monospace, monospace";
    for (let k = 0; k <= 4; k++) {
      const val = (maxBw * k) / 4;
      const y = yOf(val);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText(val.toFixed(0), 6, y + 3);
    }

    // Q1 regime boundaries
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(245, 158, 11, 0.45)";
    for (const reg of STATE.data.regimes) {
      if (reg.bw_hi_mbps !== null && reg.bw_hi_mbps < maxBw) {
        const y = yOf(reg.bw_hi_mbps);
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
        ctx.fillStyle = "rgba(245, 158, 11, 0.85)";
        ctx.fillText(`${reg.bw_hi_mbps} Mb/s`, w - padR - 64, y - 3);
      }
    }
    ctx.restore();

    // Bandwidth area & line
    ctx.beginPath();
    steps.forEach((s, i) => {
      const x = xOf(i), y = yOf(s.bw);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.6;
    ctx.stroke();

    drawCursor(ctx, xOf(STATE.t), padT, ph);
  }

  function renderCutChart() {
    const { ctx, w, h } = prepCanvas($("chartCut"));
    const splits = STATE.data.meta.split_order;
    const prim = $("selPrimary").value;
    const cmp = $("selCompare").value;
    const sP = STATE.data.timelines[prim];
    const sO = STATE.data.timelines.oracle;
    const sC = STATE.data.timelines[cmp];
    const n = sP.length;
    const padL = 94, padR = 14, padT = 12, padB = 22;
    const pw = w - padL - padR, ph = h - padT - padB;
    const xOf = (i) => padL + (i / Math.max(1, n - 1)) * pw;
    const yOf = (idx) => padT + (idx / Math.max(1, splits.length - 1)) * ph;

    ctx.font = "10px ui-monospace, monospace";
    splits.forEach((sp, idx) => {
      const y = yOf(idx);
      ctx.strokeStyle = "#1f293b";
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillStyle = "#93a1b8";
      ctx.fillText(sp, 6, y + 3);
    });

    const drawStepLine = (arr, color, width, dash = []) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      arr.forEach((s, i) => {
        const x = xOf(i), y = yOf(splits.indexOf(s.cut));
        if (i === 0) ctx.moveTo(x, y);
        else { ctx.lineTo(x, yOf(splits.indexOf(arr[i - 1].cut))); ctx.lineTo(x, y); }
      });
      ctx.stroke();
      ctx.restore();
    };

    drawStepLine(sO, "rgba(34, 197, 94, 0.55)", 1.3, [3, 3]);
    drawStepLine(sC, "rgba(251, 113, 133, 0.65)", 1.3, [5, 3]);
    drawStepLine(sP, "#38bdf8", 2.0);

    // Probe & timeout markers on Primary
    sP.forEach((s, i) => {
      if (s.is_probe || s.timed_out) {
        ctx.fillStyle = s.timed_out ? "#ef4444" : "#2dd4bf";
        ctx.beginPath();
        ctx.arc(xOf(i), yOf(splits.indexOf(s.cut)), 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
    });

    drawCursor(ctx, xOf(STATE.t), padT, ph);
  }

  function renderLatChart() {
    const { ctx, w, h } = prepCanvas($("chartLat"));
    const prim = $("selPrimary").value;
    const cmp = $("selCompare").value;
    const sP = STATE.data.timelines[prim];
    const sC = STATE.data.timelines[cmp];
    const n = sP.length;
    const sla = STATE.data.meta.all_local_ms;
    const padL = 54, padR = 14, padT = 12, padB = 22;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxLat = Math.max(sla * 1.15, ...sP.map((s) => s.lat), ...sC.map((s) => s.lat));
    const xOf = (i) => padL + (i / Math.max(1, n - 1)) * pw;
    const yOf = (v) => padT + ph - (v / maxLat) * ph;

    ctx.strokeStyle = "#1f293b";
    ctx.fillStyle = "#93a1b8";
    ctx.font = "10.5px ui-monospace, monospace";
    for (let k = 0; k <= 4; k++) {
      const val = (maxLat * k) / 4;
      const y = yOf(val);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText(val.toFixed(0), 6, y + 3);
    }

    // All-local SLA line
    ctx.save();
    ctx.strokeStyle = "rgba(239, 68, 68, 0.75)";
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(padL, yOf(sla)); ctx.lineTo(w - padR, yOf(sla)); ctx.stroke();
    ctx.restore();

    const drawLine = (arr, color, width) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      arr.forEach((s, i) => {
        const x = xOf(i), y = yOf(s.lat);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };
    drawLine(sC, "rgba(251, 113, 133, 0.75)", 1.3);
    drawLine(sP, "#38bdf8", 1.8);

    drawCursor(ctx, xOf(STATE.t), padT, ph);
  }

  // ---- Tab 2: Scorecard, Cut Usage, CDF ----
  function renderScorecardTab() {
    const m = STATE.data.meta;
    $("scTraceSubtitle").textContent = `${m.model} (${m.layout.toUpperCase()}) · ${m.trace_name} · ${m.steps} steps · RTT ${m.rtt_ms} ms`;
    const order = ["oracle", "best_fixed(train)", "best_fixed(hindsight)", "exp_lat", "exp_lat_cvar", "exp_tmo"];

    let html = `
      <thead><tr>
        <th>Policy</th><th>Mean (ms)</th><th>Gain vs BF</th><th>p50</th><th>p95</th><th>p99</th><th>Max</th>
        <th>Miss%</th><th>Timeout%</th><th>Sw/100</th><th>Probes</th><th>Det%</th><th>Decide (µs)</th>
      </tr></thead><tbody>
    `;
    for (const p of order) {
      const s = STATE.data.scorecard[p];
      const hl = p === "exp_tmo" ? ' class="highlight-row"' : "";
      const gCls = s.gain_vs_bf_train_pct > 0 ? "pos" : (s.gain_vs_bf_train_pct < 0 ? "neg" : "");
      html += `<tr${hl}>
        <td class="mono">${p}</td>
        <td class="mono">${s.mean_ms.toFixed(2)}</td>
        <td class="mono ${gCls}">${s.gain_vs_bf_train_pct >= 0 ? "+" : ""}${s.gain_vs_bf_train_pct.toFixed(2)}%</td>
        <td class="mono">${s.p50_ms.toFixed(1)}</td>
        <td class="mono">${s.p95_ms.toFixed(1)}</td>
        <td class="mono">${s.p99_ms.toFixed(1)}</td>
        <td class="mono">${s.max_ms.toFixed(1)}</td>
        <td class="mono">${s.deadline_miss_pct.toFixed(2)}%</td>
        <td class="mono">${s.timeout_pct.toFixed(2)}%</td>
        <td class="mono">${s.switch_per_100.toFixed(2)}</td>
        <td class="mono">${s.probes}</td>
        <td class="mono">${s.detected_pct.toFixed(1)}%</td>
        <td class="mono">${s.decide_us_mean.toFixed(2)}</td>
      </tr>`;
    }
    html += "</tbody>";
    $("tblScorecard").innerHTML = html;

    // Cut distribution bars + table
    const splits = m.split_order;
    $("cutDistBars").innerHTML = order.map((p) => {
      const s = STATE.data.scorecard[p];
      const segs = splits.map((sp, i) => {
        const pct = s.cuts_pct[sp] || 0;
        if (pct <= 0) return "";
        const lbl = pct >= 9 ? `${sp} ${pct.toFixed(0)}%` : "";
        return `<div class="bd-seg" style="width:${pct}%;background:${SPLIT_COLORS[i % SPLIT_COLORS.length]}" title="${sp}: ${s.cuts_count[sp]} (${pct.toFixed(1)}%)">${lbl}</div>`;
      }).join("");
      return `<div class="cut-bar-row"><div class="mono small">${p}</div><div class="cut-stack">${segs}</div></div>`;
    }).join("");

    let cHtml = `<thead><tr><th>Policy</th><th>Sw/100</th>` + splits.map((sp) => `<th>${sp}</th>`).join("") + `</tr></thead><tbody>`;
    for (const p of order) {
      const s = STATE.data.scorecard[p];
      cHtml += `<tr><td class="mono">${p}</td><td class="mono">${s.switch_per_100.toFixed(2)}</td>` +
        splits.map((sp) => `<td class="mono">${s.cuts_count[sp]} (${s.cuts_pct[sp].toFixed(1)}%)</td>`).join("") + `</tr>`;
    }
    cHtml += "</tbody>";
    $("tblCutCounts").innerHTML = cHtml;
  }

  function renderCdfChart() {
    const canvas = $("chartCdf");
    if (!canvas || canvas.clientWidth === 0) return;
    const { ctx, w, h } = prepCanvas(canvas);
    const padL = 48, padR = 16, padT = 14, padB = 26;
    const pw = w - padL - padR, ph = h - padT - padB;
    const sla = STATE.data.meta.all_local_ms;
    const pols = [
      ["oracle", "#22c55e"],
      ["exp_tmo", "#38bdf8"],
      ["exp_lat", "#f59e0b"],
      ["exp_lat_cvar", "#a78bfa"],
      ["best_fixed(train)", "#fb7185"],
    ];
    let maxLat = sla * 1.25;
    for (const [p] of pols) {
      const pts = STATE.data.cdfs[p];
      if (pts.length) maxLat = Math.max(maxLat, pts[pts.length - 1][0]);
    }
    const xOf = (v) => padL + (Math.min(v, maxLat) / maxLat) * pw;
    const yOf = (q) => padT + ph - (q / 100) * ph;

    ctx.strokeStyle = "#1f293b";
    ctx.fillStyle = "#93a1b8";
    ctx.font = "10.5px ui-monospace, monospace";
    for (const q of [0, 25, 50, 75, 95, 99, 100]) {
      const y = yOf(q);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText(`${q}%`, 6, y + 3);
    }
    for (let k = 0; k <= 4; k++) {
      const v = (maxLat * k) / 4;
      ctx.fillText(`${v.toFixed(0)}ms`, xOf(v) - 18, h - 6);
    }

    // All-local vertical line
    ctx.save();
    ctx.strokeStyle = "rgba(239, 68, 68, 0.7)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(xOf(sla), padT); ctx.lineTo(xOf(sla), padT + ph); ctx.stroke();
    ctx.restore();

    for (const [p, col] of pols) {
      const pts = STATE.data.cdfs[p];
      ctx.strokeStyle = col;
      ctx.lineWidth = p === "exp_tmo" ? 2.2 : 1.5;
      ctx.beginPath();
      pts.forEach(([x, y], i) => {
        if (i === 0) ctx.moveTo(xOf(x), yOf(y)); else ctx.lineTo(xOf(x), yOf(y));
      });
      ctx.stroke();
    }
  }

  // ---- Tab 3: Official Results & Q1 ----
  async function refreshOfficialResults() {
    const layout = $("selResLayout").value;
    try {
      STATE.officialResults = await apiGet(`/api/results?layout=${layout}`);
      renderQ1Panel();
      renderOfficialTables();
    } catch (err) {
      $("resStatusNote").textContent = `Could not load results: ${err.message}`;
    }
  }

  function renderQ1Panel() {
    const q1 = STATE.officialResults?.q1?.regimes || {};
    const html = Object.entries(q1).map(([lay, models]) => {
      const rows = Object.entries(models).map(([mod, rttMap]) => {
        const lines = Object.entries(rttMap).map(([rtt, regs]) => {
          const b = regs.filter((r) => r.bw_hi_mbps !== null).map((r) => r.bw_hi_mbps.toFixed(2)).join(", ");
          const p = regs.map((r) => r.cut).join(" → ");
          return `<tr><td class="mono">${rtt} ms</td><td class="mono">${b || "none"}</td><td style="text-align:left">${p}</td></tr>`;
        }).join("");
        return `<div style="margin-bottom:8px;"><div class="mono" style="margin-bottom:4px;font-weight:700;">${mod}</div><table><thead><tr><th>RTT</th><th>Boundaries (Mb/s)</th><th style="text-align:left">Regime Progression</th></tr></thead><tbody>${lines}</tbody></table></div>`;
      }).join("");
      return `<div class="q1-box"><h4>Layout: ${lay.toUpperCase()}</h4>${rows}</div>`;
    }).join("");
    $("q1Panel").innerHTML = html || "<p class='muted'>Run python3 run_reproduce.py --stage q1 to populate Q1 boundaries.</p>";
  }

  function renderOfficialTables() {
    const res = STATE.officialResults;
    if (!res || !res.available) {
      $("resStatusNote").textContent = `No saved official results yet for ${res?.layout?.toUpperCase()}. Run: python3 run_reproduce.py --stage main --layout ${res?.layout}`;
      $("officialOverallWrap").innerHTML = "";
      $("tblFoldRank").innerHTML = "";
      return;
    }
    $("resStatusNote").textContent = `Loaded from results/main_lomo7030_${res.layout}/`;
    const models = [...new Set(res.overall.map((r) => r.model))];
    $("officialOverallWrap").innerHTML = models.map((m) => {
      const rows = res.overall.filter((r) => r.model === m && r.scope === "all_folds");
      const trs = rows.map((r) => {
        const g = parseFloat(r.gain_vs_bf_train_pct);
        return `<tr${r.policy === "exp_tmo" ? ' class="highlight-row"' : ""}>
          <td class="mono">${r.policy}</td>
          <td class="mono">${parseFloat(r.mean_ms).toFixed(2)}</td>
          <td class="mono ${g >= 0 ? "pos" : "neg"}">${g >= 0 ? "+" : ""}${g.toFixed(2)}%</td>
          <td class="mono">${parseFloat(r.p95_ms).toFixed(1)}</td>
          <td class="mono">${parseFloat(r.p99_ms).toFixed(1)}</td>
          <td class="mono">${parseFloat(r.deadline_miss_pct).toFixed(2)}%</td>
          <td class="mono">${parseFloat(r.timeout_pct).toFixed(2)}%</td>
          <td class="mono">${parseFloat(r.switch_per_100).toFixed(2)}</td>
          <td class="mono">${r.probes}</td>
        </tr>`;
      }).join("");
      return `<h4 class="mono" style="margin:10px 0 6px;color:var(--cyan);">${m} (${res.layout.toUpperCase()})</h4>
        <div class="table-wrap"><table><thead><tr>
          <th>Policy</th><th>Mean (ms)</th><th>Gain vs BF</th><th>p95</th><th>p99</th><th>Miss%</th><th>Timeout%</th><th>Sw/100</th><th>Probes</th>
        </tr></thead><tbody>${trs}</tbody></table></div>`;
    }).join("");

    renderFoldRankTable();
  }

  function renderFoldRankTable() {
    const res = STATE.officialResults;
    if (!res || !res.available) return;
    const pol = $("selFoldPolicy").value;
    const rows = res.by_fold
      .filter((r) => r.model === "mobilenet_v3_large" && r.policy === pol)
      .sort((a, b) => parseFloat(b.gain_vs_bf_train_pct) - parseFloat(a.gain_vs_bf_train_pct));

    let html = `<thead><tr><th>Rank</th><th>Fold</th><th>Unseen Mode</th><th>Mean (ms)</th><th>Gain vs BF</th><th>p95</th><th>p99</th><th>Miss%</th><th>Sw/100</th></tr></thead><tbody>`;
    rows.forEach((r, idx) => {
      const g = parseFloat(r.gain_vs_bf_train_pct);
      html += `<tr${idx === 0 ? ' class="highlight-row"' : ""}>
        <td class="mono">#${idx + 1}</td>
        <td class="mono">${r.fold}</td>
        <td class="mono">${r.unseen_mode_fold}</td>
        <td class="mono">${parseFloat(r.mean_ms).toFixed(1)}</td>
        <td class="mono ${g >= 0 ? "pos" : "neg"}">${g >= 0 ? "+" : ""}${g.toFixed(2)}%</td>
        <td class="mono">${parseFloat(r.p95_ms).toFixed(1)}</td>
        <td class="mono">${parseFloat(r.p99_ms).toFixed(1)}</td>
        <td class="mono">${parseFloat(r.deadline_miss_pct).toFixed(2)}%</td>
        <td class="mono">${parseFloat(r.switch_per_100).toFixed(2)}</td>
      </tr>`;
    });
    html += "</tbody>";
    $("tblFoldRank").innerHTML = html;
  }

  window.addEventListener("DOMContentLoaded", init);
})();
