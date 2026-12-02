const NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, text = null) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== null) n.textContent = text;
  return n;
}

function fmt(v, d = 3) {
  if (v === null || v === undefined) return "--";
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(d) : "--";
}

function evalOnlyHtml(episode) {
  if (!episode?.evaluation_only) return "";
  const ev = episode.evaluation_only;
  const pols = ev.policies || {};
  const rows = Object.entries(pols).map(([name, o]) => {
    const actCell = o.acted
      ? `${o.action_knob}=${fmt(o.action_value, 1)}`
      : (o.status || "REFUSE");
    return `<tr class="mono"><td>${name}</td><td>${actCell}</td><td>${fmt(o.benefit, 3)}</td><td>${fmt(o.risk_after, 3)}</td></tr>`;
  }).join("");
  return `
    <div class="eval-only-box">
      <div class="eval-only-hdr">${ev.label || "Evaluation-Only Oracle Benchmark"} | p0=${fmt(ev.p0_oracle, 3)} | OracleBest=${fmt(ev.oracle_best_benefit, 3)}</div>
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Policy</th><th>Action</th><th>Oracle Ben</th><th>R_after</th></tr></thead><tbody>${rows}</tbody></table></div>
    </div>
  `;
}

export function renderDecisionPanel(badgeEl, ruleEl, bodyEl, episode) {
  const tr = episode.trace;
  const fallbackRule = tr ? `Live run (${tr.preset}, seed=${tr.seed}, probes=${tr.probes_executed ?? 0})` : "";
  ruleEl.textContent = episode.selection_rule || episode.subtitle || fallbackRule;
  if (episode.no_matching_state || !tr) {
    badgeEl.textContent = "NO MATCH";
    badgeEl.className = "status-badge status-refuse";
    bodyEl.innerHTML = `<div class="empty-state">${episode.message || "no matching state"}</div>${evalOnlyHtml(episode)}`;
    return;
  }

  const dec = tr.final_decision;
  const st = dec.status;
  const isRec = st === "RECOMMEND";
  const isEsc = tr.final_status === "ESCALATED";
  badgeEl.textContent = isEsc ? `ESCALATED (${st})` : st;
  badgeEl.className = `status-badge ${isRec ? "status-recommend" : (st === "NO_ACTION_NEEDED" ? "status-ok" : "status-refuse")}`;

  const q20 = dec.robust_benefit_q20 !== null && dec.robust_benefit_q20 !== undefined
    ? `${Number(dec.robust_benefit_q20) >= 0 ? "+" : ""}${fmt(dec.robust_benefit_q20, 3)}`
    : "--";
  const harmP = fmt(dec.harm_prob, 3);
  const actText = dec.action
    ? `Set ${dec.action.target} = ${fmt(dec.action.value, 2)} for ${dec.action.duration}m${dec.partial ? " (partial mitigation: cannot reach 0.10 target)" : ""}`
    : (isEsc
      ? `ESCALATED TO OPERATOR (${st}) — abstained safely (${tr.probes_executed ?? 0} probe(s), ${tr.probes_aborted ?? 0} aborted)`
      : `No intervention needed (${st})`);

  let html = `
    <div class="mono" style="font-size:13px; color:${isRec ? "#38bdf8" : (st === "NO_ACTION_NEEDED" ? "#22c55e" : "#f59e0b")}">${actText}</div>
    <div class="metric-grid">
      <div class="metric-card"><div class="metric-lbl">Risk Before -> After</div><div class="metric-val">${fmt(dec.expected_risk_before, 3)} -> ${fmt(dec.expected_risk_after, 3)}</div></div>
      <div class="metric-card"><div class="metric-lbl">Worst-20% q20 Ben</div><div class="metric-val">${q20}</div></div>
      <div class="metric-card"><div class="metric-lbl">Harm Prob / Agree</div><div class="metric-val">${harmP} / ${fmt(dec.agreement, 2)}</div></div>
      <div class="metric-card"><div class="metric-lbl">Cost / q80 Risk</div><div class="metric-val">${fmt(dec.cost, 2)} / ${fmt(dec.risk_after_q80, 3)}</div></div>
    </div>
  `;

  if (dec.reasons && dec.reasons.length) {
    html += `<ul style="margin:0; padding-left:18px; color:#93a3b5; font-size:12px;">${dec.reasons.map((r) => `<li>${r}</li>`).join("")}</ul>`;
  }
  if (dec.unidentified_knobs?.length || dec.contested_edges?.length) {
    const uTxt = (dec.unidentified_knobs || []).join(", ") || "none";
    const cTxt = (dec.contested_edges || []).slice(0, 3).map((e) => e.edge || `${e.source}->${e.target}`).join(", ") || "none";
    html += `<div class="mono" style="font-size:11px; color:#93a3b5">Unidentified: ${uTxt} | Contested: ${cTxt}</div>`;
  }

  const alts = dec.ranked_alternatives || [];
  if (alts.length) {
    html += `<div class="table-wrap"><table class="data-table"><thead><tr><th>Target</th><th>Value</th><th>Dur</th><th>q20/Agree</th><th>Cost</th><th>RiskAfter</th></tr></thead><tbody>`;
    for (const a of alts.slice(0, 5)) {
      const qOrA = a.robust_benefit_q20 !== undefined ? `q20=${fmt(a.robust_benefit_q20, 3)}` : `ag=${fmt(a.agreement, 2)}`;
      html += `<tr class="mono"><td>${a.target}</td><td>${fmt(a.value, 2)}</td><td>${a.duration}m</td><td>${qOrA}</td><td>${fmt(a.cost, 2)}</td><td>${fmt(a.risk_after, 3)}</td></tr>`;
    }
    html += `</tbody></table></div>`;
  }

  // Evaluation-only oracle strip strictly for precomputed cached stories
  html += evalOnlyHtml(episode);
  bodyEl.innerHTML = html;
}

export function renderFaceoffPanel(selectEl, bodyEl, scoreboard, currentEpisode) {
  selectEl.innerHTML = "";
  bodyEl.innerHTML = "";

  const aggHtml = (() => {
    const agg = currentEpisode?.evaluation_only?.scenario_aggregate;
    if (!agg || !agg.summaries) return "";
    const v2 = agg.summaries["Twin-v2"];
    const sgb = agg.summaries["SingleGraphBot"];
    const pd = agg.paired_v2_vs_sgb;
    if (!v2 || !sgb || !pd) return "";
    return `
      <div class="eval-only-box" style="border-color:#38bdf8">
        <div class="eval-only-hdr" style="color:#38bdf8">Evaluation-Only Scenario Aggregate (n=${agg.n_states})</div>
        <div class="mono" style="font-size:12px">
          Twin-v2: ben=${v2.mean_benefit >= 0 ? "+" : ""}${fmt(v2.mean_benefit, 3)} [${fmt(v2.benefit_ci_lo, 3)}, ${fmt(v2.benefit_ci_hi, 3)}], capt=${fmt(v2.capture_ratio, 2)}, harm=${fmt(v2.harm_rate, 3)} |
          SingleGraphBot: ben=${sgb.mean_benefit >= 0 ? "+" : ""}${fmt(sgb.mean_benefit, 3)} |
          Paired diff: ${pd.mean_diff >= 0 ? "+" : ""}${fmt(pd.mean_diff, 3)} [${fmt(pd.ci_lo, 3)}, ${fmt(pd.ci_hi, 3)}]
        </div>
      </div>
    `;
  })();

  if (!scoreboard || scoreboard.status !== "ready" || !scoreboard.blocks?.length) {
    bodyEl.innerHTML = `${aggHtml}<div class="empty-state">Scoreboard empty: ${scoreboard?.reason || "run gate5 --full and export_scoreboard.py to populate data/scoreboard.json."}</div>`;
    return;
  }

  scoreboard.blocks.forEach((b, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = b.title;
    selectEl.appendChild(opt);
  });

  const drawBlock = (idx) => {
    const blk = scoreboard.blocks[idx] || scoreboard.blocks[0];
    const W = 560;
    const rowH = 26;
    const H = 22 + blk.policies.length * rowH + 14;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Policy benefit confidence intervals" });
    const loB = Math.min(-0.05, ...blk.policies.map((p) => p.benefit_ci_lo));
    const hiB = Math.max(0.55, ...blk.policies.map((p) => p.benefit_ci_hi));
    const xOf = (v) => 122 + ((v - loB) / (hiB - loB)) * (W - 210);
    const x0 = xOf(0);
    svg.appendChild(svgEl("line", { x1: x0, y1: 8, x2: x0, y2: H - 14, stroke: "#273241", "stroke-width": 1 }));

    blk.policies.forEach((p, i) => {
      const y = 18 + i * rowH;
      const col = p.policy === "Twin-v2" ? "#38bdf8" : (p.policy === "CorrelationBot" ? "#f59e0b" : "#93a3b5");
      svg.appendChild(svgEl("text", { x: 4, y: y + 4, fill: "#e5ebf1", "font-size": 11, class: "mono" }, p.policy));
      const bx = Math.min(x0, xOf(p.mean_benefit));
      const bw = Math.max(2, Math.abs(xOf(p.mean_benefit) - x0));
      svg.appendChild(svgEl("rect", { x: bx, y: y - 5, width: bw, height: 10, fill: col, "fill-opacity": 0.75 }));
      svg.appendChild(svgEl("line", { x1: xOf(p.benefit_ci_lo), y1: y, x2: xOf(p.benefit_ci_hi), y2: y, stroke: "#e5ebf1", "stroke-width": 1.3 }));
      svg.appendChild(svgEl("text", { x: W - 82, y: y + 4, fill: "#e5ebf1", "font-size": 10.5, class: "mono" }, `${p.mean_benefit >= 0 ? "+" : ""}${fmt(p.mean_benefit, 3)}`));
    });

    const pairedHtml = (blk.paired_diffs || []).map((pd) =>
      `<div class="mono" style="font-size:12px; color:#38bdf8">${pd.name}: ${pd.mean_diff >= 0 ? "+" : ""}${fmt(pd.mean_diff, 3)} [${fmt(pd.ci_lo, 3)}, ${fmt(pd.ci_hi, 3)}]${pd.win_count != null ? ` (W/T/L=${pd.win_count}/${pd.tie_count}/${pd.loss_count})` : ""}</div>`
    ).join("");
    const rowsHtml = blk.policies.map((p) =>
      `<tr class="mono"><td>${p.policy}</td><td>${p.acted}/${p.n_states}</td><td>${fmt(p.mean_benefit, 3)}</td><td>${fmt(p.capture_ratio, 2)}</td><td>${fmt(p.harm_rate, 3)} [${fmt(p.harm_ci_lo, 2)},${fmt(p.harm_ci_hi, 2)}]</td><td>${fmt(p.aux_fan_share, 2)}</td><td>${fmt(p.mean_cost, 1)}</td></tr>`
    ).join("");

    bodyEl.innerHTML = `
      ${aggHtml}
      <div class="sb-chart"></div>
      ${pairedHtml}
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Policy</th><th>Act</th><th>Ben</th><th>Capt</th><th>Harm [Wilson]</th><th>Fan</th><th>Cost</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>
    `;
    bodyEl.querySelector(".sb-chart").appendChild(svg);
  };

  selectEl.onchange = () => drawBlock(Number(selectEl.value));
  drawBlock(0);
}
