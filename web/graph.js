const NS = "http://www.w3.org/2000/svg";

const NODE_POS = {
  temp_sp: [68, 44],
  coolant_flow: [195, 44],
  feed_rate: [68, 122],
  aux_fan: [68, 200],
  inlet_temp: [195, 198],
  temp_core: [330, 118],
  pressure: [452, 56],
  outlet_flow: [452, 122],
  fouling_idx: [330, 204],
  vibration: [516, 174],
  motor_current: [516, 224],
};

function el(tag, attrs = {}, text = null) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== null) n.textContent = text;
  return n;
}

function fmtNum(v, d = 2) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(d) : "--";
}

function snapPillLabel(label, idx, total) {
  if (idx === 0) return `BEFORE (${label})`;
  if (idx === total - 1) return `AFTER (${label})`;
  return label;
}

export function renderGraphPanel(toggleHost, graphHost, tooltipHost, knobHost, charts, state) {
  toggleHost.innerHTML = "";
  graphHost.innerHTML = "";
  knobHost.innerHTML = "";
  tooltipHost.textContent = "Hover an edge to inspect lag, coef +/- std, and stability.";

  const snaps = charts?.edge_snapshots || [];
  if (!snaps.length) {
    graphHost.innerHTML = '<div class="empty-state">No causal graph snapshots for this story.</div>';
    return;
  }
  const activeIdx = Math.max(0, Math.min(snaps.length - 1, state.snapIdx || 0));

  snaps.forEach((sn, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `stage-pill ${idx === activeIdx ? "active" : ""}`;
    btn.textContent = snapPillLabel(sn.label, idx, snaps.length);
    btn.addEventListener("click", () => {
      state.snapIdx = idx;
      renderGraphPanel(toggleHost, graphHost, tooltipHost, knobHost, charts, state);
    });
    toggleHost.appendChild(btn);
  });

  const snap = snaps[activeIdx];
  const W = 580;
  const H = 250;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Causal ensemble graph" });

  const defs = el("defs");
  for (const [id, color] of [["arr-cool", "#38bdf8"], ["arr-warm", "#f59e0b"], ["arr-mut", "#64748b"]]) {
    const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto" });
    m.appendChild(el("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: color }));
    defs.appendChild(m);
  }
  svg.appendChild(defs);

  // Aggregate across lags for clean visual rendering while preserving lag details for tooltip
  const aggMap = new Map();
  for (const e of snap.edges || []) {
    if (e.source === e.target) continue;
    const key = `${e.source}->${e.target}`;
    const cur = aggMap.get(key) || { ...e, lags: [e.lag] };
    if (Number(e.stability) > Number(cur.stability)) {
      cur.stability = e.stability;
      cur.coef_mean = e.coef_mean;
      cur.coef_std = e.coef_std;
      cur.sign = e.sign;
    }
    if (!cur.lags.includes(e.lag)) cur.lags.push(e.lag);
    aggMap.set(key, cur);
  }

  for (const e of aggMap.values()) {
    const p1 = NODE_POS[e.source];
    const p2 = NODE_POS[e.target];
    if (!p1 || !p2) continue;
    const dx = p2[0] - p1[0];
    const dy = p2[1] - p1[1];
    const len = Math.max(1, Math.hypot(dx, dy));
    const sx = p1[0] + (dx / len) * 28;
    const sy = p1[1] + (dy / len) * 14;
    const ex = p2[0] - (dx / len) * 30;
    const ey = p2[1] - (dy / len) * 15;

    const stab = Number(e.stability ?? 0);
    const color = e.decoy ? "#f59e0b" : (e.sign > 0 ? "#64748b" : "#38bdf8");
    const marker = e.decoy ? "url(#arr-warm)" : (e.sign > 0 ? "url(#arr-mut)" : "url(#arr-cool)");
    const strokeW = e.decoy ? Math.max(2.2, 1.4 + 3.0 * stab) : Math.max(1, 0.8 + 3.0 * stab);
    if (e.decoy) {
      svg.appendChild(el("line", {
        x1: sx, y1: sy, x2: ex, y2: ey,
        stroke: "#f59e0b", "stroke-width": strokeW + 3, "stroke-opacity": 0.22,
      }));
    }
    const line = el("line", {
      x1: sx, y1: sy, x2: ex, y2: ey,
      stroke: color,
      "stroke-width": strokeW,
      "stroke-opacity": e.decoy ? 0.98 : Math.max(0.22, stab),
      "marker-end": marker,
      "data-decoy": e.decoy ? "true" : "false",
      style: "cursor: pointer;",
    });
    if (e.low_resolution || e.decoy) line.setAttribute("stroke-dasharray", e.decoy ? "6,3" : "4,3");

    const info = `${e.source} -> ${e.target} | lags=[${e.lags.sort().join(",")}] | stab=${fmtNum(stab, 2)} | coef=${fmtNum(e.coef_mean, 3)} +/- ${fmtNum(e.coef_std, 3)}${e.decoy ? " | DECOY EDGE" : ""}`;
    line.addEventListener("mouseenter", () => { tooltipHost.textContent = info; });
    svg.appendChild(line);

    if (e.decoy) {
      const mx = (sx + ex) / 2;
      const my = (sy + ey) / 2;
      svg.appendChild(el("rect", {
        x: mx - 38, y: my - 9, width: 76, height: 15, rx: 3,
        fill: "#0c1117", stroke: "#f59e0b", "stroke-width": 1,
      }));
      svg.appendChild(el("text", {
        x: mx, y: my + 2, "text-anchor": "middle", fill: "#f59e0b", "font-size": 9, class: "mono",
      }, `DECOY ${fmtNum(stab, 2)}`));
    }
  }

  // Nodes
  for (const [name, [cx, cy]] of Object.entries(NODE_POS)) {
    const isKnob = ["temp_sp", "coolant_flow", "feed_rate", "aux_fan"].includes(name);
    const isCore = name === "temp_core";
    const stroke = isCore ? "#f59e0b" : (isKnob ? "#38bdf8" : "#273241");
    svg.appendChild(el("rect", {
      x: cx - 44, y: cy - 11, width: 88, height: 22, rx: 4,
      fill: "#0c1117", stroke, "stroke-width": isCore || isKnob ? 1.3 : 1,
    }));
    svg.appendChild(el("text", {
      x: cx, y: cy + 3.5, "text-anchor": "middle", fill: "#e5ebf1", "font-size": 10, class: "mono",
    }, name));
  }
  graphHost.appendChild(svg);

  // Knob status timeline for matching stage + decoy stability indicator
  const decoyBadge = document.createElement("span");
  const dStab = Number(snap.decoy_stability ?? 0);
  decoyBadge.className = `knob-tag ${dStab > 0 ? "unidentified" : "interventional"}`;
  decoyBadge.textContent = `decoy(aux_fan->temp_core): ${fmtNum(dStab, 2)}`;
  knobHost.appendChild(decoyBadge);

  const tl = charts?.knob_status_timeline || [];
  const kMatch = tl.find((x) => x.label === snap.label) || tl[tl.length - 1];
  if (kMatch && kMatch.statuses) {
    for (const [k, st] of Object.entries(kMatch.statuses)) {
      const span = document.createElement("span");
      const cls = st === "identified_interventional" ? "interventional" : (st === "unidentified" ? "unidentified" : "");
      span.className = `knob-tag ${cls}`;
      span.textContent = `${k}: ${st}`;
      knobHost.appendChild(span);
    }
  }
}
