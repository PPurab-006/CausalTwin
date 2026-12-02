const NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, text = null) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    n.setAttribute(k, String(v));
  }
  if (text !== null) n.textContent = text;
  return n;
}

export function renderPlantChart(host, charts, selectedIdx) {
  host.innerHTML = "";
  if (!charts || !charts.t || !charts.t.length) {
    host.innerHTML = '<div class="empty-state">No plant telemetry series for this story.</div>';
    return;
  }
  const W = 580;
  const H = 250;
  const padL = 44;
  const padR = 44;
  const padT = 16;
  const splitY = 148;
  const padB = 24;

  const tArr = charts.t;
  const tcArr = charts.temp_core;
  const rkArr = charts.twin_risk;
  const tMin = tArr[0];
  const tMax = Math.max(tMin + 1, tArr[tArr.length - 1]);

  const al = Number(charts.alarm_limit ?? 78.0);
  let tcMin = Math.min(...tcArr, al - 3);
  let tcMax = Math.max(...tcArr, al + 2);
  if (tcMax - tcMin < 2) { tcMin -= 1; tcMax += 1; }

  const xOf = (t) => padL + ((t - tMin) / (tMax - tMin)) * (W - padL - padR);
  const yTemp = (v) => (splitY - 12) - ((v - tcMin) / (tcMax - tcMin)) * (splitY - 12 - padT);
  const yRisk = (r) => (H - padB) - Math.max(0, Math.min(1, r)) * (H - padB - splitY - 10);

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Plant temperature and risk timeline" });

  // Probe pulse bands
  const probeTimes = (charts.commands || []).filter((c) => c.source === "probe").map((c) => c.t);
  if (probeTimes.length) {
    const pMin = Math.min(...probeTimes);
    const pMax = Math.max(...probeTimes) + 1;
    const x1 = xOf(pMin);
    const wP = Math.max(4, xOf(pMax) - x1);
    svg.appendChild(el("rect", { x: x1, y: padT, width: wP, height: H - padT - padB, fill: "#22c55e", class: "probe-pulse" }));
  }

  // Alarm limit line
  const yAl = yTemp(al);
  svg.appendChild(el("line", { x1: padL, y1: yAl, x2: W - padR, y2: yAl, stroke: "#ef4444", "stroke-dasharray": "4,3", "stroke-width": 1.2 }));
  svg.appendChild(el("text", { x: W - padR + 4, y: yAl + 3, fill: "#ef4444", "font-size": 10, class: "mono" }, `${al.toFixed(1)}C`));

  // Divider between temperature & risk tracks
  svg.appendChild(el("line", { x1: padL, y1: splitY, x2: W - padR, y2: splitY, stroke: "#273241", "stroke-width": 1 }));
  const yTarget = yRisk(0.10);
  svg.appendChild(el("line", { x1: padL, y1: yTarget, x2: W - padR, y2: yTarget, stroke: "#38bdf8", "stroke-opacity": 0.4, "stroke-dasharray": "3,3", "stroke-width": 1 }));

  // Curves
  const tcPts = tArr.map((t, i) => `${xOf(t).toFixed(1)},${yTemp(tcArr[i]).toFixed(1)}`).join(" ");
  const rkPts = tArr.map((t, i) => `${xOf(t).toFixed(1)},${yRisk(rkArr[i]).toFixed(1)}`).join(" ");
  svg.appendChild(el("polyline", { points: tcPts, fill: "none", stroke: "#e5ebf1", "stroke-width": 1.5 }));
  svg.appendChild(el("polyline", { points: rkPts, fill: "none", stroke: "#38bdf8", "stroke-width": 1.5 }));

  // Observable events
  for (const ev of charts.events || []) {
    const xv = xOf(ev.t);
    const col = ev.event_type === "failure" ? "#ef4444" : "#f59e0b";
    svg.appendChild(el("line", { x1: xv, y1: padT, x2: xv, y2: splitY - 10, stroke: col, "stroke-opacity": 0.55, "stroke-width": 1 }));
  }

  // Action command markers
  for (const cmd of charts.commands || []) {
    if (cmd.source !== "action") continue;
    const xv = xOf(cmd.t);
    svg.appendChild(el("line", { x1: xv, y1: padT, x2: xv, y2: H - padB, stroke: "#f59e0b", "stroke-width": 1.6 }));
    svg.appendChild(el("circle", { cx: xv, cy: padT + 4, r: 3.5, fill: "#f59e0b" }));
  }

  // Scrubber cursor
  const idx = Math.max(0, Math.min(tArr.length - 1, selectedIdx));
  const curX = xOf(tArr[idx]);
  svg.appendChild(el("line", { x1: curX, y1: padT, x2: curX, y2: H - padB, stroke: "#38bdf8", "stroke-width": 1.2, "stroke-dasharray": "2,2" }));
  svg.appendChild(el("circle", { cx: curX, cy: yTemp(tcArr[idx]), r: 3.5, fill: "#e5ebf1" }));
  svg.appendChild(el("circle", { cx: curX, cy: yRisk(rkArr[idx]), r: 3.5, fill: "#38bdf8" }));

  // Axis labels
  svg.appendChild(el("text", { x: 4, y: padT + 8, fill: "#93a3b5", "font-size": 10, class: "mono" }, `${tcMax.toFixed(0)}C`));
  svg.appendChild(el("text", { x: 4, y: splitY - 12, fill: "#93a3b5", "font-size": 10, class: "mono" }, `${tcMin.toFixed(0)}C`));
  svg.appendChild(el("text", { x: 4, y: splitY + 12, fill: "#38bdf8", "font-size": 10, class: "mono" }, "1.0"));
  svg.appendChild(el("text", { x: 4, y: H - padB, fill: "#38bdf8", "font-size": 10, class: "mono" }, "0.0"));
  svg.appendChild(el("text", { x: padL, y: H - 6, fill: "#93a3b5", "font-size": 10, class: "mono" }, `t=${tMin}`));
  svg.appendChild(el("text", { x: W - padR - 48, y: H - 6, fill: "#93a3b5", "font-size": 10, class: "mono" }, `t=${tMax}`));

  host.appendChild(svg);
}
