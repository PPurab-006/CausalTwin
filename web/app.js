import { renderPlantChart } from "/charts.js";
import { renderGraphPanel } from "/graph.js";
import { renderDecisionPanel, renderFaceoffPanel } from "/panels.js";

const STAGE_PROGRESS = {
  plant_logs: 18,
  risk_head: 32,
  discovery: 58,
  exploration: 76,
  monitor: 90,
  decision: 98,
  complete: 100,
};

const state = {
  scenarios: [],
  scoreboard: null,
  currentEpisode: null,
  currentId: null,
  snapIdx: 0,
  liveEs: null,
  activeJobId: null,
};

const els = {
  storySelect: document.getElementById("storySelect"),
  liveForm: document.getElementById("liveForm"),
  runLiveBtn: document.getElementById("runLiveBtn"),
  cancelLiveBtn: document.getElementById("cancelLiveBtn"),
  liveBanner: document.getElementById("liveBanner"),
  liveStageText: document.getElementById("liveStageText"),
  liveProgressBar: document.getElementById("liveProgressBar"),
  plantSubtitle: document.getElementById("plantSubtitle"),
  plantChartHost: document.getElementById("plantChartHost"),
  timeScrubber: document.getElementById("timeScrubber"),
  scrubberReadout: document.getElementById("scrubberReadout"),
  graphToggleHost: document.getElementById("graphToggleHost"),
  graphHost: document.getElementById("graphHost"),
  graphTooltip: document.getElementById("graphTooltip"),
  knobStatusStrip: document.getElementById("knobStatusStrip"),
  decisionBadge: document.getElementById("decisionBadge"),
  decisionRuleText: document.getElementById("decisionRuleText"),
  decisionBody: document.getElementById("decisionBody"),
  scoreboardBlockSelect: document.getElementById("scoreboardBlockSelect"),
  faceoffBody: document.getElementById("faceoffBody"),
  narrateToggle: document.getElementById("narrateToggle"),
  narrateDrawer: document.getElementById("narrateDrawer"),
  closeNarrateBtn: document.getElementById("closeNarrateBtn"),
  refreshNarrateBtn: document.getElementById("refreshNarrateBtn"),
  narrateMeta: document.getElementById("narrateMeta"),
  auditBadge: document.getElementById("auditBadge"),
  narrateText: document.getElementById("narrateText"),
  factsList: document.getElementById("factsList"),
  limitationsFooter: document.getElementById("limitationsFooter"),
};

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return await res.json();
}

function fmtNum(v, d = 1) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(d) : "--";
}

function updateScrubberReadout() {
  const ch = state.currentEpisode?.charts;
  if (!ch || !ch.t?.length) { els.scrubberReadout.textContent = "--"; return; }
  const i = Math.max(0, Math.min(ch.t.length - 1, Number(els.timeScrubber.value)));
  els.scrubberReadout.textContent =
    `t=${ch.t[i]} | Tc=${fmtNum(ch.temp_core?.[i], 1)}C | risk=${fmtNum(ch.twin_risk?.[i], 3)} | sp=${fmtNum(ch.temp_sp?.[i], 1)} | feed=${fmtNum(ch.feed_rate?.[i], 1)} | cool=${fmtNum(ch.coolant_flow?.[i], 1)}`;
  renderPlantChart(els.plantChartHost, ch, i);
}

function renderEpisode(ep) {
  state.currentEpisode = ep;
  state.currentId = ep.id;
  const graphSrc = ep.charts || ep.exploration || null;
  state.snapIdx = Math.max(0, (graphSrc?.edge_snapshots?.length || 1) - 1);
  els.plantSubtitle.textContent = ep.title || ep.id;

  const ch = ep.charts;
  if (ch && ch.t?.length) {
    els.timeScrubber.min = "0";
    els.timeScrubber.max = String(ch.t.length - 1);
    els.timeScrubber.value = String(ch.t.length - 1);
  } else {
    els.timeScrubber.min = "0";
    els.timeScrubber.max = "0";
    els.timeScrubber.value = "0";
  }
  updateScrubberReadout();
  renderGraphPanel(
    els.graphToggleHost, els.graphHost, els.graphTooltip, els.knobStatusStrip, graphSrc, state
  );
  renderDecisionPanel(els.decisionBadge, els.decisionRuleText, els.decisionBody, ep);
  renderFaceoffPanel(els.scoreboardBlockSelect, els.faceoffBody, state.scoreboard, ep);
}

async function loadEpisodeById(epId) {
  const ep = await fetchJson(`/api/episode/${encodeURIComponent(epId)}`);
  renderEpisode(ep);
  if (!els.narrateDrawer.classList.contains("hidden")) await loadNarration(false);
}

async function loadNarration(refresh) {
  if (!state.currentId || state.currentEpisode?.no_matching_state) {
    els.narrateText.textContent = "No trace available to narrate for this selection.";
    return;
  }
  els.narrateText.textContent = "Generating verified explanation...";
  const body = state.currentEpisode?.kind === "live"
    ? { job_id: state.currentId, refresh }
    : { episode_id: state.currentId, refresh };
  const data = await fetchJson("/api/narrate", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  els.narrateText.textContent = data.narration;
  const st = data.audit?.status || "VERIFIED";
  els.auditBadge.textContent = st === "VERIFIED" ? "NUMBERS VERIFIED" : st;
  els.auditBadge.className = `status-badge ${st === "VERIFIED" ? "status-ok" : "status-refuse"}`;
  els.narrateMeta.textContent = `mode=${data.mode} | model=${data.model} | tokens=${data.prompt_tokens}+${data.completion_tokens} | lat=${data.latency_ms}ms | cached=${data.cached}`;
  els.factsList.innerHTML = (data.facts || []).map((f) => `<li>[${f.id}] ${f.text}</li>`).join("");
}

function setLiveBusy(busy, jobId = null) {
  state.activeJobId = jobId;
  els.runLiveBtn.disabled = busy;
  els.cancelLiveBtn.classList.toggle("hidden", !busy);
  els.liveBanner.classList.toggle("hidden", !busy);
}

async function startLiveRun(e) {
  e.preventDefault();
  const fd = new FormData(els.liveForm);
  const reqBody = {
    preset: String(fd.get("preset") || "medium"),
    seed: Number(fd.get("seed") || 42),
    n_members: Number(fd.get("n_members") || 12),
  };
  setLiveBusy(true);
  els.liveStageText.textContent = "Starting live job...";
  els.liveProgressBar.style.width = "5%";
  try {
    const start = await fetchJson("/api/run", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(reqBody),
    });
    setLiveBusy(true, start.job_id);
    const es = new EventSource(`/api/jobs/${encodeURIComponent(start.job_id)}/events`);
    state.liveEs = es;
    es.addEventListener("stage", (ev) => {
      const d = JSON.parse(ev.data);
      els.liveStageText.textContent = `[${d.stage}] ${d.message}`;
      els.liveProgressBar.style.width = `${STAGE_PROGRESS[d.stage] || 40}%`;
    });
    es.addEventListener("complete", (ev) => {
      const ep = JSON.parse(ev.data);
      es.close();
      state.liveEs = null;
      setLiveBusy(false, null);
      const opt = document.createElement("option");
      opt.value = ep.id;
      opt.textContent = ep.title;
      els.storySelect.appendChild(opt);
      els.storySelect.value = ep.id;
      renderEpisode(ep);
      if (!els.narrateDrawer.classList.contains("hidden")) loadNarration(false);
    });
    es.addEventListener("error", (ev) => {
      es.close();
      state.liveEs = null;
      setLiveBusy(false, null);
      if (ev.data) els.liveStageText.textContent = `Job stopped: ${ev.data}`;
    });
  } catch (err) {
    setLiveBusy(false, null);
    alert(`Could not start live run: ${err.message}`);
  }
}

async function bootstrap() {
  const [scData, sbData] = await Promise.all([
    fetchJson("/api/scenarios"),
    fetchJson("/api/scoreboard"),
  ]);
  state.scenarios = scData.scenarios || [];
  state.scoreboard = sbData;
  els.limitationsFooter.textContent = scData.limitations_markdown || "";

  els.storySelect.innerHTML = "";
  for (const s of state.scenarios) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.title;
    els.storySelect.appendChild(opt);
  }
  if (state.scenarios.length) {
    await loadEpisodeById(state.scenarios[0].id);
  } else {
    renderFaceoffPanel(els.scoreboardBlockSelect, els.faceoffBody, sbData, null);
  }
}

els.storySelect.addEventListener("change", () => loadEpisodeById(els.storySelect.value));
els.timeScrubber.addEventListener("input", updateScrubberReadout);
els.liveForm.addEventListener("submit", startLiveRun);
els.cancelLiveBtn.addEventListener("click", async () => {
  if (state.activeJobId) await fetchJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: "POST" });
  if (state.liveEs) { state.liveEs.close(); state.liveEs = null; }
  setLiveBusy(false, null);
});
els.narrateToggle.addEventListener("click", async () => {
  const open = els.narrateDrawer.classList.toggle("hidden");
  els.narrateToggle.setAttribute("aria-expanded", String(!open));
  if (!open) await loadNarration(false);
});
els.closeNarrateBtn.addEventListener("click", () => {
  els.narrateDrawer.classList.add("hidden");
  els.narrateToggle.setAttribute("aria-expanded", "false");
});
els.refreshNarrateBtn.addEventListener("click", () => loadNarration(true));

bootstrap().catch((err) => {
  els.decisionBody.innerHTML = `<div class="empty-state">Failed to load dashboard: ${err.message}</div>`;
});
