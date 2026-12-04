(() => {
  "use strict";

  const el = {
    wsIndicator: document.getElementById("ws-indicator"),
    statFps: document.getElementById("stat-fps"),
    statPose: document.getElementById("stat-pose"),
    statFace: document.getElementById("stat-face"),
    statReID: document.getElementById("stat-reid"),
    statDevice: document.getElementById("stat-device"),
    badgeReID: document.getElementById("badge-reid"),
    badgeBackend: document.getElementById("badge-backend"),
    sourceForm: document.getElementById("source-form"),
    sourceInput: document.getElementById("source-input"),
    btnSkeleton: document.getElementById("btn-skeleton"),
    btnDebug: document.getElementById("btn-debug"),
    tracksSummary: document.getElementById("tracks-summary"),
    tracksGrid: document.getElementById("tracks-grid"),
    sliderFace: document.getElementById("slider-face-thresh"),
    sliderMargin: document.getElementById("slider-margin"),
    sliderReID: document.getElementById("slider-reid-thresh"),
    valFace: document.getElementById("val-face-thresh"),
    valMargin: document.getElementById("val-margin"),
    valReID: document.getElementById("val-reid-thresh"),
    eventLog: document.getElementById("event-log"),
    btnClearLog: document.getElementById("btn-clear-log"),
    registryCount: document.getElementById("registry-count"),
    registryList: document.getElementById("registry-list"),
    enrollForm: document.getElementById("enroll-form"),
    enrollName: document.getElementById("enroll-name"),
    enrollFiles: document.getElementById("enroll-files"),
    fileLabel: document.getElementById("file-label"),
    btnEnrollSnapshot: document.getElementById("btn-enroll-snapshot"),
    enrollStatus: document.getElementById("enroll-status"),
    conflictBanner: document.getElementById("conflict-banner"),
    conflictText: document.getElementById("conflict-text"),
    btnForceEnroll: document.getElementById("btn-force-enroll"),
    btnCancelEnroll: document.getElementById("btn-cancel-enroll"),
  };

  let configState = {
    face_threshold: 0.55,
    margin_delta: 0.08,
    reid_threshold: 0.68,
    show_skeleton: true,
    show_debug: true,
  };
  let pendingEnrollAction = null;
  let sliderTimer = null;
  let renderedEvents = [];

  function escapeHtml(text) {
    return String(text ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function showEnrollStatus(msg, isError = false) {
    el.enrollStatus.textContent = msg;
    el.enrollStatus.classList.remove("hidden", "error");
    if (isError) el.enrollStatus.classList.add("error");
  }

  function hideConflict() {
    el.conflictBanner.classList.add("hidden");
    pendingEnrollAction = null;
  }

  async function patchConfig(partial) {
    try {
      const resp = await fetch("/api/config", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(partial),
      });
      if (!resp.ok) return;
      configState = await resp.json();
      syncConfigUI();
    } catch (err) {
      console.error("Config update error:", err);
    }
  }

  function syncConfigUI() {
    el.sliderFace.value = configState.face_threshold;
    el.sliderMargin.value = configState.margin_delta;
    el.sliderReID.value = configState.reid_threshold;
    el.valFace.textContent = Number(configState.face_threshold).toFixed(2);
    el.valMargin.textContent = Number(configState.margin_delta).toFixed(2);
    el.valReID.textContent = Number(configState.reid_threshold).toFixed(2);
    el.btnSkeleton.classList.toggle("active", Boolean(configState.show_skeleton));
    el.btnDebug.classList.toggle("active", Boolean(configState.show_debug));
  }

  function renderTelemetry(t) {
    if (!t) return;
    el.statFps.textContent = Number(t.fps || 0).toFixed(1);
    el.statPose.textContent = `${Number(t.pose_ms || 0).toFixed(1)} ms`;
    el.statFace.textContent = `${Number(t.face_ms || 0).toFixed(1)} ms`;
    el.statReID.textContent = `${Number(t.reid_ms || 0).toFixed(1)} ms`;
    el.statDevice.textContent = String(t.device || "--").toUpperCase();
    el.badgeReID.textContent = String(t.reid_backbone || "OSNET").toUpperCase();
    el.badgeBackend.textContent = String(t.registry_backend || "NUMPY").toUpperCase();
    if (!el.sourceInput.matches(":focus") && t.source !== undefined) {
      el.sourceInput.placeholder = `Source: ${t.source}`;
    }
  }

  function renderTracks(tracks, telemetry) {
    const tList = tracks || [];
    const locked = telemetry ? telemetry.locked_count : 0;
    const unk = telemetry ? telemetry.unknown_count : 0;
    el.tracksSummary.textContent = `${tList.length} Active | ${locked} Locked | ${unk} Unknown`;

    if (tList.length === 0) {
      el.tracksGrid.innerHTML = '<div class="empty-state">No people currently tracked in frame.</div>';
      return;
    }

    el.tracksGrid.innerHTML = tList
      .map((trk) => {
        const cls = trk.state === "LOCKED" ? "locked" : trk.state === "UNKNOWN" ? "unknown" : "verifying";
        const conf = trk.confidence > 0 ? trk.confidence.toFixed(2) : "--";
        const gateText = trk.gate_passed
          ? `yaw ${trk.yaw_deg ?? 0}° | blur ${trk.sharpness ?? 0}`
          : `gate: ${trk.gate_reason || "wait"}`;
        return `
          <div class="track-card ${cls}">
            <div class="track-top">
              <span class="track-name">#${trk.track_id} ${escapeHtml(trk.label)}</span>
              <span class="mono">${escapeHtml(trk.modality)}</span>
            </div>
            <div class="track-meta mono">sim: ${conf} · votes: ${escapeHtml(trk.votes)} · ${escapeHtml(gateText)}</div>
          </div>
        `;
      })
      .join("");
  }

  function prependEvents(newEvents) {
    if (!newEvents || newEvents.length === 0) return;
    renderedEvents = [...newEvents, ...renderedEvents].slice(0, 80);
    el.eventLog.innerHTML = renderedEvents
      .map(
        (ev) => `
        <div class="event-item ${escapeHtml(ev.kind)}">
          <span class="event-ts mono">${escapeHtml(ev.timestamp)}</span>
          <div>
            <span class="mono muted">${escapeHtml(ev.modality || "")}</span>
            <span>${escapeHtml(ev.message)}</span>
          </div>
        </div>
      `
      )
      .join("");
  }

  async function refreshRegistry() {
    try {
      const resp = await fetch("/api/registry");
      if (!resp.ok) return;
      const data = await resp.json();
      const persons = data.persons || [];
      el.registryCount.textContent = `${persons.length} Enrolled (${String(data.backend || "").toUpperCase()})`;

      if (persons.length === 0) {
        el.registryList.innerHTML = '<div class="empty-state">No identities enrolled yet.</div>';
        return;
      }

      el.registryList.innerHTML = persons
        .map(
          (p) => `
          <div class="registry-item">
            <div>
              <div class="registry-item-name">${escapeHtml(p.name)}</div>
              <div class="registry-item-meta mono">${p.sample_count} templates · ${escapeHtml(p.person_id)}</div>
            </div>
            <button class="btn btn-ghost btn-delete" data-person-id="${escapeHtml(p.person_id)}" type="button">Delete</button>
          </div>
        `
        )
        .join("");

      el.registryList.querySelectorAll(".btn-delete").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const pid = btn.getAttribute("data-person-id");
          if (!pid) return;
          const delResp = await fetch(`/api/registry/${encodeURIComponent(pid)}`, { method: "DELETE" });
          if (delResp.ok) {
            showEnrollStatus("Identity removed from registry.");
            refreshRegistry();
          }
        });
      });
    } catch (err) {
      console.error("Failed refreshing registry:", err);
    }
  }

  async function submitUploadEnroll(force = false) {
    const name = el.enrollName.value.trim();
    const files = el.enrollFiles.files;
    if (!name) {
      showEnrollStatus("Please enter a person name.", true);
      return;
    }
    if (!files || files.length === 0) {
      showEnrollStatus("Select at least one photo, or click 'Capture Live'.", true);
      return;
    }

    const fd = new FormData();
    fd.append("name", name);
    fd.append("force", force ? "true" : "false");
    for (const f of files) {
      fd.append("files", f);
    }

    const resp = await fetch("/api/registry/enroll", { method: "POST", body: fd });
    const data = await resp.json();
    if (resp.status === 409) {
      el.conflictText.textContent = data.detail || "Potential duplicate identity detected.";
      el.conflictBanner.classList.remove("hidden");
      pendingEnrollAction = () => submitUploadEnroll(true);
      return;
    }
    if (!resp.ok) {
      showEnrollStatus(data.detail || "Enrollment failed.", true);
      return;
    }

    hideConflict();
    showEnrollStatus(`Enrolled ${data.person.name} (+${data.accepted_count} clean, ${data.rejected_count} filtered).`);
    el.enrollFiles.value = "";
    el.fileLabel.textContent = "Select multi-angle photos (optional for live capture)";
    refreshRegistry();
  }

  async function submitSnapshotEnroll(force = false) {
    const name = el.enrollName.value.trim();
    if (!name) {
      showEnrollStatus("Enter a name before capturing from live feed.", true);
      return;
    }
    const resp = await fetch("/api/registry/enroll-snapshot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, force }),
    });
    const data = await resp.json();
    if (resp.status === 409) {
      el.conflictText.textContent = data.detail || "Potential duplicate identity detected.";
      el.conflictBanner.classList.remove("hidden");
      pendingEnrollAction = () => submitSnapshotEnroll(true);
      return;
    }
    if (!resp.ok) {
      showEnrollStatus(data.detail || "Live capture failed Quality Gate.", true);
      return;
    }
    hideConflict();
    showEnrollStatus(`Captured & enrolled ${data.person.name} (total=${data.person.sample_count}).`);
    refreshRegistry();
  }

  function scheduleSliderPatch() {
    el.valFace.textContent = Number(el.sliderFace.value).toFixed(2);
    el.valMargin.textContent = Number(el.sliderMargin.value).toFixed(2);
    el.valReID.textContent = Number(el.sliderReID.value).toFixed(2);
    if (sliderTimer) clearTimeout(sliderTimer);
    sliderTimer = setTimeout(() => {
      patchConfig({
        face_threshold: Number(el.sliderFace.value),
        margin_delta: Number(el.sliderMargin.value),
        reid_threshold: Number(el.sliderReID.value),
      });
    }, 90);
  }

  function connectWebSocket() {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/events`);

    ws.onopen = () => {
      el.wsIndicator.classList.remove("error");
      el.wsIndicator.classList.add("connected");
    };

    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        renderTelemetry(msg.telemetry);
        renderTracks(msg.tracks, msg.telemetry);
        if (msg.events && msg.events.length > 0) {
          prependEvents(msg.events);
          if (msg.events.some((e) => e.kind === "REGISTRY")) {
            refreshRegistry();
          }
        }
      } catch (err) {
        console.error("WebSocket message parse error:", err);
      }
    };

    ws.onclose = () => {
      el.wsIndicator.classList.remove("connected");
      el.wsIndicator.classList.add("error");
      setTimeout(connectWebSocket, 1500);
    };
  }

  // Event bindings
  el.sliderFace.addEventListener("input", scheduleSliderPatch);
  el.sliderMargin.addEventListener("input", scheduleSliderPatch);
  el.sliderReID.addEventListener("input", scheduleSliderPatch);

  el.btnSkeleton.addEventListener("click", () => {
    patchConfig({ show_skeleton: !configState.show_skeleton });
  });

  el.btnDebug.addEventListener("click", () => {
    patchConfig({ show_debug: !configState.show_debug });
  });

  el.sourceForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const src = el.sourceInput.value.trim();
    if (!src) return;
    await fetch("/api/source", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: src }),
    });
    el.sourceInput.value = "";
  });

  el.enrollFiles.addEventListener("change", () => {
    const count = el.enrollFiles.files ? el.enrollFiles.files.length : 0;
    el.fileLabel.textContent = count > 0 ? `${count} image(s) selected` : "Select multi-angle photos (optional for live capture)";
  });

  el.enrollForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitUploadEnroll(false);
  });

  el.btnEnrollSnapshot.addEventListener("click", () => submitSnapshotEnroll(false));
  el.btnForceEnroll.addEventListener("click", () => {
    if (pendingEnrollAction) pendingEnrollAction();
  });
  el.btnCancelEnroll.addEventListener("click", hideConflict);
  el.btnClearLog.addEventListener("click", () => {
    renderedEvents = [];
    el.eventLog.innerHTML = '<div class="empty-state">Log cleared.</div>';
  });

  // Boot
  fetch("/api/config")
    .then((r) => r.json())
    .then((cfg) => {
      configState = cfg;
      syncConfigUI();
    })
    .catch(() => {});

  refreshRegistry();
  connectWebSocket();
})();
