(() => {
  "use strict";

  const COCO_SKELETON = [
    [0, 1], [0, 2], [1, 3], [2, 4],
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12],
    [11, 13], [13, 15], [12, 14], [14, 16],
  ];

  const COLORS = {
    LOCKED: "#10B981",
    VERIFYING: "#F59E0B",
    UNKNOWN: "#FF2A4D",
    SKELETON: "#56C4E6",
  };

  const el = {
    wsIndicator: document.getElementById("ws-indicator"),
    statFps: document.getElementById("stat-fps"),
    statPose: document.getElementById("stat-pose"),
    statFace: document.getElementById("stat-face"),
    statReID: document.getElementById("stat-reid"),
    statDevice: document.getElementById("stat-device"),
    badgeReID: document.getElementById("badge-reid"),
    badgeBackend: document.getElementById("badge-backend"),
    backendForm: document.getElementById("backend-form"),
    backendInput: document.getElementById("backend-input"),
    sourceForm: document.getElementById("source-form"),
    sourceInput: document.getElementById("source-input"),
    btnBrowserCam: document.getElementById("btn-browser-cam"),
    btnSkeleton: document.getElementById("btn-skeleton"),
    btnDebug: document.getElementById("btn-debug"),
    mjpegStream: document.getElementById("mjpeg-stream"),
    camVideo: document.getElementById("browser-cam-video"),
    camOverlay: document.getElementById("browser-cam-overlay"),
    cloudSetupCard: document.getElementById("cloud-setup-card"),
    cloudSetupDesc: document.getElementById("cloud-setup-desc"),
    btnClearBackend: document.getElementById("btn-clear-backend"),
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

  function isLocalOriginHost() {
    const host = window.location.hostname;
    return host === "localhost" || host === "127.0.0.1";
  }

  function resolveInitialBackend() {
    const params = new URLSearchParams(window.location.search);
    const paramApi = params.get("api") || params.get("backend");
    if (paramApi) {
      const cleaned = paramApi.replace(/\/+$/, "");
      localStorage.setItem("poseid_api_base", cleaned);
      return cleaned;
    }
    const stored = localStorage.getItem("poseid_api_base");
    if (stored && !stored.includes(".modal.run")) return stored.replace(/\/+$/, "");
    if (isLocalOriginHost()) {
      return window.location.origin;
    }
    return "";
  }

  let apiBase = resolveInitialBackend();
  let backendReachable = false;
  let configState = {
    face_threshold: 0.55,
    margin_delta: 0.08,
    reid_threshold: 0.76,
    show_skeleton: true,
    show_debug: true,
  };
  let pendingEnrollAction = null;
  let sliderTimer = null;
  let renderedEvents = [];
  let eventsSocket = null;

  // 60 FPS client video + smoothed overlay state
  let browserCamActive = false;
  let camMediaStream = null;
  let camCaptureCanvas = null;
  let inferSocket = null;
  let inferInFlight = false;
  let camPumpTimer = null;
  let overlayRafId = null;
  const smoothedTracks = new Map();

  function showCloudSetup(message, allowClear = false) {
    if (!el.cloudSetupCard) return;
    if (message && el.cloudSetupDesc) {
      el.cloudSetupDesc.textContent = message;
    }
    if (el.btnClearBackend) {
      el.btnClearBackend.classList.toggle("hidden", !allowClear);
    }
    el.mjpegStream.removeAttribute("src");
    el.mjpegStream.classList.add("hidden");
    el.cloudSetupCard.classList.remove("hidden");
  }

  function hideCloudSetup() {
    if (el.cloudSetupCard) {
      el.cloudSetupCard.classList.add("hidden");
    }
    if (!browserCamActive) {
      el.mjpegStream.classList.remove("hidden");
    }
  }

  function apiUrl(path) {
    return `${apiBase}${path}`;
  }

  function wsUrl(path) {
    if (!apiBase) return "";
    const u = new URL(apiBase);
    u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
    const [pathname, search] = path.split("?");
    u.pathname = pathname;
    u.search = search ? `?${search}` : "";
    return u.toString();
  }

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
    if (!apiBase) return;
    try {
      const resp = await fetch(apiUrl("/api/config"), {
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
    if (!apiBase) return;
    try {
      const resp = await fetch(apiUrl("/api/registry"));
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
          const delResp = await fetch(apiUrl(`/api/registry/${encodeURIComponent(pid)}`), { method: "DELETE" });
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

  async function parseJsonSafe(resp) {
    const rawText = await resp.text();
    if (!rawText) return {};
    try {
      return JSON.parse(rawText);
    } catch (_) {
      return { detail: rawText.slice(0, 180) };
    }
  }

  async function prepareUploadBlob(file) {
    if (typeof createImageBitmap !== "function") return { blob: file, filename: file.name || "photo.jpg" };
    let bmp = null;
    try {
      bmp = await createImageBitmap(file);
      const maxSide = Math.max(bmp.width, bmp.height);
      const scale = maxSide > 1280 ? 1280 / maxSide : 1;
      const w = Math.max(2, Math.round(bmp.width * scale));
      const h = Math.max(2, Math.round(bmp.height * scale));
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(bmp, 0, 0, w, h);
      const jpegBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.90));
      if (jpegBlob && jpegBlob.size > 0) {
        const stem = (file.name || "photo").replace(/\.[^.]+$/, "");
        return { blob: jpegBlob, filename: `${stem}.jpg` };
      }
    } catch (_) {
      // Fallback to raw File upload if browser cannot decode format
    } finally {
      if (bmp && typeof bmp.close === "function") bmp.close();
    }
    return { blob: file, filename: file.name || "photo.jpg" };
  }

  async function submitUploadEnroll(force = false) {
    if (!apiBase) {
      showEnrollStatus("Connect your Colab T4 GPU backend first (click Colab T4 GPU -> Run all).", true);
      return;
    }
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

    const submitBtn = el.enrollForm.querySelector('button[type="submit"]');
    if (submitBtn) submitBtn.disabled = true;
    showEnrollStatus(`Processing & uploading ${files.length} photo(s)...`);

    try {
      const fd = new FormData();
      fd.append("name", name);
      fd.append("force", force ? "true" : "false");
      for (const f of files) {
        const prepared = await prepareUploadBlob(f);
        fd.append("files", prepared.blob, prepared.filename);
      }

      const resp = await fetch(apiUrl("/api/registry/enroll"), { method: "POST", body: fd });
      const data = await parseJsonSafe(resp);
      if (resp.status === 409) {
        el.conflictText.textContent = data.detail || "Potential duplicate identity detected.";
        el.conflictBanner.classList.remove("hidden");
        pendingEnrollAction = () => submitUploadEnroll(true);
        showEnrollStatus("Duplicate check paused enrollment — choose Force Enroll or Cancel.", true);
        return;
      }
      if (!resp.ok) {
        const reasons = Array.isArray(data.rejected_reasons) && data.rejected_reasons.length
          ? ` [${data.rejected_reasons.join(", ")}]`
          : "";
        showEnrollStatus((data.detail || `Enrollment failed (HTTP ${resp.status}).`) + reasons, true);
        return;
      }

      hideConflict();
      showEnrollStatus(`Enrolled ${data.person.name} (+${data.accepted_count} clean, ${data.rejected_count} filtered).`);
      el.enrollFiles.value = "";
      el.fileLabel.textContent = "Select multi-angle photos (optional for live capture)";
      refreshRegistry();
    } catch (err) {
      showEnrollStatus(
        `Upload failed — cannot reach backend (${apiBase}). Paste a live Colab/local URL above and click Connect.`,
        true
      );
      console.error("Upload enroll error:", err);
    } finally {
      if (submitBtn) submitBtn.disabled = false;
    }
  }

  async function submitSnapshotEnroll(force = false) {
    if (!apiBase) {
      showEnrollStatus("Connect your Colab T4 GPU backend first (click Colab T4 GPU -> Run all).", true);
      return;
    }
    const name = el.enrollName.value.trim();
    if (!name) {
      showEnrollStatus("Enter a name before capturing from live feed.", true);
      return;
    }
    el.btnEnrollSnapshot.disabled = true;
    showEnrollStatus("Capturing live frame & extracting face...");
    try {
      const resp = await fetch(apiUrl("/api/registry/enroll-snapshot"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, force }),
      });
      const data = await parseJsonSafe(resp);
      if (resp.status === 409) {
        el.conflictText.textContent = data.detail || "Potential duplicate identity detected.";
        el.conflictBanner.classList.remove("hidden");
        pendingEnrollAction = () => submitSnapshotEnroll(true);
        showEnrollStatus("Duplicate check paused capture — choose Force Enroll or Cancel.", true);
        return;
      }
      if (!resp.ok) {
        showEnrollStatus(data.detail || `Live capture failed (HTTP ${resp.status}).`, true);
        return;
      }
      hideConflict();
      showEnrollStatus(`Captured & enrolled ${data.person.name} (total=${data.person.sample_count}).`);
      refreshRegistry();
    } catch (err) {
      showEnrollStatus(
        `Capture failed — cannot reach backend (${apiBase}). Make sure backend is connected.`,
        true
      );
      console.error("Snapshot enroll error:", err);
    } finally {
      el.btnEnrollSnapshot.disabled = false;
    }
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

  function connectEventsSocket() {
    if (eventsSocket) {
      try { eventsSocket.close(); } catch (_) {}
      eventsSocket = null;
    }
    const targetWs = wsUrl("/ws/events");
    if (!targetWs) return;
    const ws = new WebSocket(targetWs);
    eventsSocket = ws;

    ws.onopen = () => {
      el.wsIndicator.classList.remove("error");
      el.wsIndicator.classList.add("connected");
    };

    ws.onmessage = (evt) => {
      if (browserCamActive) return;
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
      if (eventsSocket !== ws) return;
      el.wsIndicator.classList.remove("connected");
      el.wsIndicator.classList.add("error");
      if (!apiBase || !backendReachable) return;
      setTimeout(() => {
        if (eventsSocket === ws && apiBase && backendReachable) connectEventsSocket();
      }, 3000);
    };
  }

  function updateSmoothedTargets(tracks) {
    const now = performance.now();
    const seen = new Set();
    for (const trk of tracks || []) {
      seen.add(trk.track_id);
      const existing = smoothedTracks.get(trk.track_id);
      if (!existing) {
        smoothedTracks.set(trk.track_id, {
          bbox: trk.bbox ? [...trk.bbox] : null,
          targetBbox: trk.bbox ? [...trk.bbox] : null,
          kpts: trk.keypoints ? trk.keypoints.map((k) => [...k]) : null,
          targetKpts: trk.keypoints ? trk.keypoints.map((k) => [...k]) : null,
          meta: trk,
          lastSeenMs: now,
        });
      } else {
        if (trk.bbox) {
          if (!existing.bbox) existing.bbox = [...trk.bbox];
          existing.targetBbox = [...trk.bbox];
        }
        if (trk.keypoints) {
          if (!existing.kpts) existing.kpts = trk.keypoints.map((k) => [...k]);
          existing.targetKpts = trk.keypoints.map((k) => [...k]);
        }
        existing.meta = trk;
        existing.lastSeenMs = now;
      }
    }
    for (const [tid, st] of smoothedTracks.entries()) {
      if (!seen.has(tid) && now - st.lastSeenMs > 500) {
        smoothedTracks.delete(tid);
      }
    }
  }

  function getVideoRenderRect(canvasW, canvasH, videoW, videoH) {
    if (!videoW || !videoH) return { x: 0, y: 0, w: canvasW, h: canvasH };
    const scale = Math.min(canvasW / videoW, canvasH / videoH);
    const rw = videoW * scale;
    const rh = videoH * scale;
    return {
      x: (canvasW - rw) * 0.5,
      y: (canvasH - rh) * 0.5,
      w: rw,
      h: rh,
    };
  }

  function drawOverlayFrame() {
    if (!browserCamActive) return;

    const canvas = el.camOverlay;
    const video = el.camVideo;
    const cssW = canvas.clientWidth || 1;
    const cssH = canvas.clientHeight || 1;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const rect = getVideoRenderRect(cssW, cssH, video.videoWidth, video.videoHeight);
    const now = performance.now();
    const alpha = 0.38;

    for (const [tid, st] of smoothedTracks.entries()) {
      if (now - st.lastSeenMs > 550) {
        smoothedTracks.delete(tid);
        continue;
      }
      if (!st.bbox || !st.targetBbox) continue;

      for (let i = 0; i < 4; i++) {
        st.bbox[i] += (st.targetBbox[i] - st.bbox[i]) * alpha;
      }
      if (st.kpts && st.targetKpts) {
        for (let k = 0; k < st.kpts.length && k < st.targetKpts.length; k++) {
          const tc = st.targetKpts[k][2];
          if (tc >= 0.25) {
            if (st.kpts[k][2] < 0.25) {
              st.kpts[k][0] = st.targetKpts[k][0];
              st.kpts[k][1] = st.targetKpts[k][1];
            } else {
              st.kpts[k][0] += (st.targetKpts[k][0] - st.kpts[k][0]) * alpha;
              st.kpts[k][1] += (st.targetKpts[k][1] - st.kpts[k][1]) * alpha;
            }
          }
          st.kpts[k][2] = tc;
        }
      }

      const trk = st.meta;
      const color = COLORS[trk.state] || COLORS.VERIFYING;
      const x1 = rect.x + st.bbox[0] * rect.w;
      const y1 = rect.y + st.bbox[1] * rect.h;
      const x2 = rect.x + st.bbox[2] * rect.w;
      const y2 = rect.y + st.bbox[3] * rect.h;

      // Skeleton overlay
      if (configState.show_skeleton && st.kpts) {
        ctx.lineWidth = 2;
        ctx.strokeStyle = COLORS.SKELETON;
        for (const [i, j] of COCO_SKELETON) {
          if (st.kpts[i] && st.kpts[j] && st.kpts[i][2] >= 0.35 && st.kpts[j][2] >= 0.35) {
            ctx.beginPath();
            ctx.moveTo(rect.x + st.kpts[i][0] * rect.w, rect.y + st.kpts[i][1] * rect.h);
            ctx.lineTo(rect.x + st.kpts[j][0] * rect.w, rect.y + st.kpts[j][1] * rect.h);
            ctx.stroke();
          }
        }
        for (const kp of st.kpts) {
          if (kp[2] >= 0.35) {
            const kx = rect.x + kp[0] * rect.w;
            const ky = rect.y + kp[1] * rect.h;
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(kx, ky, 3, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = "#FFFFFF";
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        }
      }

      // Bounding box + corner brackets
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      const cl = Math.max(10, Math.min(24, (x2 - x1) / 5, (y2 - y1) / 5));
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(x1, y1 + cl); ctx.lineTo(x1, y1); ctx.lineTo(x1 + cl, y1);
      ctx.moveTo(x2 - cl, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + cl);
      ctx.moveTo(x1, y2 - cl); ctx.lineTo(x1, y2); ctx.lineTo(x1 + cl, y2);
      ctx.moveTo(x2 - cl, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - cl);
      ctx.stroke();

      // Label pill
      const confStr = trk.confidence > 0 ? trk.confidence.toFixed(2) : "--";
      const header = `#${trk.track_id} ${trk.label}  ${confStr}  ${trk.modality}`;
      ctx.font = "600 12px -apple-system, BlinkMacSystemFont, Inter, sans-serif";
      const textW = ctx.measureText(header).width;
      const pillH = 22;
      const pillY = Math.max(0, y1 - pillH - 2);
      ctx.fillStyle = color;
      ctx.fillRect(x1, pillY, textW + 14, pillH);
      ctx.fillStyle = trk.state === "UNKNOWN" ? "#FFFFFF" : "#0B0C10";
      ctx.fillText(header, x1 + 7, pillY + 15);

      if (configState.show_debug) {
        if (trk.face_bbox) {
          const fx1 = rect.x + trk.face_bbox[0] * rect.w;
          const fy1 = rect.y + trk.face_bbox[1] * rect.h;
          const fx2 = rect.x + trk.face_bbox[2] * rect.w;
          const fy2 = rect.y + trk.face_bbox[3] * rect.h;
          ctx.strokeStyle = color;
          ctx.lineWidth = 1;
          ctx.strokeRect(fx1, fy1, fx2 - fx1, fy2 - fy1);
        }
        const gateTag = trk.gate_passed ? "PASS" : `SKIP:${trk.gate_reason || "wait"}`;
        const dbg = `yaw:${trk.yaw_deg ?? 0}° blur:${trk.sharpness ?? 0} [${gateTag}]`;
        ctx.font = "500 11px ui-monospace, Menlo, monospace";
        const dw = ctx.measureText(dbg).width;
        const dy = Math.min(cssH - 6, y2 + 16);
        ctx.fillStyle = "rgba(11, 12, 16, 0.85)";
        ctx.fillRect(x1, dy - 13, dw + 10, 17);
        ctx.fillStyle = "#A8AEBA";
        ctx.fillText(dbg, x1 + 5, dy);
      }
    }

    overlayRafId = requestAnimationFrame(drawOverlayFrame);
  }

  function sendNextCamFrame() {
    if (!browserCamActive || !inferSocket || inferSocket.readyState !== WebSocket.OPEN) return;
    if (inferInFlight || el.camVideo.videoWidth === 0) return;

    if (!camCaptureCanvas) camCaptureCanvas = document.createElement("canvas");
    const targetW = Math.min(512, el.camVideo.videoWidth || 512);
    const targetH = Math.max(240, Math.round((el.camVideo.videoHeight / el.camVideo.videoWidth) * targetW));
    camCaptureCanvas.width = targetW;
    camCaptureCanvas.height = targetH;
    const ctx = camCaptureCanvas.getContext("2d");
    ctx.drawImage(el.camVideo, 0, 0, targetW, targetH);

    inferInFlight = true;
    camCaptureCanvas.toBlob(
      (blob) => {
        if (!blob || !inferSocket || inferSocket.readyState !== WebSocket.OPEN) {
          inferInFlight = false;
          return;
        }
        inferSocket.send(blob);
      },
      "image/jpeg",
      0.82
    );
  }

  async function stopBrowserCam() {
    browserCamActive = false;
    el.btnBrowserCam.classList.remove("active");
    if (overlayRafId) {
      cancelAnimationFrame(overlayRafId);
      overlayRafId = null;
    }
    if (camPumpTimer) {
      clearInterval(camPumpTimer);
      camPumpTimer = null;
    }
    if (inferSocket) {
      try { inferSocket.close(); } catch (_) {}
      inferSocket = null;
    }
    if (camMediaStream) {
      camMediaStream.getTracks().forEach((t) => t.stop());
      camMediaStream = null;
    }
    smoothedTracks.clear();
    inferInFlight = false;

    el.camVideo.srcObject = null;
    el.camVideo.classList.add("hidden");
    el.camOverlay.classList.add("hidden");
    if (apiBase && backendReachable) {
      el.mjpegStream.classList.remove("hidden");
      el.mjpegStream.src = apiUrl("/api/stream");
    }
  }

  async function startBrowserCam() {
    if (!apiBase) {
      showEnrollStatus("No Colab backend connected yet. Click Colab T4 GPU -> Run all first.", true);
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showEnrollStatus("Browser camera API unavailable (requires HTTPS or localhost).", true);
      return;
    }
    try {
      camMediaStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        audio: false,
      });
    } catch (err) {
      showEnrollStatus(`Camera permission denied: ${err.message}`, true);
      return;
    }

    el.camVideo.srcObject = camMediaStream;
    await el.camVideo.play();

    browserCamActive = true;
    el.btnBrowserCam.classList.add("active");
    el.mjpegStream.classList.add("hidden");
    el.mjpegStream.removeAttribute("src");
    el.camVideo.classList.remove("hidden");
    el.camOverlay.classList.remove("hidden");

    overlayRafId = requestAnimationFrame(drawOverlayFrame);

    inferSocket = new WebSocket(wsUrl("/ws/infer?format=json"));
    inferSocket.onopen = () => {
      el.wsIndicator.classList.remove("error");
      el.wsIndicator.classList.add("connected");
      sendNextCamFrame();
    };
    inferSocket.onmessage = (evt) => {
      inferInFlight = false;
      try {
        const res = JSON.parse(evt.data);
        updateSmoothedTargets(res.tracks);
        renderTelemetry(res.telemetry);
        renderTracks(res.tracks, res.telemetry);
        if (res.events && res.events.length > 0) {
          prependEvents(res.events);
        }
      } catch (err) {
        console.error("Cloud infer parse error:", err);
      }
      if (browserCamActive) {
        setTimeout(sendNextCamFrame, 10);
      }
    };
    inferSocket.onclose = () => {
      if (browserCamActive) stopBrowserCam();
    };

    // Fallback watchdog if a frame packet dropped before response
    camPumpTimer = setInterval(() => {
      if (browserCamActive && !inferInFlight) {
        sendNextCamFrame();
      }
    }, 350);
  }

  function reconnectBackend(newBase) {
    const cleaned = String(newBase || "").trim().replace(/\/+$/, "");
    apiBase = cleaned;
    backendReachable = false;

    if (!apiBase) {
      localStorage.removeItem("poseid_api_base");
      el.backendInput.value = "";
      el.wsIndicator.classList.remove("connected");
      el.wsIndicator.classList.add("error");
      if (eventsSocket) {
        try { eventsSocket.close(); } catch (_) {}
        eventsSocket = null;
      }
      showCloudSetup(
        "Run all YOLO11-Pose, ArcFace, and OSNet inference on free Google Colab T4 GPU so your laptop stays completely cool.",
        false
      );
      showEnrollStatus("Waiting for Colab T4 GPU URL — click Open Colab T4 GPU -> Run all.", true);
      return;
    }

    localStorage.setItem("poseid_api_base", apiBase);
    el.backendInput.value = apiBase === window.location.origin ? "" : apiBase;
    fetch(apiUrl("/api/config"))
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((cfg) => {
        backendReachable = true;
        configState = cfg;
        syncConfigUI();
        hideCloudSetup();
        if (!browserCamActive) {
          el.mjpegStream.src = apiUrl("/api/stream");
        }
        if (el.enrollStatus.textContent.startsWith("Backend offline") || el.enrollStatus.textContent.startsWith("Waiting for Colab")) {
          el.enrollStatus.classList.add("hidden");
        }
        refreshRegistry();
        connectEventsSocket();
      })
      .catch(() => {
        backendReachable = false;
        el.wsIndicator.classList.remove("connected");
        el.wsIndicator.classList.add("error");
        showCloudSetup(
          `Saved backend offline (${apiBase}). Click Open Colab T4 GPU -> Run all to generate a fresh live tunnel URL.`,
          !isLocalOriginHost()
        );
        showEnrollStatus(
          `Backend offline at ${apiBase}. Click Colab T4 GPU -> Run all, then click its Dashboard button.`,
          true
        );
      });
  }

  // Event bindings
  if (el.btnClearBackend) {
    el.btnClearBackend.addEventListener("click", () => {
      reconnectBackend("");
    });
  }

  el.backendForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = el.backendInput.value.trim();
    reconnectBackend(val || (isLocalOriginHost() ? window.location.origin : ""));
  });

  el.btnBrowserCam.addEventListener("click", () => {
    if (browserCamActive) {
      stopBrowserCam();
    } else {
      startBrowserCam();
    }
  });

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
    if (!apiBase) {
      showEnrollStatus("Connect a Colab T4 GPU backend first.", true);
      return;
    }
    const src = el.sourceInput.value.trim();
    if (!src) return;
    if (browserCamActive) await stopBrowserCam();
    try {
      await fetch(apiUrl("/api/source"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: src }),
      });
      el.sourceInput.value = "";
    } catch (err) {
      showEnrollStatus(`Source switch failed (${apiBase}).`, true);
      console.error("Source switch error:", err);
    }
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
  reconnectBackend(apiBase);
})();
