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
    UNKNOWN: "#FF3B5C",
    SKELETON: "#56C4E6",
  };

  const el = {
    wsIndicator: document.getElementById("ws-indicator"),
    statusPill: document.getElementById("status-pill"),
    backendForm: document.getElementById("backend-form"),
    backendInput: document.getElementById("backend-input"),
    btnLaunchColab: document.getElementById("btn-launch-colab"),
    btnBrowserCam: document.getElementById("btn-browser-cam"),
    btnSkeleton: document.getElementById("btn-skeleton"),
    mjpegStream: document.getElementById("mjpeg-stream"),
    camVideo: document.getElementById("browser-cam-video"),
    camOverlay: document.getElementById("browser-cam-overlay"),
    cloudSetupCard: document.getElementById("cloud-setup-card"),
    cloudSetupDesc: document.getElementById("cloud-setup-desc"),
    btnCopyColab: document.getElementById("btn-copy-colab"),
    btnClearBackend: document.getElementById("btn-clear-backend"),
    tracksSummary: document.getElementById("tracks-summary"),
    tracksGrid: document.getElementById("tracks-grid"),
    registryCount: document.getElementById("registry-count"),
    registryList: document.getElementById("registry-list"),
    enrollForm: document.getElementById("enroll-form"),
    enrollName: document.getElementById("enroll-name"),
    fileDrop: document.getElementById("file-drop"),
    enrollFiles: document.getElementById("enroll-files"),
    fileLabel: document.getElementById("file-label"),
    btnUploadEnroll: document.getElementById("btn-upload-enroll"),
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
  let showSkeleton = true;
  let pendingEnrollAction = null;
  let droppedFiles = null;
  let eventsSocket = null;

  // 60 FPS client camera preview + smoothed overlay state
  let browserCamActive = false;
  let camMediaStream = null;
  let camCaptureCanvas = null;
  let inferSocket = null;
  let inferInFlight = false;
  let inferSentAtMs = 0;
  let camPumpTimer = null;
  let overlayRafId = null;
  const smoothedTracks = new Map();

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

  function setStatus(text, state = "idle") {
    el.statusPill.textContent = text;
    el.statusPill.classList.toggle("live", state === "live");
    el.wsIndicator.classList.toggle("connected", state === "live");
    el.wsIndicator.classList.toggle("error", state === "error");
  }

  function showEnrollStatus(msg, isError = false) {
    el.enrollStatus.textContent = msg;
    el.enrollStatus.classList.remove("hidden", "error");
    if (isError) el.enrollStatus.classList.add("error");
  }

  function hideEnrollStatus() {
    el.enrollStatus.classList.add("hidden");
  }

  function hideConflict() {
    el.conflictBanner.classList.add("hidden");
    pendingEnrollAction = null;
  }

  function showCloudSetup(message, allowClear = false) {
    if (message) el.cloudSetupDesc.textContent = message;
    el.btnClearBackend.classList.toggle("hidden", !allowClear);
    el.mjpegStream.removeAttribute("src");
    el.mjpegStream.classList.add("hidden");
    el.cloudSetupCard.classList.remove("hidden");
  }

  function hideCloudSetup() {
    el.cloudSetupCard.classList.add("hidden");
    if (!browserCamActive) {
      el.mjpegStream.classList.remove("hidden");
    }
  }

  function updateSkeletonButton() {
    el.btnSkeleton.classList.toggle("active", Boolean(showSkeleton));
  }

  async function patchSkeletonConfig(nextVal) {
    showSkeleton = Boolean(nextVal);
    updateSkeletonButton();
    if (!apiBase || !backendReachable) return;
    try {
      await fetch(apiUrl("/api/config"), {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ show_skeleton: showSkeleton, show_debug: false }),
      });
    } catch (_) {}
  }

  function renderStatusFromTelemetry(t) {
    if (!t || !backendReachable) return;
    const fps = Number(t.fps || 0);
    const dev = String(t.device || "GPU").toUpperCase();
    setStatus(fps > 0.5 ? `${dev} · ${fps.toFixed(0)} FPS` : `${dev} · Ready`, "live");
  }

  function renderTracks(tracks) {
    const tList = tracks || [];
    el.tracksSummary.textContent = `${tList.length} in frame`;

    if (tList.length === 0) {
      el.tracksGrid.innerHTML = browserCamActive
        ? '<div class="empty-state">No people detected in frame.</div>'
        : '<div class="empty-state">Start camera to identify people in real time.</div>';
      return;
    }

    el.tracksGrid.innerHTML = tList
      .map((trk) => {
        const cls = trk.state === "LOCKED" ? "locked" : trk.state === "UNKNOWN" ? "unknown" : "verifying";
        const pct = trk.confidence > 0 ? `${Math.round(trk.confidence * 100)}%` : "";
        const badge = trk.state === "LOCKED"
          ? `Verified${pct ? ` · ${pct}` : ""}`
          : trk.state === "UNKNOWN"
            ? "Unrecognized"
            : "Verifying...";
        return `
          <div class="track-card ${cls}">
            <span class="track-name">${escapeHtml(trk.label)}</span>
            <span class="track-badge mono">${escapeHtml(badge)}</span>
          </div>
        `;
      })
      .join("");
  }

  async function refreshRegistry() {
    if (!apiBase) return;
    try {
      const resp = await fetch(apiUrl("/api/registry"));
      if (!resp.ok) return;
      const data = await resp.json();
      const persons = data.persons || [];
      el.registryCount.textContent = `${persons.length} enrolled`;

      if (persons.length === 0) {
        el.registryList.innerHTML = '<div class="empty-state">No people enrolled yet.</div>';
        return;
      }

      el.registryList.innerHTML = persons
        .map(
          (p) => `
          <div class="registry-item">
            <div>
              <div class="registry-item-name">${escapeHtml(p.name)}</div>
              <div class="registry-item-meta mono">${p.sample_count} sample${p.sample_count === 1 ? "" : "s"}</div>
            </div>
            <button class="btn btn-ghost btn-delete" data-person-id="${escapeHtml(p.person_id)}" type="button">Remove</button>
          </div>
        `
        )
        .join("");

      el.registryList.querySelectorAll(".btn-delete").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const pid = btn.getAttribute("data-person-id");
          if (!pid) return;
          btn.disabled = true;
          try {
            const delResp = await fetch(apiUrl(`/api/registry/${encodeURIComponent(pid)}`), { method: "DELETE" });
            if (delResp.ok) {
              showEnrollStatus("Removed from registry.");
              refreshRegistry();
            }
          } catch (_) {
            showEnrollStatus("Could not reach backend to remove person.", true);
          } finally {
            btn.disabled = false;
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
      return { detail: rawText.slice(0, 160) };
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
      // Fallback to original file if decode is unsupported
    } finally {
      if (bmp && typeof bmp.close === "function") bmp.close();
    }
    return { blob: file, filename: file.name || "photo.jpg" };
  }

  function selectedUploadFiles() {
    if (droppedFiles && droppedFiles.length > 0) return droppedFiles;
    return el.enrollFiles.files;
  }

  function clearSelectedFiles() {
    droppedFiles = null;
    el.enrollFiles.value = "";
    el.fileLabel.textContent = "Drop or select photos";
  }

  async function submitUploadEnroll(force = false) {
    if (!apiBase || !backendReachable) {
      showEnrollStatus("Connect a Colab T4 GPU backend first.", true);
      return;
    }
    const name = el.enrollName.value.trim();
    const files = selectedUploadFiles();
    if (!name) {
      showEnrollStatus("Please enter a person name.", true);
      return;
    }
    if (!files || files.length === 0) {
      showEnrollStatus("Select at least one photo, or click Capture Live.", true);
      return;
    }

    el.btnUploadEnroll.disabled = true;
    showEnrollStatus(`Enrolling ${files.length} photo${files.length === 1 ? "" : "s"}...`);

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
        el.conflictText.textContent = data.detail || "Similar person already enrolled.";
        el.conflictBanner.classList.remove("hidden");
        pendingEnrollAction = () => submitUploadEnroll(true);
        hideEnrollStatus();
        return;
      }
      if (!resp.ok) {
        const reasons = Array.isArray(data.rejected_reasons) && data.rejected_reasons.length
          ? ` (${data.rejected_reasons.join(", ")})`
          : "";
        showEnrollStatus((data.detail || `Enrollment failed (HTTP ${resp.status}).`) + reasons, true);
        return;
      }

      hideConflict();
      showEnrollStatus(`Enrolled ${data.person.name} (+${data.accepted_count} photo${data.accepted_count === 1 ? "" : "s"}).`);
      clearSelectedFiles();
      refreshRegistry();
    } catch (err) {
      showEnrollStatus("Upload failed — Colab backend is unreachable.", true);
      console.error("Upload enroll error:", err);
    } finally {
      el.btnUploadEnroll.disabled = false;
    }
  }

  async function submitSnapshotEnroll(force = false) {
    if (!apiBase || !backendReachable) {
      showEnrollStatus("Connect a Colab T4 GPU backend first.", true);
      return;
    }
    const name = el.enrollName.value.trim();
    if (!name) {
      showEnrollStatus("Enter a name before capturing from camera.", true);
      return;
    }

    el.btnEnrollSnapshot.disabled = true;
    showEnrollStatus("Capturing frame...");
    try {
      const resp = await fetch(apiUrl("/api/registry/enroll-snapshot"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, force }),
      });
      const data = await parseJsonSafe(resp);
      if (resp.status === 409) {
        el.conflictText.textContent = data.detail || "Similar person already enrolled.";
        el.conflictBanner.classList.remove("hidden");
        pendingEnrollAction = () => submitSnapshotEnroll(true);
        hideEnrollStatus();
        return;
      }
      if (!resp.ok) {
        showEnrollStatus(data.detail || "No clear face ready — start camera and look forward.", true);
        return;
      }
      hideConflict();
      showEnrollStatus(`Captured & enrolled ${data.person.name}.`);
      refreshRegistry();
    } catch (err) {
      showEnrollStatus("Capture failed — backend unreachable.", true);
      console.error("Snapshot enroll error:", err);
    } finally {
      el.btnEnrollSnapshot.disabled = false;
    }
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

    ws.onmessage = (evt) => {
      if (browserCamActive) return;
      try {
        const msg = JSON.parse(evt.data);
        renderStatusFromTelemetry(msg.telemetry);
        renderTracks(msg.tracks);
        if (msg.events && msg.events.some((e) => e.kind === "REGISTRY")) {
          refreshRegistry();
        }
      } catch (err) {
        console.error("WebSocket message parse error:", err);
      }
    };

    ws.onclose = () => {
      if (eventsSocket !== ws) return;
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

      if (showSkeleton && st.kpts) {
        ctx.lineWidth = 1.75;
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
            ctx.arc(kx, ky, 2.5, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }

      // Clean bounding box + corner accents
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      const cl = Math.max(10, Math.min(20, (x2 - x1) / 5, (y2 - y1) / 5));
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(x1, y1 + cl); ctx.lineTo(x1, y1); ctx.lineTo(x1 + cl, y1);
      ctx.moveTo(x2 - cl, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + cl);
      ctx.moveTo(x1, y2 - cl); ctx.lineTo(x1, y2); ctx.lineTo(x1 + cl, y2);
      ctx.moveTo(x2 - cl, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - cl);
      ctx.stroke();

      // Minimalist Name badge
      const pct = trk.confidence > 0 ? ` ${Math.round(trk.confidence * 100)}%` : "";
      const header = trk.state === "LOCKED" ? `${trk.label}${pct}` : trk.label;
      ctx.font = "600 12px -apple-system, BlinkMacSystemFont, Inter, sans-serif";
      const textW = ctx.measureText(header).width;
      const pillH = 22;
      const pillY = Math.max(0, y1 - pillH - 2);
      ctx.fillStyle = color;
      ctx.fillRect(x1, pillY, textW + 14, pillH);
      ctx.fillStyle = trk.state === "UNKNOWN" ? "#FFFFFF" : "#07140E";
      ctx.fillText(header, x1 + 7, pillY + 15);
    }

    overlayRafId = requestAnimationFrame(drawOverlayFrame);
  }

  function sendNextCamFrame() {
    if (!browserCamActive || !inferSocket || inferSocket.readyState !== WebSocket.OPEN) return;
    if (inferInFlight && (performance.now() - inferSentAtMs) < 4000) return;
    if (el.camVideo.videoWidth === 0) return;

    if (!camCaptureCanvas) camCaptureCanvas = document.createElement("canvas");
    const targetW = Math.min(512, el.camVideo.videoWidth || 512);
    const targetH = Math.max(240, Math.round((el.camVideo.videoHeight / el.camVideo.videoWidth) * targetW));
    camCaptureCanvas.width = targetW;
    camCaptureCanvas.height = targetH;
    const ctx = camCaptureCanvas.getContext("2d");
    ctx.drawImage(el.camVideo, 0, 0, targetW, targetH);

    inferInFlight = true;
    inferSentAtMs = performance.now();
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
    el.btnBrowserCam.textContent = "Start Camera";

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
    renderTracks([]);

    if (apiBase && backendReachable) {
      el.mjpegStream.classList.remove("hidden");
      el.mjpegStream.src = apiUrl("/api/stream");
    }
  }

  async function startBrowserCam() {
    if (!apiBase || !backendReachable) {
      showEnrollStatus("Connect a Colab T4 GPU backend first.", true);
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showEnrollStatus("Browser camera requires HTTPS or localhost.", true);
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
    el.btnBrowserCam.textContent = "Stop Camera";
    el.mjpegStream.classList.add("hidden");
    el.mjpegStream.removeAttribute("src");
    el.camVideo.classList.remove("hidden");
    el.camOverlay.classList.remove("hidden");

    overlayRafId = requestAnimationFrame(drawOverlayFrame);

    inferSocket = new WebSocket(wsUrl("/ws/infer?format=json"));
    inferSocket.onopen = () => {
      setStatus("Camera Live", "live");
      sendNextCamFrame();
    };
    inferSocket.onmessage = (evt) => {
      inferInFlight = false;
      try {
        const res = JSON.parse(evt.data);
        updateSmoothedTargets(res.tracks);
        renderStatusFromTelemetry(res.telemetry);
        renderTracks(res.tracks);
      } catch (err) {
        console.error("Inference parse error:", err);
      }
      if (browserCamActive) {
        setTimeout(sendNextCamFrame, 12);
      }
    };
    inferSocket.onclose = () => {
      if (browserCamActive) stopBrowserCam();
    };

    camPumpTimer = setInterval(() => {
      if (browserCamActive) {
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
      setStatus("Not Connected", "idle");
      if (eventsSocket) {
        try { eventsSocket.close(); } catch (_) {}
        eventsSocket = null;
      }
      showCloudSetup(
        "Run all YOLO11-Pose, ArcFace, and OSNet models on free Google Colab T4 GPU so your laptop stays completely cool.",
        false
      );
      return;
    }

    localStorage.setItem("poseid_api_base", apiBase);
    el.backendInput.value = apiBase === window.location.origin ? "" : apiBase;
    setStatus("Connecting...", "idle");

    fetch(apiUrl("/api/config"))
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((cfg) => {
        backendReachable = true;
        showSkeleton = Boolean(cfg.show_skeleton);
        updateSkeletonButton();
        hideCloudSetup();
        hideEnrollStatus();
        setStatus("Connected", "live");
        if (!browserCamActive) {
          el.mjpegStream.src = apiUrl("/api/stream");
        }
        refreshRegistry();
        connectEventsSocket();
      })
      .catch(() => {
        backendReachable = false;
        setStatus("Offline", "error");
        showCloudSetup(
          `Saved backend offline (${apiBase}). Open Colab T4 GPU and run all cells to get a fresh URL.`,
          !isLocalOriginHost()
        );
      });
  }

  // Event listeners
  el.btnCopyColab.addEventListener("click", async () => {
    const colabUrl = "https://colab.research.google.com/github/Saish-patil03/PoseId/blob/main/colab_backend.ipynb";
    try {
      await navigator.clipboard.writeText(colabUrl);
      el.btnCopyColab.textContent = "Copied!";
      setTimeout(() => {
        el.btnCopyColab.textContent = "Copy Colab Link";
      }, 1800);
    } catch (_) {
      window.prompt("Copy this Google Colab URL:", colabUrl);
    }
  });

  el.btnClearBackend.addEventListener("click", () => {
    hideEnrollStatus();
    reconnectBackend("");
  });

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

  el.btnSkeleton.addEventListener("click", () => {
    patchSkeletonConfig(!showSkeleton);
  });

  el.enrollFiles.addEventListener("change", () => {
    droppedFiles = null;
    const count = el.enrollFiles.files ? el.enrollFiles.files.length : 0;
    el.fileLabel.textContent = count > 0 ? `${count} photo${count === 1 ? "" : "s"} selected` : "Drop or select photos";
  });

  el.fileDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.fileDrop.classList.add("dragover");
  });

  el.fileDrop.addEventListener("dragleave", () => {
    el.fileDrop.classList.remove("dragover");
  });

  el.fileDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    el.fileDrop.classList.remove("dragover");
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length > 0) {
      droppedFiles = files;
      el.fileLabel.textContent = `${files.length} photo${files.length === 1 ? "" : "s"} selected`;
    }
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

  // Boot
  reconnectBackend(apiBase);
})();
