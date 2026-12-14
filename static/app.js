(() => {
  const EMOTION_ORDER = ["happy", "surprise", "neutral", "angry", "sad", "fear", "disgust"];
  const MOOD_EMOJI = {
    happy: "😊",
    sad: "🌧️",
    energetic: "⚡",
    calm: "🌿",
  };
  const MOOD_COLORS = {
    happy: "#f59e0b",
    sad: "#38bdf8",
    energetic: "#f43f5e",
    calm: "#10b981",
  };

  let appState = null;
  let allTracks = [];
  let ytTracks = [];
  let libraryFilter = "all";
  let libraryQuery = "";
  let isSeeking = false;
  let isAdjustingVolume = false;
  let lastCameraActive = null;
  let lastAnalysisTs = 0;
  let ws = null;

  // YouTube IFrame Player state
  let ytApiRequested = false;
  let ytApiReady = false;
  let ytPlayer = null;
  let ytPlayerReady = false;
  let pendingYtTrack = null;
  let activeYtVideoId = null;
  let ytEndedGuardKey = null;
  let lastYtSyncAt = 0;
  let forceYtSeekSec = null;

  const $ = (id) => document.getElementById(id);

  function formatTime(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${m}:${rem < 10 ? "0" : ""}${rem}`;
  }

  function showToast(msg) {
    const container = $("toast-container");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 3200);
  }

  async function api(url, options = {}) {
    const res = await fetch(url, options);
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const body = await res.json();
        if (body && body.detail) detail = body.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws`);
    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        applyState(data);
      } catch (_) {}
    };
    ws.onclose = () => {
      setTimeout(connectWebSocket, 1800);
    };
  }

  async function refreshTracks() {
    const params = new URLSearchParams();
    if (libraryFilter === "favorites") {
      params.set("favorites", "true");
    } else if (libraryFilter !== "all") {
      params.set("mood", libraryFilter);
    }
    if (libraryQuery.trim()) {
      params.set("q", libraryQuery.trim());
    }
    try {
      const data = await api(`/api/tracks?${params.toString()}`);
      allTracks = data.tracks || [];
      renderLibraryTracks();
    } catch (err) {
      showToast(err.message);
    }
  }

  function applyState(state) {
    if (!state || !state.vision) return;
    appState = state;
    const { vision, player, recommendations, moods, settings, analytics } = state;

    // Theme mood
    document.body.setAttribute("data-mood", vision.confirmed_mood || "energetic");

    // Model & camera status pills
    const modelDot = $("model-dot");
    modelDot.className = "dot";
    if (vision.model_status === "ready") {
      modelDot.classList.add("ready");
      const detLabel = vision.detector && vision.detector !== "none" ? ` (${vision.detector.toUpperCase()})` : "";
      $("model-status-text").textContent = `DeepFace: Ready${detLabel}`;
    } else if (vision.model_status === "loading") {
      modelDot.classList.add("loading");
      $("model-status-text").textContent = "DeepFace: Loading...";
    } else if (vision.model_status === "error") {
      modelDot.classList.add("error");
      $("model-status-text").textContent = "DeepFace: Error";
    } else {
      $("model-status-text").textContent = "DeepFace: Standby";
    }

    const camDot = $("camera-dot");
    camDot.className = "dot";
    if (vision.camera_active) {
      camDot.classList.add("ready");
      $("camera-status-text").textContent = `Camera: Live ${vision.fps ? `(${Math.round(vision.fps)} FPS)` : ""}`;
      $("camera-toggle-btn").textContent = "Close Camera";
    } else {
      $("camera-status-text").textContent = "Camera: Off";
      $("camera-toggle-btn").textContent = "Open Camera";
    }

    // Switch video element smoothly between MJPEG stream and snapshot frame
    if (lastCameraActive !== vision.camera_active) {
      lastCameraActive = vision.camera_active;
      $("video-feed").src = vision.camera_active
        ? `/api/video_feed?t=${Date.now()}`
        : `/api/video_frame?t=${Date.now()}`;
    } else if (!vision.camera_active && vision.last_analysis_ts && vision.last_analysis_ts !== lastAnalysisTs) {
      lastAnalysisTs = vision.last_analysis_ts;
      $("video-feed").src = `/api/video_frame?t=${Date.now()}`;
    }

    const errBanner = $("camera-error-banner");
    const bannerError = vision.camera_error || (vision.model_status === "error" ? `DeepFace Error: ${vision.model_error || "Model failed to load"}` : "");
    if (bannerError) {
      errBanner.textContent = bannerError;
      errBanner.classList.remove("hidden");
    } else {
      errBanner.classList.add("hidden");
    }

    const faceBadge = $("face-badge");
    if (vision.face_detected) {
      faceBadge.textContent = "Face Locked";
      faceBadge.classList.add("locked");
    } else if (vision.camera_active && vision.model_status === "loading") {
      faceBadge.textContent = "Loading DeepFace...";
      faceBadge.classList.remove("locked");
    } else {
      faceBadge.textContent = vision.camera_active ? "Scanning Face..." : "No Face Locked";
      faceBadge.classList.remove("locked");
    }

    $("vision-source-label").textContent = `Source: ${(vision.last_source || "standby").toUpperCase()}`;

    // Auto-DJ toggle
    const autoBtn = $("autodj-btn");
    autoBtn.classList.toggle("active", Boolean(vision.auto_dj));
    $("autodj-label").textContent = vision.auto_dj ? "ON" : "OFF";

    // Mood telemetry
    $("mood-emoji").textContent = MOOD_EMOJI[vision.confirmed_mood] || "🎵";
    $("current-emotion").textContent = capitalize(vision.current_emotion || "neutral");
    $("confirmed-mood").textContent = capitalize(vision.confirmed_mood || "energetic");
    $("mood-description").textContent = (vision.theme && vision.theme.description) || "Adaptive music selection";
    $("confidence-pct").textContent = `${Math.round((vision.confidence || 0) * 100)}%`;

    const stabPct = Math.round((vision.stability_progress || 0) * 100);
    $("stability-label").textContent = stabPct >= 100 ? "Locked" : `${stabPct}%`;
    $("stability-bar").style.width = `${stabPct}%`;

    const cooldownPill = $("cooldown-pill");
    if (vision.cooldown_remaining_sec > 0.5 && vision.auto_dj) {
      cooldownPill.textContent = `Switch cooldown ${Math.ceil(vision.cooldown_remaining_sec)}s`;
      cooldownPill.classList.remove("hidden");
    } else {
      cooldownPill.classList.add("hidden");
    }

    renderEmotionBars(vision.scores || {}, vision.current_emotion);
    renderPlayer(player);
    renderQueue(recommendations || [], vision.confirmed_mood);
    renderMoodFilterChips(moods || []);
    renderAnalytics(analytics || {});

    // Highlight active demo chip
    document.querySelectorAll("#demo-chips .chip").forEach((chip) => {
      chip.classList.toggle("active", chip.dataset.emotion === vision.current_emotion);
    });
  }

  function capitalize(str) {
    return str ? str.charAt(0).toUpperCase() + str.slice(1) : "";
  }

  function renderEmotionBars(scores, dominant) {
    const container = $("emotion-bars");
    container.innerHTML = "";
    EMOTION_ORDER.forEach((label) => {
      const val = Math.max(0, Math.min(100, Number(scores[label] || 0)));
      const row = document.createElement("div");
      row.className = `emotion-bar-row${label === dominant ? " top" : ""}`;
      row.innerHTML = `
        <span class="emotion-name">${label}</span>
        <div class="emotion-bar-track">
          <div class="emotion-bar-fill" style="width: ${val.toFixed(1)}%"></div>
        </div>
        <span class="emotion-pct">${val.toFixed(0)}%</span>
      `;
      container.appendChild(row);
    });
  }

  function ensureYouTubePlayer(initialVideoId) {
    if (ytPlayer) return;
    if (!ytApiRequested) {
      ytApiRequested = true;
      window.onYouTubeIframeAPIReady = () => {
        ytApiReady = true;
        if (pendingYtTrack) {
          createYouTubePlayerInstance(pendingYtTrack.video_id, pendingYtTrack.position_sec || 0);
        }
      };
      const tag = document.createElement("script");
      tag.src = "https://www.youtube.com/iframe_api";
      tag.async = true;
      document.head.appendChild(tag);
    }
    if (ytApiReady && initialVideoId) {
      createYouTubePlayerInstance(initialVideoId, 0);
    }
  }

  function createYouTubePlayerInstance(videoId, startSeconds) {
    if (ytPlayer || !window.YT || !window.YT.Player) return;
    ytPlayer = new window.YT.Player("yt-player-host", {
      height: "150",
      width: "100%",
      videoId: videoId,
      playerVars: {
        autoplay: 1,
        controls: 1,
        modestbranding: 1,
        rel: 0,
        start: Math.floor(startSeconds || 0),
      },
      events: {
        onReady: () => {
          ytPlayerReady = true;
          activeYtVideoId = videoId;
          if (appState?.player) {
            syncYouTubePlayer(appState.player);
          }
        },
        onStateChange: async (ev) => {
          if (!window.YT || !window.YT.PlayerState) return;
          const track = appState?.player?.current_track;
          if (!track || track.source !== "youtube") return;

          if (ev.data === window.YT.PlayerState.PLAYING) {
            ytEndedGuardKey = null;
            const dur = ytPlayer.getDuration ? ytPlayer.getDuration() : 0;
            const pos = ytPlayer.getCurrentTime ? ytPlayer.getCurrentTime() : 0;
            if (dur > 0) {
              fetch("/api/player/yt-sync", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ track_id: track.id, position_sec: pos, duration_sec: dur }),
              }).catch(() => {});
            }
          } else if (ev.data === window.YT.PlayerState.ENDED) {
            const key = `${track.id}:${track.play_count || 0}`;
            if (ytEndedGuardKey === key) return;
            ytEndedGuardKey = key;
            try {
              const nextState = await api("/api/player/ended", { method: "POST" });
              applyState(nextState);
            } catch (err) {
              showToast(err.message);
            }
          }
        },
        onError: async () => {
          const track = appState?.player?.current_track;
          if (!track || track.source !== "youtube") return;
          showToast("YouTube track blocked embedding — skipping to next...");
          try {
            const nextState = await api("/api/player/next", { method: "POST" });
            applyState(nextState);
          } catch (_) {}
        },
      },
    });
  }

  function syncYouTubePlayer(player) {
    const track = player.current_track;
    const ytWrap = $("yt-embed-wrap");
    const isYt = Boolean(track && track.source === "youtube" && track.video_id);

    if (!isYt) {
      ytWrap.classList.add("hidden");
      if (ytPlayer && ytPlayerReady && ytPlayer.getPlayerState) {
        const st = ytPlayer.getPlayerState();
        if (st === window.YT?.PlayerState?.PLAYING || st === window.YT?.PlayerState?.BUFFERING) {
          ytPlayer.pauseVideo();
        }
      }
      activeYtVideoId = null;
      return;
    }

    ytWrap.classList.remove("hidden");
    $("yt-open-link").href = track.path || `https://www.youtube.com/watch?v=${track.video_id}`;
    pendingYtTrack = { video_id: track.video_id, position_sec: player.position_sec || 0 };

    if (!ytPlayer) {
      ensureYouTubePlayer(track.video_id);
      return;
    }
    if (!ytPlayerReady) return;

    if (activeYtVideoId !== track.video_id) {
      activeYtVideoId = track.video_id;
      ytEndedGuardKey = null;
      ytPlayer.loadVideoById({
        videoId: track.video_id,
        startSeconds: Math.max(0, Number(player.position_sec || 0)),
      });
    } else if (forceYtSeekSec !== null) {
      ytPlayer.seekTo(forceYtSeekSec, true);
      forceYtSeekSec = null;
    }

    if (ytPlayer.setVolume) {
      ytPlayer.setVolume(Math.round((player.volume ?? 0.75) * 100));
    }
    if (player.muted && ytPlayer.mute) {
      ytPlayer.mute();
    } else if (!player.muted && ytPlayer.unMute) {
      ytPlayer.unMute();
    }

    const ytState = ytPlayer.getPlayerState ? ytPlayer.getPlayerState() : -1;
    if (player.is_playing && !player.is_paused) {
      if (ytState !== window.YT?.PlayerState?.PLAYING && ytState !== window.YT?.PlayerState?.BUFFERING) {
        ytPlayer.playVideo();
      }
      const nowMs = Date.now();
      if (nowMs - lastYtSyncAt > 2000 && ytPlayer.getCurrentTime) {
        lastYtSyncAt = nowMs;
        const pos = ytPlayer.getCurrentTime();
        const dur = ytPlayer.getDuration ? ytPlayer.getDuration() : 0;
        fetch("/api/player/yt-sync", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            track_id: track.id,
            position_sec: pos,
            duration_sec: dur > 0 ? dur : undefined,
          }),
        }).catch(() => {});
      }
    } else if (ytState === window.YT?.PlayerState?.PLAYING) {
      ytPlayer.pauseVideo();
    }
  }

  function renderPlayer(player) {
    const track = player.current_track;
    const eq = $("eq-bars");
    const playingActive = Boolean(player.is_playing && !player.is_paused);
    eq.classList.toggle("playing", playingActive);
    $("play-pause-btn").textContent = playingActive ? "⏸" : "▶";

    const thumbEl = $("album-thumb");
    const sourceBadge = $("player-source-badge");

    if (track) {
      $("track-title").textContent = track.title;
      $("track-artist").textContent = track.artist;
      $("player-mood-tag").textContent = (track.mood || "").toUpperCase();
      $("player-reason").textContent = player.reason || "Matched to your mood";
      $("like-current-btn").classList.toggle("liked", track.reaction === "like");
      $("dislike-current-btn").classList.toggle("disliked", track.reaction === "dislike");
      if (track.thumbnail) {
        thumbEl.src = track.thumbnail;
        thumbEl.classList.remove("hidden");
      } else {
        thumbEl.classList.add("hidden");
      }
      if (track.source === "youtube") {
        sourceBadge.textContent = "YOUTUBE";
        sourceBadge.classList.remove("hidden");
      } else {
        sourceBadge.classList.add("hidden");
      }
    } else {
      $("track-title").textContent = "No Track Playing";
      $("track-artist").textContent = "Click Open Camera to detect your mood & play matching music";
      $("player-mood-tag").textContent = (appState?.vision?.confirmed_mood || "energetic").toUpperCase();
      $("player-reason").textContent = "Ready";
      $("like-current-btn").classList.remove("liked");
      $("dislike-current-btn").classList.remove("disliked");
      thumbEl.classList.add("hidden");
      sourceBadge.classList.add("hidden");
    }

    const dur = Number(player.duration_sec || 0);
    const pos = Number(player.position_sec || 0);
    $("time-elapsed").textContent = formatTime(pos);
    $("time-duration").textContent = formatTime(dur);

    const seek = $("seek-slider");
    if (!isSeeking) {
      seek.max = dur > 0 ? dur : 100;
      seek.value = dur > 0 ? pos : 0;
    }

    if (!isAdjustingVolume) {
      $("volume-slider").value = player.volume ?? 0.75;
    }
    $("mute-btn").textContent = player.muted || player.volume === 0 ? "🔇" : "🔊";
    $("shuffle-btn").classList.toggle("active", Boolean(player.shuffle));

    const repBtn = $("repeat-btn");
    repBtn.classList.toggle("active", player.repeat_mode !== "off");
    repBtn.textContent = player.repeat_mode === "one" ? "↻¹" : "↻";
    repBtn.title = `Repeat: ${player.repeat_mode}`;

    syncYouTubePlayer(player);
  }

  function createTrackRow(track, { showMatch = false } = {}) {
    const activeId = appState?.player?.current_track?.id;
    const row = document.createElement("div");
    row.className = `track-item${track.id === activeId ? " active" : ""}`;

    const subParts = [track.artist, track.mood.toUpperCase()];
    if (track.source === "youtube") subParts.push("YouTube");
    if (track.duration_sec > 0) subParts.push(formatTime(track.duration_sec));
    if (showMatch && track.reason) subParts.push(track.reason);

    const thumbHtml = track.thumbnail
      ? `<img class="track-thumb" src="${escapeHtml(track.thumbnail)}" alt="" loading="lazy" />`
      : "";

    row.innerHTML = `
      ${thumbHtml}
      <div class="track-item-info">
        <div class="track-item-title">${escapeHtml(track.title)}</div>
        <div class="track-item-sub">${escapeHtml(subParts.join(" • "))}</div>
      </div>
      <div class="track-item-right">
        ${showMatch && track.match_score ? `<span class="match-pill">${track.match_score}%</span>` : ""}
        <button class="mini-react ${track.reaction === "like" ? "liked" : ""}" data-react="like" type="button" title="Like">♥</button>
        <button class="mini-react ${track.reaction === "dislike" ? "disliked" : ""}" data-react="dislike" type="button" title="Dislike">✕</button>
      </div>
    `;

    row.addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-react]");
      if (btn) {
        e.stopPropagation();
        const targetReact = btn.dataset.react;
        const nextReact = track.reaction === targetReact ? "none" : targetReact;
        try {
          const updated = await api("/api/tracks/reaction", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ track_id: track.id, reaction: nextReact }),
          });
          applyState(updated);
          refreshTracks();
        } catch (err) {
          showToast(err.message);
        }
        return;
      }

      try {
        const updated = await api("/api/player/play", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            track_id: track.id,
            reason: track.reason || `Played from ${track.mood} list`,
          }),
        });
        applyState(updated);
      } catch (err) {
        showToast(err.message);
      }
    });

    return row;
  }

  function renderQueue(recs, mood) {
    $("queue-subtitle").textContent = `Personalized picks for ${capitalize(mood)} mood`;
    const list = $("queue-list");
    list.innerHTML = "";
    if (!recs.length) {
      list.innerHTML = `<div class="card-meta">No tracks found. Upload MP3 files in the Music Library tab.</div>`;
      return;
    }
    recs.forEach((t) => list.appendChild(createTrackRow(t, { showMatch: true })));
  }

  function renderMoodFilterChips(moods) {
    const wrap = $("library-mood-filters");
    const uploadSelect = $("upload-mood-select");
    const prevVal = uploadSelect.value;

    wrap.innerHTML = "";
    const chips = [
      { key: "all", label: "All" },
      ...moods.map((m) => ({ key: m.name, label: `${capitalize(m.name)} (${m.count})` })),
      { key: "favorites", label: "♥ Favorites" },
    ];

    chips.forEach((c) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `chip${libraryFilter === c.key ? " active" : ""}`;
      btn.textContent = c.label;
      btn.addEventListener("click", () => {
        libraryFilter = c.key;
        renderMoodFilterChips(moods);
        refreshTracks();
      });
      wrap.appendChild(btn);
    });

    if (moods.length) {
      uploadSelect.innerHTML = moods
        .map((m) => `<option value="${escapeHtml(m.name)}">${escapeHtml(capitalize(m.name))}</option>`)
        .join("");
      if ([...uploadSelect.options].some((o) => o.value === prevVal)) {
        uploadSelect.value = prevVal;
      }
    }
  }

  function renderYouTubeResults(tracks, emptyMessage = "Search any song or pick a mood above.") {
    const list = $("yt-results-list");
    list.innerHTML = "";
    if (!tracks.length) {
      list.innerHTML = `<div class="card-meta">${escapeHtml(emptyMessage)}</div>`;
      return;
    }
    tracks.forEach((t) => list.appendChild(createTrackRow(t, { showMatch: false })));
  }

  async function loadYouTubeMood(mood, refresh = false) {
    const list = $("yt-results-list");
    list.innerHTML = `<div class="card-meta">Searching YouTube Music for ${escapeHtml(capitalize(mood))} tracks...</div>`;
    try {
      const res = await api("/api/youtube/mood", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mood, refresh, limit: 12 }),
      });
      ytTracks = res.tracks || [];
      if (res.state) applyState(res.state);
      renderYouTubeResults(
        ytTracks,
        res.error ? `YouTube search unavailable (${res.error})` : "No tracks found for this mood."
      );
    } catch (err) {
      renderYouTubeResults([], err.message);
    }
  }

  function renderLibraryTracks() {
    const list = $("library-list");
    list.innerHTML = "";
    if (!allTracks.length) {
      list.innerHTML = `<div class="card-meta">No matching tracks in this filter.</div>`;
      return;
    }
    allTracks.forEach((t) => list.appendChild(createTrackRow(t, { showMatch: false })));
  }

  function renderAnalytics(analytics) {
    $("kpi-detections").textContent = analytics.total_detections ?? 0;
    $("kpi-plays").textContent = analytics.tracks_played ?? 0;
    $("kpi-switches").textContent = analytics.mood_switches ?? 0;
    $("kpi-top-mood").textContent = capitalize(analytics.dominant_session_mood || "energetic");

    drawTimeline(analytics.timeline || []);

    const evList = $("events-list");
    evList.innerHTML = "";
    const events = analytics.events || [];
    if (!events.length) {
      evList.innerHTML = `<div class="card-meta">Events will appear here as moods and tracks change.</div>`;
      return;
    }
    events.slice(0, 12).forEach((ev) => {
      const item = document.createElement("div");
      item.className = "event-item";
      const timeStr = new Date(ev.ts * 1000).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
      item.innerHTML = `
        <div>
          <strong>${escapeHtml(ev.title)}</strong>
          <span class="card-meta"> — ${escapeHtml(ev.detail || "")}</span>
        </div>
        <span class="event-time">${timeStr}</span>
      `;
      evList.appendChild(item);
    });
  }

  function drawTimeline(points) {
    const canvas = $("timeline-canvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle horizontal grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    [0.25, 0.5, 0.75].forEach((f) => {
      const y = h * f;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    });

    if (!points.length) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "12px Segoe UI, sans-serif";
      ctx.fillText("Waiting for emotion detections...", 16, h / 2);
      return;
    }

    const padX = 14;
    const padY = 16;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;

    if (points.length === 1) {
      const p = points[0];
      const y = padY + plotH * (1 - (p.confidence || 0.5));
      ctx.fillStyle = MOOD_COLORS[p.mood] || "#f59e0b";
      ctx.beginPath();
      ctx.arc(padX + plotW / 2, y, 5, 0, Math.PI * 2);
      ctx.fill();
      return;
    }

    // Line segments colored by mood
    for (let i = 1; i < points.length; i++) {
      const p0 = points[i - 1];
      const p1 = points[i];
      const x0 = padX + (plotW * (i - 1)) / (points.length - 1);
      const y0 = padY + plotH * (1 - Math.max(0, Math.min(1, p0.confidence || 0)));
      const x1 = padX + (plotW * i) / (points.length - 1);
      const y1 = padY + plotH * (1 - Math.max(0, Math.min(1, p1.confidence || 0)));

      ctx.strokeStyle = MOOD_COLORS[p1.mood] || "#f59e0b";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }

    // Points
    points.forEach((p, idx) => {
      const x = padX + (plotW * idx) / (points.length - 1);
      const y = padY + plotH * (1 - Math.max(0, Math.min(1, p.confidence || 0)));
      ctx.fillStyle = MOOD_COLORS[p.mood] || "#f59e0b";
      ctx.beginPath();
      ctx.arc(x, y, 3.2, 0, Math.PI * 2);
      ctx.fill();
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function openSettingsModal() {
    if (!appState) return;
    const s = appState.settings || {};
    $("set-interval").value = s.analysis_interval_sec ?? 0.8;
    $("set-window").value = s.stability_window ?? 2;
    $("set-cooldown").value = s.auto_switch_cooldown_sec ?? 12;
    $("set-confidence").value = s.min_confidence ?? 0.30;
    $("set-music-source").value = s.music_source || "hybrid";
    $("set-detector").value = s.detector_backend || "auto";
    $("set-calibration").checked = s.emotion_calibration !== false;

    const moodNames = (appState.moods || []).map((m) => m.name);
    const choices = moodNames.length ? moodNames : ["happy", "energetic", "sad"];
    const mapping = s.emotion_to_mood || {};
    const grid = $("mapping-grid");
    grid.innerHTML = "";
    EMOTION_ORDER.forEach((em) => {
      const row = document.createElement("div");
      row.className = "mapping-row";
      const cur = mapping[em] || "energetic";
      row.innerHTML = `
        <span>${em}</span>
        <select data-emotion-map="${em}">
          ${choices.map((c) => `<option value="${c}" ${c === cur ? "selected" : ""}>${capitalize(c)}</option>`).join("")}
        </select>
      `;
      grid.appendChild(row);
    });

    $("settings-modal").classList.remove("hidden");
  }

  function bindEvents() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(`tab-${btn.dataset.tab}`).classList.add("active");
        if (btn.dataset.tab === "library" && !allTracks.length) {
          refreshTracks();
        }
        if (btn.dataset.tab === "youtube" && !ytTracks.length) {
          loadYouTubeMood(appState?.vision?.confirmed_mood || "energetic");
        }
      });
    });

    // Camera & Vision controls
    $("camera-toggle-btn").addEventListener("click", async () => {
      const btn = $("camera-toggle-btn");
      btn.disabled = true;
      try {
        if (appState?.vision?.camera_active) {
          const st = await api("/api/camera/stop", { method: "POST" });
          applyState(st);
        } else {
          showToast("Opening camera & detecting facial emotion...");
          const st = await api("/api/camera/start", { method: "POST" });
          applyState(st);
        }
      } catch (err) {
        showToast(err.message);
      } finally {
        btn.disabled = false;
      }
    });

    const triggerScan = async () => {
      $("scan-btn").disabled = true;
      $("snapshot-btn").disabled = true;
      try {
        const st = await api("/api/camera/scan", { method: "POST" });
        applyState(st);
        showToast(`Detected ${st.vision.current_emotion} → playing ${st.vision.confirmed_mood} music`);
      } catch (err) {
        showToast(err.message);
      } finally {
        $("scan-btn").disabled = false;
        $("snapshot-btn").disabled = false;
      }
    };

    $("scan-btn").addEventListener("click", triggerScan);
    $("snapshot-btn").addEventListener("click", triggerScan);

    $("photo-upload-input").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      fd.append("play", "true");
      try {
        showToast("Analyzing uploaded photo...");
        const st = await api("/api/analyze-image", { method: "POST", body: fd });
        applyState(st);
        showToast(`Photo mood: ${st.vision.current_emotion} → ${st.vision.confirmed_mood}`);
      } catch (err) {
        showToast(err.message);
      } finally {
        e.target.value = "";
      }
    });

    $("demo-chips").addEventListener("click", async (e) => {
      const chip = e.target.closest("[data-emotion]");
      if (!chip) return;
      try {
        const st = await api("/api/demo-mood", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ emotion: chip.dataset.emotion, play: true }),
        });
        applyState(st);
      } catch (err) {
        showToast(err.message);
      }
    });

    $("autodj-btn").addEventListener("click", async () => {
      const next = !appState?.vision?.auto_dj;
      try {
        const st = await api("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ auto_dj: next }),
        });
        applyState(st);
        showToast(`Auto-DJ ${next ? "enabled" : "paused"}`);
      } catch (err) {
        showToast(err.message);
      }
    });

    // Player controls
    $("play-pause-btn").addEventListener("click", async () => {
      try {
        applyState(await api("/api/player/toggle", { method: "POST" }));
      } catch (err) {
        showToast(err.message);
      }
    });

    $("next-btn").addEventListener("click", async () => {
      try {
        applyState(await api("/api/player/next", { method: "POST" }));
      } catch (err) {
        showToast(err.message);
      }
    });

    $("prev-btn").addEventListener("click", async () => {
      try {
        applyState(await api("/api/player/prev", { method: "POST" }));
      } catch (err) {
        showToast(err.message);
      }
    });

    $("mute-btn").addEventListener("click", async () => {
      try {
        applyState(await api("/api/player/mute", { method: "POST" }));
      } catch (err) {
        showToast(err.message);
      }
    });

    $("shuffle-btn").addEventListener("click", async () => {
      const next = !appState?.player?.shuffle;
      try {
        applyState(
          await api("/api/player/mode", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ shuffle: next }),
          })
        );
      } catch (err) {
        showToast(err.message);
      }
    });

    $("repeat-btn").addEventListener("click", async () => {
      const order = ["off", "all", "one"];
      const cur = appState?.player?.repeat_mode || "all";
      const next = order[(order.indexOf(cur) + 1) % order.length];
      try {
        applyState(
          await api("/api/player/mode", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ repeat_mode: next }),
          })
        );
      } catch (err) {
        showToast(err.message);
      }
    });

    const seek = $("seek-slider");
    seek.addEventListener("input", () => {
      isSeeking = true;
      $("time-elapsed").textContent = formatTime(seek.value);
    });
    seek.addEventListener("change", async () => {
      try {
        if (appState?.player?.current_track?.source === "youtube") {
          forceYtSeekSec = Number(seek.value);
        }
        applyState(
          await api("/api/player/seek", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ position_sec: Number(seek.value) }),
          })
        );
      } catch (err) {
        showToast(err.message);
      } finally {
        isSeeking = false;
      }
    });

    const vol = $("volume-slider");
    vol.addEventListener("input", () => {
      isAdjustingVolume = true;
    });
    vol.addEventListener("change", async () => {
      try {
        applyState(
          await api("/api/player/volume", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ volume: Number(vol.value) }),
          })
        );
      } catch (err) {
        showToast(err.message);
      } finally {
        isAdjustingVolume = false;
      }
    });

    const reactCurrent = async (reaction) => {
      const track = appState?.player?.current_track;
      if (!track) return;
      const next = track.reaction === reaction ? "none" : reaction;
      try {
        applyState(
          await api("/api/tracks/reaction", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ track_id: track.id, reaction: next }),
          })
        );
        refreshTracks();
      } catch (err) {
        showToast(err.message);
      }
    };

    $("like-current-btn").addEventListener("click", () => reactCurrent("like"));
    $("dislike-current-btn").addEventListener("click", () => reactCurrent("dislike"));

    // Queue & Library actions
    $("refresh-queue-btn").addEventListener("click", async () => {
      try {
        applyState(await api("/api/state"));
      } catch (err) {
        showToast(err.message);
      }
    });

    $("library-search").addEventListener("input", (e) => {
      libraryQuery = e.target.value;
      refreshTracks();
    });

    $("rescan-btn").addEventListener("click", async () => {
      try {
        applyState(await api("/api/library/rescan", { method: "POST" }));
        await refreshTracks();
        showToast("Library rescanned");
      } catch (err) {
        showToast(err.message);
      }
    });

    $("yt-search-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = $("yt-search-input").value.trim();
      const mood = $("yt-search-mood").value || "energetic";
      if (!q) return;
      $("yt-results-list").innerHTML = `<div class="card-meta">Searching YouTube Music for "${escapeHtml(q)}"...</div>`;
      try {
        const res = await api(`/api/youtube/search?q=${encodeURIComponent(q)}&mood=${encodeURIComponent(mood)}&limit=12`);
        ytTracks = res.tracks || [];
        renderYouTubeResults(
          ytTracks,
          res.error ? `YouTube search failed (${res.error})` : "No matching YouTube songs found."
        );
      } catch (err) {
        renderYouTubeResults([], err.message);
      }
    });

    $("yt-mood-chips").addEventListener("click", (e) => {
      const chip = e.target.closest("[data-yt-mood]");
      if (!chip) return;
      document.querySelectorAll("#yt-mood-chips .chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      loadYouTubeMood(chip.dataset.ytMood, true);
    });

    $("track-upload-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const input = $("track-upload-input");
      const file = input.files?.[0];
      if (!file) return;
      const fd = new FormData();
      fd.append("mood", $("upload-mood-select").value);
      fd.append("file", file);
      try {
        const res = await api("/api/tracks/upload", { method: "POST", body: fd });
        if (res.state) applyState(res.state);
        await refreshTracks();
        input.value = "";
        showToast(`Added "${res.track?.title}" to ${res.track?.mood}`);
      } catch (err) {
        showToast(err.message);
      }
    });

    // Settings modal
    $("settings-open-btn").addEventListener("click", openSettingsModal);
    $("settings-close-btn").addEventListener("click", () => $("settings-modal").classList.add("hidden"));
    $("settings-cancel-btn").addEventListener("click", () => $("settings-modal").classList.add("hidden"));
    $("settings-modal").addEventListener("click", (e) => {
      if (e.target.id === "settings-modal") $("settings-modal").classList.add("hidden");
    });

    $("settings-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const mapping = {};
      document.querySelectorAll("[data-emotion-map]").forEach((sel) => {
        mapping[sel.dataset.emotionMap] = sel.value;
      });
      try {
        const st = await api("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            analysis_interval_sec: Number($("set-interval").value),
            stability_window: Number($("set-window").value),
            auto_switch_cooldown_sec: Number($("set-cooldown").value),
            min_confidence: Number($("set-confidence").value),
            music_source: $("set-music-source").value,
            detector_backend: $("set-detector").value,
            emotion_calibration: $("set-calibration").checked,
            emotion_to_mood: mapping,
          }),
        });
        applyState(st);
        $("settings-modal").classList.add("hidden");
        showToast("Settings saved");
      } catch (err) {
        showToast(err.message);
      }
    });
  }

  async function init() {
    bindEvents();
    try {
      const initial = await api("/api/state");
      applyState(initial);
    } catch (err) {
      showToast("Connecting to MoodTune server...");
    }
    await refreshTracks();
    connectWebSocket();
  }

  init();
})();
