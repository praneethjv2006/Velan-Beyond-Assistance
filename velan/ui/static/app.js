(() => {
  const hudCanvas = document.getElementById("hudCanvas");
  const reactorScene = document.getElementById("reactorScene");
  const reactor3D = document.getElementById("reactor3D");

  const connDot = document.getElementById("connDot");
  const statusDetail = document.getElementById("statusDetail");
  const orbStateText = document.getElementById("orbStateText");
  const statusBadge = document.getElementById("statusBadge");
  const micPill = document.getElementById("micPill");

  const chronoMonth = document.getElementById("chronoMonth");
  const chronoDay = document.getElementById("chronoDay");
  const chronoWeekday = document.getElementById("chronoWeekday");
  const chronoClock = document.getElementById("chronoClock");
  const teleUptime = document.getElementById("teleUptime");
  const diskList = document.getElementById("diskList");

  const voiceNoticeBox = document.getElementById("voiceNoticeBox");
  const voiceNoticeText = document.getElementById("voiceNoticeText");
  const headerModeTag = document.getElementById("headerModeTag");

  const teleCpu = document.getElementById("teleCpu");
  const teleRam = document.getElementById("teleRam");
  const teleBat = document.getElementById("teleBat");
  const cpuArc = document.getElementById("cpuArc");
  const ramArc = document.getElementById("ramArc");
  const batArc = document.getElementById("batArc");
  const sessionTimer = document.getElementById("sessionTimer");

  const btnThinkToggle = document.getElementById("btnThinkToggle");
  const btnTtsToggle = document.getElementById("btnTtsToggle");
  const btnWakeToggle = document.getElementById("btnWakeToggle");
  const modeButtons = Array.from(document.querySelectorAll(".mode-btn"));
  const quickDialButtons = Array.from(document.querySelectorAll(".dial-btn[data-quick]"));

  const btnStart = document.getElementById("btnStart");
  const btnPause = document.getElementById("btnPause");
  const btnContinue = document.getElementById("btnContinue");
  const btnStop = document.getElementById("btnStop");
  const btnClearFeed = document.getElementById("btnClearFeed");

  const confirmCard = document.getElementById("confirmCard");
  const confirmPrompt = document.getElementById("confirmPrompt");
  const btnConfirmYes = document.getElementById("btnConfirmYes");
  const btnConfirmNo = document.getElementById("btnConfirmNo");

  const feedScroll = document.getElementById("feedScroll");
  const welcomeCard = document.getElementById("welcomeCard");
  const commandForm = document.getElementById("commandForm");
  const commandInput = document.getElementById("commandInput");

  let ws = null;
  let activeThinkCard = null;
  let activeThinkStartedAt = 0;
  let activeAnswerCard = null;
  let activeVoiceWarnEl = null;
  let historyRendered = false;
  const openActionCards = new Map();
  const sessionStartedAt = Date.now();

  // ---- 3D Parallax & Animated Circuit/Particle Canvas ----
  let mouseNX = 0;
  let mouseNY = 0;

  window.addEventListener("mousemove", (e) => {
    mouseNX = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 2;
    mouseNY = (e.clientY / Math.max(1, window.innerHeight) - 0.5) * 2;
    if (reactor3D) {
      const rx = (-mouseNY * 14).toFixed(2);
      const ry = (mouseNX * 16).toFixed(2);
      reactor3D.style.transform = `rotateX(${rx}deg) rotateY(${ry}deg)`;
    }
  });

  if (reactorScene && reactor3D) {
    reactorScene.addEventListener("mouseleave", () => {
      reactor3D.style.transform = "rotateX(0deg) rotateY(0deg)";
    });
  }

  function startHudCanvas() {
    if (!hudCanvas) return;
    const ctx = hudCanvas.getContext("2d");
    if (!ctx) return;

    let w = 0;
    let h = 0;
    const particles = Array.from({ length: 65 }, () => ({
      x: Math.random(),
      y: Math.random(),
      z: 0.3 + Math.random() * 0.9,
      r: 0.8 + Math.random() * 1.9,
      vx: (Math.random() - 0.5) * 0.00018,
      vy: (Math.random() - 0.5) * 0.00018,
      hue: Math.random() > 0.78 ? "#00ff9d" : "#00eaff",
    }));

    const pulses = Array.from({ length: 10 }, (_, i) => ({
      angle: (Math.PI * 2 * i) / 10,
      t: Math.random(),
      speed: 0.004 + Math.random() * 0.004,
      bend: (i % 2 === 0 ? 1 : -1) * 0.22,
    }));

    function resize() {
      w = hudCanvas.width = window.innerWidth;
      h = hudCanvas.height = window.innerHeight;
    }
    resize();
    window.addEventListener("resize", resize);

    function drawHex(cx, cy, radius, alpha) {
      ctx.beginPath();
      for (let i = 0; i < 6; i++) {
        const a = (Math.PI / 3) * i + Math.PI / 6;
        const px = cx + radius * Math.cos(a);
        const py = cy + radius * Math.sin(a);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.strokeStyle = `rgba(0, 234, 255, ${alpha})`;
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    function frame(now) {
      ctx.clearRect(0, 0, w, h);

      // Subtle glowing PCB circuit traces radiating from core
      const ox = w * 0.5 + mouseNX * -10;
      const oy = h * 0.44 + mouseNY * -10;
      pulses.forEach((p) => {
        p.t = (p.t + p.speed) % 1;
        const len = Math.max(w, h) * 0.55;
        const midR = len * 0.45;
        const x1 = ox + Math.cos(p.angle) * 110;
        const y1 = oy + Math.sin(p.angle) * 110;
        const xm = ox + Math.cos(p.angle) * midR;
        const ym = oy + Math.sin(p.angle) * midR;
        const x2 = ox + Math.cos(p.angle + p.bend) * len;
        const y2 = oy + Math.sin(p.angle + p.bend) * len;

        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(xm, ym);
        ctx.lineTo(x2, y2);
        ctx.strokeStyle = "rgba(0, 234, 255, 0.09)";
        ctx.lineWidth = 1.1;
        ctx.stroke();

        // Travelling light pulse along trace
        const seg = p.t < 0.5 ? p.t * 2 : (p.t - 0.5) * 2;
        const px = p.t < 0.5 ? x1 + (xm - x1) * seg : xm + (x2 - xm) * seg;
        const py = p.t < 0.5 ? y1 + (ym - y1) * seg : ym + (y2 - ym) * seg;
        ctx.beginPath();
        ctx.arc(px, py, 2.3, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(0, 234, 255, 0.65)";
        ctx.fill();
      });

      // 3D depth particles
      particles.forEach((pt) => {
        pt.x = (pt.x + pt.vx + 1) % 1;
        pt.y = (pt.y + pt.vy + 1) % 1;
        const px = pt.x * w + mouseNX * -22 * pt.z;
        const py = pt.y * h + mouseNY * -22 * pt.z;
        ctx.beginPath();
        ctx.arc(px, py, pt.r * pt.z, 0, Math.PI * 2);
        ctx.fillStyle = pt.hue;
        ctx.globalAlpha = 0.2 + pt.z * 0.45;
        ctx.fill();
      });
      ctx.globalAlpha = 1;

      // Bottom-right futuristic hex cluster (like reference image)
      const pulseHex = 0.14 + 0.08 * Math.sin(now * 0.002);
      const baseX = w - 135;
      const baseY = h - 75;
      const hexOffsets = [
        [0, 0], [28, -16], [28, 16], [56, 0], [56, 32], [84, 16],
      ];
      hexOffsets.forEach(([dx, dy], idx) => {
        const a = idx === 3 ? pulseHex + 0.18 : 0.13;
        drawHex(baseX + dx, baseY + dy, 15, a);
      });

      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }
  startHudCanvas();

  // ---- Live Clock & Session Timer ----
  const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
  const DAYS = ["SUNDAY", "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY"];

  function updateClock() {
    const now = new Date();
    if (chronoMonth) chronoMonth.textContent = MONTHS[now.getMonth()];
    if (chronoDay) chronoDay.textContent = String(now.getDate()).padStart(2, "0");
    if (chronoWeekday) chronoWeekday.textContent = DAYS[now.getDay()];
    if (chronoClock) {
      chronoClock.textContent = now.toLocaleTimeString([], {
        hour12: false,
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    }
    if (sessionTimer) {
      const elapsed = Math.floor((Date.now() - sessionStartedAt) / 1000);
      const mins = String(Math.floor(elapsed / 60)).padStart(2, "0");
      const secs = String(elapsed % 60).padStart(2, "0");
      sessionTimer.textContent = `${mins}:${secs}`;
    }
  }
  updateClock();
  setInterval(updateClock, 1000);

  function hideWelcome() {
    if (welcomeCard) {
      welcomeCard.style.display = "none";
    }
  }

  function scrollBottom() {
    feedScroll.scrollTop = feedScroll.scrollHeight;
  }

  function formatTime(ev) {
    if (ev && ev.created_at) {
      const d = new Date(ev.created_at);
      if (!Number.isNaN(d.getTime())) {
        return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      }
    }
    const ts = ev && ev.ts ? new Date(ev.ts * 1000) : new Date();
    return ts.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function setGaugeArc(el, pct) {
    if (!el) return;
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    const circ = 201;
    el.style.strokeDashoffset = String(circ - (circ * clamped) / 100);
  }

  function sendCommand(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }

  function applyVoiceNotice(text, kind) {
    if (!text) return;
    voiceNoticeText.textContent = text;
    voiceNoticeBox.className = `voice-notice-box ${kind || "info"}`;
  }

  function applyState(state) {
    const status = (state.status || "idle").toLowerCase();
    document.body.dataset.status = status;

    const label = status.replace(/_/g, " ").toUpperCase();
    orbStateText.textContent = label;
    statusBadge.textContent = label;
    statusDetail.textContent = state.detail || "Ready";

    const thinkOn = Boolean(state.think_enabled);
    btnThinkToggle.classList.toggle("active", thinkOn);
    btnThinkToggle.querySelector(".dial-label").textContent = thinkOn ? "THINK: ON" : "THINK: OFF";

    const ttsOn = state.tts_enabled !== false;
    btnTtsToggle.classList.toggle("active", ttsOn);
    btnTtsToggle.querySelector(".dial-label").textContent = ttsOn ? "TTS: ON" : "TTS: OFF";

    const wakeOn = Boolean(state.wake_word_enabled);
    btnWakeToggle.classList.toggle("active", wakeOn);
    btnWakeToggle.querySelector(".dial-label").textContent = wakeOn ? "WAKE: ON" : "WAKE: OFF";

    const inputMode = (state.input_mode || "both").toLowerCase();
    modeButtons.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === inputMode);
    });
    const modeLabel =
      inputMode === "chat" ? "CHAT ONLY" : inputMode === "voice" ? "VOICE" : "VOICE + CHAT";
    headerModeTag.textContent = `INPUT: ${modeLabel}`;

    const micActive = state.mic_active !== false;
    micPill.textContent = micActive ? "MIC: LIVE (VOICE + CHAT)" : "MIC: MUTED (CHAT ONLY)";
    micPill.classList.toggle("muted", !micActive);

    if (state.voice_notice) {
      applyVoiceNotice(state.voice_notice, state.voice_notice_kind || "info");
    }

    const isBusy = ["running", "thinking", "running_tool", "speaking", "verifying"].includes(status);
    const isPaused = status === "paused";
    const isConfirm = Boolean(state.awaiting_confirm) || status === "awaiting_confirm";

    btnStart.disabled = isBusy && !isPaused;
    btnPause.disabled = !(isBusy || isConfirm) || isPaused;
    btnContinue.disabled = !isPaused;
    btnStop.disabled = !(isBusy || isPaused || isConfirm);

    if (isConfirm) {
      confirmPrompt.textContent = state.confirm_prompt || "Approve this action?";
      confirmCard.classList.remove("hidden");
    } else {
      confirmCard.classList.add("hidden");
    }
  }

  function applyTelemetry(data) {
    if (typeof data.cpu_pct === "number") {
      teleCpu.textContent = `${data.cpu_pct.toFixed(0)}%`;
      setGaugeArc(cpuArc, data.cpu_pct);
    }
    if (typeof data.ram_pct === "number") {
      teleRam.textContent = `${data.ram_pct.toFixed(0)}%`;
      setGaugeArc(ramArc, data.ram_pct);
    }
    if (typeof data.battery_pct === "number") {
      teleBat.textContent = `${data.battery_pct}%${data.battery_plugged ? "⚡" : ""}`;
      setGaugeArc(batArc, data.battery_pct);
    } else {
      teleBat.textContent = "AC";
      setGaugeArc(batArc, 100);
    }
    if (typeof data.uptime_s === "number" && teleUptime) {
      const hrs = Math.floor(data.uptime_s / 3600);
      const mins = Math.floor((data.uptime_s % 3600) / 60);
      teleUptime.textContent = `${hrs}h ${String(mins).padStart(2, "0")}m`;
    }
    if (Array.isArray(data.disks) && diskList && data.disks.length) {
      diskList.innerHTML = "";
      data.disks.forEach((d) => {
        const row = document.createElement("div");
        row.className = "drive-row";
        row.innerHTML =
          `<div class="drive-head"><span>${d.drive}</span><span>${d.free_gb} GB free / ${d.total_gb} GB</span></div>` +
          `<div class="drive-bar"><span style="width: ${Math.min(100, Math.max(2, d.pct))}%"></span></div>`;
        diskList.appendChild(row);
      });
    }
  }

  function appendUserCard(ev) {
    hideWelcome();
    finalizeThinking();
    activeAnswerCard = null;
    if (!ev.history && activeVoiceWarnEl && activeVoiceWarnEl.parentNode) {
      activeVoiceWarnEl.remove();
      activeVoiceWarnEl = null;
    }
    const isHistory = Boolean(ev.history);
    const modeTag = (ev.input_mode || "voice").toUpperCase();
    const label = modeTag === "HISTORY" ? "YOU (PREVIOUS)" : `YOU // ${modeTag}`;

    const card = document.createElement("div");
    card.className = `msg-card msg-user${isHistory ? " history-item" : ""}`;
    card.innerHTML = `<div class="msg-meta"><span class="msg-label">${label}</span><span class="msg-time">${formatTime(ev)}</span></div>`;
    const body = document.createElement("div");
    body.textContent = ev.text || "";
    card.appendChild(body);
    feedScroll.appendChild(card);
    scrollBottom();
  }

  function appendVoiceWarningPill(text, kind) {
    applyVoiceNotice(text, kind);
    if (kind === "warn") {
      hideWelcome();
      if (activeVoiceWarnEl && activeVoiceWarnEl.parentNode) {
        activeVoiceWarnEl.remove();
      }
      const pill = document.createElement("div");
      pill.className = "msg-voice-warn";
      pill.textContent = `Audio Gate: ${text}`;
      feedScroll.appendChild(pill);
      activeVoiceWarnEl = pill;
      scrollBottom();
    } else if (kind === "ok" && activeVoiceWarnEl && activeVoiceWarnEl.parentNode) {
      activeVoiceWarnEl.remove();
      activeVoiceWarnEl = null;
    }
  }

  function ensureThinkingCard() {
    hideWelcome();
    if (activeThinkCard) {
      return activeThinkCard;
    }
    activeThinkStartedAt = performance.now();
    const details = document.createElement("details");
    details.className = "think-card";
    details.open = true;

    const summary = document.createElement("summary");
    summary.className = "think-summary";
    summary.innerHTML = `<span class="think-spinner"></span><span class="think-title">Thinking live...</span>`;

    const body = document.createElement("div");
    body.className = "think-body";

    details.appendChild(summary);
    details.appendChild(body);
    feedScroll.appendChild(details);
    activeThinkCard = details;
    scrollBottom();
    return details;
  }

  function appendThinkingDelta(delta) {
    const card = ensureThinkingCard();
    const body = card.querySelector(".think-body");
    body.textContent += delta;
    body.scrollTop = body.scrollHeight;
    scrollBottom();
  }

  function finalizeThinking(fullText) {
    if (!activeThinkCard) {
      return;
    }
    const elapsed = Math.max(0.1, (performance.now() - activeThinkStartedAt) / 1000);
    activeThinkCard.classList.add("done");
    const title = activeThinkCard.querySelector(".think-title");
    title.textContent = `Thought process (${elapsed.toFixed(1)}s)`;
    const body = activeThinkCard.querySelector(".think-body");
    if (fullText && !body.textContent.trim()) {
      body.textContent = fullText;
    }
    activeThinkCard.open = false;
    activeThinkCard = null;
  }

  function appendActionStart(data) {
    hideWelcome();
    finalizeThinking();
    const card = document.createElement("div");
    card.className = "action-card";

    const top = document.createElement("div");
    top.className = "action-top";
    const argsStr = data.args && Object.keys(data.args).length ? ` ${JSON.stringify(data.args)}` : "";
    top.innerHTML = `<span class="action-name">⚡ ${data.tool || "action"}</span><span class="action-state">RUNNING</span>`;

    const detail = document.createElement("div");
    detail.className = "action-detail";
    detail.textContent = argsStr.trim();

    card.appendChild(top);
    card.appendChild(detail);
    feedScroll.appendChild(card);

    const key = data.tool || "action";
    const list = openActionCards.get(key) || [];
    list.push(card);
    openActionCards.set(key, list);
    scrollBottom();
  }

  function updateActionResult(data) {
    const key = data.tool || "action";
    const list = openActionCards.get(key) || [];
    const card = list.shift();
    if (!card) {
      return;
    }
    card.classList.add(data.ok === false ? "err" : "ok");
    const badge = card.querySelector(".action-state");
    badge.textContent = data.ok === false ? "FAILED" : "DONE";
    const detail = card.querySelector(".action-detail");
    if (data.result) {
      detail.textContent = detail.textContent ? `${detail.textContent}\n→ ${data.result}` : data.result;
    }
    scrollBottom();
  }

  function ensureAnswerCard(ev) {
    hideWelcome();
    finalizeThinking();
    if (activeAnswerCard) {
      return activeAnswerCard;
    }
    const isHistory = Boolean(ev && ev.history);
    const card = document.createElement("div");
    card.className = `msg-card msg-assistant${isHistory ? " history-item" : ""}`;
    card.innerHTML = `<div class="msg-meta"><span class="msg-label">VELAN</span><span class="msg-time">${formatTime(ev)}</span></div>`;
    const body = document.createElement("div");
    body.className = "answer-body";
    card.appendChild(body);
    feedScroll.appendChild(card);
    activeAnswerCard = card;
    scrollBottom();
    return card;
  }

  function appendAnswerDelta(delta) {
    const card = ensureAnswerCard({});
    const body = card.querySelector(".answer-body");
    body.textContent += delta;
    scrollBottom();
  }

  function finalizeAnswer(ev) {
    const card = ensureAnswerCard(ev);
    const body = card.querySelector(".answer-body");
    body.textContent = (ev && ev.text) || body.textContent || "Done.";
    activeAnswerCard = null;
    scrollBottom();
  }

  function appendProactiveCard(source, text) {
    hideWelcome();
    const card = document.createElement("div");
    card.className = "msg-card msg-proactive";
    card.innerHTML = `<div class="msg-meta"><span class="msg-label">PROACTIVE EVENT // ${(source || "system").toUpperCase()}</span><span class="msg-time">${formatTime({})}</span></div>`;
    const body = document.createElement("div");
    body.textContent = text;
    card.appendChild(body);
    feedScroll.appendChild(card);
    scrollBottom();
  }

  function renderHistoryBatch(turns) {
    if (historyRendered || !Array.isArray(turns) || !turns.length) {
      return;
    }
    historyRendered = true;
    hideWelcome();
    const div = document.createElement("div");
    div.className = "history-divider";
    div.textContent = "PREVIOUS CONVERSATION";
    feedScroll.appendChild(div);

    turns.forEach((ev) => handleEvent(ev));

    const divNow = document.createElement("div");
    divNow.className = "history-divider";
    divNow.textContent = "CURRENT SESSION";
    feedScroll.appendChild(divNow);
    scrollBottom();
  }

  function handleEvent(ev) {
    switch (ev.type) {
      case "snapshot":
        if (ev.state) applyState(ev.state);
        if (Array.isArray(ev.feed) && ev.feed.length) {
          const hist = ev.feed.filter((item) => item.history);
          const live = ev.feed.filter((item) => !item.history);
          if (hist.length) {
            renderHistoryBatch(hist);
          }
          live.forEach(handleEvent);
        }
        break;
      case "history_loaded":
        renderHistoryBatch(ev.turns || []);
        break;
      case "state":
        applyState(ev);
        break;
      case "telemetry":
        applyTelemetry(ev);
        break;
      case "voice_notice":
        appendVoiceWarningPill(ev.text || "", ev.kind || "info");
        break;
      case "user_message":
        appendUserCard(ev);
        break;
      case "thinking_delta":
        appendThinkingDelta(ev.delta || "");
        break;
      case "thinking_done":
        finalizeThinking(ev.text || "");
        break;
      case "action_start":
        appendActionStart(ev);
        break;
      case "action_result":
        updateActionResult(ev);
        break;
      case "answer_delta":
        appendAnswerDelta(ev.delta || "");
        break;
      case "assistant_message":
        finalizeAnswer(ev);
        break;
      case "proactive_event":
        appendProactiveCard(ev.source, ev.text || "");
        break;
      case "system_notice":
        appendProactiveCard("system", ev.text || "");
        break;
      default:
        break;
    }
  }

  function connectWS() {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${window.location.host}/ws`);

    ws.onopen = () => {
      connDot.classList.add("connected");
    };
    ws.onmessage = (msg) => {
      try {
        handleEvent(JSON.parse(msg.data));
      } catch (_) {}
    };
    ws.onclose = () => {
      connDot.classList.remove("connected");
      setTimeout(connectWS, 1200);
    };
  }

  quickDialButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const cmd = btn.getAttribute("data-quick");
      if (cmd) {
        sendCommand({ type: "submit_text", text: cmd });
      }
    });
  });

  btnStart.addEventListener("click", () => {
    const draft = commandInput.value.trim();
    if (draft) {
      sendCommand({ type: "submit_text", text: draft });
      commandInput.value = "";
    } else {
      sendCommand({ type: "control", action: "start" });
    }
  });
  btnPause.addEventListener("click", () => sendCommand({ type: "control", action: "pause" }));
  btnContinue.addEventListener("click", () => sendCommand({ type: "control", action: "continue" }));
  btnStop.addEventListener("click", () => sendCommand({ type: "control", action: "stop" }));

  btnThinkToggle.addEventListener("click", () => {
    const next = !btnThinkToggle.classList.contains("active");
    sendCommand({ type: "toggle_think", enabled: next });
  });
  btnTtsToggle.addEventListener("click", () => {
    const next = !btnTtsToggle.classList.contains("active");
    sendCommand({ type: "toggle_tts", enabled: next });
  });
  btnWakeToggle.addEventListener("click", () => {
    const next = !btnWakeToggle.classList.contains("active");
    sendCommand({ type: "toggle_wake_word", enabled: next });
  });

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.mode || "both";
      sendCommand({ type: "set_input_mode", mode });
      if (mode === "chat") {
        commandInput.focus();
      }
    });
  });

  btnConfirmYes.addEventListener("click", () => sendCommand({ type: "confirm", approved: true }));
  btnConfirmNo.addEventListener("click", () => sendCommand({ type: "confirm", approved: false }));

  btnClearFeed.addEventListener("click", () => {
    feedScroll.innerHTML = "";
    activeThinkCard = null;
    activeAnswerCard = null;
    activeVoiceWarnEl = null;
    historyRendered = false;
    openActionCards.clear();
  });

  commandForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = commandInput.value.trim();
    if (!text) return;
    sendCommand({ type: "submit_text", text });
    commandInput.value = "";
  });

  connectWS();
})();
