(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const ACCESS_CODE_KEY = "cubeLanAccessCode";

  function isLoopbackHost(hostname) {
    const host = String(hostname || "").trim().toLowerCase().replace(/^\[|\]$/g, "");
    return host === "localhost" || host === "::1" || /^127(?:\.\d{1,3}){3}$/.test(host);
  }

  function accessCode() {
    try { return sessionStorage.getItem(ACCESS_CODE_KEY) || ""; }
    catch (_) { return ""; }
  }

  function saveAccessCode(value) {
    const code = String(value || "").trim();
    try {
      if (code) sessionStorage.setItem(ACCESS_CODE_KEY, code);
      else sessionStorage.removeItem(ACCESS_CODE_KEY);
    } catch (_) {
      throw new Error("浏览器无法保存本次会话的访问码，请检查隐私设置");
    }
    return code;
  }

  const state = {
    view: "home",
    enrollments: [],
    enrollmentRecording: null,
    enrollmentBlob: null,
    voiceprintMode: "identify",
    transcripts: { asr: [], combined: [], live: [] },
    live: { socket: null, recorder: null, running: false, connecting: false, startedAt: 0, timer: null, partialNode: null, stopping: false },
    lan: {
      shared: !isLoopbackHost(location.hostname),
      insecure: !isLoopbackHost(location.hostname) && !window.isSecureContext,
      lastUnauthorizedToast: 0
    }
  };

  const pageTitles = { home: "概览", enroll: "声纹登记", voiceprint: "单声纹", asr: "单识别", combined: "联合识别", live: "实时麦克风" };

  function toast(message, type = "") {
    const node = document.createElement("div");
    node.className = `toast ${type}`;
    node.textContent = message;
    $("#toast-region").append(node);
    setTimeout(() => node.remove(), 3800);
  }

  function errorMessage(error) {
    if (!error) return "发生未知错误";
    if (typeof error === "string") return error;
    return error.message || "请求失败，请检查本地服务";
  }

  function showLanAccess({ focus = false, error = false, message = null } = {}) {
    const panel = $("#lan-access-panel"), toggle = $("#lan-share-toggle"), input = $("#lan-access-code");
    toggle.classList.remove("hidden");
    toggle.setAttribute("aria-expanded", "true");
    panel.classList.remove("hidden");
    panel.classList.toggle("access-error", error);
    if (message) $("#lan-access-message").textContent = message;
    if (focus) setTimeout(() => input.focus(), 0);
  }

  function handleUnauthorized() {
    showLanAccess({ focus: true, error: true, message: "访问码无效或已失效，请重新输入后再试。" });
    const now = Date.now();
    if (now - state.lan.lastUnauthorizedToast > 4000) {
      state.lan.lastUnauthorizedToast = now;
      toast("需要有效的共享访问码，请重新输入", "error");
    }
  }

  function setupLanAccess() {
    const panel = $("#lan-access-panel"), toggle = $("#lan-share-toggle"), input = $("#lan-access-code");
    input.value = accessCode();
    toggle.addEventListener("click", () => {
      const opening = panel.classList.contains("hidden");
      panel.classList.toggle("hidden", !opening);
      toggle.setAttribute("aria-expanded", String(opening));
      if (opening) input.focus();
    });
    $("#lan-access-form").addEventListener("submit", event => {
      event.preventDefault();
      try {
        const saved = saveAccessCode(input.value);
        panel.classList.remove("access-error");
        $("#lan-access-message").textContent = saved ? "访问码已保存到本次浏览器会话，将自动用于工作站请求。" : "访问码已清除；如果工作站启用了共享保护，请重新填写。";
        toast(saved ? "共享访问码已保存" : "共享访问码已清除", "success");
        checkHealth(); loadEnrollments();
      } catch (error) { toast(errorMessage(error), "error"); }
    });

    if (!state.lan.shared) return;
    if (accessCode()) toggle.classList.remove("hidden");
    if (state.lan.insecure) {
      showLanAccess({ message: `正在通过非安全地址 ${location.host} 访问这台语音工作站。` });
      $("#lan-security-notice").classList.remove("hidden");
      const liveButton = $("#live-toggle"), recordButton = $("#enroll-record-button");
      liveButton.disabled = true;
      liveButton.setAttribute("aria-disabled", "true");
      liveButton.title = "局域网实时麦克风需要 HTTPS";
      recordButton.disabled = true;
      recordButton.title = "局域网现场录制需要 HTTPS";
      $("#live-prompt").textContent = "当前连接不能使用实时麦克风";
      $("#live-subprompt").textContent = "文件上传仍可使用；共享麦克风需要 HTTPS";
      $("#enroll-record-status").textContent = "共享访问需使用 HTTPS 才能录音";
    }
  }

  async function api(path, options = {}) {
    let response;
    const requestOptions = { ...options };
    if (path.startsWith("/avs/")) {
      const headers = new Headers(options.headers || {});
      const code = accessCode();
      if (code) headers.set("X-Cube-Access-Code", code);
      requestOptions.headers = headers;
    }
    try {
      response = await fetch(path, requestOptions);
    } catch (_) {
      throw new Error("无法连接本地服务，请确认服务已启动");
    }
    const raw = await response.text();
    let payload = null;
    try { payload = raw ? JSON.parse(raw) : null; } catch (_) { payload = raw; }
    if (response.status === 401) {
      handleUnauthorized();
      throw new Error("共享访问码无效或已失效，请重新输入");
    }
    if (!response.ok) {
      const detail = payload && (payload.detail || payload.message);
      if (Array.isArray(detail)) throw new Error(detail.map(x => x.msg || String(x)).join("；"));
      if (detail && typeof detail === "object") throw new Error(detail.message || JSON.stringify(detail));
      throw new Error(detail || `请求失败（HTTP ${response.status}）`);
    }
    if (payload && typeof payload === "object" && "code" in payload && payload.code !== 200) {
      throw new Error(payload.message || `服务返回错误码 ${payload.code}`);
    }
    return payload && typeof payload === "object" && "data" in payload ? payload.data : payload;
  }

  function setLoading(form, loading) {
    const button = $("button[type=submit]", form);
    if (!button) return;
    button.disabled = loading;
    button.classList.toggle("loading", loading);
  }

  function navigate(view) {
    if (!pageTitles[view]) return;
    if (state.view === "live" && view !== "live") {
      if (state.live.running) stopLive();
      else if (state.live.connecting) { state.live.stopping = true; state.live.socket?.close(); }
    }
    if (state.view === "enroll" && view !== "enroll" && state.enrollmentRecording) {
      const recorder = state.enrollmentRecording; state.enrollmentRecording = null;
      clearInterval(recorder.uiTimer); recorder.stop().then(() => { state.enrollmentBlob = recorder.wavBlob(); }).catch(() => {});
      $("#enroll-record-orb").classList.remove("recording"); $("#enroll-record-status").textContent = "录制已停止"; $("#enroll-record-button").textContent = "重新录制";
    }
    state.view = view;
    $$(".view").forEach(panel => panel.classList.toggle("active", panel.dataset.panel === view));
    $$(".nav-item").forEach(button => button.classList.toggle("active", button.dataset.view === view));
    $("#page-title").textContent = pageTitles[view];
    $(".sidebar").classList.remove("open");
    window.scrollTo({ top: 0, behavior: "smooth" });
    history.replaceState(null, "", view === "home" ? location.pathname : `#${view}`);
    if (view === "enroll" || view === "voiceprint") loadEnrollments();
  }

  async function checkHealth() {
    const el = $("#service-status");
    try {
      const health = await api("/avs/health");
      const ready = health && (health.status === "ready" || health.ready === true);
      el.className = `service-status ${ready ? "ready" : "checking"}`;
      $("span", el).textContent = ready ? (state.lan.shared ? "共享服务就绪" : "本地服务就绪") : "模型正在准备";
    } catch (_) {
      el.className = "service-status error";
      $("span", el).textContent = "本地服务未连接";
    }
  }

  function initials(name) {
    return String(name || "?").trim().slice(0, 1).toUpperCase() || "?";
  }

  function sampleCount(item) {
    return item.sample_count ?? item.enrollment_count ?? item.count ?? item.num_samples ?? 1;
  }

  async function loadEnrollments() {
    try {
      const data = await api("/avs/audio/v1/speaker/enroll");
      state.enrollments = Array.isArray(data) ? data : [];
      renderEnrollmentList();
    } catch (error) {
      $("#people-list").innerHTML = `<div class="people-empty">${escapeHtml(errorMessage(error))}</div>`;
      $("#enroll-count").textContent = "名单读取失败";
    }
  }

  function renderEnrollmentList() {
    const list = $("#people-list");
    list.replaceChildren();
    $("#enroll-count").textContent = `共 ${state.enrollments.length} 位人员`;
    $("#home-enrollment-count").textContent = `${state.enrollments.length} 位已登记`;
    const select = $("#verify-speaker");
    select.replaceChildren();
    if (!state.enrollments.length) {
      list.innerHTML = '<div class="people-empty">尚未登记任何人<br>请先在左侧添加第一条声纹</div>';
      const option = new Option("请先登记人员", "");
      select.append(option);
      return;
    }
    state.enrollments.forEach(item => {
      const id = String(item.speaker_id ?? item.id ?? item.name ?? "未命名");
      const row = document.createElement("div");
      row.className = "person-row";
      const avatar = document.createElement("span"); avatar.className = "person-avatar"; avatar.textContent = initials(id);
      const meta = document.createElement("div");
      const strong = document.createElement("strong"); strong.textContent = id;
      const small = document.createElement("small"); small.textContent = `${sampleCount(item)} 个登记样本 · 本地声纹`;
      meta.append(strong, small);
      const del = document.createElement("button"); del.type = "button"; del.textContent = "×"; del.title = `删除 ${id}`;
      del.addEventListener("click", () => confirmDelete(id));
      row.append(avatar, meta, del); list.append(row);
      select.append(new Option(id, id));
    });
  }

  function confirmDelete(speakerId) {
    const modal = $("#confirm-modal");
    $("#confirm-message").textContent = `将从本机声纹库删除“${speakerId}”及其全部登记样本。此操作不可撤销。`;
    modal.classList.remove("hidden");
    const close = () => modal.classList.add("hidden");
    $("#confirm-cancel").onclick = close;
    $("#confirm-ok").onclick = async () => {
      $("#confirm-ok").disabled = true;
      try {
        await api(`/avs/audio/v1/speaker/enroll/${encodeURIComponent(speakerId)}`, { method: "DELETE" });
        toast(`已删除 ${speakerId}`, "success"); close(); await loadEnrollments();
      } catch (error) { toast(errorMessage(error), "error"); }
      finally { $("#confirm-ok").disabled = false; }
    };
  }

  function bindFileInput(id, nameId) {
    const input = $(id), label = input.closest(".dropzone"), name = $(nameId);
    input.addEventListener("change", () => { name.textContent = input.files[0]?.name || ""; });
    ["dragenter", "dragover"].forEach(type => label.addEventListener(type, event => { event.preventDefault(); label.classList.add("dragging"); }));
    ["dragleave", "drop"].forEach(type => label.addEventListener(type, event => { event.preventDefault(); label.classList.remove("dragging"); }));
    label.addEventListener("drop", event => {
      const file = event.dataTransfer.files[0];
      if (!file) return;
      const transfer = new DataTransfer(); transfer.items.add(file); input.files = transfer.files; name.textContent = file.name;
    });
  }

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>'"]/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" }[char]));
  }

  class PcmRecorder {
    constructor(onChunk = null, onLevel = null, retainAudio = true) {
      this.onChunk = onChunk; this.onLevel = onLevel; this.retainAudio = retainAudio; this.chunks = []; this.sampleCount = 0; this.context = null; this.stream = null; this.processor = null; this.startedAt = 0;
    }
    async start() {
      if (state.lan.insecure) throw new Error("当前 HTTP 共享访问仍可上传文件，但浏览器麦克风需要 HTTPS");
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("当前浏览器不支持麦克风采集，请使用最新版 Chrome 或 Edge");
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true }, video: false });
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      this.context = new AudioContext();
      await this.context.resume();
      const source = this.context.createMediaStreamSource(this.stream);
      this.processor = this.context.createScriptProcessor(4096, 1, 1);
      const mute = this.context.createGain(); mute.gain.value = 0;
      source.connect(this.processor); this.processor.connect(mute); mute.connect(this.context.destination);
      this.processor.onaudioprocess = event => {
        const input = event.inputBuffer.getChannelData(0);
        const float16k = resample(input, this.context.sampleRate, 16000);
        const pcm = floatToPcm16(float16k);
        if (pcm.length) {
          this.sampleCount += pcm.length;
          if (this.retainAudio) this.chunks.push(pcm);
          if (this.onChunk) this.onChunk(pcm);
        }
        if (this.onLevel) {
          let sum = 0; for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
          this.onLevel(Math.min(1, Math.sqrt(sum / input.length) * 7));
        }
      };
      this.startedAt = Date.now();
    }
    async stop() {
      if (this.processor) { this.processor.onaudioprocess = null; this.processor.disconnect(); }
      if (this.stream) this.stream.getTracks().forEach(track => track.stop());
      if (this.context && this.context.state !== "closed") await this.context.close();
      this.processor = null; this.stream = null; this.context = null;
    }
    wavBlob() { return pcm16Wav(this.chunks, 16000); }
    seconds() { return this.sampleCount / 16000; }
  }

  function resample(input, sourceRate, targetRate) {
    if (sourceRate === targetRate) return new Float32Array(input);
    const ratio = sourceRate / targetRate;
    const length = Math.max(1, Math.round(input.length / ratio));
    const output = new Float32Array(length);
    for (let i = 0; i < length; i++) {
      const position = i * ratio;
      const left = Math.floor(position), right = Math.min(left + 1, input.length - 1), mix = position - left;
      output[i] = input[left] * (1 - mix) + input[right] * mix;
    }
    return output;
  }

  function floatToPcm16(float32) {
    const output = new Int16Array(float32.length);
    for (let i = 0; i < float32.length; i++) {
      const value = Math.max(-1, Math.min(1, float32[i]));
      output[i] = value < 0 ? Math.round(value * 32768) : Math.round(value * 32767);
    }
    return output;
  }

  function pcm16Wav(chunks, sampleRate) {
    const samples = chunks.reduce((n, chunk) => n + chunk.length, 0);
    const buffer = new ArrayBuffer(44 + samples * 2), view = new DataView(buffer);
    const text = (offset, value) => { for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i)); };
    text(0, "RIFF"); view.setUint32(4, 36 + samples * 2, true); text(8, "WAVE"); text(12, "fmt ");
    view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true); view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true); text(36, "data"); view.setUint32(40, samples * 2, true);
    let offset = 44; chunks.forEach(chunk => { for (let i = 0; i < chunk.length; i++, offset += 2) view.setInt16(offset, chunk[i], true); });
    return new Blob([buffer], { type: "audio/wav" });
  }

  function formatClock(seconds) {
    const safe = Math.max(0, Math.floor(seconds));
    return `${String(Math.floor(safe / 60)).padStart(2, "0")}:${String(safe % 60).padStart(2, "0")}`;
  }

  function formatTimestamp(value) {
    const ms = Number(value || 0);
    return formatClock(ms / 1000);
  }

  function normalizedDocument(data) {
    let documentData = data;
    if (Array.isArray(documentData)) documentData = documentData[0] || {};
    if (documentData?.result && typeof documentData.result === "object") documentData = Array.isArray(documentData.result) ? documentData.result[0] : documentData.result;
    const segments = documentData?.display_segments || documentData?.identified_segments || documentData?.segments || documentData?.sentence_info || data?.segments || [];
    return { doc: documentData || {}, segments: Array.isArray(segments) ? segments : [] };
  }

  function segmentRecord(segment, index, named) {
    const speakerMap = segment.speaker_identity || segment.identity || {};
    const rawSpeaker = segment.speaker_label ?? segment.display_speaker ?? segment.speaker_name ?? speakerMap.speaker_label ?? segment.speaker_id ?? segment.spk;
    let speaker;
    if (named) speaker = rawSpeaker == null || rawSpeaker === "" ? `陌生人 ${index + 1}` : String(rawSpeaker);
    else if (rawSpeaker == null || rawSpeaker === "") speaker = "说话人 1";
    else if (/^\d+$/.test(String(rawSpeaker))) speaker = `说话人 ${Number(rawSpeaker) + 1}`;
    else speaker = String(rawSpeaker);
    const status = String(segment.identity_status || speakerMap.status || "").toLowerCase();
    const unknown = status === "unknown" || /陌生|unknown/i.test(speaker);
    return {
      start: Number(segment.start_ms ?? segment.start ?? segment.begin ?? 0),
      end: Number(segment.end_ms ?? segment.end ?? 0),
      speaker,
      text: String(segment.text ?? segment.transcript ?? "").trim(),
      unknown,
      score: segment.identity_score ?? speakerMap.score ?? null,
      partial: Boolean(segment.partial)
    };
  }

  function renderTranscript(targetId, records, kind) {
    const target = $(targetId); target.replaceChildren(); target.classList.remove("empty");
    if (!records.length) {
      target.classList.add("empty"); target.innerHTML = "<span>—</span><strong>音频中没有识别到有效语音</strong><small>请检查音量、格式或录音内容</small>"; return;
    }
    records.forEach(record => target.append(makeSegment(record)));
    state.transcripts[kind] = records;
  }

  function makeSegment(record) {
    const row = document.createElement("div"); row.className = `segment${record.unknown ? " unknown" : ""}${record.partial ? " partial" : ""}`;
    const time = document.createElement("time"); time.textContent = formatTimestamp(record.start);
    const avatar = document.createElement("span"); avatar.className = "speaker-avatar"; avatar.textContent = initials(record.speaker);
    const body = document.createElement("div"); body.className = "segment-body";
    const speaker = document.createElement("strong"); speaker.textContent = record.speaker;
    const text = document.createElement("p"); text.textContent = record.text || "（未识别到文字）";
    body.append(speaker, text); row.append(time, avatar, body); return row;
  }

  async function submitRecognition(form, endpoint, named, kind) {
    const fileInput = kind === "asr" ? $("#asr-file") : $("#combined-file");
    if (!fileInput.files[0]) return toast("请先选择音频文件", "error");
    const fd = new FormData(); fd.append("file", fileInput.files[0]);
    fd.append("language", kind === "asr" ? $("#asr-language").value : $("#combined-language").value);
    if (kind === "asr") { fd.append("diarize", $("#asr-diarize").checked ? "true" : "false"); fd.append("allow_partial", "false"); }
    const count = kind === "asr" ? $("#asr-speakers").value : $("#combined-speakers").value;
    if (count && (kind !== "asr" || $("#asr-diarize").checked)) fd.append("num_speakers", count);
    setLoading(form, true);
    const summary = $(`#${kind}-summary`); summary.textContent = "正在分析，请稍候…";
    try {
      const data = await api(endpoint, { method: "POST", body: fd });
      const normalized = normalizedDocument(data);
      const records = normalized.segments.filter(segment => !segment.status || segment.status === "ok").map((segment, index) => segmentRecord(segment, index, named)).filter(record => record.text);
      if (!records.length && normalized.doc.text) records.push({ start: 0, speaker: named ? "说话人" : "转写", text: normalized.doc.text, unknown: named, partial: false });
      renderTranscript(`#${kind}-result`, records, kind);
      const duration = normalized.doc.audio_metadata?.duration_seconds ?? normalized.doc.duration_seconds;
      summary.textContent = `${records.length} 条结果${duration ? ` · ${Number(duration).toFixed(1)} 秒音频` : ""}`;
      toast(kind === "combined" ? "联合分析完成" : "语音转写完成", "success");
    } catch (error) {
      summary.textContent = "分析失败"; toast(errorMessage(error), "error");
    } finally { setLoading(form, false); }
  }

  function setupEnrollment() {
    $$(".source-switch button").forEach(button => button.addEventListener("click", () => {
      $$(".source-switch button").forEach(x => x.classList.toggle("active", x === button));
      $$("[data-source-pane]").forEach(pane => pane.classList.toggle("active", pane.dataset.sourcePane === button.dataset.source));
    }));
    $("#enroll-record-button").addEventListener("click", async () => {
      const button = $("#enroll-record-button");
      if (!state.enrollmentRecording) {
        try {
          const recorder = new PcmRecorder(); await recorder.start(); state.enrollmentRecording = recorder; state.enrollmentBlob = null;
          button.textContent = "停止并使用"; $("#enroll-record-orb").classList.add("recording"); $("#enroll-record-status").textContent = "正在录制";
          recorder.uiTimer = setInterval(() => { $("#enroll-record-time").textContent = formatClock(recorder.seconds()); }, 250);
        } catch (error) { toast(errorMessage(error), "error"); }
      } else {
        const recorder = state.enrollmentRecording; clearInterval(recorder.uiTimer); await recorder.stop();
        state.enrollmentBlob = recorder.wavBlob(); state.enrollmentRecording = null;
        button.textContent = "重新录制"; $("#enroll-record-orb").classList.remove("recording"); $("#enroll-record-status").textContent = `录制完成（${recorder.seconds().toFixed(1)} 秒）`;
      }
    });
    $("#enroll-form").addEventListener("submit", async event => {
      event.preventDefault(); const form = event.currentTarget; const speaker = $("#enroll-name").value.trim();
      const recordMode = $(".source-switch button.active").dataset.source === "record";
      const audio = recordMode ? state.enrollmentBlob : $("#enroll-file").files[0];
      if (!speaker) return toast("请填写登记姓名", "error");
      if (!audio) return toast(recordMode ? "请先完成一段现场录音" : "请选择登记音频", "error");
      const fd = new FormData(); fd.append("speaker_id", speaker); fd.append("file", audio, audio.name || "microphone-enrollment.wav");
      setLoading(form, true);
      try {
        const result = await api("/avs/audio/v1/speaker/enroll", { method: "POST", body: fd });
        const count = sampleCount(result?.enrollment || {});
        const box = $("#enroll-result"); box.className = "result-box"; box.textContent = `登记成功：${speaker}（当前共 ${count} 个样本）`;
        toast(`${speaker} 已写入本地声纹库`, "success"); await loadEnrollments();
      } catch (error) {
        const box = $("#enroll-result"); box.className = "result-box error"; box.textContent = errorMessage(error);
      } finally { setLoading(form, false); }
    });
  }

  function setupVoiceprint() {
    $$("[data-vp-mode]").forEach(button => button.addEventListener("click", () => {
      state.voiceprintMode = button.dataset.vpMode; $$("[data-vp-mode]").forEach(x => x.classList.toggle("active", x === button));
      $(".verify-only").classList.toggle("hidden", state.voiceprintMode !== "verify");
    }));
    $("#voiceprint-form").addEventListener("submit", async event => {
      event.preventDefault(); const form = event.currentTarget, file = $("#voiceprint-file").files[0];
      if (!file) return toast("请选择待分析音频", "error");
      const fd = new FormData(); fd.append("file", file);
      let endpoint = "/avs/audio/v1/speaker/identify";
      if (state.voiceprintMode === "verify") {
        const id = $("#verify-speaker").value; if (!id) return toast("请选择要核验的人员", "error"); fd.append("speaker_id", id); endpoint = "/avs/audio/v1/speaker/verify";
      } else fd.append("top_k", "5");
      setLoading(form, true);
      try { renderVoiceprintResult(await api(endpoint, { method: "POST", body: fd }), state.voiceprintMode); }
      catch (error) { toast(errorMessage(error), "error"); }
      finally { setLoading(form, false); }
    });
  }

  function renderVoiceprintResult(data, mode) {
    const target = $("#voiceprint-result"); target.className = "result-stage";
    const accepted = mode === "verify" ? Boolean(data?.verified) : Boolean(data?.accepted);
    const best = data?.matches?.[0] || {};
    const speaker = mode === "verify" ? (data?.speaker_id || $("#verify-speaker").value) : (data?.identified_speaker_id || best.speaker_id || "未匹配到已登记人员");
    const score = Number(data?.score ?? best.score ?? best.similarity ?? 0);
    target.innerHTML = `<div class="identity-result"><div class="identity-avatar">${escapeHtml(initials(speaker))}</div><h3>${escapeHtml(speaker)}</h3><p>${accepted ? (mode === "verify" ? "声纹核验通过" : "已匹配本地声纹库") : (mode === "verify" ? "声纹核验未通过" : "当前阈值下未找到可信匹配")}</p><div class="score-meter"><i style="width:${Math.max(0, Math.min(100, score * 100))}%"></i></div><div class="score-label">余弦相似度 ${Number.isFinite(score) ? score.toFixed(4) : "—"} · 非概率值</div></div>`;
  }

  function wsUrl(path) { return `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`; }

  function setLiveUi(running, label = null) {
    state.live.running = running;
    $("#live-toggle").classList.toggle("active", running);
    $("#live-state").classList.toggle("active", running);
    $("#live-state").innerHTML = `<i></i>${running ? "会话进行中" : "会话已停止"}`;
    $("#live-prompt").textContent = label || (running ? "正在听，请自然说话" : "点击开始实时识别");
    $("#live-subprompt").textContent = running ? "停顿约一秒后返回当前语句" : "浏览器将请求麦克风权限";
  }

  function setVisualizer(level = 0) {
    const bars = $$("#visualizer i"), center = (bars.length - 1) / 2;
    bars.forEach((bar, index) => {
      const shape = .35 + .65 * (1 - Math.abs(index - center) / (center + 1));
      const jitter = .72 + Math.random() * .4;
      bar.style.height = `${Math.max(5, Math.round(5 + level * 70 * shape * jitter))}px`;
    });
  }

  async function startLive() {
    if (state.live.running || state.live.connecting || state.live.stopping) return;
    if (state.lan.insecure) {
      showLanAccess({ message: "当前 HTTP 共享访问可以上传文件，但实时麦克风必须通过 HTTPS 使用。" });
      return toast("实时麦克风需要 HTTPS；你仍可使用文件上传入口", "error");
    }
    let socket;
    try { socket = new WebSocket(wsUrl("/avs/audio/v1/realtime")); }
    catch (_) { return toast("无法创建实时连接", "error"); }
    state.live.socket = socket; state.live.connecting = true; state.live.stopping = false;
    $("#live-prompt").textContent = "正在连接本地服务…";
    socket.addEventListener("message", handleLiveMessage);
    socket.addEventListener("error", () => { if (!state.live.stopping) toast("实时连接发生错误，请确认服务已启动", "error"); });
    socket.addEventListener("close", event => {
      if (event.code === 1008) handleUnauthorized();
      const unexpected = state.live.running && !state.live.stopping;
      finishLive(false);
      if (unexpected) toast("实时连接已中断", "error");
    });
    socket.addEventListener("open", () => {
      const start = { type: "start", sample_rate: 16000, encoding: "pcm_s16le", channels: 1, language: "zh-CN" };
      const code = accessCode();
      if (code) start.access_code = code;
      socket.send(JSON.stringify(start));
    });
  }

  async function beginLiveCapture(socket) {
    if (!socket || state.live.recorder || state.live.running || state.live.stopping || socket !== state.live.socket || socket.readyState !== WebSocket.OPEN) return;
    try {
      const recorder = new PcmRecorder(
        pcm => { if (socket.readyState === WebSocket.OPEN && !state.live.stopping) socket.send(pcm.buffer.slice(pcm.byteOffset, pcm.byteOffset + pcm.byteLength)); },
        setVisualizer,
        false
      );
      await recorder.start();
      if (socket !== state.live.socket || socket.readyState !== WebSocket.OPEN || state.live.stopping) { await recorder.stop(); return; }
      state.live.recorder = recorder; state.live.connecting = false; state.live.startedAt = Date.now(); setLiveUi(true);
      state.live.timer = setInterval(() => { $("#live-time").textContent = formatClock((Date.now() - state.live.startedAt) / 1000); }, 250);
    } catch (error) {
      toast(errorMessage(error), "error"); state.live.connecting = false; socket.close();
    }
  }

  async function stopLive() {
    if (!state.live.running || state.live.stopping) return;
    state.live.stopping = true; $("#live-prompt").textContent = "正在完成最后一句…";
    if (state.live.recorder) { await state.live.recorder.stop(); state.live.recorder = null; }
    if (state.live.socket?.readyState === WebSocket.OPEN) state.live.socket.send(JSON.stringify({ type: "stop" }));
    else finishLive(false);
    setTimeout(() => { if (state.live.stopping) { state.live.socket?.close(); finishLive(false); } }, 12000);
  }

  function finishLive(showToast = true) {
    if (state.live.timer) clearInterval(state.live.timer); state.live.timer = null;
    const recorder = state.live.recorder; state.live.recorder = null; if (recorder) recorder.stop().catch(() => {});
    state.live.socket = null; state.live.connecting = false; state.live.stopping = false; setLiveUi(false); setVisualizer(0);
    if (showToast) toast("实时会话已结束", "success");
  }

  function handleLiveMessage(event) {
    let message; try { message = JSON.parse(event.data); } catch (_) { return; }
    const type = String(message.type || message.event || "").toLowerCase();
    if (type === "error") {
      if (Number(message.code || message.status || message.data?.code) === 401) handleUnauthorized();
      return toast(message.message || message.detail || "实时识别失败", "error");
    }
    if (["speech_start", "speech_started"].includes(type)) { $("#live-prompt").textContent = "检测到语音，正在聆听…"; return; }
    if (["processing", "utterance_end"].includes(type)) { $("#live-prompt").textContent = "正在识别刚才的话…"; return; }
    if (["ready", "started", "session_started"].includes(type)) { beginLiveCapture(event.currentTarget); return; }
    if (["summary", "session_summary", "stopped", "complete", "completed"].includes(type)) {
      if (state.live.socket?.readyState === WebSocket.OPEN) state.live.socket.close(); finishLive(true); return;
    }
    if (["partial", "segment", "final", "result", "transcript"].includes(type) || message.text || message.segment) {
      const source = message.segment || message.data?.segment || message.data || message;
      const record = segmentRecord({ ...source, partial: type === "partial" || source.partial }, state.transcripts.live.length, true);
      if (!record.text) return;
      appendLiveRecord(record);
      $("#live-prompt").textContent = "正在听，请继续说话";
    }
  }

  function appendLiveRecord(record) {
    const target = $("#live-result");
    if (target.classList.contains("empty")) target.replaceChildren();
    target.classList.remove("empty");
    if (state.live.partialNode) { state.live.partialNode.remove(); state.live.partialNode = null; }
    const node = makeSegment(record); target.append(node);
    if (record.partial) state.live.partialNode = node;
    else state.transcripts.live.push(record);
    $("#live-summary").textContent = `${state.transcripts.live.length} 条结果`;
    target.scrollTo({ top: target.scrollHeight, behavior: "smooth" });
  }

  function clearLive() {
    state.transcripts.live = []; state.live.partialNode = null;
    const target = $("#live-result"); target.className = "transcript live-transcript empty";
    target.innerHTML = "<span>●</span><strong>等待实时会话</strong><small>说完一句后稍作停顿，结果会自动出现</small>";
    $("#live-summary").textContent = "0 条结果";
  }

  async function copyTranscript(kind) {
    const lines = state.transcripts[kind].map(item => `[${formatTimestamp(item.start)}] ${item.speaker}：${item.text}`).join("\n");
    if (!lines) return toast("当前没有可复制的内容");
    try { await navigator.clipboard.writeText(lines); toast("已复制到剪贴板", "success"); }
    catch (_) { toast("浏览器不允许访问剪贴板", "error"); }
  }

  function bindUi() {
    $$("[data-view]").forEach(button => button.addEventListener("click", () => navigate(button.dataset.view)));
    $$("[data-go]").forEach(button => button.addEventListener("click", () => navigate(button.dataset.go)));
    $("#menu-button").addEventListener("click", () => $(".sidebar").classList.toggle("open"));
    $(".main").addEventListener("click", event => { if (innerWidth <= 760 && !event.target.closest("#menu-button")) $(".sidebar").classList.remove("open"); });
    $$('[data-refresh-enrollments]').forEach(button => button.addEventListener("click", loadEnrollments));
    bindFileInput("#enroll-file", "#enroll-file-name"); bindFileInput("#voiceprint-file", "#voiceprint-file-name"); bindFileInput("#asr-file", "#asr-file-name"); bindFileInput("#combined-file", "#combined-file-name");
    setupEnrollment(); setupVoiceprint();
    $("#asr-form").addEventListener("submit", event => { event.preventDefault(); submitRecognition(event.currentTarget, "/avs/audio/v1/recognition/advanced", false, "asr"); });
    $("#combined-form").addEventListener("submit", event => { event.preventDefault(); submitRecognition(event.currentTarget, "/avs/audio/v1/recognition/identified", true, "combined"); });
    $("#live-toggle").addEventListener("click", () => state.live.running ? stopLive() : (!state.live.connecting && startLive()));
    $("#clear-live").addEventListener("click", clearLive);
    $$('[data-copy]').forEach(button => button.addEventListener("click", () => copyTranscript(button.dataset.copy)));
    document.addEventListener("keydown", event => { if (event.key === "Enter" && state.view === "live" && state.live.running && !event.target.matches("input,select,textarea,button")) { event.preventDefault(); stopLive(); } });
    window.addEventListener("beforeunload", () => { if (state.live.socket?.readyState === WebSocket.OPEN) state.live.socket.close(); });
  }

  setupLanAccess(); bindUi();
  const hashView = location.hash.slice(1); navigate(pageTitles[hashView] ? hashView : "home");
  checkHealth(); loadEnrollments(); setInterval(checkHealth, 20000);
})();
