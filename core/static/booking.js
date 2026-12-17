import { BookingAudio } from "./audio.js?v=5";
import { BookingMap } from "./map.js?v=5";

const $ = id => document.getElementById(id);
const ROLES = { pickup: "Điểm đón", dropoff: "Điểm đến" };
const STORAGE_KEY = "haui-booking-draft";
const pendingBrowserDiagnostics = new Set();
const map = new BookingMap(reportBrowserDiagnostic);
let draftId = localStorage.getItem(STORAGE_KEY) || newDraftId();
let socket;
let state;
let reconnectTimer;
let reconnectDelay = 300;
let closing = false;
let micStarting = false;
let micEnabled = false;
let voiceReady = false;
let connectedBefore = false;
let caption = null;
let receivedPCM = null;
let micFrames = 0;
let micDrops = 0;
$("mark-issue").onclick = () => {
  if (online()) send({ type: "mark_issue" });
};

const audio = new BookingAudio(
  pcm => {
    if (!voiceReady || !online()) return;
    micFrames++;
    if (socket.bufferedAmount < 32000) socket.send(pcm);
    else micDrops++;
    // Send a clock marker behind the preceding frame, without changing its wire format.
    if (micFrames % 50 === 0) {
      send({ type: "mic_stats", frames: micFrames, dropped: micDrops, sent_at: Date.now() / 1000 });
    }
  },
  playbackId => {
    send({ type: "playback_done", playback_id: playbackId });
    if (voiceReady) $("mic-status").textContent = "Đang nghe";
  },
  (playbackId, startedAt, timingSource) => {
    send({ type: "browser_playback_started", playback_id: playbackId, started_at: startedAt, received_at: receivedPCM, timing_source: timingSource });
    if (caption?.id === playbackId) {
      $("question").textContent = caption.text;
      if ($("message").textContent && caption.text.includes($("message").textContent)) notice("");
      $("interrupted").hidden = true;
      $("mic-status").textContent = "Trợ lý đang nói";
    }
  },
  () => { $("interrupted").hidden = false; reportBrowserDiagnostic("playback_interrupted"); },
);

function newDraftId() {
  const id = crypto.randomUUID();
  localStorage.setItem(STORAGE_KEY, id);
  return id;
}

function online() {
  return socket?.readyState === WebSocket.OPEN;
}

function send(message) {
  if (online()) socket.send(JSON.stringify(message));
}

function reportBrowserDiagnostic(code) {
  if (closing) return;
  if (online()) send({ type: "browser_diagnostic", code });
  else pendingBrowserDiagnostics.add(code);
}

function notice(message) {
  $("message").textContent = message || "";
  $("message").hidden = !message;
}

function connection(label) {
  $("connection").textContent = label;
  $("connection").dataset.online = online();
}

function renderOptions(draft) {
  const container = $("candidates");
  container.replaceChildren();
  for (const [role, title] of Object.entries(ROLES)) {
    if (draft.status !== "collecting") break;
    const slot = draft[role];
    if (!slot.candidates.length && slot.status !== "lookup_error") continue;
    const group = document.createElement("div");
    group.className = "candidate-group";
    const heading = document.createElement("h2");
    heading.textContent = slot.choice_purpose === "landmark" && slot.candidates.length
      ? `Mốc tham chiếu cho ${title.toLowerCase()}` : title;
    group.append(heading);
    const options = document.createElement("ol");
    for (const candidate of slot.candidates) {
      const item = document.createElement("li");
      item.textContent = (candidate.approximate ? "Mốc gần đúng · " : "") + candidate.display_label;
      options.append(item);
    }
    if (options.childElementCount) group.append(options);
    if (slot.status === "lookup_error") {
      const retry = document.createElement("p");
      retry.textContent = 'Nói “thử lại” để tra địa điểm.';
      group.append(retry);
    }
    container.append(group);
  }
  container.hidden = !container.childElementCount;
}

function render(draft) {
  state = draft;
  if (!voiceReady || !caption) $("question").textContent = draft.question;
  notice(draft.message);
  for (const role of Object.keys(ROLES)) {
    const slot = draft[role];
    $(`${role}-value`).textContent = slot.location_label || slot.resolved?.full_label || slot.area_hint?.full_label || slot.raw_text || "Chưa chọn";
    const quality = $(`${role}-quality`);
    quality.textContent = slot.quality === "approximate" ? "Tọa độ gần đúng"
      : slot.quality === "text_only" ? "Chỉ có mô tả, chưa có tọa độ" : "";
    quality.hidden = !quality.textContent;
  }
  $("vehicle-value").textContent = draft.vehicle_seats ? `Xe ${draft.vehicle_seats} chỗ` : "Chưa chọn";
  $("pickup-time").textContent = draft.pickup_time_label || "đi ngay";
  const active = draft.status === "collecting"
    ? (draft.pending_question?.kind === "pickup_time" ? "pickup-time" : draft.focus + "-value") : null;
  for (const row of document.querySelectorAll(".route-row")) {
    row.classList.toggle("active", Boolean(active && row.querySelector("strong")?.id === active));
  }
  if (voiceReady && draft.waiting && !audio.playback) $("mic-status").textContent = "Đang tra địa điểm";
  $("vehicles").hidden = !draft.show_vehicles;
  $("receipt").hidden = !draft.receipt;
  $("receipt-code").textContent = draft.receipt
    ? `${draft.receipt.booking_code}${draft.receipt.status === "cancelled" ? " · Đã hủy" : ""}` : "";
  renderRoute(draft);
  renderOptions(draft);
  map.update(draft);
}

function renderRoute(draft) {
  const route = draft.route;
  $("fare").textContent = draft.estimated_fare_vnd == null ? "" :
    `Giá minh họa · ${draft.estimated_fare_vnd.toLocaleString("vi-VN")} đồng · Chưa gồm phụ phí`;
  $("fare").hidden = !$("fare").textContent;
  $("route-summary").hidden = !route;
  if (!route) return;
  let info;
  let note = "";
  if (route.status === "ready") {
    const kilometers = Math.ceil(route.distance_m / 1000);
    const minutes = Math.max(1, Math.ceil(route.duration_ms / 300000)) * 5;
    info = `Khoảng ${kilometers} km · ${minutes} phút`;
    const approximate = Object.keys(ROLES).some(role =>
      draft.receipt?.[`${role}_quality`] === "approximate" || draft[role]?.quality === "approximate");
    note = `${approximate ? "Tuyến được tính từ tọa độ gần đúng. " : ""}Nói “đọc tuyến đường” để nghe.`;
  } else if (route.status === "pending") {
    info = "Đang tra tuyến đường…";
  } else if (route.status === "error") {
    info = "Chưa tra được tuyến đường.";
    note = "Nói “thử lại tuyến” để tra lại.";
  } else {
    info = "Chưa có tuyến đường cho cuốc này.";
  }
  $("route-info").textContent = info;
  $("route-note").textContent = note;
  $("route-note").hidden = !note;
}

function handleEvent(message) {
  switch (message.type) {
    case "issue_marked":
      $("mark-status").textContent = message.ok ? "Đã đánh dấu" : "Không ghi được nhật ký";
      setTimeout(() => { $("mark-status").textContent = ""; }, 2500);
      break;
    case "state": render(message.state); break;
    case "error":
      if (message.state) render(message.state);
      notice(message.message);
      break;
    case "action_result":
      if (!state || message.state.revision > state.revision ||
          message.state.revision === state.revision && message.state.receipt && !state.receipt) {
        render(message.state);
      }
      break;
    case "new_draft":
      if (message.draft_id && message.draft_id !== draftId &&
          (state?.status === "booked" || state?.status === "cancelled")) switchDraft(message.draft_id);
      break;
    case "mic_off": void stopMic(); break;
    case "map_command": {
      const amount = message.command === "zoom_in" ? 1 : message.command === "zoom_out" ? -1 : 0;
      if (!amount) break;
      let status = "unavailable";
      try { status = map.zoomBy(amount); } catch { map.reportIssue("map_init_failed"); }
      send({ type: "map_command_result", action_id: message.action_id, status });
      break;
    }
    case "voice_ready":
      $("record-status").hidden = !message.recording;
      micFrames = micDrops = 0;
      voiceReady = micEnabled;
      $("mic-toggle").textContent = micEnabled ? "Tắt mic" : "Mở mic";
      $("mic-toggle").setAttribute("aria-pressed", String(micEnabled));
      $("mic-status").textContent = voiceReady ? "Mic đang nghe. Nói “tắt mic” để dừng." : MIC_HINT;
      break;
    case "voice_warning":
      $("mic-status").textContent = message.message;
      break;
    case "listening":
      if (voiceReady) $("mic-status").textContent = message.speaking ? "Đang nghe bạn nói…" : "Đang xử lý";
      break;
    case "user_caption":
      $("guest").hidden = false;
      $("guest-text").textContent = message.text;
      $("mic-status").textContent = "Đang xử lý";
      break;
    case "playback_start":
      if (voiceReady) {
        audio.begin(message.playback_id, message.sample_rate);
        caption = { id: message.playback_id, text: message.caption };
      }
      break;
    case "playback_end": audio.end(message.playback_id); break;
    case "playback_stop": audio.clear(message.playback_id); break;
  }
}

function scheduleReconnect() {
  if (closing || reconnectTimer) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    connect();
  }, reconnectDelay);
  reconnectDelay = Math.min(reconnectDelay * 2, 3500);
}

async function connect() {
  const id = draftId;
  try {
    const health = await fetch("/health", { signal: AbortSignal.timeout(2000) }).then(result => result.json());
    if (closing || id !== draftId) return;
    if (!health.text_ready) {
      connection(health.status === "error" ? "Lỗi khởi động" : "Đang nạp model");
      scheduleReconnect();
      return;
    }
    const response = await fetch(`/api/drafts/${id}`, { method: "PUT", signal: AbortSignal.timeout(3000) });
    if (closing || id !== draftId) return;
    if (!response.ok) throw new Error("Không mở được bản nháp");
    const initial = await response.json();
    if (closing || id !== draftId) return;
    render(initial);
    const ws = socket = new WebSocket(`ws://${location.host}/ws?draft_id=${id}`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      if (ws !== socket) return;
      $("mark-issue").disabled = false;
      reconnectDelay = 300;
      connection("Đã kết nối");
      if (connectedBefore) reportBrowserDiagnostic("websocket_reconnected");
      connectedBefore = true;
      for (const code of pendingBrowserDiagnostics) reportBrowserDiagnostic(code);
      pendingBrowserDiagnostics.clear();
      if (micEnabled) send({ type: "voice_start" });
    };
    ws.onmessage = event => {
      if (ws !== socket) return;
      if (typeof event.data === "string") handleEvent(JSON.parse(event.data));
      else if (voiceReady) {
        if (audio.playback && !audio.playback.reportedStart) receivedPCM = Date.now() / 1000;
        audio.enqueue(event.data);
      }
    };
    ws.onclose = () => {
      if (ws !== socket) return;
      audio.clear();
      voiceReady = false;
      $("record-status").hidden = true;
      $("mark-issue").disabled = true;
      if (micEnabled) $("mic-status").textContent = "Đang kết nối lại giọng nói…";
      connection("Đang kết nối lại");
      scheduleReconnect();
    };
  } catch {
    if (closing || id !== draftId) return;
    connection("Đang kết nối lại");
    scheduleReconnect();
  }
}

const MIC_HINT = "Chạm vào trang hoặc nhấn Enter một lần để mở mic.";

async function startMic(automatic = false) {
  if (closing || micEnabled || micStarting) return;
  micStarting = true;
  $("mic-status").textContent = "Đang mở mic…";
  try {
    await audio.start({ automatic });
    if (closing) return;
    micEnabled = true;
    $("mic-toggle").textContent = "Tắt mic";
    $("mic-toggle").setAttribute("aria-pressed", "true");
    $("mic-status").textContent = "Đang kết nối giọng nói…";
    send({ type: "voice_start" });
  } catch (error) {
    if (closing) return;
    $("mic-status").textContent = automatic ? MIC_HINT : error.name === "NotAllowedError"
      ? "Hãy cho phép dùng mic trong Edge, rồi chạm vào trang để thử lại."
      : "Không mở được mic. Kiểm tra thiết bị rồi chạm vào trang để thử lại.";
    if (!automatic || error.name !== "InvalidStateError") {
      const code = error.name === "NotAllowedError" ? "mic_permission_denied"
        : ["NotFoundError", "NotReadableError", "NotSupportedError"].includes(error.name) ? "mic_unavailable"
        : "mic_start_failed";
      reportBrowserDiagnostic(code);
    }
  } finally {
    micStarting = false;
  }
}

async function stopMic() {
  $("record-status").hidden = true;
  micEnabled = voiceReady = false;
  caption = null;
  $("mic-toggle").textContent = "Mở mic";
  $("mic-toggle").setAttribute("aria-pressed", "false");
  send({ type: "voice_stop" });
  $("mic-status").textContent = MIC_HINT;
  await audio.stop();
}

function switchDraft(nextId) {
  audio.clear();
  caption = null;
  $("guest").hidden = $("interrupted").hidden = true;
  const previous = socket;
  socket = undefined;
  previous?.close();
  connectedBefore = false;
  voiceReady = false;
  state = null;
  clearTimeout(reconnectTimer);
  reconnectTimer = null;
  draftId = nextId;
  localStorage.setItem(STORAGE_KEY, draftId);
  connection("Đang mở bản nháp");
  connect();
}

function activateMic(event) {
  if (event.target.closest?.("a,button") || (event.type === "keydown" && (event.key !== "Enter" || event.repeat))) return;
  if (micStarting) {
    void audio.context?.resume().catch(() => {});
  } else {
    void startMic();
  }
}

async function resumeGrantedMic() {
  try {
    const permission = await navigator.permissions.query({ name: "microphone" });
    if (permission.state === "granted") await startMic(true);
  } catch {
    // First-time permission and unsupported browsers use a page gesture.
  }
}

addEventListener("click", activateMic);
addEventListener("keydown", activateMic);
$("mic-toggle").addEventListener("click", () => micEnabled ? stopMic() : startMic());
$("fullscreen").addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch { notice("Chưa mở được toàn màn hình. Bạn có thể nhấn F11 trong Edge."); }
});
document.addEventListener("fullscreenchange", () => {
  $("fullscreen").textContent = document.fullscreenElement ? "Thu màn hình" : "Toàn màn hình";
  $("fullscreen").setAttribute("aria-pressed", String(Boolean(document.fullscreenElement)));
});

addEventListener("pagehide", () => {
  closing = true;
  clearTimeout(reconnectTimer);
  reconnectTimer = null;
  const previous = socket;
  socket = undefined;
  previous?.close();
  $("record-status").hidden = true;
  micEnabled = voiceReady = false;
  void audio.stop();
});
addEventListener("pageshow", event => {
  if (!event.persisted) return;
  closing = false;
  $("mic-status").textContent = MIC_HINT;
  connect();
  void resumeGrantedMic();
});

fetch("/api/config", { signal: AbortSignal.timeout(5000) }).then(result => {
  if (!result.ok) throw new Error("Chưa đọc được cấu hình bản đồ.");
  return result.json();
}).then(config => map.init(config.tilemap_key)).catch(() => map.unavailable("map_config_failed"));
connect();
void resumeGrantedMic();
