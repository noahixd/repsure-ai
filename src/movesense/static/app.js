const ui = {
  camera: document.querySelector("#camera"), canvas: document.querySelector("#captureCanvas"),
  empty: document.querySelector("#emptyCamera"), start: document.querySelector("#startButton"),
  reset: document.querySelector("#resetButton"), save: document.querySelector("#saveButton"),
  exercise: document.querySelector("#exercise"), reps: document.querySelector("#repCount"),
  phase: document.querySelector("#phase"), feedback: document.querySelector("#feedback"),
  confidence: document.querySelector("#confidence"), knee: document.querySelector("#kneeAngle"),
  latency: document.querySelector("#latency"), status: document.querySelector("#connectionStatus"),
  dot: document.querySelector("#statusDot"), badge: document.querySelector("#poseBadge"),
  frame: document.querySelector("#trackingFrame"), hint: document.querySelector("#cameraHint"),
  toast: document.querySelector("#appToast"), toastMessage: document.querySelector("#toastMessage")
};

let stream = null;
let sessionId = null;
let timer = null;
let requestInFlight = false;
let lastRepCount = 0;
let runGeneration = 0;
let analysisController = null;
let consecutiveErrors = 0;

function setStatus(label, state = "") {
  ui.status.textContent = label;
  ui.dot.className = `status-dot ${state}`;
}

function showToast(message) {
  ui.toastMessage.textContent = message;
  if (window.bootstrap) bootstrap.Toast.getOrCreateInstance(ui.toast).show();
}

function resetDisplay() {
  lastRepCount = 0;
  ui.reps.textContent = "0";
  ui.phase.textContent = "READY";
  ui.feedback.textContent = "ยืนตรงและให้ระบบเห็นร่างกายเต็มเฟรม";
  ui.confidence.textContent = ui.knee.textContent = ui.latency.textContent = "—";
}

async function api(url, options = {}, timeoutMs = 5000) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  const externalSignal = options.signal;
  const abortFromExternal = () => controller.abort();
  externalSignal?.addEventListener("abort", abortFromExternal, { once: true });
  try {
    const response = await fetch(url, { ...options, signal: controller.signal });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail || "เกิดข้อผิดพลาดในการเชื่อมต่อ");
    }
    return response.json();
  } catch (error) {
    if (error.name === "AbortError") throw new Error("ระบบตอบสนองช้า กรุณาลองใหม่");
    throw error;
  } finally {
    window.clearTimeout(timeout);
    externalSignal?.removeEventListener("abort", abortFromExternal);
  }
}

async function startCamera() {
  if (ui.start.disabled || stream) return;
  ui.start.disabled = true;
  try {
    setStatus("กำลังเปิดกล้อง…");
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
    ui.camera.srcObject = stream;
    await ui.camera.play();
    sessionId = (await api("/api/session", { method: "POST" })).session_id;
    ui.camera.style.display = "block";
    ui.empty.style.display = "none";
    ui.start.textContent = "หยุดกล้อง";
    ui.reset.disabled = ui.save.disabled = false;
    ui.hint.textContent = "กำลังวิเคราะห์ประมาณ 6–7 ครั้ง/วินาที";
    setStatus("กำลังติดตาม", "active");
    consecutiveErrors = 0;
    runGeneration += 1;
    timer = window.setInterval(analyzeFrame, 150);
  } catch (error) {
    stopCamera(false);
    setStatus("เปิดกล้องไม่สำเร็จ", "error");
    showToast(error.message);
  } finally {
    ui.start.disabled = false;
  }
}

function stopCamera(notifyServer = true) {
  const closingSession = sessionId;
  runGeneration += 1;
  analysisController?.abort();
  analysisController = null;
  if (timer) window.clearInterval(timer);
  timer = null;
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  sessionId = null;
  ui.camera.srcObject = null;
  ui.camera.style.display = "none";
  ui.empty.style.display = "flex";
  ui.frame.style.display = "none";
  ui.start.textContent = "เปิดกล้องและเริ่ม";
  ui.reset.disabled = ui.save.disabled = true;
  ui.badge.textContent = "NO POSE";
  ui.badge.classList.remove("active");
  ui.hint.textContent = "กล้องยังไม่เปิด";
  setStatus("พร้อมเริ่ม");
  requestInFlight = false;
  if (notifyServer && closingSession) {
    const payload = new Blob([JSON.stringify({ session_id: closingSession })], { type: "application/json" });
    if (!navigator.sendBeacon("/api/session/stop", payload)) {
      fetch("/api/session/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: payload, keepalive: true }).catch(() => {});
    }
  }
}

async function analyzeFrame() {
  if (!stream || !sessionId || requestInFlight || document.hidden || ui.camera.readyState < 2) return;
  requestInFlight = true;
  const generation = runGeneration;
  const activeSession = sessionId;
  const controller = new AbortController();
  analysisController = controller;
  const width = 640;
  const height = Math.round(width * ui.camera.videoHeight / ui.camera.videoWidth) || 480;
  ui.canvas.width = width; ui.canvas.height = height;
  ui.canvas.getContext("2d").drawImage(ui.camera, 0, 0, width, height);
  try {
    const blob = await new Promise(resolve => ui.canvas.toBlob(resolve, "image/jpeg", .72));
    if (!blob) throw new Error("ไม่สามารถอ่านภาพจากกล้องได้");
    const form = new FormData();
    form.append("session_id", activeSession);
    form.append("exercise", ui.exercise.value);
    form.append("frame", blob, "camera.jpg");
    const result = await api("/api/analyze", { method: "POST", body: form, signal: controller.signal }, 7000);
    if (generation !== runGeneration || activeSession !== sessionId) return;
    consecutiveErrors = 0;
    renderResult(result);
  } catch (error) {
    if (generation !== runGeneration) return;
    consecutiveErrors += 1;
    setStatus("การวิเคราะห์หยุดชั่วคราว", "error");
    ui.feedback.textContent = error.message;
    if (consecutiveErrors >= 3) showToast("การวิเคราะห์ขัดข้องต่อเนื่อง ลองหยุดแล้วเปิดกล้องใหม่");
  } finally {
    if (generation === runGeneration) requestInFlight = false;
    if (analysisController === controller) analysisController = null;
  }
}

function renderResult(result) {
  if (!result.pose_detected) {
    ui.badge.textContent = "NO POSE";
    ui.badge.classList.remove("active");
    ui.frame.style.display = "none";
    ui.feedback.textContent = "ถอยออกจากกล้องจนเห็นศีรษะและข้อเท้า";
    return;
  }
  setStatus("กำลังติดตาม", "active");
  ui.badge.textContent = "POSE LOCKED";
  ui.badge.classList.add("active");
  ui.frame.style.display = "block";
  const count = result.reps?.[ui.exercise.value] ?? 0;
  if (count !== lastRepCount) {
    ui.reps.classList.remove("bump"); void ui.reps.offsetWidth; ui.reps.classList.add("bump");
    lastRepCount = count;
  }
  ui.reps.textContent = count;
  ui.phase.textContent = String(result.phase || "ready").toUpperCase();
  ui.feedback.textContent = result.feedback?.[0] || "ฟอร์มดี ทำต่อได้เลย";
  ui.confidence.textContent = `${Math.round((result.confidence || 0) * 100)}%`;
  const knee = result.measurements?.knee_angle;
  ui.knee.textContent = knee ? `${Math.round(knee)}°` : "—";
  ui.latency.textContent = `${Math.round(result.latency_ms || 0)}ms`;
}

ui.start.addEventListener("click", () => stream ? stopCamera() : startCamera());
ui.reset.addEventListener("click", async () => {
  if (!sessionId) return;
  try {
    await api("/api/session/reset", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({session_id:sessionId}) });
    resetDisplay(); showToast("เริ่มนับใหม่แล้ว");
  } catch (error) { showToast(error.message); }
});
ui.save.addEventListener("click", async () => {
  if (!sessionId) return;
  try {
    const result = await api("/api/session/save", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({session_id:sessionId}) });
    showToast(`บันทึก Session #${result.session_id} แล้ว · ${lastRepCount} ครั้ง`);
  } catch (error) { showToast(error.message); }
});
ui.exercise.addEventListener("change", async () => {
  try {
    if (sessionId) await api("/api/session/reset", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({session_id:sessionId}) });
  } catch (error) { showToast(error.message); }
  resetDisplay();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && stream) analyzeFrame();
});
window.addEventListener("beforeunload", () => stopCamera(true));
