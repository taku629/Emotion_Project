import time
import cv2
import numpy as np
import gradio as gr
from collections import deque

# ---------- OpenCV 顔検出（Haar Cascade） ----------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def detect_face(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
    if len(faces) == 0:
        return False, (0,0,0,0)
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return True, (x, y, x+w, y+h)

def calc_motion(prev, curr):
    if prev is None: return 0.0
    return float(np.mean(cv2.absdiff(curr, prev)))

def status_from(dev, y=0.8, r=1.2):
    if dev >= r: return "🔴 休憩を検討"
    if dev >= y: return "🟡 少し負荷"
    return "🟢 安定"

# ---------- アプリ状態 ----------
class State:
    def __init__(self):
        self.phase = "idle"   # idle | baseline | run
        self.start = 0.0
        self.baseline_sec = 30
        self.samples = []
        self.mean = None
        self.std = None
        self.prev_face = None
        self.hist = deque(maxlen=10)

    def start_baseline(self, sec):
        self.phase = "baseline"
        self.start = time.time()
        self.baseline_sec = sec
        self.samples = []
        self.mean = None
        self.std = None
        self.prev_face = None
        self.hist.clear()

state = State()

def on_start(baseline_sec):
    state.start_baseline(int(baseline_sec))
    return "開始：まずはベースライン学習"

def on_stop():
    state.phase = "idle"
    return "停止しました"

def process(frame, baseline_sec, yellow, red):
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    found, (x1,y1,x2,y2) = detect_face(frame_bgr)
    motion = None
    dev_s = 0.0
    msg = ""

    if found:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray[y1:y2, x1:x2], (200,200))
        motion = calc_motion(state.prev_face, face)
        state.prev_face = face
        cv2.rectangle(frame_bgr,(x1,y1),(x2,y2),(0,255,0),2)
    else:
        state.prev_face = None

    t = time.time() - state.start

    if state.phase == "baseline":
        if found and motion is not None:
            state.samples.append(motion)
        remain = max(0.0, state.baseline_sec - t)
        cv2.putText(frame_bgr, f"BASELINE {remain:4.1f}s  samples={len(state.samples)}",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,(255,255,255),2)
        if t >= state.baseline_sec and len(state.samples) >= 30:
            state.mean = float(np.mean(state.samples))
            state.std = float(np.std(state.samples)) or 1.0
            state.phase = "run"
            state.hist.clear()
        msg = "ベースライン学習中"
    elif state.phase == "run" and found and motion is not None:
        z = abs((motion - state.mean) / state.std)
        state.hist.append(z)
        dev_s = float(np.mean(state.hist))
        msg = status_from(dev_s, yellow, red)
        cv2.putText(frame_bgr, f"dev={dev_s:.2f}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,255,255),2)
        cv2.putText(frame_bgr, msg, (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,(255,255,255),2)
    else:
        msg = "▶ Start を押してください"

    out = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return out, msg, f"dev_abs_smooth={dev_s:.2f}"

with gr.Blocks(title="Self-care MVP") as demo:
    gr.Markdown("## 本人向けセルフケア（断定しない）")
    with gr.Row():
        start = gr.Button("▶ Start", variant="primary")
        stop = gr.Button("■ Stop")
    with gr.Row():
        baseline = gr.Slider(10, 90, value=30, step=5, label="Baseline seconds")
        yellow = gr.Slider(0.2, 2.0, value=0.8, step=0.05, label="🟡 threshold")
        red = gr.Slider(0.5, 3.0, value=1.2, step=0.05, label="🔴 threshold")
    status = gr.Textbox(label="Status")
    devtxt = gr.Textbox(label="dev")
    cam = gr.Image(sources=["webcam"], streaming=True, type="numpy")

    start.click(on_start, inputs=baseline, outputs=status)
    stop.click(on_stop, outputs=status)
    cam.stream(process, inputs=[cam, baseline, yellow, red], outputs=[cam, status, devtxt])

demo.launch()
