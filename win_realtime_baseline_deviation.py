import cv2
import numpy as np
import time
import csv
from pathlib import Path
from collections import deque
import mediapipe as mp

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ カメラを開けませんでした。VideoCapture(0)→1も試してね")
        return

    # MediaPipe 顔検出
    mp_face = mp.solutions.face_detection
    face_det = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)

    baseline_sec = 30.0
    warn_threshold = 2.5
    smooth_window = 10

    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    out_csv = out_dir / "realtime_dev_log.csv"

    label = 0
    prev_face_gray = None
    start_time = time.time()

    baseline_scores = []
    base_mean = None
    base_std = None
    dev_hist = deque(maxlen=smooth_window)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t_sec", "motion_score", "dev_abs_smooth", "face_found", "label"])

        print("✅ qキーで終了")
        print(f"✅ 最初の {baseline_sec:.0f} 秒は『平常（ベースライン）』を学習します")
        print("✅ ラベル入力: 1=平気 2=少しつらい 3=つらい 0=不明")
        print(f"✅ ログ保存先: {out_csv.resolve()}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t = time.time() - start_time

            # MediaPipeはRGB入力
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = face_det.process(rgb)

            motion_score = None
            face_found = 0
            dev_abs_smooth = 0.0

            if res.detections:
                # 一番スコア高い検出を使う
                det = max(res.detections, key=lambda d: d.score[0])
                box = det.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x1 = int(box.xmin * w)
                y1 = int(box.ymin * h)
                bw = int(box.width * w)
                bh = int(box.height * h)

                # 画面外をクリップ
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(w, x1 + bw); y2 = min(h, y1 + bh)

                if x2 - x1 > 20 and y2 - y1 > 20:
                    face_found = 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    face_gray = gray[y1:y2, x1:x2]
                    face_gray = cv2.resize(face_gray, (200, 200))

                    if prev_face_gray is not None:
                        diff = cv2.absdiff(face_gray, prev_face_gray)
                        motion_score = float(np.mean(diff))
                    else:
                        motion_score = 0.0

                    prev_face_gray = face_gray
                else:
                    prev_face_gray = None
            else:
                prev_face_gray = None

            # ---- ベースライン学習 ----
            if base_mean is None:
                remain = max(0.0, baseline_sec - t)
                if face_found == 1 and motion_score is not None:
                    baseline_scores.append(motion_score)

                cv2.putText(frame, f"BASELINE... remaining {remain:4.1f}s", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                cv2.putText(frame, f"samples={len(baseline_scores)}", (20, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

                if t >= baseline_sec:
                    if len(baseline_scores) < 30:
                        print("❌ ベースラインが短すぎます。顔が映る状態でやり直してください。")
                        break
                    base_mean = float(np.mean(baseline_scores))
                    base_std = float(np.std(baseline_scores))
                    if base_std < 1e-6:
                        base_std = 1.0
                    print(f"✅ baseline fixed: mean={base_mean:.3f}, std={base_std:.3f}")

            # ---- 通常フェーズ ----
            else:
                if face_found == 0 or motion_score is None:
                    cv2.putText(frame, "No face", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                else:
                    z = (motion_score - base_mean) / base_std
                    dev_abs = abs(z)
                    dev_hist.append(dev_abs)
                    dev_abs_smooth = float(np.mean(dev_hist))

                    cv2.putText(frame, f"motion={motion_score:6.2f}", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    cv2.putText(frame, f"dev_abs={dev_abs_smooth:5.2f}", (20, 75),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    cv2.putText(frame, f"label={label}", (20, 110),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

                    if dev_abs_smooth >= warn_threshold:
                        cv2.putText(frame, "High change: consider break / support", (20, 145),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            # ログ（顔がないときは motion_score を空欄にする：解析が綺麗になる）
            ms = "" if motion_score is None else f"{motion_score:.4f}"
            writer.writerow([f"{t:.3f}", ms, f"{dev_abs_smooth:.4f}", str(face_found), str(label)])

            cv2.imshow("Realtime deviation (MediaPipe) + logging", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("0"):
                label = 0
            elif key == ord("1"):
                label = 1
            elif key == ord("2"):
                label = 2
            elif key == ord("3"):
                label = 3

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
