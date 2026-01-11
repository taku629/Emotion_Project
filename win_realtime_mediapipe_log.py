import cv2
import numpy as np
import time
import csv
from pathlib import Path
from collections import deque

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ カメラを開けませんでした。VideoCapture(0)→1も試してね")
        return

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    # ---- パラメータ ----
    baseline_sec = 30.0          # まずは30秒に短縮（慣れたら60秒に戻してOK）
    warn_threshold = 2.5         # dev_abs の注意ライン
    smooth_window = 10           # 移動平均でブレ抑制

    # ---- ログ出力 ----
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    out_csv = out_dir / "realtime_dev_log.csv"

    # 自己申告ラベル（あとで学習データにできる）
    # 0=不明, 1=平気, 2=少しつらい, 3=つらい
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
        print("✅ ラベル入力: 1=平気 2=少しつらい 3=つらい 0=不明（いつでも押してOK）")
        print(f"✅ ログ保存先: {out_csv.resolve()}")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ フレーム取得失敗")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))

            t = time.time() - start_time

            motion_score = 0.0
            face_found = 0

            if len(faces) > 0:
                face_found = 1
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

                face_gray = gray[y:y+h, x:x+w]
                face_gray = cv2.resize(face_gray, (200, 200))

                if prev_face_gray is not None:
                    diff = cv2.absdiff(face_gray, prev_face_gray)
                    motion_score = float(np.mean(diff))

                prev_face_gray = face_gray
            else:
                prev_face_gray = None

            dev_abs_smooth = 0.0

            # ---- ベースライン学習 ----
            if base_mean is None:
                remain = max(0.0, baseline_sec - t)
                if face_found == 1:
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
                if face_found == 0:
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

            # ログ（毎フレーム）
            writer.writerow([f"{t:.3f}", f"{motion_score:.4f}", f"{dev_abs_smooth:.4f}", str(face_found), str(label)])

            cv2.imshow("Realtime deviation + logging (q to quit)", frame)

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
