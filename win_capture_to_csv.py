import cv2
import numpy as np
import csv
import time
from pathlib import Path

def main():
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    out_csv = out_dir / "motion_log.csv"

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ カメラを開けませんでした。VideoCapture(0)→1も試してね")
        return

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    prev_face_gray = None
    start_time = time.time()

    # CSVヘッダ
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t_sec", "motion_score", "face_found"])

        print("✅ 記録開始: q で終了（data/motion_log.csv に保存）")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ フレーム取得失敗")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))

            t = time.time() - start_time

            if len(faces) == 0:
                # 顔がない
                writer.writerow([f"{t:.3f}", "0.0", "0"])
                prev_face_gray = None
                cv2.putText(frame, "No face", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            else:
                # 一番大きい顔を採用
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

                face_gray = gray[y:y+h, x:x+w]
                face_gray = cv2.resize(face_gray, (200, 200))

                motion_score = 0.0
                if prev_face_gray is not None:
                    diff = cv2.absdiff(face_gray, prev_face_gray)
                    motion_score = float(np.mean(diff))

                prev_face_gray = face_gray

                writer.writerow([f"{t:.3f}", f"{motion_score:.4f}", "1"])
                cv2.putText(frame, f"motion={motion_score:.2f}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

            cv2.imshow("Windows capture (q to quit)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ 保存完了: {out_csv.resolve()}")

if __name__ == "__main__":
    main()
