import pandas as pd
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv("data/motion_log.csv")

    df["t_sec"] = pd.to_numeric(df["t_sec"], errors="coerce")
    df["motion_score"] = pd.to_numeric(df["motion_score"], errors="coerce")
    df["face_found"] = pd.to_numeric(df["face_found"], errors="coerce")
    df = df.dropna()

    df = df[df["face_found"] == 1].copy()

    plt.figure()
    plt.plot(df["t_sec"], df["motion_score"])
    plt.title("Face motion score (trend)")
    plt.xlabel("time (s)")
    plt.ylabel("motion_score")
    plt.tight_layout()

    # GUIが出ない環境でも確実に見れるように保存
    plt.savefig("data/motion_plot.png", dpi=150)
    print("saved: data/motion_plot.png")

if __name__ == "__main__":
    main()
