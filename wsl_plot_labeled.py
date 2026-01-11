import pandas as pd
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv("data/realtime_dev_log.csv")

    df["t_sec"] = pd.to_numeric(df["t_sec"], errors="coerce")
    df["dev_abs_smooth"] = pd.to_numeric(df["dev_abs_smooth"], errors="coerce")
    df["face_found"] = pd.to_numeric(df["face_found"], errors="coerce")
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna()

    # 顔が見えてるところだけ
    df = df[df["face_found"] == 1].copy()

    plt.figure()
    # ラベルごとに線を重ねる（色は自動）
    for lab, name in [(1, "OK"), (2, "Hard"), (3, "Very hard")]:
        part = df[df["label"] == lab]
        if len(part) > 0:
            plt.plot(part["t_sec"], part["dev_abs_smooth"], label=f"{lab}:{name}")

    plt.title("dev_abs_smooth over time (by label)")
    plt.xlabel("time (s)")
    plt.ylabel("dev_abs_smooth")
    plt.legend()
    plt.tight_layout()
    plt.savefig("data/dev_abs_labeled_timeseries.png", dpi=150)
    print("saved: data/dev_abs_labeled_timeseries.png")

    # ラベル別の箱ひげ（分布）
    df_l = df[df["label"].isin([1,2,3])].copy()
    data = [df_l[df_l["label"] == lab]["dev_abs_smooth"] for lab in [1,2,3]]

    plt.figure()
    plt.boxplot(data, labels=["1:OK", "2:Hard", "3:Very hard"])
    plt.title("dev_abs_smooth distribution by label")
    plt.ylabel("dev_abs_smooth")
    plt.tight_layout()
    plt.savefig("data/dev_abs_by_label_boxplot.png", dpi=150)
    print("saved: data/dev_abs_by_label_boxplot.png")

if __name__ == "__main__":
    main()
