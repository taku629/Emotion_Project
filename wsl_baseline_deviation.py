import pandas as pd
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv("data/motion_log.csv")

    # 数値に変換（文字列で入ってる可能性があるので）
    df["t_sec"] = pd.to_numeric(df["t_sec"], errors="coerce")
    df["motion_score"] = pd.to_numeric(df["motion_score"], errors="coerce")
    df["face_found"] = pd.to_numeric(df["face_found"], errors="coerce")
    df = df.dropna()

    # 顔が検出できた行だけ使う
    df = df[df["face_found"] == 1].copy()

    # ---- ベースライン設定：最初の60秒を「平常」とする ----
    baseline_window_sec = 60.0
    base = df[df["t_sec"] <= baseline_window_sec]["motion_score"]

    if len(base) < 20:
        print("❌ ベースラインが短いです。最初の60秒は顔が映る状態で記録してね。")
        print(f"   baseline points={len(base)}")
        return

    base_mean = base.mean()
    base_std = base.std(ddof=0)
    if base_std < 1e-6:
        base_std = 1.0

    # 個人差対応スコア：zスコア（平均との差/標準偏差）
    df["z"] = (df["motion_score"] - base_mean) / base_std
    # “変化量”として見たいので絶対値
    df["dev_abs"] = df["z"].abs()

    print(f"baseline mean={base_mean:.3f}, std={base_std:.3f}")

    # 可視化（PNG保存）
    plt.figure()
    plt.plot(df["t_sec"], df["dev_abs"])
    plt.title("Deviation from personal baseline (abs z-score)")
    plt.xlabel("time (s)")
    plt.ylabel("dev_abs")
    plt.tight_layout()
    plt.savefig("data/deviation_plot.png", dpi=150)
    print("saved: data/deviation_plot.png")

    # ついでにCSVも保存（次のリアルタイム化で使う）
    out_df = df[["t_sec", "motion_score", "z", "dev_abs"]].copy()
    out_df.to_csv("data/motion_with_deviation.csv", index=False)
    print("saved: data/motion_with_deviation.csv")

if __name__ == "__main__":
    main()
