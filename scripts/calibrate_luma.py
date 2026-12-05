#!/usr/bin/env python3
"""
量影片的亮度分布，用來校正 cause.py 的 dark_luma 門檻。

用法：
    python scripts/calibrate_luma.py --dark data/clips/clip4_lowlight.mp4 \
                                     --lit  data/clips/clip5_quiet.mp4

    # 只看單支
    python scripts/calibrate_luma.py --dark data/clips/clip4_lowlight.mp4

----------------------------------------------------------------------
為什麼要有這支
----------------------------------------------------------------------
`cause.DEFAULT_DARK_LUMA = 40.0` 是**暫定值**，從來沒有被量測支持過。

clip4（關燈）本來是要校正它的，但那支片跑出 0% 不可信影格 ——
原因分類器只在 reliability 不是 ok 的時候才被呼叫，所以門檻一次都沒有
被查詢到。「拍了關燈的片」不等於「校正了門檻」。

而亮度**不存在 keypoint dump 裡**：frame_luma() 吃的是影像陣列，
dump 只有關鍵點。所以校正只能直接量影片，沒有捷徑。

這支腳本用的是 cause.frame_luma() 本人（含 stride=8 的取樣方式），
不是另外寫一份平均 —— 不然校出來的門檻跟線上實際算的值不是同一個東西。

它只擺數字並指出可分性，門檻要你自己決定：挑一個說得出理由的值，
而不是挑一個剛好讓某支片過關的值。
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.temporal.cause import DEFAULT_DARK_LUMA, frame_luma  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def measure(video: str, stride: int, step: int) -> list[float]:
    """走過整支影片，回傳每 step 格取一格的亮度。"""
    import cv2

    if not Path(video).is_file():
        raise SystemExit(f"找不到影片：{video}")
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"開不了影片：{video}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"  {Path(video).name}　{total or '?'} 格 @ {fps:.2f} fps"
          f"（每 {step} 格取一格）", flush=True)

    out: list[float] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                v = frame_luma(frame, stride=stride)
                if v is not None:
                    out.append(v)
            idx += 1
    finally:
        cap.release()
    if not out:
        raise SystemExit(f"一格都讀不到：{video}")
    return out


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def describe(name: str, vals: list[float]) -> dict:
    d = {"name": name, "n": len(vals),
         "min": min(vals), "max": max(vals),
         "mean": statistics.fmean(vals),
         "median": statistics.median(vals),
         "p01": pct(vals, 1), "p05": pct(vals, 5),
         "p95": pct(vals, 95), "p99": pct(vals, 99)}
    print(f"\n{name}（{d['n']} 個樣本）")
    print(f"  最小 {d['min']:6.2f}　p01 {d['p01']:6.2f}　p05 {d['p05']:6.2f}")
    print(f"  中位 {d['median']:6.2f}　平均 {d['mean']:6.2f}")
    print(f"  p95  {d['p95']:6.2f}　p99 {d['p99']:6.2f}　最大 {d['max']:6.2f}")
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description="校正 dark_luma 的亮度量測")
    ap.add_argument("--dark", required=True, help="低光影片（clip4）")
    ap.add_argument("--lit", help="正常光影片（clip5），用來看可分性")
    ap.add_argument("--stride", type=int, default=8,
                    help="像素取樣間隔，必須與線上一致（預設 8）")
    ap.add_argument("--step", type=int, default=5,
                    help="每幾格取一格（預設 5，純粹是為了跑得快）")
    args = ap.parse_args()

    print("=" * 66)
    print(f"亮度量測　stride={args.stride}（與 frame_luma 線上一致）")
    print("=" * 66)
    print("\n讀取中 …")
    dark_v = measure(args.dark, args.stride, args.step)
    lit_v = measure(args.lit, args.stride, args.step) if args.lit else None

    d = describe("暗端（關燈）", dark_v)
    l = describe("亮端（正常光）", lit_v) if lit_v else None

    print("\n" + "=" * 66)
    print(f"現行門檻 DEFAULT_DARK_LUMA = {DEFAULT_DARK_LUMA}（未校準）")
    print("=" * 66)

    under = sum(1 for v in dark_v if v < DEFAULT_DARK_LUMA) / len(dark_v)
    print(f"\n暗端有 {under*100:.1f}% 的影格低於現行門檻 {DEFAULT_DARK_LUMA}")
    if l:
        over = sum(1 for v in lit_v if v < DEFAULT_DARK_LUMA) / len(lit_v)
        print(f"亮端有 {over*100:.1f}% 的影格低於現行門檻"
              "（這個數字應該是 0%）")

    if not l:
        print("\n只量了暗端，沒有亮端可以比 —— 無法判斷可分性。"
              "\n加上 --lit 再跑一次，不然挑出來的門檻沒有對照。")
        return

    # ★ 可分 ≠ 有效。這個檢查先來，因為它會否決下面整段。
    #
    #   原本這支腳本只報「兩端不重疊 → 取中點」。那在暗端真的暗的時候
    #   是對的，但 clip4 量出來是 68.85–75.88（中位 75），那是正常偏暗的
    #   室內照明，不是低光 —— 而且它跑出 0% 不可信影格、照樣抓到事件。
    #   對兩支都不暗的片取中點，會得到一個「正常室內也算光線不足」的門檻。
    #
    #   dark_luma 的用途是**解釋**關鍵點為什麼不穩，只在 reliability 不是
    #   ok 時被查詢。所以該問的是「模型在什麼亮度開始失效」，不是
    #   「什麼數字分得開這兩支片」。暗端沒失效 → 這組資料答不了那個問題。
    NOT_DARK = 50.0
    if d["median"] >= NOT_DARK:
        print("\n" + "!" * 66)
        print(f"暗端的中位亮度是 {d['median']:.1f} —— 這不叫暗。")
        print("!" * 66)
        print(f"""
  一般的參考尺度（0–255 平均亮度）：
      正常室內      80 ~ 130
      偏暗室內      50 ~ 80     ← 暗端落在這裡
      真正的低光    10 ~ 40
      接近全黑      < 10

  所以這支「暗端」影片沒有包含它要測的現象，這組量測**不能**用來校正
  dark_luma。兩端不重疊只說明兩支片的打光不同，不說明門檻該放哪裡。

  下面不會給你中點建議。可走的路有三條：

   (a) 維持現值，並在簡報誠實標成「未校準、保守值」。
       {DEFAULT_DARK_LUMA} 以任何常識尺度都算「明顯偏暗」，所以它不會在
       正常病房誤觸。10 天內這是最低風險的選項。

   (b) 補拍一支**真的**暗的（目標平均亮度 10–30），再跑這支腳本。

   (c) 從模型行為反推，不用新素材：把正常光的片逐級調暗，每一級跑一次
       推論，找關鍵點有效率崩掉的那個亮度。那是模型的性質，不是兩支片
       的性質，所以說得出理由。
       ⚠ 合成調暗不會重現真實低光的感測器雜訊與曝光拉長，所以它給的是
         **樂觀下界** —— 真實失效亮度會比它更高。要這樣寫才誠實。
""")
        return

    # 暗端確實夠暗，才談可分性
    gap_lo, gap_hi = d["p99"], l["p01"]
    print("\n可分性")
    print(f"  暗端 p99 = {gap_lo:.2f}　亮端 p01 = {gap_hi:.2f}")
    if gap_hi > gap_lo:
        mid = (gap_lo + gap_hi) / 2.0
        print(f"  ✓ 兩端不重疊，中間有 {gap_hi - gap_lo:.2f} 的空隙")
        print(f"  → 門檻放在 {gap_lo:.1f} ~ {gap_hi:.1f} 之間都說得通，"
              f"中點 {mid:.1f}")
        if not (gap_lo <= DEFAULT_DARK_LUMA <= gap_hi):
            print(f"  ⚠ 現行的 {DEFAULT_DARK_LUMA} 落在這個區間**外面** —— 要改")
        else:
            print(f"  現行的 {DEFAULT_DARK_LUMA} 剛好落在區間內，"
                  "可以保留，但要改口徑說它有量測支持")
        print("\n  ★ 即使不重疊，n=2 的空隙中點仍然只是「這兩支片之間」，"
              "\n    不是模型的失效邊界。要更強的理由就走 (c)：把亮片逐級"
              "\n    調暗，找關鍵點有效率崩掉的亮度。")
    else:
        print(f"  ✗ 兩端重疊 {gap_lo - gap_hi:.2f} —— "
              "單一亮度門檻分不開這兩支片")
        print("  → 不要硬挑一個數字。誠實的說法是「這個情境下亮度單獨不足以"
              "判別」，或者改用別的訊號（關鍵點信心的分布）。")

    print("\n★ 門檻由你決定，這支腳本不幫你挑。"
          "\n  挑的理由要寫進簡報 —— 「量了兩支片、兩端不重疊、取中點」"
          "\n  是理由；「調到剛好讓 clip4 過關」不是。")


if __name__ == "__main__":
    main()
