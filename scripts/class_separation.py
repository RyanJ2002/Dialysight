#!/usr/bin/env python3
"""類別間距 —— 有事件的素材與沒事件的素材，訊號差多遠。

用途：回答「0.15 這個門檻有沒有素材上的佐證」。
門檻本身是在**舊特徵（長度版）**上調出來的，不是校準的結果；這支腳本
量的是「現有素材能不能獨立支持這個門檻」，而不是重新校準它。

----------------------------------------------------------------------
★ 為什麼需要一支專門的腳本，不能直接拿 report.json 相除
----------------------------------------------------------------------
因為 report.json 裡的 `peak` **跨兩種量綱**，相除會得到沒有意義的數字。

  慢通道  吃 `deviations[primary]`（相對基準的偏離量），門檻 0.15
  快通道  吃 1 秒窗內的**振幅** max−min，門檻 0.12

`config/default.yaml` 自己就寫了警語：
「amplitude_threshold 與 enter_threshold 不是同一個量綱，不要互相比較」。

實測可以直接看出兩者不同尺度：demo.mp4 的事件峰值是
fast 0.1625、fast 0.1667、slow 0.2489，而 verify_equivalence 量到
同一支片的偏離量最大值是 0.1570 —— 比 slow 的峰值小，比 fast 的大。
把三個 peak 丟進同一個 min() 取「事件類最小值」會拿振幅去跟偏離量比。

所以這支腳本在**同一趟 replay、同一條序列**上同時取「安靜類的最大值」
與「事件類的最小峰值」，而且兩個通道各算一次，永不混用。

----------------------------------------------------------------------
分類的定義（會印在輸出裡，因為它影響結論）
----------------------------------------------------------------------
慢通道：有確認過慢事件的素材 → 事件類；其餘 → 無事件類。
快通道：同理，用快事件。

★ clip2（被子遮蔽）會分開列。它沒有告警，但 46.11% 的影格不可信 ——
  那些影格的偏離量不是「安靜的病人」，是「看不到的病人」。
  把它算進安靜類會讓間距變成遮蔽雜訊的函數，而不是訊號的函數。
  兩種算法都印出來，由人決定要主張哪一個，而不是腳本偷偷選一個。

用法：
    python scripts/class_separation.py
    python scripts/class_separation.py --clips-dir results/clips
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections import deque
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import Pipeline

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

NAN = float("nan")


def _registry() -> list[tuple[str, str]]:
    """沿用 run_clips 的素材清單與檔名表，不要自己維護第二份。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_rc", str(Path(__file__).resolve().parent / "run_clips.py"))
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    return [(k, zh) for k, zh, _ in rc.CLIPS]


def rolling_amplitude(series: list[tuple[float, float]],
                      window_s: float) -> float:
    """1 秒窗內 max−min 的最大值 —— 快通道看的那個量。

    快通道在內部算這個值，沒有逐格露出來，所以這裡用同一個定義重算。
    用 deque 維持窗內的樣本，O(n)。
    """
    best = 0.0
    buf: deque[tuple[float, float]] = deque()
    for ts, v in series:
        if v != v:                       # NaN：該格沒有有效特徵
            continue
        buf.append((ts, v))
        while buf and ts - buf[0][0] > window_s:
            buf.popleft()
        if len(buf) >= 2:
            vals = [x[1] for x in buf]
            best = max(best, max(vals) - min(vals))
    return best


def run_clip(cfg: dict, kp: Path) -> dict:
    """replay 一支素材，回傳慢／快兩條序列的統計與事件清單。

    ★ 只統計**基準線建立之後**的影格。基準線期間偏離量定義上是 0
      （還沒有基準可偏離），把那段算進最大值會稀釋分母。
      這也是 report.json 裡 unreliable_rate 的分母 —— 兩邊一致。
    """
    c = copy.deepcopy(cfg)
    c["inference"] = {"backend": "replay", "keypoints_json": str(kp)}
    pipe = Pipeline(c, use_baseline_machine=False, enable_sink=False,
                    fps_hint=10.0)
    primary = c["features"]["enabled"][0]

    max_dev = 0.0
    feat_series: list[tuple[float, float]] = []
    n_total = n_assessed = 0

    try:
        for r in pipe.run(None):
            n_total += 1
            if not r.baseline_ready:
                continue
            n_assessed += 1
            d = r.deviations.get(primary, NAN)
            if d == d:
                max_dev = max(max_dev, abs(d))
            f = r.features.get(primary, NAN)
            feat_series.append((r.obs.timestamp, f))

        slow = [{"start": round(e.start_time, 2),
                 "peak": round(e.peak_value, 4)}
                for e in pipe.machine.confirmed_events()]
        fast = ([{"start": round(e.start_time, 2),
                  "peak": round(e.peak_value, 4)}
                 for e in pipe.fast.confirmed_events()]
                if pipe.fast is not None else [])
        summary = pipe.summary()
    finally:
        pipe.close()

    fc = c.get("fast_channel", {}) or {}
    amp = rolling_amplitude(feat_series, float(fc.get("window_s", 1.0)))

    return {
        "primary": primary,
        "frames": n_total, "assessed": n_assessed,
        "max_deviation": round(max_dev, 4),
        "max_amplitude_1s": round(amp, 4),
        "slow_events": slow, "fast_events": fast,
        "unreliable_rate": round(
            (summary.get("fusion") or {}).get("unreliable_rate", 0.0), 4),
    }


def ratio(sep: float, noise: float) -> str:
    if noise <= 0:
        return "∞（安靜類量到 0）"
    return f"{sep / noise:.1f}×"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--clips-dir", default="results/clips",
                    help="run_clips.py 產生的關鍵點 dump 放哪裡")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    cfg = yaml.safe_load(
        (ROOT / args.config).read_text(encoding="utf-8"))
    kp_dir = Path(args.clips_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sm = cfg.get("state_machine", {}) or {}
    fc = cfg.get("fast_channel", {}) or {}
    th_slow = float(sm.get("enter_threshold", 0.15))
    th_fast = float(fc.get("amplitude_threshold", 0.12))

    print("=" * 70)
    print("類別間距　慢通道門檻 "
          f"{th_slow}（偏離量）　快通道門檻 {th_fast}（1 秒振幅）")
    print("=" * 70)
    print("⚠ 兩個門檻不是同一個量綱，以下永不混算。\n")

    rows: dict[str, dict] = {}
    for key, zh in _registry():
        kp = kp_dir / f"{key}.json"
        if not kp.is_file():
            print(f"  ✗ {key}　找不到 {kp}　—— 先跑 run_clips.py")
            continue
        r = run_clip(cfg, kp)
        r["zh"] = zh
        rows[key] = r
        print(f"  {key:7s} {zh:<12s} 偏離量最大 {r['max_deviation']:.4f}"
              f"　1s 振幅最大 {r['max_amplitude_1s']:.4f}"
              f"　慢 {len(r['slow_events'])} 快 {len(r['fast_events'])}"
              f"　不可信 {r['unreliable_rate']*100:.2f}%")

    if not rows:
        raise SystemExit("\n沒有任何素材可讀。先跑 python scripts/run_clips.py")

    # -- 慢通道 --------------------------------------------------------
    slow_ev = {k: min(e["peak"] for e in v["slow_events"])
               for k, v in rows.items() if v["slow_events"]}
    slow_no = {k: v["max_deviation"]
               for k, v in rows.items() if not v["slow_events"]}
    # clip2 的「安靜」是遮蔽造成的，不是病人安靜 —— 分開看
    occl = {k for k, v in rows.items() if v["unreliable_rate"] >= 0.10}
    slow_no_clean = {k: v for k, v in slow_no.items() if k not in occl}

    print("\n" + "=" * 70)
    print("慢通道（偏離量，門檻 "
          f"{th_slow}）")
    print("=" * 70)
    if slow_ev:
        lo_k = min(slow_ev, key=slow_ev.get)
        lo = slow_ev[lo_k]
        print(f"  事件類最小峰值　{lo:.4f}（{lo_k}）"
              f"　= 門檻的 {lo/th_slow:.2f} 倍")
        for k in sorted(slow_ev, key=slow_ev.get):
            print(f"      {k:7s} {slow_ev[k]:.4f}")
    else:
        lo = None
        print("  沒有任何素材觸發慢事件")

    if slow_no:
        hi_k = max(slow_no, key=slow_no.get)
        print(f"\n  無事件類最大偏離量　{slow_no[hi_k]:.4f}（{hi_k}）")
        for k in sorted(slow_no, key=slow_no.get, reverse=True):
            tag = "　⚠ 遮蔽素材" if k in occl else ""
            print(f"      {k:7s} {slow_no[k]:.4f}{tag}")

    if lo is not None and slow_no:
        hi_all = max(slow_no.values())
        print(f"\n  間距（全部無事件素材）　{lo:.4f} ÷ {hi_all:.4f} = "
              f"**{ratio(lo, hi_all)}**")
        if slow_no_clean and set(slow_no_clean) != set(slow_no):
            hi_cl = max(slow_no_clean.values())
            print(f"  間距（排除遮蔽素材 {'、'.join(sorted(occl & set(slow_no)))}）"
                  f"　{lo:.4f} ÷ {hi_cl:.4f} = **{ratio(lo, hi_cl)}**")
            print("\n  ★ 兩個都印出來是刻意的。遮蔽素材沒有告警，但它的偏離量"
                  "不是\n     「安靜的病人」而是「看不到的病人」—— 要主張哪一個"
                  "由人決定，\n     並且在簡報裡寫明分類定義。")

    # -- 快通道 --------------------------------------------------------
    fast_ev = {k: min(e["peak"] for e in v["fast_events"])
               for k, v in rows.items() if v["fast_events"]}
    fast_no = {k: v["max_amplitude_1s"]
               for k, v in rows.items() if not v["fast_events"]}

    print("\n" + "=" * 70)
    print(f"快通道（1 秒窗振幅，門檻 {th_fast}）")
    print("=" * 70)
    print("  ⚠ 振幅由本腳本依快通道的定義（窗內 max−min）重算，"
          "因為它沒有逐格露出來。")
    if fast_ev:
        lo_k = min(fast_ev, key=fast_ev.get)
        lo_f = fast_ev[lo_k]
        print(f"\n  事件類最小峰值　{lo_f:.4f}（{lo_k}）"
              f"　= 門檻的 {lo_f/th_fast:.2f} 倍")
    else:
        lo_f = None
        print("\n  沒有任何素材觸發快事件")
    if fast_no:
        hi_k = max(fast_no, key=fast_no.get)
        print(f"  無事件類最大振幅　{fast_no[hi_k]:.4f}（{hi_k}）")
        for k in sorted(fast_no, key=fast_no.get, reverse=True)[:4]:
            print(f"      {k:7s} {fast_no[k]:.4f}")
    if lo_f is not None and fast_no:
        hi_f = max(fast_no.values())
        print(f"\n  間距　{lo_f:.4f} ÷ {hi_f:.4f} = **{ratio(lo_f, hi_f)}**")
        print("  ★ 快通道只有一支素材有事件（demo.mp4），所以這個間距"
              "n=1，\n     不要當成特性化。")

    payload = {
        "thresholds": {"slow_enter": th_slow, "fast_amplitude": th_fast},
        "note": "慢通道吃偏離量、快通道吃 1 秒振幅，兩者量綱不同，不可互比",
        "clips": rows,
    }
    (out_dir / "class_separation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✓ {out_dir / 'class_separation.json'}")
    print("\n門檻的來源仍是舊特徵上的調整，這支腳本只量現有素材的佐證強度，"
          "\n不是校準。簡報不要寫成「已校準」。")


if __name__ == "__main__":
    main()
