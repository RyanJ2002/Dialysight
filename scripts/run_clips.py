#!/usr/bin/env python3
"""
把補拍的素材一次跑完，印成一張可以直接看的表。

用法（在有卡的那台）：
    python scripts/run_clips.py --backend hailo
    python scripts/run_clips.py --backend hailo --only clip2      # 只跑一支
    python scripts/run_clips.py --backend ultralytics --reuse     # 用已有的 dump

輸出：
    results/clips/<名稱>.json      關鍵點 dump（含 provenance）
    results/clips/report.md        彙整表
    results/clips/report.json

----------------------------------------------------------------------
為什麼要有這支
----------------------------------------------------------------------
五支片各自回答一件事，但它們必須用**完全相同的設定**跑，否則比不了：

    clip1 緩慢外移   慢通道抓不抓得到 ★ 核心主張，到今天才第一次有素材
    clip2 被子遮蔽   原因直方圖 ★ 這支的結果決定 CLIP 要不要做
    clip3 第二人     病人判別擋不擋得住（subject.enabled 開啟才有意義）
    clip4 關燈       校正 dark_luma —— 在這之前那個門檻是暫定值
    clip5 安靜       偽陽性的分母。最便宜也最重要

手打十個指令很容易在某一支上用錯 backend 或忘了加參數，
而那種錯誤不會報錯，只會讓某一列的數字默默沒有可比性。

這支腳本不下結論，只把數字擺出來 —— 判讀要對照你拍攝時記的時間。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import Pipeline            # noqa: E402
from src.temporal.cause import label         # noqa: E402

# 每支片要回答什麼。name 對應 data/clips/<name>*.mp4
CLIPS = [
    ("clip1", "緩慢外移", "慢通道要抓到，而且只抓一次"),
    ("clip2", "被子遮蔽", "原因直方圖 ★ 決定 CLIP 要不要做"),
    ("clip3", "第二人進場", "病人判別（需 subject.enabled: true）"),
    ("clip4", "關燈低光", "校正 dark_luma"),
    ("clip5", "安靜對照", "不可以有任何告警"),
]


def find_clip(name: str, clips_dir: Path) -> Path | None:
    hits = sorted(clips_dir.glob(f"{name}*.mp4"))
    return hits[0] if hits else None


def dump(video: Path, out: Path, backend: str, hef: str | None) -> dict:
    cmd = [sys.executable, str(ROOT / "scripts" / "dump_keypoints.py"),
           "--video", str(video), "--out", str(out), "--backend", backend]
    if hef:
        cmd += ["--hef", hef]
    # 子行程的輸出被 pipe 接走時，Python 會用系統編碼（繁中 Windows 是 cp950），
    # 而子腳本會印 ✓ 之類的符號 → UnicodeEncodeError。
    # 強制子行程用 UTF-8，這樣不管子腳本自己有沒有防護都不會炸。
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip()[-800:])
    return {"seconds": round(time.monotonic() - t0, 1)}


def run_pipeline(cfg: dict, kp_json: Path, fps: float, baseline: bool):
    c = copy.deepcopy(cfg)
    c["inference"] = {"backend": "replay", "keypoints_json": str(kp_json)}
    pipe = Pipeline(c, use_baseline_machine=baseline,
                    enable_sink=False, fps_hint=fps)
    try:
        for _ in pipe.run(None):
            pass
        return pipe.summary()
    finally:
        pipe.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="一次跑完補拍的素材")
    ap.add_argument("--backend", choices=["hailo", "ultralytics"],
                    default="hailo")
    ap.add_argument("--hef", default=None)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--baseline-config", default="config/baseline.yaml")
    ap.add_argument("--clips-dir", default="data/clips")
    ap.add_argument("--out-dir", default="results/clips")
    ap.add_argument("--only", help="只跑這一支（例：clip2）")
    ap.add_argument("--reuse", action="store_true",
                    help="已有 dump 就不重跑推論")
    args = ap.parse_args()

    clips_dir, out_dir = Path(args.clips_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    bcfg_p = Path(args.baseline_config)
    bcfg = (yaml.safe_load(bcfg_p.read_text(encoding="utf-8"))
            if bcfg_p.is_file() else None)

    print("=" * 70)
    print(f"素材批次  後端 {args.backend}  "
          f"subject.enabled={cfg.get('subject', {}).get('enabled')}")
    print("=" * 70)

    rows = []
    for name, zh, question in CLIPS:
        if args.only and name != args.only:
            continue
        video = find_clip(name, clips_dir)
        print(f"\n--- {name} {zh} —— {question}")
        if video is None:
            print(f"    ✗ 找不到 {clips_dir}/{name}*.mp4")
            rows.append({"clip": name, "zh": zh, "error": "找不到影片"})
            continue
        print(f"    {video.name}")

        kp = out_dir / f"{name}.json"
        try:
            if args.reuse and kp.is_file():
                print("    （沿用既有 dump）", flush=True)
            else:
                print("    推論中 …", flush=True)
                t = dump(video, kp, args.backend, args.hef)
                print(f"    推論 {t['seconds']} 秒")
            d = json.loads(kp.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"    ✗ {type(e).__name__}: {e}")
            rows.append({"clip": name, "zh": zh, "error": str(e)[:200]})
            continue

        fps = float(d.get("fps") or 30.0)
        prov = d.get("provenance") or {}
        n = len(d["frames"])
        print(f"    {n} 格 / {n/fps:.1f} 秒 · 產生者 {prov.get('backend')}"
              f" · {prov.get('model')}")

        s = run_pipeline(cfg, kp, fps, False)
        fus = s.get("fusion") or {}
        hist = s.get("cause_histogram") or {}
        base_alerts = None
        if bcfg is not None:
            base_alerts = run_pipeline(bcfg, kp, fps, True)["alerts"]

        row = {
            "clip": name, "zh": zh, "video": video.name,
            "frames": n, "seconds": round(n / fps, 1),
            "backend": prov.get("backend"), "model": prov.get("model"),
            "subject_filter": prov.get("subject_filter"),
            "alerts": s["alerts"], "slow": s["alerts_slow"],
            "fast": s["alerts_fast"],
            "dismissed": s.get("dismissed_in_watching"),
            "baseline_alerts": base_alerts,
            "unreliable_rate": round(fus.get("unreliable_rate", 0.0), 4),
            "degraded_rate": round(fus.get("degraded_rate", 0.0), 4),
            "cause_histogram": hist,
            "events": [{"channel": e["channel"], "start": e["start"],
                        "end": e["end"], "peak": e["peak"]}
                       for e in s.get("events", [])],
        }
        rows.append(row)

        print(f"    告警 {row['alerts']}（慢 {row['slow']} / 快 {row['fast']}）"
              + (f"　對照組 {base_alerts}" if base_alerts is not None else ""))
        for e in row["events"]:
            print(f"      {e['channel']:5s} {e['start']}s → {e['end']}s"
                  f"  峰值 {e['peak']}")
        print(f"    不可信 {row['unreliable_rate']*100:.2f}%"
              f"　降級 {row['degraded_rate']*100:.2f}%")
        if hist:
            print("    原因：" + "、".join(
                f"{label(k)} {v}" for k, v in hist.items()))

    # ---- 彙整 --------------------------------------------------------
    ok = [r for r in rows if "error" not in r]
    print("\n" + "=" * 70)
    print("彙整")
    print("=" * 70)
    print(f"{'片':<7}{'說明':<10}{'告警':>5}{'慢/快':>8}{'對照':>6}"
          f"{'不可信':>9}{'未分類遮蔽':>11}")
    for r in ok:
        unc = (r["cause_histogram"] or {}).get("occluded_unclassified", 0)
        sf = f"{r['slow']}/{r['fast']}"
        bl = r["baseline_alerts"] if r["baseline_alerts"] is not None else "—"
        print(f"{r['clip']:<7}{r['zh']:<10}{r['alerts']:>5}{sf:>8}{bl:>6}"
              f"{r['unreliable_rate']*100:>8.2f}%{unc:>11}")

    # ★ CLIP 的決策數字
    tot = {}
    for r in ok:
        for k, v in (r["cause_histogram"] or {}).items():
            tot[k] = tot.get(k, 0) + v
    allf = sum(tot.values())
    print("\n全部素材的不可信原因分布：")
    if allf:
        for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
            print(f"  {label(k):<12} {v:>6}  ({v/allf*100:.1f}%)")
        unc = tot.get("occluded_unclassified", 0)
        print(f"\n★ 未分類遮蔽佔 {unc/allf*100:.1f}% —— "
              + ("現有訊號已經解釋了大部分，CLIP 的邊際價值低"
                 if unc / allf < 0.3 else
                 "有相當比例現有訊號解釋不了，CLIP 有數據支撐"))
    else:
        print("  （沒有不可信的影格）")

    (out_dir / "report.json").write_text(
        json.dumps({"backend": args.backend, "rows": rows,
                    "cause_total": tot}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    L = ["# 補拍素材批次結果", "",
         f"- 後端：{args.backend}",
         f"- subject.enabled：{cfg.get('subject', {}).get('enabled')}", "",
         "| 片 | 說明 | 告警 | 慢/快 | 對照組 | 不可信 | 未分類遮蔽 |",
         "|---|---|---|---|---|---|---|"]
    for r in ok:
        unc = (r["cause_histogram"] or {}).get("occluded_unclassified", 0)
        L.append(f"| {r['clip']} | {r['zh']} | {r['alerts']} "
                 f"| {r['slow']}/{r['fast']} "
                 f"| {r['baseline_alerts'] if r['baseline_alerts'] is not None else '—'} "
                 f"| {r['unreliable_rate']*100:.2f}% | {unc} |")
    L += ["", "## 事件明細", ""]
    for r in ok:
        L.append(f"**{r['clip']} {r['zh']}** — {r['video']}，"
                 f"{r['frames']} 格 / {r['seconds']} 秒")
        if r["events"]:
            for e in r["events"]:
                L.append(f"- `{e['channel']}` {e['start']}s → {e['end']}s"
                         f"，峰值 {e['peak']}")
        else:
            L.append("- （無事件）")
        L.append("")
    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n✓ {out_dir / 'report.md'}")
    print(f"✓ {out_dir / 'report.json'}")
    print("\n判讀時對照你拍攝當下記的時間 —— 這支腳本只擺數字，不下結論。")


if __name__ == "__main__":
    main()
