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
    # clip4 跑出 0% 不可信影格，而且中位亮度 75 —— 關了燈但畫面不暗，
    # 所以 dark_luma 一次都沒被查詢到，門檻到現在還是未標定的 40.0。
    # 這支是為了那件事補拍的，判讀要先看 calibrate_luma.py 的亮度分布。
    ("clip6", "更暗的低光", "校正 dark_luma（clip4 不夠暗）"),
]

# key → data/clips/ 裡的精確檔名。
#
# ⚠️ 這張表是為了一個具體的失效加上來的，不是為了整潔。
#
#   原本用 key 當前綴去 glob（`clip4*.mp4`），而 12/06 補拍的
#   `clip4_lowlight2.mp4` 讓 `clip4` 這個前綴同時命中兩支影片。
#   舊的 find_clip 回 sorted(hits)[0]，而 '.'(0x2E) < '2'(0x32)，
#   所以它**剛好**還是回 clip4_lowlight.mp4 —— 簡報第 8 頁 clip4 那一列
#   （2 → 1、峰值 0.1836）是靠 ASCII 排序湊巧沒錯的。
#   再補一支 `clip4_a.mp4` 之類的檔名就會換人，而且不會有任何錯誤訊息，
#   只會讓某一列數字悄悄變成另一支影片的結果。
#
#   注意前綴比對**根本解不開**這一組：`clip4_lowlight` 本身也是
#   `clip4_lowlight2.mp4` 的前綴。所以只能用精確檔名。
FILES = {
    "clip1": "clip1_drift.mp4",
    "clip2": "clip2_blanket.mp4",
    "clip3": "clip3_second_person.mp4",
    "clip4": "clip4_lowlight.mp4",
    "clip5": "clip5_quiet.mp4",
    "clip6": "clip4_lowlight2.mp4",      # 檔名沿用拍攝者的命名，不改他的檔
}


class AmbiguousClip(ValueError):
    """一個名稱命中多支影片。不要猜，讓呼叫端把它當成這一列的錯誤。"""


def subject_tally(frames: list[dict]) -> dict | None:
    """統計每格的選人結果，回答「第二人進場時有沒有被排除」。

    dump 的 subject 欄位是 dump_keypoints.py 寫的：
        [n_detected, n_passed, n_out_of_roi, n_not_lying, subject_filter]
    舊的 dump 沒有這個欄位 → 回 None（不要假造判別結果）。
    """
    rows = [f["subject"] for f in frames if f.get("subject")]
    if not rows:
        return None
    multi = [r for r in rows if r[0] >= 2]
    passed = sum(1 for r in rows if r[1] >= 1)
    return {
        "total": len(rows),
        "multi": len(multi),
        "multi_pct": 100.0 * len(multi) / len(rows),
        "multi_one_pass": sum(1 for r in multi if r[1] == 1),
        "multi_none": sum(1 for r in multi if r[1] == 0),
        "multi_many": sum(1 for r in multi if r[1] >= 2),
        "out_of_roi": sum(r[2] for r in rows),
        "not_lying": sum(r[3] for r in rows),
        "filter_on": bool(rows[0][4]),
        # ★ 有多少格「至少選到一個人」。這是整份報表的有效性前提：
        #   一個人都沒選到的話，特徵算不出來、基準線建不起來、
        #   融合層不評估，於是所有統計都變成空的 0。
        "frames_with_subject": passed,
        "subject_pct": 100.0 * passed / len(rows),
    }


def find_clip(name: str, clips_dir: Path) -> Path | None:
    """key → 影片路徑。精確檔名優先，前綴比對只是改名後的退路。

    多重命中會丟 AmbiguousClip —— 見 FILES 上方的說明。
    「安靜地換掉一支片」不會報錯，只會讓表上某一列變成另一支影片的結果，
    所以這裡寧可停下來。
    """
    exact = FILES.get(name)
    if exact:
        p = clips_dir / exact
        if p.is_file():
            return p
        # 檔案被改名了。退回前綴比對，但仍然不猜。
        stem = exact[:-4] if exact.endswith(".mp4") else exact
        hits = sorted(clips_dir.glob(f"{stem}*.mp4"))
        if len(hits) == 1:
            print(f"    （{exact} 不在，改用 {hits[0].name}）")
            return hits[0]
        if len(hits) > 1:
            raise AmbiguousClip(
                f"{name}：{exact} 不在，而前綴 '{stem}' 命中 "
                f"{'、'.join(h.name for h in hits)} —— 改 FILES 指定要哪一支")
        return None

    hits = sorted(clips_dir.glob(f"{name}*.mp4"))
    if len(hits) > 1:
        raise AmbiguousClip(
            f"{name} 命中 {'、'.join(h.name for h in hits)} —— "
            f"把它加進 FILES 並指定精確檔名")
    return hits[0] if hits else None


def dump(video: Path, out: Path, backend: str, hef: str | None,
         subject: bool | None = None, lying: bool | None = None) -> dict:
    cmd = [sys.executable, str(ROOT / "scripts" / "dump_keypoints.py"),
           "--video", str(video), "--out", str(out), "--backend", backend]
    if hef:
        cmd += ["--hef", hef]
    # 選人發生在推論當下，所以開關要傳給子行程，不是等 replay 再說
    if subject is not None:
        cmd += ["--subject" if subject else "--no-subject"]
    if lying is False:
        cmd += ["--no-lying"]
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
    # ★ clip3 的意義完全取決於這個開關，而它必須在推論時生效。
    #   不要再用手改 config 的方式 —— 改完若又覆蓋 default.yaml 就沒了，
    #   而輸出只會安靜地印 subject.enabled=False。
    ap.add_argument("--subject", dest="subject", action="store_true",
                    default=None, help="強制開啟病人判別（覆寫 config）"
                                       "　★ clip3 要用這個")
    ap.add_argument("--no-subject", dest="subject", action="store_false",
                    help="強制關閉病人判別（覆寫 config）")
    # 見 dump_keypoints.py 的同名參數。clip3 的機位需要它。
    ap.add_argument("--no-lying", dest="lying", action="store_false",
                    default=None,
                    help="關閉臥姿判定，只用 ROI 判別（床在畫面上縱向時需要）")
    args = ap.parse_args()

    clips_dir, out_dir = Path(args.clips_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.subject is not None:
        cfg.setdefault("subject", {})["enabled"] = bool(args.subject)
    if args.lying is not None:
        cfg.setdefault("subject", {})["require_lying"] = bool(args.lying)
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
        print(f"\n--- {name} {zh} —— {question}")
        try:
            video = find_clip(name, clips_dir)
        except AmbiguousClip as e:
            print(f"    ✗ {e}")
            rows.append({"clip": name, "zh": zh, "error": str(e)[:200]})
            continue
        if video is None:
            want = FILES.get(name, f"{name}*.mp4")
            print(f"    ✗ 找不到 {clips_dir}/{want}")
            rows.append({"clip": name, "zh": zh, "error": "找不到影片"})
            continue
        print(f"    {video.name}")

        kp = out_dir / f"{name}.json"
        try:
            if args.reuse and kp.is_file():
                print("    （沿用既有 dump）", flush=True)
            else:
                print("    推論中 …", flush=True)
                t = dump(video, kp, args.backend, args.hef, args.subject,
                         args.lying)
                print(f"    推論 {t['seconds']} 秒")
            d = json.loads(kp.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"    ✗ {type(e).__name__}: {e}")
            rows.append({"clip": name, "zh": zh, "error": str(e)[:200]})
            continue

        fps = float(d.get("fps") or 30.0)
        prov = d.get("provenance") or {}
        n = len(d["frames"])
        # ★ 時長由**時間戳**算，不要用 n/fps —— 節流開啟後兩者不一樣，
        #   而時間戳永遠是對的（clip3 曾因此在報表上從 78.0 秒變成 26.0 秒）。
        fr = d["frames"]
        span = (fr[-1]["timestamp"] - fr[0]["timestamp"]) if n >= 2 else 0.0
        dur = span if span > 0 else (n / fps if fps else 0.0)
        src = d.get("source_fps")
        rate = f"{fps:.1f} fps"
        if src and abs(float(src) - fps) > 0.05:
            rate += f"（原生 {float(src):.1f}，節流生效）"
        print(f"    {n} 格 / {dur:.1f} 秒 · {rate} · 產生者 "
              f"{prov.get('backend')} · {prov.get('model')}")

        s = run_pipeline(cfg, kp, fps, False)
        fus = s.get("fusion") or {}
        hist = s.get("cause_histogram") or {}
        base_alerts = None
        if bcfg is not None:
            base_alerts = run_pipeline(bcfg, kp, fps, True)["alerts"]

        row = {
            "clip": name, "zh": zh, "video": video.name,
            "frames": n, "seconds": round(dur, 1),
            "fps": fps, "source_fps": src,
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

        # ★★ 有效性檢查，印在所有數字**之前**。
        #
        #   基準線沒建起來的話，底下每一個 0 都是空的 0：
        #   沒人被選中 → 關鍵點全無效 → 特徵算不出來 → 基準線建不起來
        #   → 融合層不評估（所以「不可信 0.00%」是 0/0，不是「沒有不可信」）
        #   → 原因分類器從沒被呼叫（所以直方圖是空的）
        #   → 0 告警，對照組也 0。
        #
        #   實際踩過：clip3 開 --subject 之後 ROI＋臥姿判定排除了**所有人**
        #   （含病人），而輸出看起來跟「乾淨無事件」一模一樣。
        #   這種失敗必須大聲，不能讓它長得像通過。
        bl = (s.get("baseline") or {})
        ready = bl.get("ready")
        sub_pre = subject_tally(d["frames"])
        vacuous = (ready is False) or (sub_pre and sub_pre["subject_pct"] < 1.0)
        if vacuous:
            print("    " + "!" * 56)
            print("    ✗ 這一輪的數字全部無效，不要採用。")
            if sub_pre and sub_pre["subject_pct"] < 1.0:
                print(f"      只有 {sub_pre['frames_with_subject']}／"
                      f"{sub_pre['total']} 格選到人"
                      f"（{sub_pre['subject_pct']:.1f}%）—— 系統幾乎全盲。")
            if ready is False:
                print("      基準線從未建立 → 特徵與偏離量不存在。")
            print("      所以下面的『0 告警』『不可信 0.00%』都是空的 0，")
            print("      不是『沒有異常』。先修選人，再看數字。")
            print("    " + "!" * 56)
            row["vacuous"] = True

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

        # ★ 病人判別的證據。
        #
        #   「0 告警」不能證明判別正確 —— 濾鏡關著的時候也是 0 告警，
        #   所以那個數字分不出「正確選中病人」和「選錯人、但兩個人
        #   都沒動到足以觸發」。clip3 拍出來就是為了測這件事，
        #   而它需要的證據在每一格的 subject 欄位裡，不在告警數裡。
        #
        #   dump 的格式：[偵測到幾人, 通過幾人, 床區外, 非臥姿, 濾鏡開否]
        sub = sub_pre
        if sub and not sub["filter_on"]:
            # ★ 濾鏡關閉時 n_passed 被設成 n（「沒有判別 → 偵測到的都算通過」），
            #   所以「通過 2 人以上」只是「偵測到 2 人」的換句話說，
            #   跟判別對不對完全無關。不要印成判別結果 ——
            #   clip2／clip3 第一次就印出「通過 2 人以上：103／306」，
            #   讀起來像判別失敗，其實只是濾鏡沒開。
            row["subject_tally"] = sub
            print(f"    （病人判別未啟用　偵測到 2 人以上的影格 {sub['multi']}"
                  f"／{sub['total']}，判別結果需加 --subject 才有意義）")
        elif sub:
            row["subject_tally"] = sub
            print(f"    判別：選到人的影格 {sub['frames_with_subject']}"
                  f"／{sub['total']}（{sub['subject_pct']:.1f}%）"
                  f"　偵測到 2 人以上 {sub['multi']}（{sub['multi_pct']:.1f}%）")
            if sub["multi"]:
                print(f"      其中只通過 1 人（＝排除了第二人）"
                      f"：{sub['multi_one_pass']}"
                      f"　通過 0 人：{sub['multi_none']}"
                      f"　通過 2 人以上：{sub['multi_many']}")
                print(f"      排除原因：床區外 {sub['out_of_roi']} 人次"
                      f"、非臥姿 {sub['not_lying']} 人次")
            else:
                print("      ⚠ 全片沒有任何影格偵測到 2 人以上 ——"
                      "這支片測不到病人判別")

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
