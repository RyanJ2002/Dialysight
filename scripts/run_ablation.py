#!/usr/bin/env python3
"""
實驗一（偽陽性對照）+ 消融：把「28 → 3」的降幅拆成前處理與時序邏輯兩段。

為什麼需要這支
--------------
config/baseline.yaml 的對照組跟實驗組有兩個不同的地方，但只有一個是刻意的：

    1. smooth.method = none     ← 檔案裡有註解「對照組不做平滑」，刻意的
    2. 沒有 subject: 區塊        ← 沒有任何註解，看起來是漏的

第 2 點的後果比看起來大。SubjectSelector 是在 **backend 層** 選人
（src/inference/ultralytics_backend.py:42, 79），不是在 pipeline，
所以少了 subject: 代表對照組是「全畫面找人」，實驗組限制在床位 ROI。
兩邊連「選到誰、哪幾格算有效」都不一樣。

這代表目前簡報上的降幅裡，有一部分只是中位數濾波與 ROI 的功勞，
不是時序邏輯的功勞。Stage II 評審看得到 config，這題會被問。

這支跑四組，把降幅拆開：

    A    單閾值 · 無平滑 · 無 ROI    baseline.yaml 原樣      ← 目前簡報的對照組
    A'   單閾值 · 無平滑 · 有 ROI    baseline.yaml 的時序設定 ← 隔離 ROI
    B    單閾值 · 有平滑 · 有 ROI    default.yaml  + 單閾值   ← 隔離平滑
    C    DialySight 完整            default.yaml            ← 實驗組

    A → C   簡報的標題數字
    A → A'  ROI 的貢獻
    A'→ B   平滑的貢獻
    B → C   時序邏輯的貢獻（遲滯 + 確認時間 + 冷卻 + 快通道）

只跑兩趟姿態推論
----------------
A 用對照組的 subject 設定選人，A'/B/C 用實驗組的。選人結果會被 dump 進
關鍵點 JSON，之後四組都用 replay backend 讀同一份檔，所以：

  * 姿態推論只跑兩趟，不是四趟
  * A'/B/C 吃到的是「逐格完全相同」的輸入 —— 這很重要，因為對照組沒有
    平滑，上升緣計數對輸入的任何微擾都極度敏感（9,015 格 vs 9,019 格
    就足以翻掉兩次告警）。共用同一份 dump 可以把這個變因消掉。

用法
----
    python scripts/run_ablation.py --video data/clips/<demo 影片用的那支>.mp4

    # 關鍵點已經 dump 過，只想重跑時序層（秒級）
    python scripts/run_ablation.py --video <同一支> --reuse

輸出
----
    results/ablation/kp_noroi.json   關鍵點（對照組 subject 設定）
    results/ablation/kp_roi.json     關鍵點（實驗組 subject 設定）
    results/ablation/ablation.csv    給學弟直接用
    results/ablation/ablation.md     人看的表 + 每組事件清單 + 叢集分析
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import Pipeline            # noqa: E402

# Windows 的繁中主控台預設 cp950，而這支腳本會印 ✓ ✗ ★ 之類的符號。
# 輸出被 pipe 或重導向時 Python 改用系統編碼 → UnicodeEncodeError，
# 而且只在被別的程式接走時才炸，直接在主控台跑看不出來。
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

OUT_DIR = ROOT / "results" / "ablation"

# 叢集判定：相鄰兩次告警間隔小於這個秒數就算同一串。
# 4.0 會重現比對文件裡的叢集 1–6 分法；用 --cluster-gap 可以改。
CLUSTER_GAP_S = 4.0


# ----------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------

def probe_fps(video: str) -> float:
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    if not (1.0 <= fps <= 240.0):
        print(f"[ablation] 影片未回報合理 FPS（{fps}），改用 30.0")
        return 30.0
    return float(fps)


def dump_keypoints(video: str, config: Path, out: Path, reuse: bool,
                   backend: str | None = None,
                   hef: str | None = None) -> int:
    """呼叫既有的 scripts/dump_keypoints.py，確保檔案格式跟 ReplayBackend 一致。

    ★ backend 要能從這裡覆寫。
      `default.yaml` 的 `inference.backend` 是 `ultralytics`，所以不帶
      這個參數跑出來的是 **CPU** 的梯度（① = 19），而簡報那張表是
      **Hailo** 的（① = 22）。兩套都正確，但混用會對不上，
      而且差異不會有任何提示。
    """
    if reuse and out.is_file():
        d = json.loads(out.read_text(encoding="utf-8"))
        n = len(d["frames"])
        prov = (d.get("provenance") or {}).get("backend")
        if backend and prov and prov != backend:
            raise SystemExit(
                f"{out.name} 是 {prov} 產生的，但這次要 {backend} —— "
                f"拿掉 --reuse 重跑，不要混用")
        print(f"[ablation] 沿用既有 {out.name}（{n} 格，{prov}）")
        return n

    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[ablation] 跑姿態推論 → {out.name}（config: {config.name}"
          + (f"，後端 {backend}" if backend else "") + "）…")
    cmd = [sys.executable, str(ROOT / "scripts" / "dump_keypoints.py"),
           "--video", video, "--out", str(out), "--config", str(config)]
    if backend:
        cmd += ["--backend", backend]
    if hef:
        cmd += ["--hef", hef]
    subprocess.run(cmd, check=True)
    return len(json.loads(out.read_text(encoding="utf-8"))["frames"])


def as_replay(cfg: dict, keypoints_json: Path) -> dict:
    """把 config 改成讀關鍵點 JSON，不重跑推論。"""
    cfg = copy.deepcopy(cfg)
    cfg["inference"]["backend"] = "replay"
    cfg["inference"]["keypoints_json"] = str(keypoints_json)
    return cfg


def ladder_cfg(dflt: dict, kp: Path, *, machine: str, smooth: bool,
               wait: bool = False, cooldown: bool = False,
               fusion: bool = False, fast: bool = False) -> tuple[dict, bool]:
    """組出梯度的某一階。回傳 (config, use_baseline_machine)。

    ⚠️ **這裡有一個會產生假數字的陷阱，第一次做消融就踩到了。**

      `SingleThresholdStateMachine` 的建構子**只吃閾值**
      （`SingleThresholdStateMachine(self.primary, th)`），完全不理
      `t_enter` / `t_confirm` / `cooldown`。所以在 machine="single" 的
      階段把那些參數加進 config，告警數不會有任何變化 —— 而那看起來
      像是「等待機制沒有用」，其實是「等待機制沒有被接上」。
      第一次跑出來的 ③ 之後全部沒變化，數字是假的。

      所以 ③ 開始必須換成真正的 `HysteresisStateMachine`
      （machine="hyst" → use_baseline_machine=False）。

    另一個容易漏的：`smooth.per_feature` 會覆蓋 `smooth.default`，
    所以關閉平滑要把整塊換掉，只改 default 沒有用。
    """
    cfg = as_replay(dflt, kp)

    if not smooth:
        cfg["smooth"] = {"default": {"method": "none"}}

    sm = cfg.setdefault("state_machine", {})
    sm["enter_threshold"] = 0.15
    # 單閾值組沒有遲滯：進出用同一個值。（這一行對 machine="single"
    # 其實沒有作用，因為那支狀態機不讀它 —— 寫出來是為了讓 config
    # 本身能說明這一階是什麼，不要靠讀者去推。）
    sm["exit_threshold"] = 0.10 if machine == "hyst" else 0.15
    sm["t_enter"] = 1.0 if wait else 0.0
    sm["t_confirm"] = 5.0 if wait else 0.0
    sm["t_exit"] = 3.0 if wait else 0.0
    sm["cooldown"] = 30.0 if cooldown else 0.0

    cfg.setdefault("fusion", {})["enabled"] = fusion
    cfg.setdefault("fast_channel", {})["enabled"] = fast
    return cfg, machine == "single"


# 梯度：每一階只多加一個機制，而且全部 replay 同一份 dump，
# 所以床位 ROI 與選人結果在各階之間完全相同 —— 這是「降幅來自
# 判斷邏輯而不是前處理」這個結論成立的前提。
LADDER = [
    ("1", "單閾值 · 不平滑",
     dict(machine="single", smooth=False)),
    ("2", "＋中位數平滑 window 7",
     dict(machine="single", smooth=True)),
    ("3", "＋磁滯雙閾值 0.15/0.10",
     dict(machine="hyst", smooth=True)),
    ("4", "＋等待 1s 進入・5s 確認・3s 離開",
     dict(machine="hyst", smooth=True, wait=True)),
    ("5", "＋30 秒冷卻",
     dict(machine="hyst", smooth=True, wait=True, cooldown=True)),
    ("6", "＋融合層",
     dict(machine="hyst", smooth=True, wait=True, cooldown=True,
          fusion=True)),
    ("7", "DialySight 完整（＋快通道）",
     dict(machine="hyst", smooth=True, wait=True, cooldown=True,
          fusion=True, fast=True)),
]


def run_arm(cfg: dict, baseline_machine: bool, fps: float) -> dict:
    pipe = Pipeline(cfg, use_baseline_machine=baseline_machine,
                    enable_sink=False, fps_hint=fps)
    try:
        last_ts, frames = 0.0, 0
        for r in pipe.run(None):
            last_ts = r.obs.timestamp
            frames += 1
        summary = pipe.summary()
    finally:
        pipe.close()
    summary["frames"] = frames
    summary["last_ts"] = round(last_ts, 2)
    return summary


def clusters(events: list[dict], gap: float = CLUSTER_GAP_S) -> list[dict]:
    """把連續的告警分串 —— 用來重現比對文件裡的叢集 1–6。"""
    out: list[dict] = []
    for ev in sorted(events, key=lambda e: e["start"]):
        if out and ev["start"] - out[-1]["end"] <= gap:
            out[-1]["end"] = ev["start"]
            out[-1]["count"] += 1
            out[-1]["peak"] = max(out[-1]["peak"], ev["peak"])
        else:
            out.append({"start": ev["start"], "end": ev["start"],
                        "count": 1, "peak": ev["peak"]})
    for c in out:
        c["span"] = round(c["end"] - c["start"], 1)
    return out


def pct(from_n: int, to_n: int) -> str:
    if from_n <= 0:
        return "—"
    return f"{(from_n - to_n) / from_n * 100:.1f}%"


# ----------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True,
                    help="demo 影片用的那支來源 mp4")
    ap.add_argument("--reuse", action="store_true",
                    help="關鍵點 JSON 已存在就不重跑推論")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--backend", choices=["ultralytics", "hailo"],
                    default=None,
                    help="覆寫 config 的 inference.backend。"
                         "簡報那張梯度表是 hailo 產生的（① = 22）；"
                         "不帶這個參數會用 default.yaml 的 ultralytics（① = 19）。")
    ap.add_argument("--hef", default=None, help="搭配 --backend hailo")
    ap.add_argument("--cluster-gap", type=float, default=CLUSTER_GAP_S,
                    help="叢集判定的間隔秒數（預設 4.0，重現比對文件的分法）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = yaml.safe_load(
        (ROOT / "config" / "baseline.yaml").read_text(encoding="utf-8"))
    dflt_cfg = yaml.safe_load(
        (ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))

    fps = probe_fps(args.video)

    # -- 兩趟姿態推論 --------------------------------------------------
    kp_noroi = out_dir / "kp_noroi.json"
    kp_roi = out_dir / "kp_roi.json"
    n_noroi = dump_keypoints(args.video, ROOT / "config" / "baseline.yaml",
                             kp_noroi, args.reuse, args.backend, args.hef)
    n_roi = dump_keypoints(args.video, ROOT / "config" / "default.yaml",
                           kp_roi, args.reuse, args.backend, args.hef)
    if n_noroi != n_roi:
        print(f"[ablation] ⚠ 兩份 dump 影格數不同（{n_noroi} vs {n_roi}），"
              f"A 組與其他組的輸入長度不一致，比較時要註明")

    # ★ A vs A' 只有在兩份 dump 的**選人設定真的不同**時才有意義。
    #
    #   出貨設定 `default.yaml` 的 `subject.enabled` 是 false，而 baseline.yaml
    #   也沒有 subject 區塊 —— 於是兩份 dump 的選人行為完全相同，A 與 A'
    #   跑出一樣的數字（實測 22 對 22），而表上會寫成
    #   「A → A' | 床位 ROI | 22 → 22 | 0.0%」。
    #   那讀起來是「ROI 沒有貢獻」，但量到的其實是「這個比較是空的」。
    #   這是本專案第三次遇到同一類失效：**設定沒生效，而輸出長得像結論。**
    #
    #   順便擋另一個會讓比較真的失效的情況：兩份 dump 用不同模型或不同
    #   信心門檻。（實測踩到帳目版本：baseline.yaml 沒有 inference.hef，
    #   所以 provenance 把模型記成 None，雖然實際用的是同一個 HEF。）
    def _prov(p: Path) -> dict:
        return (json.loads(p.read_text(encoding="utf-8")).get("provenance")
                or {})

    pv_a, pv_b = _prov(kp_noroi), _prov(kp_roi)
    roi_comparable = bool(pv_a.get("subject_filter")) != bool(
        pv_b.get("subject_filter"))

    for key, what in (("backend", "推論後端"), ("conf", "信心門檻")):
        if pv_a.get(key) != pv_b.get(key):
            print(f"[ablation] ⚠ 兩份 dump 的{what}不同"
                  f"（{pv_a.get(key)} vs {pv_b.get(key)}）—— "
                  f"A 組與其他組不可比")
    if pv_a.get("model") != pv_b.get("model"):
        print(f"[ablation] 註：兩份 dump 記錄的模型不同"
              f"（{pv_a.get('model')} vs {pv_b.get('model')}）。"
              f"baseline.yaml 沒有 inference.hef 欄位時會記成 None，"
              f"實際用的仍是同一個 HEF —— 但請自己確認一次。")
    if not roi_comparable:
        print(f"[ablation] ⚠ 兩份 dump 的病人判別都是 "
              f"{bool(pv_a.get('subject_filter'))} —— "
              f"**A 與 A' 的比較是空的，不要當成 ROI 的貢獻**。")
        print(f"           出貨設定本來就把 subject.enabled 關著，"
              f"所以這一題在目前設定下量不到。梯度不受影響。")

    # -- 四組 ----------------------------------------------------------
    arms = [
        ("A",  "單閾值 · 無平滑 · 無 ROI", "baseline.yaml",
         as_replay(base_cfg, kp_noroi), True,  "none",     "無"),
        ("A'", "單閾值 · 無平滑 · 有 ROI", "baseline.yaml",
         as_replay(base_cfg, kp_roi),   True,  "none",     "有"),
        ("B",  "單閾值 · 有平滑 · 有 ROI", "default.yaml",
         as_replay(dflt_cfg, kp_roi),   True,  "median/7", "有"),
        ("C",  "DialySight 完整",         "default.yaml",
         as_replay(dflt_cfg, kp_roi),   False, "median/7", "有"),
    ]

    rows = []
    for tag, label, cfg_name, cfg, baseline_machine, smooth, roi in arms:
        print(f"[ablation] 跑 {tag}：{label}…", flush=True)
        s = run_arm(cfg, baseline_machine, fps)
        rows.append({
            "arm": tag, "label": label, "config": cfg_name,
            "keypoints": Path(cfg["inference"]["keypoints_json"]).name,
            "smoothing": smooth, "roi": roi,
            "state_machine": "single_threshold" if baseline_machine
                             else "hysteresis+fast",
            "frames": s["frames"], "duration_s": s["last_ts"],
            "alerts": s["alerts"], "alerts_slow": s["alerts_slow"],
            "alerts_fast": s["alerts_fast"],
            "dismissed_in_watching": s["dismissed_in_watching"],
            "_events": s["events"],
        })
        print(f"           → {s['alerts']} 次告警"
              f"（慢 {s['alerts_slow']} / 快 {s['alerts_fast']}）"
              f"，{s['frames']} 格 / {s['last_ts']}s")

    a_alerts = rows[0]["alerts"]
    for r in rows:
        r["reduction_vs_A_pct"] = pct(a_alerts, r["alerts"])

    # -- 梯度：一次只加一個機制 ----------------------------------------
    #
    # 這是簡報裡那張表。全部 replay kp_roi，所以 ROI 與選人固定。
    print("\n[ablation] 梯度（每階只多加一個機制，輸入完全相同）…",
          flush=True)
    lad: list[dict] = []
    for tag, label, flags in LADDER:
        cfg, bm = ladder_cfg(dflt_cfg, kp_roi, **flags)
        s = run_arm(cfg, bm, fps)
        lad.append({
            "step": tag, "label": label,
            "machine": "single_threshold" if bm else "hysteresis",
            "smoothing": "median/7" if flags.get("smooth") else "none",
            "wait": "有" if flags.get("wait") else "無",
            "cooldown": "30s" if flags.get("cooldown") else "無",
            "fusion": "開" if flags.get("fusion") else "關",
            "fast_channel": "開" if flags.get("fast") else "關",
            "alerts": s["alerts"], "alerts_slow": s["alerts_slow"],
            "alerts_fast": s["alerts_fast"],
            "_events": s["events"],
        })
        print(f"           {tag}. {label} → {s['alerts']} 次"
              f"（慢 {s['alerts_slow']} / 快 {s['alerts_fast']}）", flush=True)

    base_n = lad[0]["alerts"]
    for i, r in enumerate(lad):
        r["vs_step1_pct"] = pct(base_n, r["alerts"])
        r["delta"] = 0 if i == 0 else r["alerts"] - lad[i - 1]["alerts"]

    lad_csv = out_dir / "ladder.csv"
    lad_fields = ["step", "label", "machine", "smoothing", "wait",
                  "cooldown", "fusion", "fast_channel", "alerts",
                  "alerts_slow", "alerts_fast", "vs_step1_pct", "delta"]
    with open(lad_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=lad_fields)
        w.writeheader()
        for r in lad:
            w.writerow({k: r[k] for k in lad_fields})

    # -- CSV -----------------------------------------------------------
    csv_path = out_dir / "ablation.csv"
    fields = ["arm", "label", "config", "keypoints", "smoothing", "roi",
              "state_machine", "frames", "duration_s", "alerts",
              "alerts_slow", "alerts_fast", "dismissed_in_watching",
              "reduction_vs_A_pct"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})

    # -- Markdown ------------------------------------------------------
    by = {r["arm"]: r for r in rows}
    md = [
        "# 實驗一 + 消融結果",
        "",
        f"- 來源影片：`{args.video}`",
        f"- FPS：{fps:g}",
        f"- 推論後端：{args.backend or '（依 config）'}",
        f"- 關鍵點：`{kp_noroi.name}`（{n_noroi} 格）、"
        f"`{kp_roi.name}`（{n_roi} 格）",
        "- A'/B/C 吃同一份關鍵點，逐格相同；A 因為 subject 設定不同，"
        "選人結果不同，所以另外 dump 一份",
        "",
        "## 四組結果",
        "",
        "| 組別 | 設定 | 平滑 | 床位 ROI | 狀態機 | 告警數 | 慢 | 快 | vs A 降幅 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['arm']} | {r['label']} | {r['smoothing']} | {r['roi']} | "
            f"{r['state_machine']} | **{r['alerts']}** | {r['alerts_slow']} | "
            f"{r['alerts_fast']} | {r['reduction_vs_A_pct']} |")

    md += ["", "## 降幅拆解", "",
           "| 區段 | 差的是什麼 | 告警數變化 | 貢獻 |", "|---|---|---|---|"]
    segments = [("A'", "B", "中位數濾波 window 7"),
                ("B", "C", "遲滯 + 確認時間 + 冷卻 + 快通道")]
    if roi_comparable:
        segments.insert(0, ("A", "A'", "床位 ROI"))
    for lo, hi, what in segments:
        md.append(f"| {lo} → {hi} | {what} | "
                  f"{by[lo]['alerts']} → {by[hi]['alerts']} | "
                  f"{pct(by[lo]['alerts'], by[hi]['alerts'])} |")
    md.append(f"| **A → C** | **全部** | "
              f"**{by['A']['alerts']} → {by['C']['alerts']}** | "
              f"**{pct(by['A']['alerts'], by['C']['alerts'])}** |")
    if not roi_comparable:
        md += ["",
               f"⚠️ **A 與 A' 的比較是空的，上表刻意不列。** 兩份關鍵點的病人判別"
               f"都是 `{bool(pv_a.get('subject_filter'))}`（出貨設定把 "
               f"`subject.enabled` 關著），所以兩組的選人行為完全相同，"
               f"實測也同為 {by['A']['alerts']} 次。那不是「ROI 沒有貢獻」，"
               f"而是這個設定下量不到 ROI 的貢獻。",
               "",
               "ROI 在梯度（下一節）裡是**固定**的 —— 全部 replay 同一份關鍵點 —— "
               "所以梯度的結論「降幅來自平滑與等待」不依賴這一題。"]

    md += ["", "## 梯度 —— 每階只多加一個機制", "",
           "全部 replay `" + kp_roi.name + "`，所以床位 ROI 與選人結果"
           "在各階之間完全相同。", "",
           "| 階 | 設定 | 狀態機 | 告警 | 對①降幅 | 本階增量 |",
           "|---|---|---|---|---|---|"]
    for r in lad:
        d = r["delta"]
        dtxt = "—" if r["step"] == "1" else (f"**{d:+d}**" if d else "0")
        md.append(f"| {r['step']} | {r['label']} | {r['machine']} | "
                  f"**{r['alerts']}** | {r['vs_step1_pct']} | {dtxt} |")
    md += ["",
           "⚠️ `SingleThresholdStateMachine` 只吃閾值，不理 `t_enter` /"
           " `t_confirm` / `cooldown`。所以第 3 階起換成"
           " `HysteresisStateMachine` —— 否則加了參數也不會有變化，"
           "而那會看起來像「等待機制沒有用」。", ""]
    md += ["## A 組告警叢集（對應比對文件的叢集 1–6）", "",
           f"相鄰間隔 < {args.cluster_gap:g} 秒算同一串。", "",
           "| # | 區間 (s) | 長度 (s) | 次數 | 峰值 |", "|---|---|---|---|---|"]
    for i, c in enumerate(clusters(by["A"]["_events"], args.cluster_gap), 1):
        md.append(f"| {i} | {c['start']:.1f}–{c['end']:.1f} | {c['span']:.1f} "
                  f"| {c['count']} | {c['peak']:.4f} |")

    md += ["", "## C 組（DialySight）事件清單", "",
           "| 通道 | 起點 (s) | 結束 (s) | 長度 (s) | 峰值 |",
           "|---|---|---|---|---|"]
    for e in by["C"]["_events"]:
        end = "—" if e["end"] is None else f"{e['end']:.1f}"
        dur = "—" if e["duration"] is None else f"{e['duration']:.1f}"
        md.append(f"| {e['channel']} | {e['start']:.1f} | {end} | {dur} "
                  f"| {e['peak']:.4f} |")

    md_path = out_dir / "ablation.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print()
    print("\n".join(md[6:]))
    print()
    print(f"✓ {csv_path}")
    print(f"✓ {lad_csv}")
    print(f"✓ {md_path}")
    print(f"✓ 關鍵點保留在 {kp_noroi} / {kp_roi}（重現用，不要進 git）")


if __name__ == "__main__":
    main()
