#!/usr/bin/env python3
"""
把影片離線轉成關鍵點 JSON。

★ 開發時優先做這一步。之後調時序層參數時不用重跑推論，
  迭代速度差一個量級。

用法：
    python scripts/dump_keypoints.py --video data/clips/clip_03.mp4 \
                                     --out data/clips/clip_03.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.base import make_backend

# Windows 的繁中主控台預設 cp950，而這支腳本會印 ✓ ✗ ★ 之類的符號。
# 輸出被 pipe 或重導向時 Python 改用系統編碼 → UnicodeEncodeError，
# 而且只在被別的程式接走時才炸，直接在主控台跑看不出來。
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--backend", choices=["ultralytics", "hailo"], default=None,
                    help="覆寫 config 的 inference.backend。"
                         "等價驗證要用這個，不要另外開一份 config："
                         "兩次 dump 必須只差這一行，多一份 config 就會悄悄差第二個地方。")
    ap.add_argument("--hef", default=None,
                    help="搭配 --backend hailo，指定 HEF 路徑")
    # ★ 病人判別要能從指令覆寫，不要逼人去改 config。
    #   選人發生在**推論當下**（dump 裡只剩被選中那個人的關鍵點），
    #   所以這個開關必須在產生 dump 時就決定，replay 階段改不了。
    #   手改 config 的失敗模式很具體：改完之後若又覆蓋了 default.yaml，
    #   改動就不見了，而輸出只是安靜地印 subject.enabled=False。
    ap.add_argument("--subject", dest="subject", action="store_true",
                    default=None, help="強制開啟病人判別（覆寫 config）")
    ap.add_argument("--no-subject", dest="subject", action="store_false",
                    help="強制關閉病人判別（覆寫 config）")
    # 臥姿判定假設床橫過畫面。床在畫面上是縱向時（直式機位），躺著的病人
    # 肩→髖向量接近垂直 → 被判成站著。clip3 實測軀幹傾角中位 79.2°，
    # 100% 影格超過 45° 門檻，於是連病人一起被排除。
    # 那個機位下軀幹方向無法區分病人與站立者（站著的人也是垂直的），
    # 所以判別只能靠 ROI。這個開關就是為了那種機位。
    ap.add_argument("--no-lying", dest="lying", action="store_false",
                    default=None,
                    help="關閉臥姿判定，只用 ROI 判別（床在畫面上縱向時需要）")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.backend:
        cfg["inference"]["backend"] = args.backend
    if args.hef:
        cfg["inference"]["hef"] = args.hef
    if args.subject is not None:
        cfg.setdefault("subject", {})["enabled"] = bool(args.subject)
    if args.lying is not None:
        cfg.setdefault("subject", {})["require_lying"] = bool(args.lying)
    print(f"後端：{cfg['inference']['backend']}"
          f"　病人判別：{bool(cfg.get('subject', {}).get('enabled'))}", flush=True)

    # ★ 全片推論要跑好幾分鐘，所以輸出路徑在開跑前就要確認寫得進去。
    #   原本是跑完 9000 格才在 write_text 那行炸 FileNotFoundError，
    #   整趟結果直接丟掉 —— 路徑問題要在第一秒失敗，不是最後一秒。
    out_path = Path(args.out)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as probe:
            probe.write("")
    except OSError as e:
        raise SystemExit(f"輸出路徑寫不進去：{out_path}\n  {e}")

    import cv2
    if not Path(args.video).is_file():
        raise SystemExit(f"找不到影片：{args.video}")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"開不了影片：{args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    print(f"影片：{args.video}  {fps:.2f} fps"
          + (f"  {total} 格" if total else ""), flush=True)

    frames = []
    provenance: dict = {}
    with make_backend(cfg) as backend:
        for obs in backend.stream(args.video):
            # ★ 記下這份 dump 是誰產生的。
            #
            #   沒有這段，檔案本身看不出是 CPU 還是 Hailo 跑的 ——
            #   而等價驗證的整個結論是「兩個後端產出同一批事件」。
            #   其中一份搞錯後端的話，比較會安靜地變成「CPU 對 CPU」，
            #   沒有任何東西會提醒你。
            if not provenance:
                provenance = {
                    "backend": obs.meta.get("backend"),
                    "model": cfg["inference"].get(
                        "hef" if obs.meta.get("backend") == "hailo" else "model"),
                    "conf": cfg["inference"].get("conf"),
                    "subject_filter": bool(obs.meta.get("subject_filter", False)),
                }
                for k in ("cls_sigmoid", "dfl_softmax"):
                    if obs.meta.get(k) is not None:
                        provenance[k] = obs.meta[k]
            rec = {
                "frame_idx": obs.frame_idx,
                "timestamp": round(obs.timestamp, 4),
                "keypoints": [
                    [round(k.x, 5), round(k.y, 5), round(k.confidence, 4)]
                    for k in obs.keypoints
                ],
            }
            # 選人的結果要跟著存，不然 replay 重跑時原因分類器拿不到資訊
            # （選人發生在 dump 當下，JSON 裡只剩選中那個人的關鍵點）。
            # 三個整數加一個布林，體積可忽略。舊的 dump 沒有這個欄位 →
            # cause 會回 unknown，而不是誤判成「沒有人」。
            if obs.meta.get("n_detected") is not None:
                rec["subject"] = [int(obs.meta["n_detected"]),
                                  int(obs.meta["n_passed"]),
                                  int(obs.meta.get("n_out_of_roi", 0)),
                                  int(obs.meta.get("n_not_lying", 0)),
                                  bool(obs.meta.get("subject_filter", False))]
            frames.append(rec)
            if obs.frame_idx % 100 == 0:
                pct = f" ({obs.frame_idx*100//total}%)" if total else ""
                print(f"  {obs.frame_idx} frames...{pct}", flush=True)

    # ★ dump 裡的 fps 必須是這批影格的**有效**幀率，不是影片的原生幀率。
    #
    #   輸入節流（inference.target_fps）開啟後，78 秒 / 2339 格的片會變成
    #   780 格 —— 但時間戳仍然橫跨 78 秒。若把原生 30 fps 寫進去，下游
    #   拿 780 ÷ 30 就算出「26 秒」，而那支片明明是 78 秒。
    #   實際踩過：clip3 在報表上從 78.0 秒變成 26.0 秒。
    #
    #   有效幀率由時間戳自己算，所以節流與否都對。source_fps 另外留著，
    #   因為「這批關鍵點取自 30 fps 的素材」本身是要記的事實。
    eff = fps
    if len(frames) >= 2:
        span = frames[-1]["timestamp"] - frames[0]["timestamp"]
        if span > 0:
            eff = round(len(frames) / span, 4)
    provenance["source_fps"] = round(float(fps), 4)
    provenance["target_fps"] = cfg["inference"].get("target_fps")

    out_path.write_text(
        json.dumps({"video_path": args.video, "fps": eff,
                    "source_fps": round(float(fps), 4),
                    "provenance": provenance, "frames": frames},
                   ensure_ascii=False),
        encoding="utf-8",
    )
    if abs(eff - fps) > 0.05:
        print(f"  （節流生效：原生 {fps:.2f} fps → 有效 {eff:.2f} fps）")
    print(f"✓ {len(frames)} frames → {args.out}")
    print(f"  產生者：{provenance.get('backend')} · "
          f"{provenance.get('model')} · conf {provenance.get('conf')}")


if __name__ == "__main__":
    main()
