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
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.backend:
        cfg["inference"]["backend"] = args.backend
    if args.hef:
        cfg["inference"]["hef"] = args.hef
    print(f"後端：{cfg['inference']['backend']}", flush=True)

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

    out_path.write_text(
        json.dumps({"video_path": args.video, "fps": fps,
                    "provenance": provenance, "frames": frames},
                   ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"✓ {len(frames)} frames → {args.out}")
    print(f"  產生者：{provenance.get('backend')} · "
          f"{provenance.get('model')} · conf {provenance.get('conf')}")


if __name__ == "__main__":
    main()
