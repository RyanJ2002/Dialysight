#!/usr/bin/env python3
"""
跑完整管線並輸出 demo 影片。

用法：
    # 即時預覽
    python scripts/run_demo.py --video data/clips/clip_03.mp4 --show

    # 輸出影片（三分鐘 demo 的素材）
    python scripts/run_demo.py --video data/clips/clip_03.mp4 \
                               --out results/clip_03_demo.mp4

    # 用對照組設定跑一次
    python scripts/run_demo.py --video data/clips/clip_02.mp4 \
                               --config config/baseline.yaml \
                               --out results/clip_02_baseline.mp4

    # 不要寫事件檔（單純看畫面時用）
    python scripts/run_demo.py --video <影片> --show --no-sink

★ 預設會把事件寫到 config 的 sink.jsonl 指定的路徑。
  那個檔案就是「影像不出床邊」的證據 —— 跑完打開來看，
  裡面只有文字與數字，沒有任何可還原畫面的東西。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import Pipeline
from src.report import session_report
from src.visualize import (DemoRenderer, PreviewWindow, layout_from_config,
                           make_writer, thresholds_from_config)

# Windows 的繁中主控台預設 cp950，而這支腳本會印 ✓ ✗ ★ 之類的符號。
# 輸出被 pipe 或重導向時 Python 改用系統編碼 → UnicodeEncodeError，
# 而且只在被別的程式接走時才炸，直接在主控台跑看不出來。
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def probe_fps(video: str) -> float:
    """讀影片的實際 FPS。

    ★ 這個值會傳給 Pipeline，用來換算舊版 config 的 baseline.n_frames，
      以及顏色模組的基準影格數。拿錯會讓基準線建立在錯的時間長度上。
    """
    import cv2
    src = int(video) if str(video).isdigit() else video
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    if not (1.0 <= fps <= 240.0):          # 攝影機常常回報 0 或荒謬值
        print(f"[run_demo] 影片未回報合理 FPS（{fps}），改用 30.0")
        fps = 30.0
    return float(fps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--out", help="輸出 mp4 路徑")
    ap.add_argument("--show", action="store_true", help="即時預覽視窗")
    ap.add_argument("--report", help="輸出事件紀錄 markdown")
    ap.add_argument("--baseline-machine", action="store_true",
                    help="強制使用單閾值狀態機（對照組）")
    ap.add_argument("--no-sink", action="store_true",
                    help="不要寫事件檔／不送護理站")
    # 沒有這兩個參數的話，唯一用 UGen300 的方法是去改 config/default.yaml ——
    # 而那份 config 預設 ultralytics，所以 demo 會安靜地跑在 CPU 上。
    ap.add_argument("--backend", choices=["ultralytics", "hailo", "replay"],
                    default=None, help="覆寫 config 的 inference.backend")
    ap.add_argument("--hef", default=None,
                    help="搭配 --backend hailo，指定 HEF 路徑")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.backend:
        cfg["inference"]["backend"] = args.backend
    if args.hef:
        cfg["inference"]["hef"] = args.hef
    print(f"後端：{cfg['inference']['backend']}", flush=True)

    layout = layout_from_config(cfg)
    renderer = DemoRenderer(
        layout=layout,
        thresholds=thresholds_from_config(cfg),
        primary_feature=cfg["features"]["enabled"][0],
    )

    fps = probe_fps(args.video)
    pipe = Pipeline(
        cfg,
        use_baseline_machine=args.baseline_machine,
        enable_sink=not args.no_sink,
        fps_hint=fps,
    )

    import cv2
    writer = make_writer(args.out, fps, layout) if args.out else None
    preview = (PreviewWindow("DialySight", layout.width, layout.height)
               if args.show else None)
    color_cfg = pipe.color_cfg if pipe.color_enabled else None
    last_ts = 0.0

    try:
        for result in pipe.run(args.video):
            last_ts = result.obs.timestamp
            canvas = renderer.render(
                result.obs,
                result.display_features,     # 偏離量 + 滲血訊號
                result.state,
                result.new_event,
                result.obs.timestamp,
                color_cfg=color_cfg,
                baseline_progress=result.baseline_progress,
                baseline_ready=result.baseline_ready,
                fusion=result.fusion,
                fast_event=result.fast_event,
                fast_verifying=result.fast_verifying,
            )
            if writer:
                writer.write(canvas)
            if preview is not None:
                preview.show(canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("l"), ord("L")):
                    renderer.toggle_language()
                if key == ord("q"):
                    break
    finally:
        if writer:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    summary = pipe.summary()        # ★ 先取 summary，close() 之後 sink 統計就沒了
    pipe.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    sink_cfg = cfg.get("sink", {})
    if not args.no_sink and sink_cfg.get("jsonl"):
        path = str(sink_cfg["jsonl"]).replace("{bed}", pipe.bed_id)
        print(f"\n✓ 事件輸出 → {path}（打開來看：裡面沒有任何影像）")

    if args.report:
        events = pipe.machine.confirmed_events()
        if pipe.fast is not None:
            events = sorted(events + pipe.fast.confirmed_events(),
                            key=lambda e: e.start_time)
        text = session_report(
            events, last_ts,
            bed_label=cfg.get("visualize", {}).get("bed_label", "Bed 07"),
        )
        Path(args.report).write_text(text, encoding="utf-8")
        print(f"✓ 事件紀錄 → {args.report}")


if __name__ == "__main__":
    main()
