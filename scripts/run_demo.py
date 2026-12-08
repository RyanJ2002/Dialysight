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

    # ★ 開跑前的全盲預檢。放在這裡而不是跑到一半才喊 ——
    #   上台前還有時間改，跑到一半就只能看著它瞎。
    #
    #   具體的失效模式（量過的）：病人判別的臥姿條件假設床橫過畫面。
    #   床在畫面上是縱向時（直式機位），躺著的病人肩→髖向量接近垂直，
    #   被判成站著而排除 —— clip3 實測軀幹傾角中位 79.2°，100% 影格
    #   超過 45° 門檻，連病人一起濾掉。
    #   然後：沒人被選中 → 關鍵點全無效 → 基準線建不起來 → 沒有告警、
    #   沒有錯誤訊息，畫面照跑。在台上不會知道。
    _subj = cfg.get("subject", {}) or {}
    if _subj.get("enabled") and _subj.get("require_lying", True):
        print("\n" + "!" * 68)
        print("⚠ subject.enabled=true 且 require_lying=true")
        print("  臥姿判定與機位相依。若床的長軸在畫面上接近垂直，")
        print("  躺著的病人會被判成站著而被排除 —— 系統會安靜地全盲。")
        print("  現場機位若是那樣，請加上 require_lying: false（判別改由 ROI 承擔）。")
        print("  判斷方法：看下面的『基準線』有沒有在 duration_s 內建立。")
        print("!" * 68 + "\n", flush=True)

    layout = layout_from_config(cfg)
    renderer = DemoRenderer(
        layout=layout,
        thresholds=thresholds_from_config(cfg),
        primary_feature=cfg["features"]["enabled"][0],
        # 面板要同時顯示「選定的取樣率」與「牆鐘算繪速率」，否則離線
        # 算繪出來的畫面會寫著 22 FPS，和「每床節流到 10 FPS」打架。
        input_fps=(cfg.get("inference") or {}).get("target_fps"),
    )

    fps = probe_fps(args.video)
    pipe = Pipeline(
        cfg,
        use_baseline_machine=args.baseline_machine,
        enable_sink=not args.no_sink,
        fps_hint=fps,
    )

    import cv2
    # ★ 輸出影片的幀率要用**節流後的有效幀率**，不是原片的幀率。
    #
    #   管線節流到 inference.target_fps 之後，300.6 秒的素材只會產出
    #   3007 格。用原片的 30 fps 寫出去，那 3007 格變成一支 100.2 秒的
    #   影片 —— **播放速度三倍快，而且畫面上的時間軸對不回原片**。
    #   不會報錯，只是看起來怪，而從這支檔案抽「第 280 秒」會直接失敗。
    #
    #   這和 dump_keypoints 踩過的是同一類錯（節流後的 dump 仍寫原生
    #   fps，78 秒的片在報表上變成 26 秒）。節流之後，任何「每秒幾格」
    #   的欄位都要重新問一次它指的是哪一種秒。
    out_fps = float((cfg.get("inference") or {}).get("target_fps") or 0) or fps
    if args.out and abs(out_fps - fps) > 0.01:
        print(f"[run_demo] 輸出幀率用節流後的 {out_fps:g} fps"
              f"（原片 {fps:g}）—— 這樣影片長度才等於素材長度", flush=True)
    writer = make_writer(args.out, out_fps, layout) if args.out else None
    preview = (PreviewWindow("DialySight", layout.width, layout.height)
               if args.show else None)
    color_cfg = pipe.color_cfg if pipe.color_enabled else None
    last_ts = 0.0

    # 執行中的全盲偵測。基準線應該在 duration_s 內建立；拖到兩倍還沒建起來，
    # 就是選不到人（或關鍵點全無效），所有後續的「沒有告警」都是空的。
    _blind_s = 2.0 * float(cfg.get("baseline", {}).get("duration_s", 30.0))
    _warned_blind = False
    _n_frames = _n_subject = 0

    try:
        for result in pipe.run(args.video):
            last_ts = result.obs.timestamp

            _n_frames += 1
            if result.obs.meta.get("subject_found"):
                _n_subject += 1
            if (not _warned_blind and not result.baseline_ready
                    and last_ts > _blind_s):
                _warned_blind = True
                pct = 100.0 * _n_subject / max(1, _n_frames)
                print("\n" + "!" * 68, flush=True)
                print(f"✗ 已跑 {last_ts:.0f} 秒，基準線仍未建立"
                      f"（應在 {_blind_s / 2:.0f} 秒內）", flush=True)
                print(f"  選到病人的影格只有 {_n_subject}／{_n_frames}"
                      f"（{pct:.1f}%）", flush=True)
                print("  → 之後的「沒有告警」都是空的，不是「沒有異常」。", flush=True)
                if (cfg.get("subject", {}) or {}).get("require_lying", True) \
                        and (cfg.get("subject", {}) or {}).get("enabled"):
                    print("  → 最可能的原因是臥姿判定。試 require_lying: false。",
                          flush=True)
                print("!" * 68 + "\n", flush=True)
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
