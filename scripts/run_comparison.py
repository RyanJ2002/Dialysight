#!/usr/bin/env python3
"""Render a frame-aligned, same-video comparison of two public Pipelines."""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import zip_longest
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import Pipeline
from src.visualize import (ComparisonRenderer, DemoRenderer, LayoutConfig,
                           PreviewWindow)

# Windows 的繁中主控台預設 cp950，而這支腳本會印 ✓ ✗ ★ 之類的符號。
# 輸出被 pipe 或重導向時 Python 改用系統編碼 → UnicodeEncodeError，
# 而且只在被別的程式接走時才炸，直接在主控台跑看不出來。
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def probe_video(video: str) -> tuple[float, int]:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return (float(fps) if 1.0 <= fps <= 240.0 else 30.0), total


def probe_fps(video: str) -> float:
    return probe_video(video)[0]


def renderer_for(cfg: dict, theme: str | None = None) -> DemoRenderer:
    layout = LayoutConfig(**{
        key: value for key, value in cfg.get("visualize", {}).items()
        if key in LayoutConfig.__dataclass_fields__
    })
    if theme:
        layout.theme = theme
    return DemoRenderer(
        layout=layout,
        thresholds={
            "enter": cfg["state_machine"]["enter_threshold"],
            "exit": cfg["state_machine"]["exit_threshold"],
        },
        primary_feature=cfg["features"]["enabled"][0],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--baseline-config", default="config/baseline.yaml")
    parser.add_argument("--ours-config", default="config/default.yaml")
    parser.add_argument("--out", help="Output MP4 path")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--theme", choices=["light", "day", "dim", "night"],
                        default=None,
                        help="畫面色票，覆蓋 config 的 visualize.theme。"
                             "light 是白底版，給投影片用。")
    parser.add_argument("--keypoints", help=(
        "Replay both pipelines from one keypoint dump "
        "(scripts/dump_keypoints.py). Strongly preferred: without it this "
        "script runs pose inference twice over the clip, which is slow and "
        "lets the two sides see different keypoints -- the comparison is "
        "about the temporal layer, so both sides must get identical input."))
    args = parser.parse_args()
    if not args.out and not args.show:
        parser.error("Use --out, --show, or both")

    baseline_cfg = yaml.safe_load(
        Path(args.baseline_config).read_text(encoding="utf-8"))
    ours_cfg = yaml.safe_load(
        Path(args.ours_config).read_text(encoding="utf-8"))

    if args.keypoints:
        if not Path(args.keypoints).is_file():
            raise SystemExit(f"Keypoint dump not found: {args.keypoints}")
        for cfg in (baseline_cfg, ours_cfg):
            cfg["inference"] = {"backend": "replay",
                                "keypoints_json": args.keypoints}
        print(f"Replaying both sides from {args.keypoints}", flush=True)

    fps, total = probe_video(args.video)
    if args.keypoints:
        try:
            total = len(json.loads(
                Path(args.keypoints).read_text(encoding="utf-8"))["frames"])
        except Exception:
            pass
    baseline = Pipeline(baseline_cfg, use_baseline_machine=True,
                        enable_sink=False, fps_hint=fps)
    ours = Pipeline(ours_cfg, use_baseline_machine=False,
                    enable_sink=False, fps_hint=fps)
    comparison = ComparisonRenderer(renderer_for(baseline_cfg, args.theme),
                                    renderer_for(ours_cfg, args.theme))

    # ★ 輸出影片的幀率要用**有效**幀率，不是原片幀率。
    #
    #   節流到 10 FPS 之後，300.6 秒的素材只產出 3007 格。用原片的 30 fps
    #   寫出去 → 一支 100.2 秒的三倍速影片，而且畫面上的治療時間對不回
    #   影片時間軸。run_demo.py 踩過同一個，已修。
    #
    #   來源的優先順序刻意是這樣：
    #     1. dump 自己記的 fps —— dump_keypoints 寫的是**有效**幀率
    #        （它也踩過同一個坑，78 秒的片曾被算成 26 秒），所以這是
    #        最可信的一手資料
    #     2. ours_config 的 inference.target_fps
    #     3. 原片幀率（沒有節流時這就是對的）
    out_fps = fps
    if args.keypoints:
        try:
            d = json.loads(Path(args.keypoints).read_text(encoding="utf-8"))
            out_fps = float(d.get("fps") or 0) or fps
        except Exception:
            pass
    else:
        out_fps = float(
            (ours_cfg.get("inference") or {}).get("target_fps") or 0) or fps
    if abs(out_fps - fps) > 0.01:
        print(f"Writing at the effective {out_fps:g} fps "
              f"(source {fps:g}) so the file length matches the footage",
              flush=True)
    print(f"Output {comparison.width}x{comparison.height} @ {out_fps:.2f} fps",
          flush=True)
    preview = (PreviewWindow("DialySight comparison",
                             comparison.width, comparison.height)
               if args.show else None)
    writer = None
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                                 out_fps, (comparison.width, comparison.height))
        if not writer.isOpened():
            baseline.close()
            ours.close()
            raise RuntimeError(f"Cannot write video: {out}")

    # Rendering two panels per frame runs at roughly 30 fps, so a five-minute
    # clip takes several minutes with nothing to look at. Print progress:
    # silence is indistinguishable from a hang, and was read as one.
    t0 = time.monotonic()
    done = 0

    try:
        for base_result, ours_result in zip_longest(
                baseline.run(args.video), ours.run(args.video)):
            if base_result is None or ours_result is None:
                raise RuntimeError("Pipeline streams have different frame counts")
            if base_result.obs.frame_idx != ours_result.obs.frame_idx:
                raise RuntimeError("Pipeline frame indices are not aligned")
            if abs(base_result.obs.timestamp - ours_result.obs.timestamp) > 1e-3:
                raise RuntimeError("Pipeline timestamps are not aligned")
            frame = comparison.render(base_result, ours_result)
            if writer is not None:
                writer.write(frame)
            if preview is not None:
                preview.show(frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            done += 1
            if done % 100 == 0:
                rate = done / max(1e-6, time.monotonic() - t0)
                eta = ((total - done) / rate) if total and rate else 0.0
                bar = f" ({done * 100 // total}%)" if total else ""
                print(f"  {done}{bar}  {rate:.1f} fps"
                      + (f"  ETA {int(eta // 60)}m{int(eta % 60):02d}s"
                         if eta > 0 else ""),
                      flush=True)
        base_summary = baseline.summary()
        ours_summary = ours.summary()
        from_summary = {
            "baseline_alerts": base_summary["alerts"],
            "ours_alerts": ours_summary["alerts"],
            "ours_alerts_slow": ours_summary["alerts_slow"],
            "ours_alerts_fast": ours_summary["alerts_fast"],
        }
        print(json.dumps(from_summary, indent=2))

        # The counters burnt into the video and the pipeline summaries are
        # computed independently, so a mismatch means the video shows numbers
        # the experiment does not support. Catch that here, not in review.
        on_screen = {"baseline_alerts": comparison.baseline_alerts,
                     "ours_alerts": comparison.ours_alerts,
                     "ours_alerts_slow": ours_summary["alerts_slow"],
                     "ours_alerts_fast": ours_summary["alerts_fast"]}
        if on_screen != from_summary:
            print("\nWARNING: on-screen counters disagree with the pipeline "
                  "summaries -- do not use this video.")
            print(f"  on screen: {on_screen}")
            print(f"  summaries: {from_summary}")
        else:
            reduction = (100.0 * (from_summary["baseline_alerts"]
                                  - from_summary["ours_alerts"])
                         / from_summary["baseline_alerts"]
                         if from_summary["baseline_alerts"] else 0.0)
            print(f"\nOn-screen counters match the summaries. "
                  f"Reduction {reduction:.1f}%.")
    finally:
        if writer is not None:
            writer.release()
        if preview is not None:
            preview.close()
        baseline.close()
        ours.close()


if __name__ == "__main__":
    main()
