#!/usr/bin/env python3
# 多床現場 demo：一次讀多支影片當成不同床位，全部共用同一張 UGen300。
#
#   python scripts/demo_multibed.py                       預設 4 床，其中 2 床開即時視窗
#   python scripts/demo_multibed.py --backend replay      不用卡：重播 results/clips 的關鍵點
#   python scripts/demo_multibed.py --beds "Bed01=clip1_drift:show,Bed02=clip5_quiet"
#
# ★ 為什麼不是開好幾個 run_demo.py：
#   卡一次只給一個行程，第二個行程開卡會拿到 HAILO_OUT_OF_PHYSICAL_DEVICES(74)。
#   出貨架構本來就是「一個行程、每床一條執行緒、共用一個 VDevice」
#   （config 的 share_device / share_model），這支照同樣的方式跑，
#   差別只是每一床用自己的床號把事件送到護理站，指定的床另外開即時視窗。
#
# ★ 量測路徑沒有動：每一床就是一條原樣的 Pipeline。這支只負責開執行緒、
#   配床號、把畫面顯示出來。
#
# 視窗裡按 Q 全部結束、L 切換中英文、N 切換色票。
# 影片各自播完就送出「治療結束」；全部結束後行程退出、卡釋放，護理站才能用 LLM。

from __future__ import annotations

import argparse
import copy
import json
import socket
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DEFAULT_BEDS = ("Bed01=clip1_drift:show,Bed02=clip2_blanket:show,"
                "Bed03=clip5_quiet:show,Bed04=clip4_lowlight:show")


def grid_canvas(frames: list, cell_w: int, cell_h: int, cols: int = 2):
    # 把幾床的畫面拼成一張（每列 cols 格）。還沒有畫面的床留黑。
    import cv2
    import numpy as np
    rows = (len(frames) + cols - 1) // cols
    out = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
    for i, f in enumerate(frames):
        if f is None:
            continue
        r, c = divmod(i, cols)
        out[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = cv2.resize(
            f, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
    return out


def parse_beds(spec: str) -> list[dict]:
    # "Bed01=clip1_drift:show,Bed02=clip5_quiet" → [{bed, clip, show}]
    out, seen = [], set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"--beds 的寫法是 床號=影片[:show]，看不懂「{part}」")
        bed, rest = part.split("=", 1)
        show = rest.endswith(":show")
        clip = rest[:-5] if show else rest
        bed = bed.strip()
        if bed in seen:
            raise SystemExit(f"--beds 裡 {bed} 出現兩次。每一床的床號要不一樣")
        seen.add(bed)
        out.append({"bed": bed, "clip": clip.strip(), "show": show})
    if not out:
        raise SystemExit("--beds 是空的")
    return out


def bed_label(bed: str) -> str:
    # Bed01 → Bed 01（跟護理站畫面的寫法一致）
    i = len(bed.rstrip("0123456789"))
    return f"{bed[:i]} {bed[i:]}" if 0 < i < len(bed) else bed


def find_video(clips_dir: Path, clip: str) -> Path | None:
    p = Path(clip)
    if p.is_file():
        return p
    for ext in ("", ".mp4", ".mov", ".avi", ".mkv"):
        q = clips_dir / (clip + ext)
        if q.is_file():
            return q
    return None


def find_dump(dumps_dir: Path, clip: str) -> Path | None:
    # 重播用：results/clips/*.json 裡記著它是從哪一支影片 dump 出來的
    stem = Path(clip).stem
    for f in sorted(dumps_dir.glob("*.json")):
        try:
            head = f.read_text(encoding="utf-8")[:400]
        except OSError:
            continue
        if f'{stem}.' in head.replace("\\\\", "/").replace("\\", "/"):
            return f
    return None


def probe_fps(video) -> float:
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    return float(fps) if 1.0 <= fps <= 240.0 else 30.0


def station_up(cfg: dict) -> tuple[bool, str]:
    # 只做 TCP 連線，不送任何東西，不會在護理站留下假事件
    url = (cfg.get("sink") or {}).get("http")
    if not url:
        return True, ""
    u = urlparse(url)
    try:
        with socket.create_connection((u.hostname, u.port or 80), timeout=2.0):
            return True, url
    except OSError:
        return False, url


class Bed(threading.Thread):
    def __init__(self, spec: dict, cfg: dict, source, fps: float, speed: float,
                 stop: threading.Event, theme: str | None):
        super().__init__(daemon=True, name=spec["bed"])
        self.spec, self.cfg, self.source = spec, cfg, source
        self.fps, self.speed, self.stop, self.theme = fps, speed, stop, theme
        self.state = "starting"
        self.error: str | None = None
        self.frames = 0
        self.video_s = 0.0
        self.summary: dict | None = None
        self.link: dict | None = None
        self.canvas = None                 # 最新一格畫面，主執行緒拿去顯示
        self.keys: list[str] = []          # 主執行緒按到的鍵，交給這條執行緒處理
        self.lock = threading.Lock()

    def run(self) -> None:
        from src.pipeline import Pipeline
        from src.sink import station_link
        pipe = renderer = None
        try:
            pipe = Pipeline(self.cfg, enable_sink=True, fps_hint=self.fps)
            if self.spec["show"]:
                from src.visualize import (DemoRenderer, layout_from_config,
                                           thresholds_from_config)
                layout = layout_from_config(self.cfg)
                if self.theme:
                    layout.theme = self.theme
                renderer = DemoRenderer(
                    layout=layout, thresholds=thresholds_from_config(self.cfg),
                    primary_feature=self.cfg["features"]["enabled"][0],
                    input_fps=(self.cfg.get("inference") or {}).get("target_fps"))
                renderer.set_station_link(lambda: station_link(pipe.sink))
            color_cfg = pipe.color_cfg if pipe.color_enabled else None
            self.state = "running"
            t0 = time.monotonic()
            for r in pipe.run(self.source):
                self.frames += 1
                self.video_s = r.obs.timestamp
                if renderer is not None:
                    with self.lock:
                        keys, self.keys = self.keys, []
                    for k in keys:
                        if k == "l":
                            renderer.toggle_language()
                        elif k == "n":
                            renderer.cycle_theme()
                    canvas = renderer.render(
                        r.obs, r.display_features, r.state, r.new_event, r.obs.timestamp,
                        color_cfg=color_cfg, baseline_progress=r.baseline_progress,
                        baseline_ready=r.baseline_ready, fusion=r.fusion,
                        fast_event=r.fast_event, fast_verifying=r.fast_verifying)
                    with self.lock:
                        self.canvas = canvas
                if self.stop.is_set():
                    break
                # 照影片本身的時間播：影片的第 N 秒不早於開跑後的第 N/speed 秒。
                # 不這樣做的話，錄影會以處理得動的最快速度跑完，現場來不及看。
                if self.speed > 0:
                    wait = r.obs.timestamp / self.speed - (time.monotonic() - t0)
                    if wait > 0:
                        self.stop.wait(min(wait, 1.0))
            self.state = "stopped" if self.stop.is_set() else "ended"
        except Exception as e:                      # noqa: BLE001 — 一床出事不拖垮其他床
            self.error = f"{type(e).__name__}: {e}"[:300]
            self.state = "crashed"
        finally:
            if pipe is not None:
                try:
                    self.summary = pipe.summary()   # 先取 summary，close() 之後 sink 統計就沒了
                    self.link = station_link(pipe.sink)
                except Exception:
                    pass
                try:
                    pipe.close()                    # 送出治療結束、放掉這一床對卡的引用
                except Exception as e:              # noqa: BLE001
                    self.error = self.error or f"close: {type(e).__name__}: {e}"[:300]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beds", default=DEFAULT_BEDS,
                    help="床號=影片[:show]，逗號分隔。加 :show 的床會開即時視窗")
    ap.add_argument("--backend", choices=["hailo", "replay", "ultralytics"], default="hailo")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--hef", default=None)
    ap.add_argument("--clips-dir", default="data/clips")
    ap.add_argument("--dumps-dir", default="results/clips",
                    help="--backend replay 用的關鍵點檔")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="播放速度。1 = 照影片的實際時間；0 = 不等，能跑多快跑多快")
    ap.add_argument("--theme", choices=["light", "day", "dim", "night"], default=None)
    ap.add_argument("--win", default=None,
                    help="每一床畫面的大小。預設：分開視窗 800x450，拼成一個視窗時每格 640x360")
    ap.add_argument("--layout", choices=["auto", "grid", "windows"], default="auto",
                    help="grid = 全部拼在一個視窗（每列兩床）；windows = 一床一個視窗；"
                         "auto = 超過兩床就用 grid")
    ap.add_argument("--no-window", action="store_true", help="不開任何視窗（只送護理站）")
    ap.add_argument("--no-require-station", action="store_true",
                    help="護理站沒開也照跑（預設會拒絕啟動）")
    args = ap.parse_args()

    base = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    specs = parse_beds(args.beds)
    if args.no_window:
        for s in specs:
            s["show"] = False

    ok, url = station_up(base)
    if not ok:
        print("!" * 68)
        print(f"✗ 連不到護理站 {url}")
        print("  先在另一個視窗啟動：python scripts\\nurse_station.py --beds "
              + ",".join(s["bed"] for s in specs))
        print("!" * 68)
        if not args.no_require_station:
            raise SystemExit(2)

    clips_dir, dumps_dir = Path(args.clips_dir), Path(args.dumps_dir)
    stop = threading.Event()
    beds: list[Bed] = []
    for s in specs:
        cfg = copy.deepcopy(base)
        cfg.setdefault("sink", {})["bed_id"] = s["bed"]
        cfg.setdefault("visualize", {})["bed_label"] = bed_label(s["bed"])
        video = find_video(clips_dir, s["clip"])
        if args.backend == "replay":
            dump = find_dump(dumps_dir, s["clip"])
            if dump is None:
                raise SystemExit(f"{s['bed']}：{dumps_dir} 裡找不到 {s['clip']} 的關鍵點檔")
            cfg["inference"] = {"backend": "replay", "keypoints_json": str(dump),
                                "target_fps": base.get("inference", {}).get("target_fps")}
            if video is None and s["show"]:
                print(f"  {s['bed']}：找不到影片 {s['clip']}，這一床不開視窗（事件照送）")
                s["show"] = False
            source = str(video) if video is not None else None
        else:
            if video is None:
                raise SystemExit(f"{s['bed']}：{clips_dir} 裡找不到影片 {s['clip']}")
            cfg["inference"]["backend"] = args.backend
            if args.hef:
                cfg["inference"]["hef"] = args.hef
            source = str(video)
        fps = probe_fps(video) if video is not None else 30.0
        beds.append(Bed(s, cfg, source, fps, args.speed, stop, args.theme))

    print(f"後端：{args.backend}　床數：{len(beds)}　即時視窗："
          + ("、".join(b.spec["bed"] for b in beds if b.spec["show"]) or "無"))
    for b in beds:
        print(f"  {b.spec['bed']} ← {b.spec['clip']}" + ("（視窗）" if b.spec["show"] else ""))

    shown = [b for b in beds if b.spec["show"]]
    windows = {}
    grid = None
    use_grid = args.layout == "grid" or (args.layout == "auto" and len(shown) > 2)
    if shown:
        import cv2
        from src.visualize import PreviewWindow
        w, h = (int(x) for x in (args.win or ("640x360" if use_grid else "800x450")).lower().split("x"))
        if use_grid:
            cols = 1 if len(shown) == 1 else 2
            rows = (len(shown) + cols - 1) // cols
            grid = PreviewWindow("DialySight", w * cols, h * rows)   # 視窗可以用滑鼠拉大拉小
            try:
                cv2.moveWindow("DialySight", 10, 10)
            except Exception:
                pass
        else:
            for i, b in enumerate(shown):
                name = f"DialySight {bed_label(b.spec['bed'])}"
                windows[b.spec["bed"]] = PreviewWindow(name, w, h)
                try:
                    cv2.moveWindow(name, 10, 10 + i * (h + 45))    # 靠左由上往下排，右邊留給瀏覽器
                except Exception:
                    pass

    for b in beds:
        b.start()
        time.sleep(0.3)        # 錯開啟動：同時開卡會把開卡那一刻的錯誤混在一起

    try:
        last_print = 0.0
        while any(b.is_alive() for b in beds):
            if shown:
                import cv2
                frames = []
                for b in shown:
                    with b.lock:
                        frames.append(b.canvas)
                if grid is not None:
                    if any(f is not None for f in frames):
                        grid.show(grid_canvas(frames, w, h, cols))
                else:
                    for b, canvas in zip(shown, frames):
                        if canvas is not None:
                            windows[b.spec["bed"]].show(canvas)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), ord("Q")):
                    stop.set()
                elif key in (ord("l"), ord("L"), ord("n"), ord("N")):
                    for b in shown:
                        with b.lock:
                            b.keys.append(chr(key).lower())
            else:
                time.sleep(0.2)
            if time.monotonic() - last_print > 10:
                last_print = time.monotonic()
                print("  " + "　".join(f"{b.spec['bed']} {b.state} {b.video_s:.0f}s" for b in beds),
                      flush=True)
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        for b in beds:
            b.join(timeout=30)
        if shown:
            import cv2
            cv2.destroyAllWindows()

    print("-" * 68)
    all_ok = True
    for b in beds:
        lk = b.link or {}
        events = None
        if isinstance(b.summary, dict):
            events = b.summary.get("events", b.summary.get("n_events"))
            if isinstance(events, (list, tuple)):
                events = len(events)
        got = (lk.get("sent", 0) > 0 and lk.get("state") == "ok" and lk.get("pending", 0) == 0)
        mark = "✓" if b.state in ("ended", "stopped") and got else "✗"
        all_ok &= mark == "✓"
        print(f"{mark} {b.spec['bed']}　{b.state}　{b.frames} 格／影片 {b.video_s:.0f} 秒"
              + (f"　告警 {events} 次" if events is not None else "")
              + f"　護理站收到 {lk.get('sent', 0)} 筆、佇列 {lk.get('pending', 0)}"
              + (f"　錯誤：{b.error}" if b.error else ""))
    print("-" * 68)
    if all_ok:
        print("全部結束，卡已釋放。護理站的紀錄整理頁現在可以用本地 LLM。")
    else:
        print("有床沒有正常收尾或護理站沒收齊，看上面標 ✗ 的那幾行。")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
