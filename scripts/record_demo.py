# 錄 demo：把整個桌面（兩個螢幕一起）錄成一支影片，同時每隔幾秒自動截一張圖，
# 結束後再照螢幕切成「左螢幕一支、右螢幕一支」。全部存到 docs/demofile/（不進 git）。
#
#   python scripts/record_demo.py test            只錄 5 秒，確認錄得到、兩個螢幕都在畫面裡
#   python scripts/record_demo.py four            四床（用卡）。在護理站點哪一床才跳出那一床的床邊畫面
#   python scripts/record_demo.py single          單床 demo.mp4（用卡）
#   python scripts/record_demo.py four nocard     不用卡排練
#   python scripts/record_demo.py four seed       四床，護理站預先放示範床次
#   python scripts/record_demo.py four grid       舊的顯示方式：床邊畫面一直開著
#   python scripts/record_demo.py only            只錄螢幕，demo 自己另外開
#
# 流程：先開始錄 → 自動啟動 demo → 你照平常操作 → 回到這個視窗按 Enter 結束錄影。
# 錄影中不要在這個視窗打別的指令（打了再按 Enter 就等於結束錄影）。截圖是錄完之後從影片裡抽的。
# 因為是同一次執行切出來的，左右兩支影片的時間完全對得上，可以並排也可以分開剪。
#
# 需要 ffmpeg（只在 Windows 上用 gdigrab 錄）。找不到時會說明怎麼裝。
# ★ 錄影本身吃 CPU。錄的那一次的 FPS 不能當成量測數字。
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "demofile"

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def find_ffmpeg(explicit: str | None) -> str | None:
    if explicit:
        return explicit if Path(explicit).exists() or shutil.which(explicit) else None
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg          # pip 套件，裡面帶一份 ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def monitors() -> list[tuple[int, int, int, int]]:
    # 每個螢幕的 (left, top, width, height)，實際像素，由左到右排。只有 Windows 有。
    if os.name != "nt":
        return []
    import ctypes
    from ctypes import wintypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)      # 不設的話縮放 125% 的螢幕會回報錯的大小
    except Exception:
        pass
    found: list[tuple[int, int, int, int]] = []
    proc_t = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.POINTER(wintypes.RECT), ctypes.c_void_p)

    def cb(_h, _dc, rect, _data):
        r = rect.contents
        found.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
        return 1

    ctypes.windll.user32.EnumDisplayMonitors(0, 0, proc_t(cb), 0)
    return sorted(found)


def crop_boxes(mons: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    # 螢幕座標 → 錄下來的影片裡的 (w, h, x, y)。影片的左上角是所有螢幕的最左、最上。
    if not mons:
        return []
    x0 = min(m[0] for m in mons)
    y0 = min(m[1] for m in mons)
    return [(w - w % 2, h - h % 2, left - x0, top - y0) for left, top, w, h in mons]


def port_busy(port: int) -> bool:
    import socket
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def record_cmd(ffmpeg: str, video: Path, shots_dir: Path | None, fps: int, shot_every: float) -> list[str]:
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
           "-f", "gdigrab", "-framerate", str(fps), "-draw_mouse", "1", "-i", "desktop",
           "-map", "0:v", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", str(video)]
    if shots_dir is not None and shot_every > 0:
        cmd += ["-map", "0:v", "-vf", f"fps=1/{shot_every:g}", str(shots_dir / "shot_%04d.png")]
    return cmd


def split_cmd(ffmpeg: str, video: Path, box: tuple[int, int, int, int], out: Path) -> list[str]:
    w, h, x, y = box
    return [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y", "-i", str(video),
            "-vf", f"crop={w}:{h}:{x}:{y}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", str(out)]


def stop_recording(proc: subprocess.Popen) -> None:
    # 送 q 讓 ffmpeg 自己收尾，影片才播得出來。直接砍掉的話檔尾沒寫完。
    try:
        proc.stdin.write(b"q")
        proc.stdin.flush()
        proc.wait(timeout=20)
    except Exception:
        proc.terminate()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["test", "four", "single", "only"])
    ap.add_argument("extra", nargs="*", default=[],
                    help="nocard = 不用卡；grid = 床邊畫面一直開著（預設是在護理站點床位才跳出來）")
    ap.add_argument("--port", type=int, default=8420, help="護理站的 port（啟動前檢查有沒有被占用）")
    ap.add_argument("--fps", type=int, default=15, help="錄影的每秒張數")
    ap.add_argument("--shot-every", type=float, default=5.0, help="每幾秒自動截一張圖；0 = 不截")
    ap.add_argument("--no-split", action="store_true", help="不要切成一個螢幕一支")
    ap.add_argument("--ffmpeg", default=None, help="ffmpeg.exe 的路徑（不在 PATH 裡時用）")
    args = ap.parse_args()

    args.extra = [e.lower() for e in args.extra]
    bad = [e for e in args.extra if e not in ("nocard", "click", "grid", "seed")]
    if bad:
        ap.error(f"看不懂 {' '.join(bad)}。後面只能加 nocard、grid、seed")

    ffmpeg = find_ffmpeg(args.ffmpeg)
    if ffmpeg is None:
        print("✗ 找不到 ffmpeg。兩種裝法擇一，裝完再跑一次：")
        print("    pip install imageio-ffmpeg")
        print("    winget install Gyan.FFmpeg      （裝完要重開終端機）")
        return 2
    if os.name != "nt":
        print("✗ 這支只在 Windows 上錄（用 ffmpeg 的 gdigrab）。")
        return 2

    mons = monitors()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = "_".join([args.mode] + sorted(set(args.extra))) + "_" + stamp
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    video = OUT_DIR / f"{name}_full.mp4"
    shots = None
    if args.mode != "test" and args.shot_every > 0:
        shots = OUT_DIR / f"{name}_shots"

    if args.mode in ("four", "single") and port_busy(args.port):
        print(f"✗ port {args.port} 已經有程式在用：上一次的護理站還開著。")
        print("  先關掉它（python demo.py stop，或關掉 DialySight Station、DialySight Bedside 兩個視窗），再錄。")
        return 2

    print(f"螢幕：{len(mons)} 個 " + "　".join(f"{w}x{h}@({l},{t})" for l, t, w, h in mons))
    print(f"錄到：{video}")
    rec = subprocess.Popen(record_cmd(ffmpeg, video, None, args.fps, 0),
                           stdin=subprocess.PIPE, cwd=str(ROOT))
    time.sleep(2.0)
    if rec.poll() is not None:
        print("✗ 錄影沒有啟動成功，看上面 ffmpeg 印的訊息。")
        return 1

    failed = False
    try:
        if args.mode == "test":
            print("錄 5 秒…")
            time.sleep(5.0)
        else:
            if args.mode in ("four", "single"):
                cmd = [sys.executable, str(ROOT / "demo.py")]
                if args.mode == "single":
                    cmd.append("single")
                cmd += sorted(set(args.extra))
                demo = subprocess.Popen(cmd, cwd=str(ROOT))
                time.sleep(6.0)
                if demo.poll() not in (None, 0):
                    print("✗ demo 沒有啟動（看上面標 ✗ 的項目）。這次不錄，處理完再跑一次。")
                    failed = True
                    return 2
            print()
            print("● 錄影中。照平常操作 demo；全部做完後回到這個視窗按 Enter 結束錄影。")
            try:
                input()
            except (EOFError, KeyboardInterrupt):
                pass
    finally:
        stop_recording(rec)
        if failed:
            try:
                video.unlink()
            except OSError:
                pass

    if not video.exists() or video.stat().st_size == 0:
        print("✗ 影片沒有寫出來。")
        return 1
    print(f"✓ 整個桌面：{video.name}（{video.stat().st_size / 1e6:.1f} MB）")

    boxes = crop_boxes(mons)
    if len(boxes) > 1 and not args.no_split:
        for i, box in enumerate(boxes, 1):
            out = OUT_DIR / f"{name}_screen{i}.mp4"
            r = subprocess.run(split_cmd(ffmpeg, video, box, out), cwd=str(ROOT))
            print(("✓" if r.returncode == 0 else "✗") + f" 螢幕 {i}（由左數）：{out.name}")
    if shots is not None:
        shots.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "warning", "-y", "-i", str(video),
                        "-vf", f"fps=1/{args.shot_every:g}", str(shots / "shot_%04d.png")], cwd=str(ROOT))
        n = len(list(shots.glob("*.png")))
        print(f"✓ 自動截圖 {n} 張：{shots.name}\\（挑要用的，其餘刪掉）")
    print("demo 的護理站與床邊視窗還開著的話，自己關掉。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
