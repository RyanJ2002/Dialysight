#!/usr/bin/env python3
# 一鍵啟動多床 demo：檢查環境 → 開護理站 → 開瀏覽器 → 開多床床邊程式。
#
#   python scripts/launch_demo.py              用 UGen300（姿態 + 本地 LLM）
#   python scripts/launch_demo.py --no-card    不用卡：重播關鍵點 + 假 LLM（備援、排練）
#   python scripts/launch_demo.py --llm off    用卡跑姿態，但不開本地 LLM
#
# Windows 上護理站與床邊各開一個新的命令提示字元視窗；要結束就關掉那兩個視窗。
# repo 根目錄的 demo.bat／demo_nocard.bat 只是替你啟動虛擬環境再呼叫這支。

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from demo_multibed import DEFAULT_BEDS, find_dump, find_video, parse_beds  # noqa: E402
from src.station.hailo_llm import DEFAULT_HEF                             # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

WIN = sys.platform.startswith("win")


def port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def utility_running() -> bool:
    # UGen Utility 開著會占住整張卡，床邊與 LLM 都會拿到錯誤 74
    if not WIN:
        return False
    try:
        out = subprocess.run(["tasklist"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return False
    return "ugen-utility" in out.lower()


def spawn(title: str, cmd: list[str], keep_open: bool) -> subprocess.Popen:
    if WIN:
        # 新視窗；/k 讓程式結束後視窗留著，看得到結尾的摘要或錯誤訊息
        full = ["cmd", "/k" if keep_open else "/c", "title", title, "&&"] + cmd
        return subprocess.Popen(full, cwd=str(ROOT),
                                creationflags=subprocess.CREATE_NEW_CONSOLE)
    return subprocess.Popen(cmd, cwd=str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beds", default=DEFAULT_BEDS, help="床號=影片[:show]，逗號分隔")
    ap.add_argument("--no-card", action="store_true", help="不用卡：重播關鍵點，LLM 用假模型")
    ap.add_argument("--llm", choices=["hailo", "mock", "off"], default=None)
    ap.add_argument("--llm-hef", default=DEFAULT_HEF)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--seed", action="store_true",
                    help="護理站預先放四份已結束的示範床次（Bed05～Bed08），現場可以直接示範紀錄頁")
    ap.add_argument("--layout", choices=["auto", "grid", "windows", "click"], default="click",
                    help="click（預設）= 在護理站點哪一床才跳出那一床的床邊畫面；grid = 全部拼成一個視窗一直顯示")
    args = ap.parse_args()

    backend = "replay" if args.no_card else "hailo"
    llm = args.llm or ("mock" if args.no_card else "hailo")
    specs = parse_beds(args.beds)
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))

    print("=" * 64)
    print("DialySight 多床 demo · 啟動前檢查")
    print("=" * 64)
    problems, notes = [], []

    for s in specs:
        video = find_video(ROOT / "data/clips", s["clip"])
        if backend == "replay":
            if find_dump(ROOT / "results/clips", s["clip"]) is None:
                problems.append(f"{s['bed']}：results/clips 裡沒有 {s['clip']} 的關鍵點檔")
            elif video is None and s["show"]:
                notes.append(f"{s['bed']}：找不到影片 {s['clip']}，這一床不會有即時視窗")
        elif video is None:
            problems.append(f"{s['bed']}：data/clips 裡找不到影片 {s['clip']}")

    if backend == "hailo":
        hef = ROOT / str((cfg.get("inference") or {}).get("hef", ""))
        if not hef.is_file():
            problems.append(f"找不到姿態模型 {hef}")
        if utility_running():
            problems.append("UGen Utility 還開著，它會占住整張卡。請先把它完全關掉")
    if llm == "hailo" and not Path(args.llm_hef).is_file():
        notes.append(f"找不到 LLM 模型檔 {args.llm_hef}，這次不開本地 LLM")
        llm = "off"
    if llm == "hailo" and backend != "hailo":
        notes.append("--no-card 搭配 --llm hailo：姿態用重播，LLM 仍會用卡")

    url = ((cfg.get("sink") or {}).get("http") or "")
    if f":{args.port}/" not in url:
        problems.append(f"config 的 sink.http 是 {url}，跟護理站的 port {args.port} 對不上")
    if port_open(args.port):
        problems.append(f"port {args.port} 已經有程式在用（上一次的護理站還沒關？）。先關掉它")

    for n in notes:
        print("  ・" + n)
    if problems:
        for p in problems:
            print("  ✗ " + p)
        print("\n沒有啟動。處理完上面標 ✗ 的項目再執行一次。")
        raise SystemExit(2)
    print(f"  ✓ 後端 {backend}　本地 LLM {llm}　床位 "
          + "、".join(s["bed"] + ("（視窗）" if s["show"] else "") for s in specs))

    py = sys.executable
    station = [py, "scripts/nurse_station.py", "--port", str(args.port),
               "--beds", ",".join(s["bed"] for s in specs)]
    if args.seed:
        station += ["--seed"]
    if llm != "off":
        station += ["--llm", llm]
        if llm == "hailo":
            station += ["--llm-hef", args.llm_hef]
    spawn("DialySight Station", station, keep_open=True)

    for _ in range(60):
        if port_open(args.port):
            break
        time.sleep(0.25)
    else:
        print("  ✗ 護理站 15 秒內沒有起來，看「DialySight Station」那個視窗的訊息。")
        raise SystemExit(2)
    print(f"  ✓ 護理站已啟動 http://localhost:{args.port}")
    if not args.no_browser:
        # 每次開場都從英文＋亮色開始（這台瀏覽器上次記住的選擇不算）；之後用右上角按鈕切換
        webbrowser.open(f"http://localhost:{args.port}/?lang=en&theme=day")

    bedside = [py, "scripts/demo_multibed.py", "--backend", backend, "--beds", args.beds,
               "--speed", str(args.speed), "--config", args.config, "--layout", args.layout]
    proc = spawn("DialySight Bedside", bedside, keep_open=True)
    print("  ✓ 床邊程式已啟動")
    print()
    print("接下來：")
    print("  1. 瀏覽器的護理站先點左下角「提示音」，告警才會有聲音。")
    print("  2. 影片各自播完會送出治療結束；全部結束後到「紀錄整理」頁，")
    print("     打補充文字、按「AI 分欄」。" if llm != "off" else "     草稿用範本。")
    print("  3. 結束：關掉「DialySight Station」與「DialySight Bedside」兩個視窗。")
    if not WIN:
        proc.wait()


if __name__ == "__main__":
    main()
