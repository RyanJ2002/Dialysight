#!/usr/bin/env python3
"""產生簡報需要的截圖。

一次跑完四張：

    IMG-1   床邊畫面・UGen300・告警中       （第 1 頁，標題）
    IMG-5a  床邊畫面・還沒告警・趨勢在爬     （第 5 頁，產品）
    IMG-5b  護理站總覽・至少一床待確認        （第 5 頁）
    IMG-5c  護理站紀錄簽核頁                 （第 5 頁）

兩張拿不到，要人去做：

    P-11    UGen300 插在 M2_1 槽、主板散熱片下的照片 —— 用手機拍
    IMG-9   clip3 兩個人各自框起來 —— **系統輸出裡沒有這個東西**。
            選人發生在推論當下，往下送的 FrameObservation 只有被選中那個人的
            關鍵點，所以 renderer 畫不出第二個人。要放只能手繪標註，
            而那必須在圖說裡寫明是標註，不能讓評審以為是系統畫面。

用法：
    python scripts/make_deck_images.py
    python scripts/make_deck_images.py --only bedside      # 只跑前兩張
    python scripts/make_deck_images.py --only station      # 只跑後兩張
    python scripts/make_deck_images.py --keep-station      # 自己手動截圖

★ IMG-1 必須在卡上跑。腳本會檢查 run_demo 印出來的後端那一行，
  對不上就**拒絕寫出 IMG-1**，而不是默默產生一張 CPU 的圖。
  那一行是唯一能從外面確認後端的證據（device_label 可以被 config 覆寫成
  任意字串，所以不能用畫面上的字當證據 —— 而用覆寫去假造一張「跑在
  加速器上」的截圖是造假，不要做）。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# (代號, 素材, 後端, 抽第幾秒, 這一秒要看到什麼)
#
# 秒數的理由：基準線要 30 秒才建立，太早抓會是「建立基準」畫面而且趨勢是空的。
#   demo.mp4  快 277.11→277.91、慢 277.31→291.02 → 280 秒時兩個通道都在告警，
#             畫面最豐富，而且 demo 是翻身坐起的情境，比靜態的片好看
#   clip1     慢 93.63→123.23 → 85 秒時偏離量正在爬但還沒確認，
#             正是第 5 頁要的「says why it has not alarmed yet」
BEDSIDE = [
    ("IMG-1", "demo.mp4", "hailo", 280.0,
     "告警中・裝置面板顯示 Hailo-10H · UGen300"),
    ("IMG-5a", "clip1_drift.mp4", "ultralytics", 85.0,
     "還沒告警・趨勢對兩條閾值"),
]

# (代號, 前端的 view 名稱, 視窗大小, 這張要看到什麼)
#
# ⚠️ 這裡用 **view 名稱**而不是 URL 路徑，是為了一個實際踩到的坑：
#   `GET /records` 伺服器照樣送出同一份 dashboard.html，而前端是
#   **hash 路由**（`location.hash`，見 dashboard.html 的 route()），
#   所以導航到 /records 只會得到一張和總覽一模一樣的圖 —— 而且不會報錯。
#   第一次跑就這樣產生了兩張相同的截圖。
#   現在改成點側欄的 .nav[data-v=...]，並且**驗證 view 真的切過去了**
#   才截圖。
STATION_SHOTS = [
    ("IMG-5b", "ward", (1600, 900), "八床總覽・至少一床待確認"),
    ("IMG-5c", "records", (1400, 1000), "紀錄簽核頁・數字核對要入鏡"),
]


def _duration(mp4: Path) -> float:
    """影片長度（秒）。讀不到回 0。"""
    import cv2
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        cap.release()
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return (n / fps) if fps > 0 else 0.0


def render(video: Path, backend: str, out_mp4: Path, hef: str | None,
           reuse: bool, theme: str = "day") -> None:
    """跑 run_demo 算繪出整支影片，並確認後端真的是我們要的那個。"""
    if reuse and out_mp4.is_file():
        # ★ 沿用之前要確認它不是舊版算繪的。
        #   run_demo 一度用原片幀率寫輸出，而管線是節流過的，所以
        #   300.6 秒的素材被寫成 100.2 秒的三倍速影片。那種檔案看起來
        #   完全正常，但抽「第 280 秒」會失敗，而抽得到的秒數也對不回素材。
        src_s, got_s = _duration(video), _duration(out_mp4)
        if src_s and got_s and abs(got_s - src_s) / src_s > 0.05:
            print(f"      ⚠ 既有的 {out_mp4.name} 長度 {got_s:.1f} 秒，"
                  f"素材是 {src_s:.1f} 秒 —— 是舊版算繪的，重跑")
        else:
            print(f"      沿用既有 {out_mp4.name}（{got_s:.1f} 秒）")
            return

    cmd = [sys.executable, str(ROOT / "scripts" / "run_demo.py"),
           "--video", str(video), "--backend", backend,
           "--out", str(out_mp4), "--theme", theme,
           # sink 會往 results/events_{bed}.jsonl 追加，而那份檔案刻意
           # 不進版控（見 results/README.md）。產圖不需要事件輸出。
           "--no-sink"]
    if hef and backend == "hailo":
        cmd += ["--hef", hef]

    print(f"      算繪中（{backend}）… 整支片要跑完，請等")
    # ★ 強迫子行程兩條輸出流都用 UTF-8。
    #   run_demo 只 reconfigure 了 stdout，所以**例外訊息（stderr）**會用
    #   系統編碼寫出來（Windows 繁中是 cp950），而我們用 UTF-8 解 → 亂碼。
    #   第一次踩到時，錯誤訊息裡唯一活下來的是 ASCII 的那行 pip 指令，
    #   中文說明全成了問號 —— 而那段說明才是告訴人該做什麼的部分。
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "").strip()
        hint = ""
        # 這個坑踩過三次了（12/07 兩次、12/08 一次），每次都是同一件事。
        if "hailo_platform" in tail:
            hint = ("\n\n★ 多半是**沒有啟用 venv** —— hailo_platform 裝在裡面。\n"
                    "   先跑：.venv\\Scripts\\activate\n"
                    "   （提示字元開頭要看到 (.venv)）")
        raise SystemExit(f"run_demo 失敗：\n{tail[-1200:]}{hint}")

    # ★ 確認後端。run_demo 第一行印「後端：xxx」。
    #   這是從外面唯一能確認的地方 —— 而這個專案真的踩過
    #   「以為在跑加速器，其實跑在 CPU 上」。
    line = next((l for l in p.stdout.splitlines() if l.startswith("後端：")),
                None)
    if line is None:
        raise SystemExit("run_demo 沒有印出後端，無法確認。腳本不猜。")
    got = line.split("：", 1)[1].strip()
    if got != backend:
        raise SystemExit(
            f"要求 {backend} 但實際跑了 {got} —— 拒絕產生這張圖。\n"
            f"  （hailo 失敗通常是沒啟用 venv，hailo_platform 匯入不到）")
    print(f"      後端確認：{got}")


def grab(mp4: Path, second: float, png: Path) -> None:
    import cv2
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"開不了 {mp4}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = int(second * fps)
    if total and idx >= total:
        cap.release()
        raise SystemExit(
            f"第 {second:g} 秒超出影片長度（{total} 格 @ {fps:.2f} fps "
            f"≈ {total / fps:.1f} 秒）—— 換一個秒數。\n"
            f"  如果這個長度明顯短於素材，那是舊版 run_demo 用原片幀率\n"
            f"  寫出的三倍速影片：刪掉 {mp4.parent} 底下的 mp4 重跑。")
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"讀不到第 {second:g} 秒（第 {idx} 格）")
    png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(png), img)
    h, w = img.shape[:2]
    print(f"      ✓ {png.name}　{w}×{h}")


def wait_for_alert(port: int, timeout: float) -> dict:
    """輪詢 /api/state，等到有一床出現待確認告警。

    ★ 不要用固定 sleep。demo 的每一床有自己的相位（`self.phase`），
      所以 Bed07 的漸進偏移要多久才確認是會變的 —— 等狀態，不等時間。
    """
    url = f"http://127.0.0.1:{port}/api/state"
    t0 = time.monotonic()
    last = ""
    while time.monotonic() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                st = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            time.sleep(1.0)
            continue
        beds = st.get("beds", [])
        pend = [b for b in beds if b.get("pending")]
        shown = ("　".join(f"{b['bed']}:{b.get('display')}" for b in beds))
        if shown != last:
            print(f"      {shown}")
            last = shown
        if pend:
            names = "、".join(b["bed"] for b in pend)
            print(f"      ✓ 待確認告警：{names}（{len(beds)} 床在線）")
            return st
        time.sleep(1.5)
    raise SystemExit(
        f"等了 {timeout:g} 秒還沒有任何床出現待確認告警。\n"
        f"  用 --keep-station 讓伺服器留著，自己開 "
        f"http://localhost:{port} 看發生什麼事。")


def shoot(port: int, out_dir: Path, lang: str = "zh",
          theme: str = "day") -> bool:
    """用 Playwright 截護理站的兩張圖。沒有 Playwright 就回 False。"""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for tag, view, (w, h), what in STATION_SHOTS:
                page = browser.new_page(viewport={"width": w, "height": h},
                                        device_scale_factor=2)
                page.goto(f"http://127.0.0.1:{port}/?lang={lang}&theme={theme}",
                          wait_until="networkidle")
                if view != "ward":
                    page.click(f'.nav[data-v="{view}"]')
                # ★ 確認 view 真的切過去了才截圖。少了這一行，hash 路由
                #   沒生效時會安靜地產生一張總覽當成紀錄頁。
                page.wait_for_selector(f"#v-{view}.on", timeout=10_000)
                if view == "records":
                    # loadRecords() 會自動選第一筆並載入草稿，但那是非同步的
                    page.wait_for_function(
                        "document.querySelector('#doc')"
                        "  && document.querySelector('#doc').children.length > 0",
                        timeout=10_000)
                # 畫面是輪詢後端再渲染的，再讓它畫完一輪
                page.wait_for_timeout(2500)
                png = out_dir / f"{tag}.png"
                page.screenshot(path=str(png))
                page.close()
                print(f"      ✓ {png.name}　{w}×{h} @2x　—— {what}")
        finally:
            browser.close()
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="docs/img")
    ap.add_argument("--clips-dir", default="data/clips")
    ap.add_argument("--work-dir", default="results/deck_renders",
                    help="算繪出來的 mp4 放這裡（可以重複利用，不要進 git）")
    ap.add_argument("--only", choices=["bedside", "station"], default=None)
    ap.add_argument("--port", type=int, default=8421,
                    help="護理站用的埠。預設 8421 而不是 8420，"
                         "免得撞到你手動開著的那個")
    ap.add_argument("--hef", default=None)
    ap.add_argument("--reuse", action="store_true",
                    help="已經算繪過的 mp4 就不要重跑（只想換秒數時用）")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--theme", choices=["light", "day", "dim", "night"],
                    default="day",
                    help="色票，床邊與護理站一起套。light＝白底，貼在白色"
                         "投影片上不會像一塊補丁；dim／night 拿來做"
                         "「夜班的樣子」那一頁。")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh",
                    help="護理站截圖的語言。en 需要先套用英文模式"
                         "（add_english_mode.py）")
    ap.add_argument("--keep-station", action="store_true",
                    help="截完圖不要關伺服器，留著自己看")
    args = ap.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()
    work = (ROOT / args.work_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    print(f"輸出 → {out_dir}\n")

    made: list[str] = []

    # ---- 床邊畫面 ---------------------------------------------------
    if args.only != "station":
        for tag, clip, backend, sec, what in BEDSIDE:
            video = ROOT / args.clips_dir / clip
            print(f"[{tag}] {clip} · {backend} · 第 {sec:g} 秒 —— {what}")
            if not video.is_file():
                print(f"      ✗ 找不到 {video} —— 跳過")
                continue
            mp4 = work / f"{clip.rsplit('.', 1)[0]}_{backend}.mp4"
            render(video, backend, mp4, args.hef, args.reuse, args.theme)
            grab(mp4, sec, out_dir / f"{tag}.png")
            made.append(tag)
            print()

    # ---- 護理站 -----------------------------------------------------
    if args.only != "bedside":
        print(f"[IMG-5b / IMG-5c] 啟動護理站 --demo（埠 {args.port}）")
        srv = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "nurse_station.py"),
             "--port", str(args.port), "--demo"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={**os.environ, "DIALYSIGHT_LANG": args.lang,
                 "DIALYSIGHT_THEME": args.theme})
        try:
            wait_for_alert(args.port, args.timeout)
            if shoot(args.port, out_dir, args.lang, args.theme):
                made += ["IMG-5b", "IMG-5c"]
            else:
                # ★ 把「哪一個 Python」印出來。這個專案已經踩過兩次
                #   「裝在一個環境、跑在另一個環境」：hailo_platform 裝在
                #   venv 裡但在外面跑，playwright 裝在系統 Python 但在
                #   venv 裡跑。訊息只說「沒安裝」會讓人再裝一次到同一個
                #   錯的地方。
                print("\n      ✗ 這個 Python 裡沒有 Playwright：")
                print(f"          {sys.executable}")
                print("        裝到**同一個** Python（提示字元要有 (.venv)）：")
                print("          .venv\\Scripts\\activate")
                print("          pip install playwright")
                print("        瀏覽器本體裝在 %LOCALAPPDATA%\\ms-playwright，"
                      "跨環境共用，")
                print("        所以 `playwright install chromium` 跑過一次"
                      "就不用再跑。")
                print(f"\n        或現在自己截：開 http://localhost:{args.port}")
                print("        總覽直接截；紀錄頁要**點左側「紀錄整理」**，"
                      "不要改網址")
                print("        （/records 是 hash 路由，直接開會停在總覽）")
                args.keep_station = True
            if args.keep_station:
                print(f"\n      伺服器留在 http://localhost:{args.port}"
                      f"　按 Ctrl+C 結束")
                srv.wait()
        except KeyboardInterrupt:
            print("\n      收到 Ctrl+C")
        finally:
            if srv.poll() is None:
                srv.terminate()
                try:
                    srv.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    srv.kill()
                print("      護理站已關閉")

    # ---- 收尾 -------------------------------------------------------
    print("\n" + "=" * 62)
    print(f"產生了 {len(made)} 張：{'、'.join(made) if made else '（無）'}")
    print("=" * 62)
    print("""
還缺兩張，腳本做不到：

  P-11   UGen300 插在 M2_1 槽、主板散熱片下的照片。手機拍，直式。
         ⚠ 兩小時以上的 benchmark 跑完再開機殼。

  IMG-9  clip3 兩個人各自框起來 —— **系統輸出裡沒有這個東西**。
         選人發生在推論當下，往下送的只有被選中那個人的關鍵點，
         所以 renderer 畫不出第二個人。建議跳過（簡報已標為 optional）。
         要放只能手繪標註，而圖說必須寫明那是標註不是系統畫面。

檢查 IMG-1 的時候請用眼睛確認裝置面板寫著 Hailo-10H · UGen300 M.2。
腳本已經驗過 run_demo 的後端那一行，但畫面上那串字是 config 可以覆寫的，
所以兩邊都看一次。""")


if __name__ == "__main__":
    main()
