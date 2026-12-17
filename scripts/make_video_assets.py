#!/usr/bin/env python3
"""產生繳件影片要用的素材，並附上剪接用的時間碼。

比賽規定：十分鐘以內，**必須包含 UGen300 的實機運作畫面**。

產出三類：

    bedside_*.mp4   床邊畫面，在卡上跑。裝置面板寫著 UGen300 —— 這就是
                    「實機運作畫面」的軟體部分
    compare_*.mp4   左右對照：單閾值 vs DialySight。兩邊 replay 同一份
                    關鍵點，所以差異只來自時序層
    station.mp4     護理站操作錄影：告警 → 點開 → 確認處理 → 紀錄簽核

    cutlist.md      ★ 每支素材的進出點與那一刻發生什麼事

★ cutlist 的時間碼是從 `results/clips/report.json` **讀**出來的，不是寫死的。
  手寫的時間碼會和重跑後的數字飄開，而剪接的人不會知道。

拿不到、要人去拍的：
    · UGen300 模組的實體畫面（手機，約 15 秒：插在 M2_1 槽、散熱片）
    · 終端機畫面（`python scripts/check_device.py` 認卡、selftest 150 項）
      —— 用 Win+G 的螢幕錄影就好，那是「實機」最直接的證據

用法：
    python scripts/make_video_assets.py
    python scripts/make_video_assets.py --only station
    python scripts/make_video_assets.py --only bedside --clips clip1,clip6
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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


# key → (這支在影片裡負責講什麼)
WHY = {
    "demo": "完整情境：翻身、坐起。三個事件，兩個通道都出現",
    "clip1": "最乾淨的漸進偏移。慢通道抓到一次，對照組 17 次",
    "clip2": "被子蓋住手臂。系統說「看不到」，不說「正常」",
    "clip6": "低光（中位亮度 19）。動作開始後 0.74 秒偵測到",
    "clip3": "第二人進場。病人判別（需另外開啟）",
    "clip4": "偏暗房間。注意：這不是低光測試，亮度 75",
    "clip5": "安靜對照。兩邊都該是零",
}

DEFAULT_BEDSIDE = ["demo", "clip1", "clip2", "clip6"]
DEFAULT_COMPARE = ["clip1", "demo"]


def _registry() -> dict[str, str]:
    """沿用 run_clips 的檔名表，不要維護第二份。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_rc", str(Path(__file__).resolve().parent / "run_clips.py"))
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    return dict(rc.FILES)


def _run(cmd: list[str], what: str) -> str:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "").strip()
        hint = ("\n\n★ 多半是沒啟用 venv —— hailo_platform 裝在裡面。\n"
                "   .venv\\Scripts\\activate"
                if "hailo_platform" in tail else "")
        raise SystemExit(f"{what} 失敗：\n{tail[-1200:]}{hint}")
    return p.stdout


def _dur(mp4: Path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        cap.release()
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return (n / fps) if fps > 0 else 0.0


def bedside(key: str, files: dict, clips_dir: Path, out_dir: Path,
            hef: str | None, theme: str = "day") -> Path | None:
    video = clips_dir / files[key]
    if not video.is_file():
        print(f"      ✗ 找不到 {video}")
        return None
    out = out_dir / f"bedside_{key}.mp4"
    print(f"      算繪中（hailo）…")
    cmd = [sys.executable, str(ROOT / "scripts" / "run_demo.py"),
           "--video", str(video), "--backend", "hailo",
           "--out", str(out), "--no-sink", "--theme", theme]
    if hef:
        cmd += ["--hef", hef]
    stdout = _run(cmd, "run_demo")

    # ★ 確認後端。這支影片的賣點就是「跑在卡上」—— 如果它其實跑在 CPU 上，
    #   那整段畫面都是假的。畫面上的裝置字串可以被 config 覆寫，所以不能
    #   拿它當證據，只能看 run_demo 自己印的那一行。
    line = next((l for l in stdout.splitlines() if l.startswith("後端：")), None)
    if line is None or line.split("：", 1)[1].strip() != "hailo":
        raise SystemExit(f"後端不是 hailo（{line}）—— 拒絕產生這支素材")
    print(f"      ✓ {out.name}　{_dur(out):.1f} 秒　後端已確認 hailo")
    return out


def compare(key: str, files: dict, clips_dir: Path, kp_dir: Path,
            out_dir: Path, theme: str = "day") -> Path | None:
    video = clips_dir / files[key]
    kp = kp_dir / f"{key}.json"
    if not video.is_file() or not kp.is_file():
        print(f"      ✗ 缺 {video.name} 或 {kp.name}"
              f"（先跑 run_clips.py --backend hailo）")
        return None
    out = out_dir / f"compare_{key}.mp4"
    print(f"      算繪中（replay 同一份關鍵點）…")
    _run([sys.executable, str(ROOT / "scripts" / "run_comparison.py"),
          "--video", str(video), "--keypoints", str(kp), "--out", str(out),
          "--theme", theme],
         "run_comparison")
    print(f"      ✓ {out.name}　{_dur(out):.1f} 秒")
    return out


def station(port: int, out_dir: Path, timeout: float,
            lang: str = "zh", theme: str = "day") -> Path | None:
    """錄一段護理站操作：告警 → 點開 → 確認處理 → 紀錄簽核。

    lang="en" 需要先套用英文模式（佳彣的 add_english_mode.py）。
    套用之後兩條路都通：伺服器端吃 DIALYSIGHT_LANG=en，網址吃 ?lang=en。
    這裡兩個都給 —— 伺服器端決定預設，網址確保這一次連線一定是英文。

    ★ 本函式的選擇器全部是 class / id，不依賴任何顯示文字，所以
      翻譯層換掉文案不會讓錄影腳本失效。
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("\n      ✗ 這個 Python 裡沒有 Playwright：")
        print(f"          {sys.executable}")
        print("        .venv\\Scripts\\activate && pip install playwright")
        return None

    env = {**os.environ, "DIALYSIGHT_LANG": lang,
           "DIALYSIGHT_THEME": theme}
    srv = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "nurse_station.py"),
         "--port", str(port), "--demo"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    raw = out_dir / f"_station_raw_{lang}"
    raw.mkdir(parents=True, exist_ok=True)
    try:
        # 先等到真的有待確認告警再開錄，不然影片前半段是空等
        url = f"http://127.0.0.1:{port}/api/state"
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            try:
                with urllib.request.urlopen(url, timeout=3) as r:
                    st = json.loads(r.read().decode("utf-8"))
                if any(b.get("pending") for b in st.get("beds", [])):
                    n = len(st.get("beds", []))
                    print(f"      ✓ 出現待確認告警（{n} 床在線），開始錄")
                    break
            except (urllib.error.URLError, OSError, json.JSONDecodeError):
                pass
            time.sleep(1.5)
        else:
            raise SystemExit(f"等了 {timeout:g} 秒沒有告警 —— 用 "
                             f"make_deck_images.py --keep-station 看看怎麼了")

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            ctx = browser.new_context(
                viewport={"width": 1600, "height": 900},
                record_video_dir=str(raw),
                record_video_size={"width": 1600, "height": 900})
            page = ctx.new_page()
            page.goto(f"http://127.0.0.1:{port}/?lang={lang}&theme={theme}",
                      wait_until="networkidle")

            def beat(sec: float, say: str) -> None:
                print(f"        · {say}")
                page.wait_for_timeout(int(sec * 1000))

            beat(4, "八床總覽，一床告警")
            page.click("button.bed.s-alert")
            beat(5, "點開那一床：為什麼告警、峰值、持續多久")
            try:
                page.click("#detail .btn.danger", timeout=5000)
                beat(4, "按下確認處理 → 轉為已確認")
            except Exception:
                print("        · （確認鍵沒出現，跳過）")
            page.click('.nav[data-v="records"]')
            page.wait_for_selector("#v-records.on", timeout=10_000)
            page.wait_for_function(
                "document.querySelector('#doc')"
                " && document.querySelector('#doc').children.length > 0",
                timeout=10_000)
            beat(7, "紀錄整理：草稿、來源、簽核前的數字核對")
            page.mouse.wheel(0, 400)
            beat(4, "往下看事件清單")
            ctx.close()           # 影片在這一刻才寫出來
            browser.close()
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()

    webm = next(iter(sorted(raw.glob("*.webm"))), None)
    if webm is None:
        print("      ✗ Playwright 沒有寫出影片")
        return None
    final = out_dir / f"station_{lang}.webm"
    shutil.move(str(webm), str(final))
    shutil.rmtree(raw, ignore_errors=True)

    # 剪接軟體多半吃 mp4，有 ffmpeg 就轉一份
    ff = shutil.which("ffmpeg")
    if ff:
        mp4 = out_dir / f"station_{lang}.mp4"
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(final),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4)],
                       check=False)
        if mp4.is_file():
            print(f"      ✓ {mp4.name}　{_dur(mp4):.1f} 秒")
            return mp4
    print(f"      ✓ {final.name}（webm）"
          f"　—— 沒有 ffmpeg，剪接軟體若不吃 webm 請自行轉檔")
    return final


def cutlist(out_dir: Path, report: Path, made: list[str]) -> None:
    """從 report.json 讀事件，寫出剪接用的進出點。

    ★ 時間碼不要寫死。重跑之後事件時間會變，而手寫的清單不會跟著變 ——
      剪接的人照著舊時間碼剪，畫面上就不會有事情發生。
    """
    if not report.is_file():
        print(f"\n   ⚠ 找不到 {report}，跳過 cutlist"
              f"（先跑 run_clips.py --backend hailo）")
        return
    rows = json.loads(report.read_text(encoding="utf-8")).get("rows", [])
    by = {r["clip"]: r for r in rows if "error" not in r}

    def mmss(s: float) -> str:
        return f"{int(s) // 60}:{int(s) % 60:02d}"

    L = ["# 剪接時間碼", "",
         "> 由 `scripts/make_video_assets.py` 從 `results/clips/report.json`",
         "> 產生。**不要手改** —— 重跑實驗之後重新產生這份。", "",
         "每支素材的前 30 秒是建立基準線的時間（系統還在學這位病人的",
         "靜止姿勢），畫面上會顯示進度，**不要從那裡開場**。", ""]

    for key in [k for k in WHY if f"bedside_{k}" in made or f"compare_{k}" in made]:
        r = by.get(key)
        if not r:
            continue
        L += [f"## {key} —— {WHY[key]}", "",
              f"- 長度 {r['seconds']:.1f} 秒　影格 {r['frames']}　"
              f"告警 **{r['alerts']}**（慢 {r['slow']} / 快 {r['fast']}）"
              f"　對照組 **{r['baseline_alerts']}**",
              f"- 不可信 {r['unreliable_rate']*100:.2f}%"
              f"　降級 {r['degraded_rate']*100:.2f}%"]
        evs = r.get("events") or []
        if evs:
            L.append("")
            L.append("| 進 | 出 | 這一段發生什麼 |")
            L.append("|---|---|---|")
            for e in evs:
                a = max(30.0, e["start"] - 8)
                b = min(r["seconds"], (e.get("end") or e["start"]) + 5)
                ch = "慢通道・漸進" if e["channel"] == "slow" else "快通道・突發"
                L.append(f"| {mmss(a)} | {mmss(b)} | {ch}　"
                         f"事件 {e['start']:.1f}→"
                         f"{(e.get('end') or e['start']):.1f} 秒"
                         f"　峰值 {e['peak']:.4f} |")
        else:
            L += ["", f"- **沒有事件**，而那就是重點。"
                      f"剪 0:40–1:10 任一段即可，畫面全程 NORMAL。"]
        if r.get("cause_histogram"):
            cz = "、".join(f"{k} {v}" for k, v in r["cause_histogram"].items())
            L.append(f"- 不可信原因：{cz}")
        L.append("")

    L += ["## station（中文 station_zh、英文 station_en）",
          "",
          "錄影本身就是照順序走的，整段可用：",
          "",
          "| 大約 | 畫面 |",
          "|---|---|",
          "| 0:00–0:04 | 八床總覽，一床告警 |",
          "| 0:04–0:09 | 點開那一床：為什麼告警、峰值、持續多久 |",
          "| 0:09–0:13 | 按下確認處理 |",
          "| 0:13–0:24 | 紀錄整理：草稿、來源、簽核前的數字核對 |",
          "",
          "★ 右上角「院內網路 0 路影像」要入鏡 —— 那是隱私主張的畫面證據。",
          "",
          "---",
          "",
          "## 還要人去拍的",
          "",
          "| 素材 | 怎麼拍 | 為什麼需要 |",
          "|---|---|---|",
          "| UGen300 實體 ~15 秒 | 手機，M2_1 槽、散熱片壓在卡上 | "
          "比賽要求「實機運作畫面」，演算法畫面不等於看到硬體 |",
          "| 終端機 ~20 秒 | Win+G 螢幕錄影，跑 `check_device.py` 與 "
          "`selftest.py` | 卡被認出來、150 項通過 —— 最直接的實機證據 |",
          ""]

    p = out_dir / "cutlist.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"\n✓ {p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="video")
    ap.add_argument("--clips-dir", default="data/clips")
    ap.add_argument("--kp-dir", default="results/clips")
    ap.add_argument("--only", choices=["bedside", "compare", "station"],
                    default=None)
    ap.add_argument("--clips", default=None,
                    help="逗號分隔，覆寫預設的素材清單")
    ap.add_argument("--port", type=int, default=8422)
    ap.add_argument("--hef", default=None)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--theme", choices=["light", "day", "dim", "night"],
                    default="day",
                    help="色票，床邊與護理站一起套。light＝白底，"
                         "night 用來錄「夜班的樣子」。")
    ap.add_argument("--lang", choices=["zh", "en", "both"], default="both",
                    help="護理站錄影的語言。en 需要先套用英文模式"
                         "（add_english_mode.py）。預設兩種都錄 —— 多一趟"
                         "只要 40 秒，而剪接的人就不必回頭要檔案。")
    args = ap.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    files = _registry()
    clips_dir = ROOT / args.clips_dir
    kp_dir = ROOT / args.kp_dir
    pick = args.clips.split(",") if args.clips else None
    made: list[str] = []

    print(f"輸出 → {out_dir}\n")

    if args.only in (None, "bedside"):
        for key in (pick or DEFAULT_BEDSIDE):
            if key not in files:
                print(f"[bedside_{key}] ✗ 不認得這個素材名稱")
                continue
            print(f"[bedside_{key}] {files[key]} —— {WHY.get(key, '')}")
            if bedside(key, files, clips_dir, out_dir, args.hef, args.theme):
                made.append(f"bedside_{key}")
            print()

    if args.only in (None, "compare"):
        for key in (pick or DEFAULT_COMPARE):
            if key not in files:
                continue
            print(f"[compare_{key}] 單閾值 vs DialySight —— {WHY.get(key, '')}")
            if compare(key, files, clips_dir, kp_dir, out_dir, args.theme):
                made.append(f"compare_{key}")
            print()

    if args.only in (None, "station"):
        langs = ["zh", "en"] if args.lang == "both" else [args.lang]
        for i, lg in enumerate(langs):
            print(f"[station_{lg}] 啟動護理站 --demo"
                  f"（埠 {args.port + i}，語言 {lg}）")
            if station(args.port + i, out_dir, args.timeout, lg, args.theme):
                made.append(f"station_{lg}")
            print()

    cutlist(out_dir, kp_dir / "report.json", made)

    print("\n" + "=" * 62)
    print(f"產生了 {len(made)} 支：{'、'.join(made) if made else '（無）'}")
    print("=" * 62)
    print("""
素材不要進 git —— 影片很大，而且 check_git_safety.py 會擋影像。
給剪接的人整個資料夾加 cutlist.md 就好。""")


if __name__ == "__main__":
    main()
