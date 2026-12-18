# 終端機用的短指令：python demo.py [single] [grid] [nocard] [fast]
#   python demo.py                四床同時跑（用卡）。床邊畫面平常不顯示，在護理站點哪一床才跳出那一床
#   python demo.py single         單床 demo.mp4（用卡），同樣點了才跳出來
#   python demo.py nocard         不用卡（重播關鍵點，LLM 用假模型）；single 也可以加 nocard
#   python demo.py seed           同上，護理站另外預先放四份已結束的示範床次（事件、待簽核紀錄），現場快速示範用
#   python demo.py grid           舊的顯示方式：床邊畫面一直開著（四床拼成 2×2）
#   python demo.py stop           關掉上一次留下的護理站與床邊視窗（port 8420 被占用時用）
#   加 fast 用四倍速（只適合不用卡時檢查流程）
# 其餘參數原樣交給 scripts/launch_demo.py，例如 --beds、--llm、--no-browser。
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SINGLE_BEDS = "Bed07=demo:show"
WORDS = {"single", "nocard", "fast", "click", "grid", "seed", "stop", "help"}


def main():
    words = [a.lower() for a in sys.argv[1:] if a.lower() in WORDS]
    rest = [a for a in sys.argv[1:] if a.lower() not in WORDS]
    if "help" in words:
        with open(os.path.abspath(__file__), encoding="utf-8") as f:
            for line in f:
                if not line.startswith("#"):
                    break
                print(line[2:].rstrip())
        return 0
    if "stop" in words:
        # 啟動時開的兩個命令視窗，標題是 DialySight Station、DialySight Bedside；連同裡面的程式一起關
        if os.name != "nt":
            print("stop 只在 Windows 上有用；其他系統直接關掉那兩個終端機。")
            return 0
        for title in ("DialySight Station", "DialySight Bedside"):
            subprocess.call(["taskkill", "/F", "/T", "/FI", f"WINDOWTITLE eq {title}*"])
        return 0
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "launch_demo.py")]
    if "single" in words:
        cmd += ["--beds", SINGLE_BEDS]
    if "nocard" in words:
        cmd += ["--no-card"]
    if "grid" in words:               # click 是預設，寫不寫都一樣
        cmd += ["--layout", "grid"]
    if "seed" in words:
        cmd += ["--seed"]
    if "fast" in words:
        cmd += ["--speed", "4"]
    return subprocess.call(cmd + rest, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
