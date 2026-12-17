# 終端機用的短指令：python demo.py [single] [nocard] [fast]
#   python demo.py                四床同時跑（用卡），四床畫面拼在一個視窗
#   python demo.py nocard         四床，不用卡（重播關鍵點，LLM 用假模型）
#   python demo.py single         單床 demo.mp4（用卡）
#   python demo.py single nocard  單床，不用卡
#   加 fast 用四倍速（只適合不用卡時檢查流程）
# 其餘參數原樣交給 scripts/launch_demo.py，例如 --beds、--llm、--no-browser。
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SINGLE_BEDS = "Bed07=demo:show"
WORDS = {"single", "nocard", "fast", "help"}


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
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "launch_demo.py")]
    if "single" in words:
        cmd += ["--beds", SINGLE_BEDS]
    if "nocard" in words:
        cmd += ["--no-card"]
    if "fast" in words:
        cmd += ["--speed", "4"]
    return subprocess.call(cmd + rest, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
