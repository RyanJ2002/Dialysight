# 幫護理站加上英文介面（只改顯示文字，不動後端資料與數字核對）
# 用法（在 repo 根目錄執行）：
#   python add_english_mode.py
# 會修改兩個檔案：
#   src/station/dashboard.html   在 </body> 前加入英文翻譯層
#   scripts/nurse_station.py     支援環境變數 DIALYSIGHT_LANG=en，讓英文變成預設
# 可以重複執行：已經加過就跳過。
import sys
from pathlib import Path


def read_raw(f):
    # 保留原本的換行（Windows 的 CRLF 或 LF），避免整個檔案被當成全部改過
    with open(f, encoding="utf-8", newline="") as fh:
        return fh.read()


def write_raw(f, text):
    with open(f, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def nl(text):
    return "\r\n" if "\r\n" in text else "\n"

# 英文翻譯層的內容，跟這支腳本放在同一個資料夾
BLOCK_FILE = Path(__file__).with_name("i18n_block.html")
MARK = "English display mode"

root = Path.cwd()
page = root / "src" / "station" / "dashboard.html"
server = root / "scripts" / "nurse_station.py"
for f in (page, server, BLOCK_FILE):
    if not f.exists():
        sys.exit(f"找不到 {f}。請在 repo 根目錄執行，並把 i18n_block.html 放在這支腳本旁邊。")

# 1. dashboard.html：在 </body> 前插入翻譯層
html = read_raw(page)
if MARK in html:
    print("dashboard.html：已經有英文模式，跳過")
else:
    if html.count("</body>") != 1:
        sys.exit("dashboard.html 的 </body> 不是剛好一個，停止，沒有修改任何檔案")
    block = BLOCK_FILE.read_text(encoding="utf-8").replace("\n", nl(html))
    html = html.replace("</body>", block + "</body>")
    write_raw(page, html)
    print("dashboard.html：已加入英文模式")

# 2. nurse_station.py：送出網頁時，依 DIALYSIGHT_LANG 標上預設語言
src = read_raw(server)
OLD = 'self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")'
NEW = 'self._send(200, _page_bytes(), "text/html; charset=utf-8")'
FUNC = '''

def _page_bytes() -> bytes:
    # 環境變數 DIALYSIGHT_LANG=en 時，網頁預設顯示英文（瀏覽器上的切換鈕仍然可以改）
    import os
    html = PAGE.read_text(encoding="utf-8")
    if os.environ.get("DIALYSIGHT_LANG", "").lower() == "en":
        html = html.replace("<html ", '<html data-default-lang="en" ', 1)
    return html.encode("utf-8")
'''
if "_page_bytes" in src:
    print("nurse_station.py：已經支援 DIALYSIGHT_LANG，跳過")
else:
    anchor = 'PAGE = ROOT / "src" / "station" / "dashboard.html"'
    if src.count(OLD) != 1 or src.count(anchor) != 1:
        sys.exit("nurse_station.py 的內容跟預期不同，停止。dashboard.html 已改好，用 ?lang=en 仍然可以切英文")
    src = src.replace(OLD, NEW).replace(anchor, anchor + FUNC.replace("\n", nl(src)))
    write_raw(server, src)
    print("nurse_station.py：已支援 DIALYSIGHT_LANG=en")
