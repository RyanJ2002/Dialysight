"""
治療結束後的紀錄草稿 —— 預設是範本填空；可選擇接上 Hailo-10H 上的 LLM 改寫成通順的句子。

★ 三道保護（紀錄整理頁右側寫的就是這三條）：

  1. 事實由程式決定
     時間、數字、次數全部直接取自床邊送來的事件文字與心跳。
     範本先把它們排成句子；有接 LLM 時，LLM 只負責把這段話改寫得更通順。

  2. 逐一核對
     fact_check() 把草稿裡出現的每個時間與數字，跟事件紀錄推得出來的數值逐一比對。
     LLM 的輸出只要有一個數字對不上（或用了沒辦法核對的中文數字、給了臨床建議），
     整份退回範本 —— 不會讓模型自己編的數字進到紀錄裡。
     護理師編輯草稿後也會重跑，打錯的數字會被標出來。

  3. 簽核才寫入
     這裡只產生草稿。寫進 nursing_records.jsonl 的是護理師簽核的版本，
     而且簽核時會記下當時的核對結果與產生方式（範本或哪一個模型）。

LLM 是選用的：護理站加 --llm 才會啟用（hailo = Hailo GenAI 的 Python 介面，見 hailo_llm.py；
或 hailo-ollama 的網址）。沒接、卡被占用、逾時，都自動用範本，紀錄整理照常運作。

只用標準函式庫。session 的資料結構由 scripts/nurse_station.py 的 Store 維護。
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from typing import Optional

HEARTBEAT_S = 5.0          # 床邊預設心跳間隔，用來把「心跳數」換算成時間

FEATURE_LABEL = {
    "arm_displacement": "手臂偏離基準",
    "torso_angle": "軀幹角度變化",
    "arm_depth_delta": "深度方向位移",
    "bed_occupancy": "離床",
    "roi_redness": "穿刺處滲血疑慮",
}

_NUM = re.compile(r"\d{1,2}:\d{2}|\d+(?:\.\d+)?")


def numbers_in(text: str) -> list[str]:
    """草稿裡出現的所有時間（HH:MM）與數字，依出現順序。"""
    return _NUM.findall(text or "")


def fact_check(text: str, facts: set[str] | list[str]) -> list[str]:
    """回傳草稿中「事件紀錄裡找不到」的時間或數字。空串列 = 全部對得上。"""
    allowed = set(facts)
    return [tok for tok in numbers_in(text) if tok not in allowed]


# ★ fact_check 只檢查「這個數字在事實集合裡存在嗎」，不檢查「它被用在對的地方嗎」。
#
#   所以合法的數字可以被用在錯的位置而不被發現：
#     事實集合因為「約 3 分鐘無法判定」而含有 "3"
#     → 模型寫「告警 3 次」（實際 5 次）→ 每個 token 都在集合裡 → 通過
#
#   下面針對最有後果的幾個主張再比一次「數值對不對」。
#   這是**額外**的一層，不是完整的語意剖析 —— 它只認得列出來的句型，
#   認不出的句型仍然只有 fact_check 擋著，最後由護理師簽核把關。
CLAIM_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("alerts",     re.compile(r"告警\s*(?:共\s*)?(\d+)\s*次")),
    ("alerts",     re.compile(r"(\d+)\s*次\s*告警")),
    ("slow",       re.compile(r"漸進(?:性)?\s*(\d+)")),
    ("fast",       re.compile(r"突發\s*(\d+)")),
    ("dismissed",  re.compile(r"觀察\s*(\d+)\s*次")),
    ("unrel_min",  re.compile(r"(\d+)\s*分鐘?\s*(?:無法判定|看不到)")),
    ("unrel_min",  re.compile(r"無法判定[^\d]{0,6}(\d+)\s*分")),

    # -- 英文模式 --------------------------------------------------------
    # 護理站切成英文時，草稿以英文顯示，護理師可能用英文改寫後簽核。
    # 沒有這幾條的話，英文模式下只剩逐一數字核對，「告警寫 3、實際 5」
    # 這種**數字真實但放錯位置**的錯誤抓不到。
    #
    # 句型對應 dashboard.html 翻譯層實際產生的句子，不是任意英文：
    #   "3 alerts (…)"、"1 gradual"、"2 sudden"、"4 watches, none escalated…"、
    #   "about 3 min with no reading (…)"、"Access-side arm not visible for ~3 min"
    #
    # ★ (?<![:\d.]) 擋掉時間：草稿裡的「10:42 Alert」不能被讀成「42 次告警」。
    ("alerts",     re.compile(r"(?<![:\d.])(\d+)\s+(?:alerts?|alarms?)\b", re.I)),
    ("slow",       re.compile(r"(?<![:\d.])(\d+)\s+gradual\b", re.I)),
    ("fast",       re.compile(r"(?<![:\d.])(\d+)\s+sudden\b", re.I)),
    ("dismissed",  re.compile(r"(?<![:\d.])(\d+)\s+watch(?:es)?\b", re.I)),
    ("unrel_min",  re.compile(r"(?<![:\d.])(\d+)\s*min(?:utes?)?\s+with\s+no\s+reading", re.I)),
    ("unrel_min",  re.compile(r"not\s+visible\s+for\s+~?\s*(\d+)\s*min", re.I)),
]

CLAIM_LABEL = {"alerts": "告警次數", "slow": "漸進次數", "fast": "突發次數",
               "dismissed": "觀察次數", "unrel_min": "無法判定分鐘數"}


def check_claims(text: str, claims: Optional[dict]) -> list[str]:
    """回傳與事件紀錄矛盾的主張描述。空串列 = 沒抓到矛盾。"""
    if not claims:
        return []
    bad = []
    for key, pat in CLAIM_PATTERNS:
        if key not in claims:
            continue
        for m in pat.finditer(text or ""):
            said = int(m.group(1))
            if said != int(claims[key]):
                bad.append(f"{CLAIM_LABEL.get(key, key)}寫 {said}，"
                           f"實際 {claims[key]}")
    return sorted(set(bad))


def _hm(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).strftime("%H:%M")


def _md(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).strftime("%m/%d")


def _event_epoch(e: dict) -> float:
    ts = e.get("ts")
    if ts:
        try:
            return datetime.fromisoformat(ts).timestamp()
        except ValueError:
            pass
    return float(e.get("_seen", time.time()))


def _duration_text(seconds: float) -> str:
    s = int(round(seconds))
    h, m = divmod(s // 60, 60)
    if h:
        return f"{h} 小時 {m} 分"
    return f"{m} 分鐘" if m else f"{s} 秒"


def _sec(seconds: Optional[float]) -> str:
    if seconds is None:
        return ""
    return "不足 1 秒" if seconds < 1 else f"{int(round(seconds))} 秒"


def session_window(s: dict) -> tuple[float, float]:
    """(開始, 結束) epoch。床次結束摘要裡的 duration 比「第一次收到心跳」準。"""
    end = s.get("end") or {}
    last = s["last"]
    dur = end.get("duration")
    if isinstance(dur, (int, float)) and dur > 0:
        return last - float(dur), last
    return s["first"], last


def alerts_of(s: dict) -> list[dict]:
    """這個床次確認過的事件（慢通道告警與快通道突發）。"""
    return [e for e in s.get("events", []) if e.get("channel") in ("slow", "fast")]


def list_item(sid: str, s: dict, signed: Optional[dict]) -> dict:
    start, end = session_window(s)
    alerts = alerts_of(s)
    end_payload = s.get("end") or {}
    unrel_min = round(s.get("unreliable_n", 0) * HEARTBEAT_S / 60)
    watch = end_payload.get("dismissed", len(s.get("watch_eps", [])))
    chips = []
    chips.append(f"告警 {len(alerts)}" if alerts else "未告警")
    if watch:
        chips.append(f"觀察 {watch}")
    if unrel_min:
        chips.append(f"遮蔽 {unrel_min} 分")
    if s.get("pauses"):
        chips.append(f"照護暫停 {s['pauses']}")
    return {
        "session": sid, "bed": s["bed"],
        "date": _md(start), "start_hm": _hm(start), "end_hm": _hm(end),
        "end_epoch": end, "alerts": len(alerts), "chips": chips,
        "status": "signed" if signed else "pending",
    }


def build_draft(sid: str, s: dict, history: list[dict],
                signed: Optional[dict] = None) -> dict:
    """單一床次的紀錄草稿。

    Args:
        s:       Store 裡的 session 字典
        history: 同一床位、更早結束的床次（舊 → 新），用來比較告警次數
    """
    t0 = time.perf_counter()
    start, end = session_window(s)
    end_payload = s.get("end") or {}

    def ev_epoch(e: dict) -> float:
        # ★ 用「床次開始 + t_offset」= 事件開始的時刻，不用 ts（那是確認／送出的時刻）。
        #   回放錄影時床邊跑得比實際快，ts 會擠在一起；t_offset 永遠是治療時間軸上的位置。
        off = e.get("t_offset")
        if end_payload.get("duration") and isinstance(off, (int, float)):
            return start + float(off)
        return _event_epoch(e)

    events = sorted(alerts_of(s), key=ev_epoch)
    n_slow = sum(1 for e in events if e.get("channel") == "slow")
    n_fast = len(events) - n_slow
    dismissed = end_payload.get("dismissed", len(s.get("watch_eps", [])))
    unrel_min = round(s.get("unreliable_n", 0) * HEARTBEAT_S / 60)

    # -- 一句話摘要 -----------------------------------------------------
    parts = []
    if events:
        kinds = "、".join(x for x in (f"漸進 {n_slow}" if n_slow else "",
                                      f"突發 {n_fast}" if n_fast else "") if x)
        head = f"告警 {len(events)} 次（{kinds}）"
        acked = [e for e in events if e.get("ack_after_s") is not None]
        if len(events) == 1 and acked:
            head += f"，{acked[0].get('ack_by') or '護理師'} 於 {acked[0]['ack_after_s']} 秒內確認"
        elif acked and len(acked) == len(events):
            head += f"，皆已確認（最慢 {max(e['ack_after_s'] for e in acked)} 秒）"
        elif acked:
            head += f"，其中 {len(acked)} 次已確認"
        else:
            head += "，護理站未留下確認紀錄"
        parts.append(head)
    else:
        parts.append("本次治療未告警")
    if dismissed:
        parts.append(f"觀察 {dismissed} 次皆未升級為告警" if dismissed > 1
                     else "觀察 1 次，未升級為告警")
    trend = sorted(
        [(w[0], w[2]) for w in s.get("watch_eps", []) if w[2] is not None]
        + [(ev_epoch(e), float(e["peak"])) for e in events
           if e.get("channel") == "slow" and isinstance(e.get("peak"), (int, float))])
    trend_vals = [round(v, 2) for _, v in trend]
    if len(trend_vals) >= 3 and all(b > a for a, b in zip(trend_vals, trend_vals[1:])):
        parts.append("偏離量逐次增加（" + " → ".join(f"{v:.2f}" for v in trend_vals) + "）")
    if unrel_min:
        parts.append(f"約 {unrel_min} 分鐘無法判定（看不到穿刺側手臂）")
    if end_payload.get("open_at_end"):
        parts.append("治療結束時仍在告警中")
    headline = "；".join(parts) + "。"

    # -- 重點事件 -------------------------------------------------------
    items = []
    alerts_detail = []
    for e in events:
        ep = ev_epoch(e)
        alerts_detail.append({
            "time": _hm(ep), "channel": e.get("channel"),
            "duration": _sec(e["duration"]) if e.get("duration") is not None else None,
            "ack_after_s": e.get("ack_after_s"),
            "paused": bool(e.get("paused")),
            "open_at_end": e.get("outcome") == "open_at_session_end",
        })
        label = FEATURE_LABEL.get(e.get("feature"), e.get("feature") or "事件")
        peak = e.get("peak")
        if e.get("channel") == "fast":
            text = f"突然移動，幅度 {peak:.2f}" if isinstance(peak, (int, float)) else "突然移動"
            kind, tag = "fast", "突發"
        else:
            text = f"{label} {peak:.2f}" if isinstance(peak, (int, float)) else label
            if e.get("duration") is not None:
                text += f"，持續 {_sec(e['duration'])}"
            kind, tag = "alert", "告警"
        if e.get("ack_after_s") is not None:
            text += f"；{e.get('ack_by') or '護理師'} 於 {e['ack_after_s']} 秒內確認"
        elif e.get("paused"):
            text += "；照護中，未通知"
        if e.get("outcome") == "open_at_session_end":
            text += "；治療結束時仍持續"
        items.append({"epoch": ep, "time": _hm(ep), "kind": kind, "tag": tag,
                      "text": text, "ref": f"#E-{e.get('eid', 0):04d}"})
    for a, b, peak in s.get("watch_eps", []):
        if any(abs(ev_epoch(e) - a) < 60 for e in events):
            continue                       # 這次觀察後來升級成告警，不重複列
        dur = max(HEARTBEAT_S, b - a)
        text = (f"偏離 {peak:.2f}，約 {int(round(dur))} 秒後自行回復"
                if peak is not None else f"約 {int(round(dur))} 秒後自行回復")
        items.append({"epoch": a, "time": _hm(a), "kind": "watch", "tag": "觀察",
                      "text": text, "ref": "心跳"})
    for a, b in s.get("unrel_eps", []):
        if b - a < 30:
            continue
        items.append({"epoch": a, "time": _hm(a), "kind": "unreliable", "tag": "無法判定",
                      "text": f"看不到穿刺側手臂約 {max(1, round((b - a) / 60))} 分鐘",
                      "ref": "心跳"})
    items.sort(key=lambda x: x["epoch"], reverse=True)

    # -- 與前幾次治療比較 -----------------------------------------------
    prev = history[-3:]
    bars = [{"label": _md(session_window(h)[0]), "alerts": len(alerts_of(h))} for h in prev]
    bars.append({"label": "本次", "alerts": len(events), "current": True})
    if prev:
        history_text = (f"本次告警 {len(events)} 次；前 {len(prev)} 次共 "
                        f"{sum(b['alerts'] for b in bars[:-1])} 次。")
    else:
        history_text = "沒有同床位的先前紀錄可比較。"

    # -- 完整模式多看的統計 ---------------------------------------------
    stats = [
        ("治療時長", _duration_text(end - start)),
        ("確認事件", f"{len(events)} 筆（漸進 {n_slow}、突發 {n_fast}）"),
        ("觀察後未升級", f"{dismissed} 次"),
        ("無法判定", f"約 {unrel_min} 分鐘"),
    ]
    if end_payload.get("glitch_rejected") is not None:
        stats.append(("快通道擋下偵測跳點", f"{end_payload['glitch_rejected']} 次"))
    stats.append(("收到心跳", f"{s.get('status_n', 0)} 筆"))

    facts = set(numbers_in(headline) + numbers_in(history_text))
    for it in items:
        facts.update(numbers_in(it["time"] + " " + it["text"]))
    # 床號、治療時段、統計值也是事件紀錄推得出來的事實（LLM 改寫時可能會提到）
    facts.update(numbers_in(f"{s['bed']} {_hm(start)} {_hm(end)} {_duration_text(end - start)}"))
    for _, value in stats:
        facts.update(numbers_in(value))
    return {
        "session": sid, "bed": s["bed"],
        "date": datetime.fromtimestamp(start).strftime("%Y/%m/%d"),
        "start_hm": _hm(start), "end_hm": _hm(end),
        "duration_text": _duration_text(end - start),
        "status": "signed" if signed else "pending",
        "headline": headline,
        "items": [{k: v for k, v in it.items() if k != "epoch"} for it in items],
        "history": bars, "history_text": history_text,
        "stats": [{"label": a, "value": b} for a, b in stats],
        "facts": sorted(facts),
        # 事實集合管「這個數字存在嗎」，claims 管「這個數字用對了嗎」。見 check_claims。
        "claims": {"alerts": len(events), "slow": n_slow, "fast": n_fast,
                   "dismissed": dismissed, "unrel_min": unrel_min},
        # 給 LLM 的事實清單用（llm_prompt），也用來檢查每一筆告警時間都有寫到
        "alerts_detail": alerts_detail,
        "alert_times": [a["time"] for a in alerts_detail],
        "open_at_end": bool(end_payload.get("open_at_end")),
        "signed": signed,
        "meta": {"method": "範本填空", "inputs": len(events)
                 + len(s.get("watch_eps", [])) + len(s.get("unrel_eps", [])),
                 "gen_ms": round((time.perf_counter() - t0) * 1000, 2)},
    }


# --------------------------------------------------------------------------
# 選用：用 Hailo-10H 上的 LLM 把摘要改寫得更通順
# --------------------------------------------------------------------------

# ★ 12/17 改寫。舊版把範本已經寫好的那句摘要（headline）連同逐筆事件一起送給模型，
#   規則又寫「照抄」——模型最省事的做法就是把輸入搬回來，搬到字數上限為止。
#   新版：不給現成句子，只給程式算好的事實（一行一件事）；規定兩句各寫什麼；附一個示範。
#   統計、趨勢、排序仍然全部由 build_draft 決定，模型只負責把事實寫成句子。
LLM_SYSTEM = (
    "你把透析監測系統已經算好的事實，寫成給下一班護理師看的 2 句繁體中文重點。"
    "事實都已確定，你不需要判斷。\n規則：\n"
    "1. 第 1 句寫告警：每一筆告警都要寫，各寫時間、持續幾秒、幾秒後確認；沒確認就寫「尚未確認」；"
    "沒有告警就只寫「本次未告警」。\n"
    "2. 第 2 句把觀察與無法判定合成一句；兩者都沒有就不寫第 2 句。\n"
    "3. 時間與數字照事實寫，用阿拉伯數字，不可出現事實裡沒有的數字。\n"
    "4. 不寫原因、評價、建議，不寫病人狀況或處置效果。\n"
    "5. 只輸出這 2 句。"
)
# ★ 12/17 實機（Qwen3-1.7B，UGen300）量到的：模型會照著示範的「形狀」寫。
#   示範是 1 筆告警時：1 筆告警的場次寫對；3 筆告警的場次只寫第 1 筆；
#   沒有告警的場次把示範的 09:20 抄過來，還寫出「持續 0 秒」。
#   所以示範不能是固定的一則 —— llm_shot() 會依這一次的事實，產生一則
#   「筆數、有沒有確認、有沒有觀察與無法判定都相同，但數字全部不同」的示範。
#   示範的數字刻意避開這一次的事實：模型把示範的數字抄過來，數字核對就會擋下。
_SHOT_TIMES = ("07:05", "07:35", "08:05", "08:35", "09:05", "09:35", "06:05", "06:35")
_SHOT_NUMS = (11, 13, 17, 19, 23, 27, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73)
LLM_MAX_CHARS = 160
_THINK = re.compile(r"<think>.*?</think>", re.S)          # 推理型模型的思考段落
_CN_NUMBER = re.compile(r"[零一二兩三四五六七八九十百]+\s*(?:次|分|秒|小時|筆|床)")
_ADVICE = ("建議", "應該", "應立即", "需要加強", "宜")
# 事件紀錄裡沒有依據的評價。實測（12/15，Qwen3-1.7B）模型會自己加上
# 「系統運作穩定」「處理及時」「未造成重大影響」「未見規律」這一類句子。
# 只用在單床紀錄草稿；交班摘要的範本自己會寫「穩定」（床位狀態），不能套這份清單。
_JUDGE = ("穩定", "及時", "良好", "正常", "未造成", "未見", "無異常", "顯示", "順利")
_ECHO = ("告警次數", "觀察未升級：", "無法判定：", "事實：", "輸出：", "【")
_QUOTES = "「」『』\"' "


class LLMClient:
    """hailo-ollama（Ollama 相容 API）的最小用戶端。

    hailo-ollama 一次只處理一個請求，所以這裡用一把鎖排隊。
    不需要另外安裝套件 —— 只是 HTTP POST。
    """

    def __init__(self, url: str, model: str = "auto", timeout: float = 90.0):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.lock = threading.Lock()
        self._resolved: Optional[str] = None

    def _request(self, path: str, body: Optional[dict] = None,
                 timeout: Optional[float] = None) -> bytes:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        req = urllib.request.Request(
            self.url + path, data=data, method="GET" if body is None else "POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return r.read()

    @property
    def model_name(self) -> str:
        return self._resolved or self.model

    def models(self, timeout: float = 3.0) -> list[str]:
        """已經下載到 hailo-ollama 的模型名稱（GET /api/tags）。"""
        obj = json.loads(self._request("/api/tags", timeout=timeout))
        return [m.get("name") or m.get("model") for m in obj.get("models", [])
                if m.get("name") or m.get("model")]

    def resolve_model(self) -> str:
        """--llm-model auto：挑一個已下載的模型，Qwen 優先。"""
        if self.model != "auto":
            return self.model
        if self._resolved is None:
            names = self.models()
            if not names:
                raise RuntimeError("hailo-ollama 上還沒有下載任何模型")
            ranked = sorted(names, key=lambda n: (0 if "qwen2.5" in n.lower()
                                                  else 1 if "qwen" in n.lower() else 2, n))
            self._resolved = ranked[0]
        return self._resolved

    def chat(self, system: str, user: str, keep_alive=None) -> str:
        """keep_alive=0：回應完就卸載模型，把卡讓出來（Ollama 相容介面的欄位）。

        ★ hailo-ollama 有沒有照做、卸載後裝置是否真的釋放，要在實機上測
          （scripts/test_card_switch.py）。
        """
        body = {
            "model": self.resolve_model(),
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
        }
        if keep_alive is not None:
            body["keep_alive"] = keep_alive
        raw = self._request("/api/chat", body)
        return _chat_text(raw)


def _chat_text(raw: bytes) -> str:
    """接受單一 JSON，或伺服器仍以串流回傳時的多行 JSON / SSE。"""
    text = raw.decode("utf-8", "replace").strip()
    try:
        chunks = [json.loads(text)]
    except json.JSONDecodeError:
        chunks = []
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                line = line[5:].strip()
            if line.startswith("{"):
                try:
                    chunks.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    out = []
    for c in chunks:
        msg = c.get("message")
        if isinstance(msg, dict):
            out.append(msg.get("content") or "")
        elif "response" in c:
            out.append(c.get("response") or "")
        elif c.get("choices"):                                  # OpenAI 格式
            ch = c["choices"][0]
            out.append((ch.get("message") or ch.get("delta") or {}).get("content") or "")
    return "".join(out)


def _alert_fact(a: dict) -> str:
    parts = [a["time"], "突發" if a.get("channel") == "fast" else "漸進"]
    if a.get("duration"):
        parts.append(f"持續 {a['duration']}")
    if a.get("ack_after_s") is not None:
        parts.append(f"{a['ack_after_s']} 秒後確認")
    elif a.get("paused"):
        parts.append("照護中，未通知")
    else:
        parts.append("尚未確認")
    if a.get("open_at_end"):
        parts.append("治療結束時仍持續")
    return "告警：" + "，".join(parts)


def _facts_text(det: list, dismissed, unrel_min) -> str:
    lines = [f"告警次數：{len(det)} 次"] + [_alert_fact(a) for a in det]
    if dismissed:
        lines.append(f"觀察未升級：{dismissed} 次")
    if unrel_min:
        lines.append(f"無法判定：約 {unrel_min} 分鐘")
    return "\n".join(lines)


def _sentences(det: list, dismissed, unrel_min) -> str:
    """示範的輸出：把事實照規則排成兩句。只用來做示範，不是草稿。"""
    if not det:
        first = "本次未告警。"
    else:
        items = []
        for a in det:
            bits = [f"持續 {a['duration']}"] if a.get("duration") else []
            if a.get("ack_after_s") is not None:
                bits.append(f"護理師於 {a['ack_after_s']} 秒後確認")
            elif a.get("paused"):
                bits.append("照護中，未通知")
            else:
                bits.append("尚未確認")
            if a.get("open_at_end"):
                bits.append("治療結束時仍持續")
            items.append(f"{a['time']} " + "，".join(bits))
        first = f"共 {len(det)} 次告警：" + "；".join(items) + "。"
    second = "，".join(x for x in (f"另有 {dismissed} 次觀察未升級為告警" if dismissed else "",
                                  f"約 {unrel_min} 分鐘無法判定" if unrel_min else "") if x)
    return first + (second + "。" if second else "")


def llm_facts(draft: dict) -> str:
    """程式算好的事實，一行一件事。不含範本寫好的句子，不含床號與歷史比較。"""
    claims = draft.get("claims") or {}
    return _facts_text(draft.get("alerts_detail") or [],
                       claims.get("dismissed"), claims.get("unrel_min"))


def llm_shot(draft: dict) -> tuple[str, str]:
    """(示範的事實, 示範的輸出)。形狀跟這一次相同，數字全部不同。"""
    used = set(draft.get("facts") or [])
    nums = iter([n for n in _SHOT_NUMS if str(n) not in used])
    times = iter([t for t in _SHOT_TIMES if t not in used])
    det = []
    for a in draft.get("alerts_detail") or []:
        det.append({
            "time": next(times, "05:55"), "channel": a.get("channel"),
            "duration": f"{next(nums, 83)} 秒" if a.get("duration") else None,
            "ack_after_s": next(nums, 89) if a.get("ack_after_s") is not None else None,
            "paused": a.get("paused"), "open_at_end": a.get("open_at_end"),
        })
    claims = draft.get("claims") or {}
    dismissed = next(nums, 97) if claims.get("dismissed") else 0
    unrel = next(nums, 79) if claims.get("unrel_min") else 0
    return _facts_text(det, dismissed, unrel), _sentences(det, dismissed, unrel)


def llm_prompt(draft: dict) -> str:
    """送給 LLM 的只有這段文字 —— 床邊送來的事件整理，沒有影像、沒有座標。"""
    shot_facts, shot_out = llm_shot(draft)
    return ("【示範】\n事實：\n" + shot_facts + "\n輸出：\n" + shot_out
            + "\n\n【這一次】示範裡的數字不可以用。\n事實：\n" + llm_facts(draft) + "\n輸出：")


def llm_limits(draft: dict) -> tuple[int, int]:
    """(輸出字數上限, 生成 token 上限)。告警多的場次要寫的時間比較多，上限跟著放寬。"""
    n = len(draft.get("alerts_detail") or [])
    return LLM_MAX_CHARS + 40 * max(0, n - 1), 120 + 40 * max(0, n - 1)


def check_llm_text(text: str, facts, claims: Optional[dict] = None,
                   alert_times: Optional[list] = None,
                   max_chars: Optional[int] = None) -> Optional[str]:
    """LLM 輸出能不能用。可以用回傳 None，不行回傳原因（會顯示在紀錄整理頁）。

    claims 省略時只做 fact_check 的存在性檢查（舊行為）；
    帶進來時會再比一次關鍵主張的數值，見 check_claims。
    """
    if not text:
        return "模型沒有回應內容"
    if len(text) > (max_chars or LLM_MAX_CHARS):
        return f"輸出太長（{len(text)} 字）"
    bad = fact_check(text, facts)
    if bad:
        return "數字對不上事件紀錄：" + "、".join(bad)
    wrong = check_claims(text, claims)
    if wrong:
        return "數字用錯位置：" + "；".join(wrong)
    if _CN_NUMBER.search(text):
        return "用了中文數字，無法逐一核對"
    hit = next((w for w in _ADVICE if w in text), None)
    if hit:
        return f"含臨床建議用語「{hit}」"
    if alert_times is not None:
        # ★ 存在性檢查只管「寫出來的數字對不對」，看不出少寫了什麼。
        #   只寫第一筆告警的摘要每個數字都對，卻是一份不完整的紀錄。
        missing = [t for t in alert_times if t not in text]
        if missing:
            return "漏掉告警時間：" + "、".join(missing)
        if not alert_times and "未告警" not in text:
            return "沒有告警的場次沒寫「本次未告警」"
        # 觀察次數與無法判定分鐘數有的話也要寫到 —— 一句完全沒有數字的話
        # 每一道數字核對都會通過，卻什麼都沒交代。
        said = set(numbers_in(text))
        for key in ("dismissed", "unrel_min"):
            v = (claims or {}).get(key)
            if v and str(v) not in said:
                return f"漏掉{CLAIM_LABEL[key]}（{v}）"
        hit = next((w for w in _JUDGE if w in text), None)
        if hit:
            return f"含事件紀錄沒有依據的評價「{hit}」"
        # 把事實清單的欄位名稱原樣搬回來 = 照抄輸入，不是寫句子。
        # 照抄的每個數字都對得上，所以前面的核對擋不住，要另外認。
        hit = next((w for w in _ECHO if w in text), None)
        if hit:
            return "模型把輸入照抄回來，沒有寫成句子"
    return None


def _chat(client, system: str, user: str, max_tokens: Optional[int] = None) -> str:
    """呼叫模型。支援 max_tokens 的後端就帶上，不支援的照舊。"""
    try:
        return client.chat(system, user, keep_alive=0, max_tokens=max_tokens)
    except TypeError:
        return client.chat(system, user, keep_alive=0)      # 用完讓出卡


def _chat_when_free(client, system: str, user: str, max_tokens: Optional[int],
                    wait_s: float, step_s: float = 5.0) -> str:
    """卡被占用（DeviceBusy）時每 step_s 秒再試一次，最多等 wait_s 秒。

    所有床都送出治療結束之後，床邊行程還要一小段時間才真的把卡放掉；
    這段時間直接判定失敗的話，第一份草稿幾乎一定會退回範本。
    """
    from .hailo_llm import DeviceBusy
    deadline = time.monotonic() + wait_s
    while True:
        try:
            with client.lock:
                return _chat(client, system, user, max_tokens)
        except DeviceBusy:
            if time.monotonic() + step_s > deadline:
                raise
            time.sleep(step_s)


def llm_rewrite(draft: dict, client: LLMClient, wait_s: float = 60.0) -> dict:
    """請 LLM 改寫摘要並核對。回傳 {status: ok|fallback, text, reason, model, ms}。"""
    t0 = time.perf_counter()
    model = client.model

    def ms() -> int:
        return round((time.perf_counter() - t0) * 1000)

    max_chars, max_tokens = llm_limits(draft)
    try:
        model = client.resolve_model()
        text = _chat_when_free(client, LLM_SYSTEM, llm_prompt(draft), max_tokens, wait_s)
    except urllib.error.HTTPError as e:
        return {"status": "fallback", "model": model, "ms": ms(),
                "reason": f"hailo-ollama 回應錯誤 {e.code}（模型名稱對嗎？用 --llm-model 指定）"}
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        return {"status": "fallback", "model": model, "ms": ms(),
                "reason": f"連不上模型（{e}）"}
    except Exception as e:                               # noqa: BLE001 — 任何失敗都退回範本
        return {"status": "fallback", "model": model, "ms": ms(),
                "reason": str(e) or type(e).__name__}
    text = " ".join(_THINK.sub("", text).split()).strip(_QUOTES)
    reason = check_llm_text(text, draft["facts"], draft.get("claims"),
                            draft.get("alert_times"), max_chars)
    if reason:
        return {"status": "fallback", "model": model, "ms": ms(), "reason": reason,
                "raw": text}
    return {"status": "ok", "model": model, "ms": ms(), "text": text}


# --------------------------------------------------------------------------
# 選用：請 LLM 替護理師的補充文字分欄
# --------------------------------------------------------------------------
#
# 紀錄整理頁的「護理師補充」是整個系統唯一沒有結構的輸入：病人說了什麼、
# 護理師做了什麼、做完之後怎樣 —— 攝影機看不到，每個人寫法也不同。
#
# ★ 模型只回每一段的代號，一個字都不寫進紀錄。
#   程式先用標點把補充文字切段，模型對每一段回一個字母；歸到欄位裡的字
#   全部是護理師的原文。模型的輸出只要不是「剛好 N 個合法字母」就整筆不採用，
#   所以模型自己編的句子沒有進入紀錄的路徑；最壞的情況是某一段放錯欄，
#   而原文還在，護理師簽核前看得到、改得了。

NOTE_LABELS = {"S": "complaint", "A": "actions", "R": "response", "O": "other"}
NOTE_FIELD_ZH = {"complaint": "病人主訴", "actions": "護理處置",
                 "response": "處置後反應", "other": "其他"}
NOTE_MAX_SEGMENTS = 12
NOTE_MAX_CHARS = 600
NOTE_SYSTEM = (
    "你只做分類。看使用者給的一段文字，回答一個代號：\n"
    "S＝病人自己說的症狀或感受\nA＝護理人員已經做完的處置\nR＝處置之後的反應或變化\n"
    "O＝其他（還沒做的計畫、猜測、看不出來）\n"
    "只回答一個大寫字母，不要解釋。"
)
# ★ 12/17 實機量到的：一次給三段、示範答案是「SAR」時，8 筆裡有 6 筆直接回 SAR
#   （不管內容是什麼），逐段只對 8／19。模型在抄示範的答案。
#   所以改成一段一個請求、答案只有一個字母，示範四類各兩則、順序打散 ——
#   沒有哪一個答案是「示範的答案」可以照抄。
NOTE_SHOTS = (
    ("病人表示肩膀痠", "S"), ("已協助調整姿勢", "A"), ("晚點再去看一次", "O"),
    ("調整後仍覺得痠", "R"), ("已通知值班醫師", "A"), ("病人說有點頭暈", "S"),
    ("之後沒有再喊痛", "R"), ("可能是姿勢壓到", "O"),
)
# turns = 示範放在多輪對話裡（user 問、assistant 答）；inline = 示範全部寫在同一則 user 裡
NOTE_VARIANT = "turns"
# 標點，或兩個中文字之間的空白（護理師常用空白代替逗號）。英文單字之間的空白不切。
_NOTE_SPLIT = re.compile(r"[，,。；;！!？?\n]+|(?<=[\u4e00-\u9fff])[ \t\u3000]+(?=[\u4e00-\u9fff])")


def split_note(text: str) -> list[str]:
    """用標點把補充文字切段。切出來的每一段都是原文的連續片段。"""
    return [seg.strip() for seg in _NOTE_SPLIT.split(text or "") if seg.strip()]


def note_request(segment: str, variant: Optional[str] = None) -> list:
    """一段補充文字的分類請求：[(角色, 文字), ...]。"""
    if (variant or NOTE_VARIANT) == "inline":
        shots = "".join(f"文字：{t}\n代號：{lab}\n\n" for t, lab in NOTE_SHOTS)
        return [("system", NOTE_SYSTEM), ("user", shots + f"文字：{segment}\n代號：")]
    req = [("system", NOTE_SYSTEM)]
    for t, lab in NOTE_SHOTS:
        req += [("user", f"文字：{t}"), ("assistant", lab)]
    return req + [("user", f"文字：{segment}")]


def parse_note_label(out: str) -> Optional[str]:
    """模型對一段的回答 → 一個代號。不是單一個合法字母就回 None。"""
    got = re.sub(r"[\s。．.：:「」]+", "", out or "").upper()
    return got if got in NOTE_LABELS else None


def _ask_many(client, requests: list, max_tokens: int, wait_s: float,
              step_s: float = 5.0) -> list[str]:
    """連續問好幾個獨立的請求。後端做得到的話只載入一次模型（chat_many）。"""
    from .hailo_llm import DeviceBusy
    deadline = time.monotonic() + wait_s
    while True:
        try:
            with client.lock:
                if hasattr(client, "chat_many"):
                    return client.chat_many(requests, max_tokens)
                outs = []
                for req in requests:              # hailo-ollama 等 HTTP 後端：示範併進同一則 user
                    system = next((t for r, t in req if r == "system"), "")
                    user = "\n\n".join((f"{t}" if r == "user" else f"代號：{t}")
                                        for r, t in req if r != "system")
                    outs.append(_chat(client, system, user, max_tokens))
                return outs
        except DeviceBusy:
            if time.monotonic() + step_s > deadline:
                raise
            time.sleep(step_s)


# ---- 用語明確的段落由規則決定，其餘才問模型 ----
# 12/18 實機：同一種句子換一個名詞（膠帶 → 繃帶），模型的答案就從處置變成其他。
# 有明確用語的段落不該靠運氣，所以先過這幾條規則；規則認不出來的才交給模型。
# 規則只看字面，寫得保守：寧可認不出來交給模型，也不要硬猜。
NOTE_RULES = True
_RULE_LEAD = re.compile(r"^(之後|然後|接著|隨後|並且|並|再)")
_RULE_AFTER = re.compile(r"之後|後")
_RULE_STATE = re.compile(r"比較|改善|緩解|減輕|好轉|不麻|不痛|沒有再|未再|不再|恢復|消失")
_RULE_STILL = re.compile(r"仍|還是|依然|依舊")
_RULE_ACT = re.compile(r"^(已|重新|協助|給予|通知|更換|調整|檢查|固定|加強|請病人|移除|拉開|確認|衛教)")
_RULE_SAY = re.compile(r"(病人|病患|個案|家屬)(主訴|自述|說|表示|抱怨|覺得|反映|反應)|^主訴")


def note_rule(segment: str) -> Optional[str]:
    # 一段文字有明確用語時回代號，否則回 None（交給模型）。
    seg = segment.strip()
    if (_RULE_AFTER.search(seg) and _RULE_STATE.search(seg)) or _RULE_STILL.search(seg):
        return "R"                      # 處置之後的變化，或「仍／還是」
    if _RULE_ACT.search(_RULE_LEAD.sub("", seg)):
        return "A"                      # 以處置動詞開頭
    if _RULE_SAY.search(seg):
        return "S"                      # 病人或家屬說的話
    return None


def note_fields(segments: list[str], labels: str) -> dict:
    """依代號把原文歸到四個欄位。同一欄的多段用「；」接起來。"""
    fields = {k: [] for k in NOTE_FIELD_ZH}
    for seg, lab in zip(segments, labels):
        fields[NOTE_LABELS[lab]].append(seg)
    return {k: "；".join(v) for k, v in fields.items()}


def classify_note(text: str, client, wait_s: float = 30.0,
                  variant: Optional[str] = None, allow_model: bool = True) -> dict:
    """請 LLM 替補充文字分欄。回傳 {status: ok|fallback, segments, fields, reason, model, ms}。

    一段一個請求。某一段的回答不是合法代號時，那一段放進「其他」並記在 unsure；
    每一段都不合法才整筆不採用。不論哪一種，歸欄的字都是護理師的原文。
    """
    t0 = time.perf_counter()

    def out(status: str, **kw) -> dict:
        return {"status": status, "model": getattr(client, "model_name", None),
                "ms": round((time.perf_counter() - t0) * 1000), **kw}

    text = (text or "").strip()
    segments = split_note(text)
    if not segments:
        return out("fallback", reason="沒有可以整理的文字")
    if len(text) > NOTE_MAX_CHARS or len(segments) > NOTE_MAX_SEGMENTS:
        return out("fallback", reason=f"補充文字太長（{len(segments)} 段），請手動分欄")
    ruled = [note_rule(seg) if NOTE_RULES else None for seg in segments]
    ask = [i for i, lab in enumerate(ruled) if lab is None]
    raws: list[str] = []
    if ask and not allow_model:
        # 卡還在監測用：有段落要問模型就整筆先不做（呼叫端會請護理師等）
        return out("fallback", reason="有段落需要模型判斷，但現在不能用模型")
    if ask:
        try:
            client.resolve_model()
            raws = _ask_many(client, [note_request(segments[i], variant) for i in ask], 4, wait_s)
        except Exception as e:                           # noqa: BLE001 — 任何失敗都維持原文
            return out("fallback", reason=str(e) or type(e).__name__)
    parsed = list(ruled)
    for i, r in zip(ask, raws):
        parsed[i] = parse_note_label(_THINK.sub("", r))
    unsure = [i for i, lab in enumerate(parsed) if lab is None]
    if len(unsure) == len(segments):
        return out("fallback", raw=[r[:40] for r in raws],
                   reason="模型的回答不是分類代號，沒有採用")
    labels = "".join(lab or "O" for lab in parsed)
    by = ["rule" if lab is not None else "model" for lab in ruled]
    return out("ok", labels=labels, unsure=unsure, by=by,
               by_rule=by.count("rule"), by_model=by.count("model"),
               segments=[{"text": seg, "label": lab, "field": NOTE_LABELS[lab], "by": b}
                         for seg, lab, b in zip(segments, labels, by)],
               fields=note_fields(segments, labels))
