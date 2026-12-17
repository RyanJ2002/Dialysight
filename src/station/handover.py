"""
交班摘要 —— 本班到現在的重點，給下一班的護理師。

----------------------------------------------------------------------
誰寫內容、誰寫措辭
----------------------------------------------------------------------
內容一律由這裡的範本從事件紀錄產生：每個數字、時間、床號都來自護理站
自己收到的資料。LLM（選用）只能改寫措辭，改寫後再核對一次：

  · 每個數字與時間都要在範本裡找得到（records.fact_check 同一套）
  · 範本裡的每一床都要還在，也不能多出範本沒有的床
  · 不能用中文數字、不能出現臨床建議用語

任何一項不過就退回範本。交班摘要不在告警路徑上，但它會被下一班的人
當成事實讀，所以規則跟紀錄草稿一樣嚴。

----------------------------------------------------------------------
為什麼 LLM 要等所有床停止
----------------------------------------------------------------------
LLM 跑在同一張 Hailo-10H 上（hailo-ollama）。床邊在監測時卡不是空的：
另一個行程開卡會拿到 HAILO_OUT_OF_PHYSICAL_DEVICES，就算開得了，卡上
多一個 network group 也曾讓第 3 路卡死。所以**監測優先**：只有所有床次
都明確結束時才呼叫 LLM。判斷寫在 nurse_station.Store.idle_for_ai()。

範本版不用卡，隨時都能產生 —— 交班常常發生在透析途中。

★ 範本刻意不用「建議」之類的字：check_rewrite 會拒絕含臨床建議用語的
  輸出，範本裡有的話 LLM 照抄回來就會被自己的範本擋掉。
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from .records import _ADVICE, _CN_NUMBER, fact_check, numbers_in

STATE = {
    "normal": ("穩定", "Stable"),
    "watching": ("觀察中", "Watching"),
    "alert": ("告警", "Alert"),
    "unreliable": ("無法判定", "No reading"),
    "care": ("照護中", "At bedside"),
    "baseline": ("建立基準", "Baseline"),
    "offline": ("離線", "Offline"),
    "never": ("從未上線", "Never connected"),
    "awaiting": ("等待連線", "Awaiting connection"),
    "ended": ("治療結束", "Treatment ended"),
}

CAUSE = {
    "no_person_in_bed": ("可能仍在床上", "likely still in bed"),
    "no_person_left_bed": ("可能已離開床位", "likely left the bed"),
}

_BED = re.compile(r"Bed\s*0*(\d+)", re.I)


def bed_label(bed: str) -> str:
    """Bed04 → Bed 04（跟護理站畫面上的寫法一致）。"""
    m = re.fullmatch(r"([A-Za-z]+)\s*(\d+)", bed or "")
    return f"{m.group(1)} {m.group(2)}" if m else str(bed)


def _hm(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).strftime("%H:%M")


def _mins(seconds: float) -> int:
    return max(0, int(round(seconds / 60)))


def _dur(seconds: float) -> tuple[str, str]:
    """(中文, 英文)。不滿一分鐘不要寫成「0 分」。"""
    if seconds < 60:
        return "未滿 1 分", "under 1 min"
    m = _mins(seconds)
    return f"{m} 分", f"{m} min"


def _nurse_en(name: str) -> str:
    return re.sub(r"^護理師\s*", "Nurse ", name or "")


def build(rows: list[dict], events: list[dict], sessions: dict, signed: dict,
          started: float, now: float, heartbeat_s: float) -> dict:
    """從護理站目前的狀態組出交班摘要。rows 是 Store.snapshot()['beds']。"""
    per_bed = []
    # (嚴重度, 中文, 英文)。交班第一眼要看到最急的，所以最後照嚴重度排，
    # 同一級內維持床號順序。
    opens: list[tuple[int, str, str]] = []
    tot_alerts = tot_acked = 0
    ack_times: list[int] = []

    for r in rows:
        bed = r["bed"]
        name = bed_label(bed)
        disp = r.get("display", "normal")
        st_zh, st_en = STATE.get(disp, (disp, disp))

        evs = [e for e in events if e.get("bed") == bed]
        n = len(evs)
        slow = sum(1 for e in evs if e.get("channel") == "slow")
        fast = sum(1 for e in evs if e.get("channel") == "fast")
        acked = [e for e in evs if e.get("ack_by")]
        secs = [int(e["ack_after_s"]) for e in acked if e.get("ack_after_s") is not None]
        tot_alerts += n
        tot_acked += len(acked)
        ack_times += secs

        unrel_min = round(sum(s.get("unreliable_n", 0) for s in sessions.values()
                              if s.get("bed") == bed) * heartbeat_s / 60)
        unsigned = [sid for sid, s in sessions.items()
                    if s.get("bed") == bed and s.get("end") is not None and sid not in signed]

        # ---- 待處理：嚴重的排前面 ----
        p = r.get("pending")
        if p:
            dz, de = _dur(p.get("since_s", 0))
            opens.append((0, f"{name} 告警未確認（" + (dz if dz.startswith("未滿") else f"已 {dz}") + "）",
                          f"{name} alert not acknowledged ({de})"))
        off = r.get("offline")
        if off and disp in ("offline", "never"):
            dz, de = _dur(off.get("since_s", 0))
            who = (off.get("acked") or {}).get("by")
            if disp == "never":
                zh, en = f"{name} 從未上線", f"{name} never connected"
            else:
                zh, en = f"{name} 離線 {dz}", f"{name} offline {de}"
            if who:
                zh += f"（{who} 已知悉）"
                en += f" (acknowledged by {_nurse_en(who)})"
            opens.append((1, zh, en))
        if r.get("open_at_end"):
            opens.append((2, f"{name} 結束時仍在告警中", f"{name} ended while still alerting"))
        if disp == "unreliable":
            cz, ce = CAUSE.get(r.get("cause") or "", (None, None))
            opens.append((3, f"{name} 目前無法判定" + (f"（{cz}）" if cz else ""),
                          f"{name} no reading now" + (f" ({ce})" if ce else "")))
        if unsigned:
            opens.append((4, f"{name} 紀錄尚未簽核" + (f"（{len(unsigned)} 份）" if len(unsigned) > 1 else ""),
                          f"{name} record not signed" + (f" ({len(unsigned)})" if len(unsigned) > 1 else "")))

        # ---- 各床一行 ----
        zh = f"{name} {st_zh} · 本班告警 {n}"
        en = f"{name} {st_en} · alerts this shift {n}"
        if n:
            parts_zh = [f"漸進 {slow}"] * bool(slow) + [f"突發 {fast}"] * bool(fast)
            parts_en = [f"{slow} gradual"] * bool(slow) + [f"{fast} sudden"] * bool(fast)
            if parts_zh:
                zh += f"（{'、'.join(parts_zh)}）"
                en += f" ({', '.join(parts_en)})"
            if acked:
                zh += f"，已確認 {len(acked)}"
                en += f", {len(acked)} acknowledged"
                if len(secs) == 1:
                    zh += f"（{secs[0]} 秒）"
                    en += f" ({secs[0]} s)"
        if disp == "care" and r.get("pause"):
            rm = _mins(r["pause"].get("remaining_s", 0))
            zh += f" · 照護中，剩 {rm} 分"
            en += f" · at bedside, {rm} min left"
        if unrel_min:
            zh += f" · 無法判定約 {unrel_min} 分"
            en += f" · about {unrel_min} min with no reading"
        per_bed.append({"bed": bed, "display": disp, "alerts": n, "slow": slow, "fast": fast,
                        "acked": len(acked), "unreliable_min": unrel_min,
                        "unsigned": len(unsigned), "zh": zh, "en": en})

    opens.sort(key=lambda o: o[0])           # sort 是穩定的：同一級維持床號順序
    open_zh = [o[1] for o in opens]
    open_en = [o[2] for o in opens]
    avg = round(sum(ack_times) / len(ack_times)) if ack_times else None
    mins = _mins(now - started)
    dz, de = _dur(now - started)
    head_zh = (f"本班 {_hm(started)} 起，共 {dz} · 床位 {len(rows)} · "
               f"告警 {tot_alerts} 次，已確認 {tot_acked} 次"
               + (f"（平均 {avg} 秒）" if avg is not None else ""))
    head_en = (f"Shift since {_hm(started)}, {de} · {len(rows)} beds · "
               f"{tot_alerts} alerts, {tot_acked} acknowledged"
               + (f" (avg {avg} s)" if avg is not None else ""))

    text_zh = "\n".join(
        [f"交班摘要 · {_hm(now)}", head_zh, "", "待處理"]
        + ([f"・{x}" for x in open_zh] or ["・無"])
        + ["", "各床"] + [f"・{b['zh']}" for b in per_bed])
    text_en = "\n".join(
        [f"Handover · {_hm(now)}", head_en, "", "Open items"]
        + ([f"- {x}" for x in open_en] or ["- None"])
        + ["", "Beds"] + [f"- {b['en']}" for b in per_bed])

    return {"generated_at": now, "since": started, "minutes": mins,
            "totals": {"beds": len(rows), "alerts": tot_alerts, "acknowledged": tot_acked,
                       "avg_ack_s": avg,
                       "ended": sum(1 for r in rows if r.get("display") == "ended")},
            "since_hm": _hm(started),
            "open": open_zh, "open_en": open_en, "beds": per_bed,
            "text_zh": text_zh, "text_en": text_en}


# --------------------------------------------------------------------------
# LLM 改寫（選用）
# --------------------------------------------------------------------------

PROMPT_ZH = (
    "你是血液透析室的護理交班助手。下面是一份由系統產生的交班摘要。"
    "請只改寫措辭，讓它讀起來更自然、適合口頭交班。規則："
    "不可新增、刪除或更改任何數字、時間或床號；每一床都必須保留；"
    "「待處理」的每一項都必須保留；一律使用阿拉伯數字；"
    "不可加入任何臨床判斷或建議。只輸出改寫後的摘要。")

PROMPT_EN = (
    "You are a handover assistant in a hemodialysis unit. Below is a handover summary "
    "generated by the system. Rewrite the wording only, so it reads naturally for a "
    "verbal handover. Rules: do not add, remove or change any number, time or bed "
    "number; keep every bed; keep every open item; use digits; add no clinical "
    "judgement or advice. Output only the rewritten summary.")


def facts_of(template: str) -> set[str]:
    """範本裡的數字與時間。整數多收一個去掉前導零的寫法（Bed 04 → 4）。"""
    toks = numbers_in(template)
    out = set(toks)
    out |= {str(int(t)) for t in toks if t.isdigit()}
    return out


def check_rewrite(out: str, template: str) -> Optional[str]:
    """LLM 的改寫能不能用。可以回傳 None，不行回傳原因。"""
    if not out or not out.strip():
        return "模型沒有回應內容"
    if len(out) > max(600, 2 * len(template)):
        return f"輸出太長（{len(out)} 字）"
    bad = fact_check(out, facts_of(template))
    if bad:
        return "數字對不上範本：" + "、".join(bad[:5])
    beds_t = {int(m) for m in _BED.findall(template)}
    beds_o = {int(m) for m in _BED.findall(out)}
    if beds_o - beds_t:
        return "出現範本裡沒有的床位：" + "、".join(str(b) for b in sorted(beds_o - beds_t))
    if beds_t - beds_o:
        return "漏掉了床位：" + "、".join(str(b) for b in sorted(beds_t - beds_o))
    if _CN_NUMBER.search(out):
        return "用了中文數字，無法逐一核對"
    hit = next((w for w in _ADVICE if w in out), None)
    if hit:
        return f"含臨床建議用語「{hit}」"
    return None
