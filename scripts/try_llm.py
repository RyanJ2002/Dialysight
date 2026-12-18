#!/usr/bin/env python3
# 本地 LLM 實測：不用開護理站，直接用護理站實際會送的 prompt 與核對規則跑一輪。
#
#   A. 護理師補充文字分欄（模型只回代號）
#   B. 單床紀錄的兩句重點（新寫法）
#
# 用法（先關掉床邊程式與 UGen Utility，卡要是空的）：
#     python scripts/try_llm.py --llm hailo            兩項都跑
#     python scripts/try_llm.py --llm hailo --task notes
#     python scripts/try_llm.py --llm mock             沒有卡時確認這支腳本跑得起來
#
# 每一筆都印出：送了什麼、模型原樣回了什麼、有沒有採用、載入與生成各幾秒。
# 結尾有一張總表（給簡報截圖用），完整結果存到 results/llm_trial/。
#
# ★ 這裡印的秒數就是實測值。沒跑過的數字不要寫進簡報。

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.station import records as R                      # noqa: E402
from src.station.hailo_llm import (DEFAULT_HEF, HailoGenAIClient,  # noqa: E402
                                   MockLLMClient, mock_reply)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# (補充文字, 預期代號)。預期代號是人工標的，用來算正確率。
NOTE_CASES = [
    ("病人說右手有點麻，已重新固定膠帶，固定後病人說比較不麻了。", "SAR"),
    ("重新固定右手針具與膠帶；病人表示沒有不舒服", "AS"),
    ("已請病人把手放回扶手，之後沒有再移動", "AR"),
    ("病人睡著翻身，蓋被子遮住手臂，已把被子拉開", "OOA"),
    ("病人說穿刺處會痛，已檢查穿刺處並通知醫師，稍後再評估", "SAO"),
    ("可能是家屬探視時碰到手臂", "O"),
    ("已加一條膠帶固定，病人說還是有點麻", "AR"),
    ("病人說想上廁所，已協助使用便盆，之後重新確認管路位置", "SAA"),
]


def _session(events, dismissed, unrel_min, open_at_end=False):
    start, dur = 1_700_000_000.0, 14520.0
    return {"bed": "Bed03", "first": start, "last": start + dur, "events": events,
            "end": {"duration": dur, "dismissed": dismissed, "open_at_end": open_at_end},
            "watch_eps": [], "unrel_eps": [],
            "unreliable_n": int(unrel_min * 60 / R.HEARTBEAT_S), "status_n": 2900, "pauses": 0}


def _alert(eid, off, peak, dur, ack=None, channel="slow"):
    e = {"channel": channel, "feature": "arm_displacement", "peak": peak,
         "duration": dur, "eid": eid, "t_offset": off}
    if ack is not None:
        e.update(ack_after_s=ack, ack_by="護理師 A")
    return e


SUMMARY_CASES = [
    ("一筆已確認", _session([_alert(1, 7860.0, 0.21, 18.0, 42)], 2, 3)),
    ("三筆其中一筆未確認", _session([_alert(1, 2100.0, 0.19, 22.0, 31), _alert(2, 6120.0, 0.24, 9.0),
                             _alert(3, 11880.0, 0.33, 40.0, 65)], 4, 1)),
    ("沒有告警但遮蔽很久", _session([], 1, 46)),
]


def make_client(args):
    if args.llm == "hailo":
        return HailoGenAIClient(args.llm_hef)
    if args.llm == "mock":
        return MockLLMClient(mock_reply)
    return R.LLMClient(args.llm, args.llm_model)


def timing(client) -> dict:
    last = getattr(client, "last", None) or {}
    return {k: last.get(k) for k in ("load_s", "generate_s", "each_s", "had_think", "raw")}


def line(ch="=") -> None:
    print(ch * 72)


# 前兩種把規則關掉，量的是模型自己；第三種是護理站實際在用的（規則先、模型後）
NOTE_VARIANTS = (("turns", "示範放在多輪對話"), ("inline", "示範寫在同一則訊息"),
                 ("rules", "正式版：用語明確的段落由規則決定，其餘問模型"))


def run_notes(client, rows) -> None:
    for variant, vname in NOTE_VARIANTS:
        line()
        print(f"A. 護理師補充文字分欄 · {vname}（一段一個請求，模型只回一個代號）")
        R.NOTE_RULES = variant == "rules"
        for text, expect in NOTE_CASES:
            segs = R.split_note(text)
            client.last = {}
            t0 = time.perf_counter()
            r = R.classify_note(text, client, variant=None if variant == "rules" else variant)
            total = round(time.perf_counter() - t0, 2)
            tm = timing(client)
            got = r.get("labels") or ""
            seg_ok = sum(1 for a, b in zip(got, expect) if a == b) if r["status"] == "ok" else 0
            line("-")
            print(f"補充：{text}")
            print(f"切段：{' ｜ '.join(segs)}")
            print(f"模型原樣輸出：{tm.get('raw')!r}")
            if r["status"] == "ok":
                for k, zh in R.NOTE_FIELD_ZH.items():
                    if r["fields"][k]:
                        print(f"  {zh}：{r['fields'][k]}")
                print(f"代號 {got}（人工標的是 {expect}）｜{'✓ 全對' if got == expect else '△ 有段落放錯欄'}"
                      + (f"｜{len(r['unsure'])} 段答不出代號，放進其他" if r.get("unsure") else ""))
            else:
                print(f"✗ 沒有採用：{r['reason']}")
            print(f"載入 {tm.get('load_s')} 秒｜生成 {tm.get('generate_s')} 秒（各段 {tm.get('each_s')}）｜整筆 {total} 秒")
            rows.append({"task": "notes", "variant": variant, "variant_name": vname, "text": text,
                         "expect": expect, "got": got, "status": r["status"],
                         "reason": r.get("reason"), "unsure": len(r.get("unsure") or []),
                         "segments": len(segs), "segments_correct": seg_ok,
                         "exact": got == expect, "total_s": total, **tm})


def run_summary(client, rows) -> None:
    line()
    print("B. 單床紀錄的兩句重點（只給算好的事實，不給範本寫好的句子）")
    for name, sess in SUMMARY_CASES:
        d = R.build_draft("try", sess, [])
        t0 = time.perf_counter()
        r = R.llm_rewrite(d, client, wait_s=0.0)
        total = round(time.perf_counter() - t0, 2)
        tm = timing(client)
        line("-")
        print(f"場次：{name}")
        print("送給模型的事實：")
        print("  " + R.llm_facts(d).replace("\n", "\n  "))
        print(f"範本原本的摘要：{d['headline']}")
        print(f"模型原樣輸出：{tm.get('raw')!r}")
        if r["status"] == "ok":
            print(f"✓ 採用：{r['text']}")
        else:
            print(f"✗ 退回範本：{r['reason']}")
        print(f"載入 {tm.get('load_s')} 秒｜生成 {tm.get('generate_s')} 秒｜整筆 {total} 秒")
        rows.append({"task": "summary", "case": name, "facts": R.llm_facts(d),
                     "template": d["headline"], "status": r["status"],
                     "text": r.get("text"), "reason": r.get("reason"), "total_s": total, **tm})


def med(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    return xs[len(xs) // 2] if xs else None


def summary_table(rows, client, args) -> str:
    notes = [r for r in rows if r["task"] == "notes"]
    summ = [r for r in rows if r["task"] == "summary"]
    out = [f"本地 LLM 實測 · {client.model_name} · {args.llm} · {time.strftime('%Y-%m-%d %H:%M')}", ""]
    for variant, vname in NOTE_VARIANTS:
        ns = [r for r in notes if r["variant"] == variant]
        if not ns:
            continue
        labs = "".join(r["got"] for r in ns)
        want = "".join(r["expect"] for r in ns)
        out += [f"A. 補充文字分欄 · {vname}",
                f"  整筆全對                  {sum(1 for r in ns if r['exact'])} / {len(ns)} 筆",
                f"  逐段放對欄                {sum(r['segments_correct'] for r in ns)} / {sum(r['segments'] for r in ns)} 段",
                f"  答不出代號的段落          {sum(r['unsure'] for r in ns)} 段",
                f"  模型回的代號分布          " + "　".join(f"{k} {labs.count(k)}" for k in "SARO")
                + "（人工標的是 " + "　".join(f"{k} {want.count(k)}" for k in "SARO") + "）",
                f"  生成時間（中位數）        {med([r.get('generate_s') for r in ns])} 秒",
                f"  含載入的整筆時間（中位數）{med([r['total_s'] for r in ns])} 秒", ""]
    if summ:
        out += ["B. 兩句重點",
                f"  通過核對並採用            {sum(1 for r in summ if r['status'] == 'ok')} / {len(summ)} 筆",
                f"  生成時間（中位數）        {med([r.get('generate_s') for r in summ])} 秒",
                f"  含載入的整筆時間（中位數）{med([r['total_s'] for r in summ])} 秒"]
        for r in summ:
            out.append(f"  · {r['case']}：" + ("採用" if r["status"] == "ok" else f"退回（{r['reason']}）"))
        out.append("")
    loads = [r.get("load_s") for r in rows]
    out.append(f"模型載入時間（中位數）{med(loads)} 秒；每一筆都重新載入，用完就把卡釋放")
    if args.llm == "mock":
        out.append("★ 這是假模型的結果，只代表腳本跑得起來，不能當成實測數字。")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="hailo", metavar="hailo|mock|URL")
    ap.add_argument("--llm-hef", default=DEFAULT_HEF)
    ap.add_argument("--llm-model", default="auto")
    ap.add_argument("--task", choices=["all", "notes", "summary"], default="all")
    ap.add_argument("--out", default="results/llm_trial")
    ap.add_argument("--text", action="append", default=None,
                    help="只試你自己打的補充文字（可以給好幾次）。不跑內建案例，也不存檔")
    args = ap.parse_args()

    client = make_client(args)
    if args.text:
        # 跟護理站按「AI 分欄」走同一條路：同一個切段、同一組規則、同一份 prompt
        for text in args.text:
            client.last = {}
            t0 = time.perf_counter()
            r = R.classify_note(text, client)
            total = round(time.perf_counter() - t0, 2)
            tm = timing(client)
            line("-")
            print(f"補充：{text}")
            print(f"切段：{' ｜ '.join(R.split_note(text))}")
            print(f"模型原樣輸出：{tm.get('raw')!r}")
            if r["status"] == "ok":
                for k, zh in R.NOTE_FIELD_ZH.items():
                    if r["fields"][k]:
                        print(f"  {zh}：{r['fields'][k]}")
            else:
                print(f"✗ 沒有採用：{r['reason']}")
            if r["status"] == "ok":
                print("來源：" + "　".join(("規則" if b == "rule" else "模型") for b in r["by"]))
            if r.get("by_model") == 0:
                print(f"全部由規則決定，沒有呼叫模型｜整筆 {total} 秒")
            else:
                print(f"載入 {tm.get('load_s')} 秒｜生成 {tm.get('generate_s')} 秒（各段 {tm.get('each_s')}）｜整筆 {total} 秒")
        return
    rows: list[dict] = []
    try:
        if args.task in ("all", "notes"):
            run_notes(client, rows)
        if args.task in ("all", "summary"):
            run_summary(client, rows)
    finally:
        table = summary_table(rows, client, args)
        line()
        print(table)
        line()
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        (out / f"trial_{stamp}.json").write_text(
            json.dumps({"llm": args.llm, "model": client.model_name, "rows": rows},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        (out / f"trial_{stamp}.txt").write_text(table + "\n", encoding="utf-8")
        print(f"完整結果 → {out / f'trial_{stamp}.json'}（把這個檔案傳回來）")


if __name__ == "__main__":
    main()
