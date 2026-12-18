#!/usr/bin/env python3
"""
自我測試 —— 不需要影片、不需要硬體，驗證整套系統有沒有裝對。

用法：
    python scripts/selftest.py

跑完會告訴你哪些子系統正常、哪些缺套件。
全部通過代表核心邏輯沒問題；要重現簡報裡的實測數字才需要素材與 UGen300
（跑完會印出那些指令）。

★ 這支腳本也是給評審看的：它證明核心邏輯可以在任何機器上重現，
  不依賴我們的影片或硬體。
"""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

# Windows 的繁中主控台預設 cp950，而這支腳本會印 ✓ ✗ ★ 之類的符號。
# 輸出被 pipe 或重導向時 Python 改用系統編碼 → UnicodeEncodeError，
# 而且只在被別的程式接走時才炸，直接在主控台跑看不出來。
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PASS, FAIL, SKIP = "✓", "✗", "–"
results: list[tuple[str, str, str]] = []


def record(name: str, ok: bool | None, detail: str = "") -> None:
    mark = SKIP if ok is None else (PASS if ok else FAIL)
    results.append((mark, name, detail))
    print(f"  {mark} {name:<34}{detail}")


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * 62}")


# --------------------------------------------------------------------------

def test_imports() -> bool:
    section("1. 模組載入")
    ok = True
    for mod, label in [
        ("src.inference.base", "推論契約 base.py"),
        ("src.inference.subject", "受試者選擇 subject.py"),
        ("src.temporal.filter", "層 0 filter.py"),
        ("src.temporal.features", "層 1 features.py"),
        ("src.temporal.smooth", "層 2 smooth.py"),
        ("src.temporal.window", "層 3 window.py"),
        ("src.temporal.state_machine", "層 4 state_machine.py（慢通道）"),
        ("src.temporal.fast_channel", "層 4 fast_channel.py（快通道）"),
        ("src.fusion", "層 5 fusion.py"),
        ("src.pipeline", "管線 pipeline.py"),
        ("src.report", "紀錄 report.py"),
        ("src.sink", "輸出層 sink.py"),
    ]:
        try:
            __import__(mod)
            record(label, True)
        except Exception as e:
            record(label, False, str(e)[:40])
            ok = False

    for mod, label in [("cv2", "OpenCV（視覺化需要）"),
                       ("matplotlib", "matplotlib（診斷圖需要）"),
                       ("ultralytics", "ultralytics（實際推論需要）"),
                       ("yaml", "PyYAML（讀 config 需要）")]:
        try:
            __import__(mod)
            record(label, True)
        except ImportError:
            record(label, None, "未安裝")
    return ok


def test_window() -> bool:
    section("2. 滑動窗 O(1) 統計")
    from src.temporal.window import SlidingWindow

    w = SlidingWindow(duration_s=10.0)
    for i in range(200):
        w.push(i * 0.1, 0.01 * i * 0.1)
    s = w.stats()

    slope_ok = abs(s.slope - 0.01) < 1e-4
    evict_ok = s.n <= 101
    record("趨勢斜率計算", slope_ok, f"slope={s.slope:.5f}（應為 0.01000）")
    record("窗長淘汰", evict_ok, f"n={s.n}（10 秒 @10FPS 應 ≤ 101）")
    return slope_ok and evict_ok


def test_state_machine() -> bool:
    section("3. 狀態機 — 偽陽性對照 ★ 核心論點")
    from src.temporal.state_machine import (
        HysteresisStateMachine, SingleThresholdStateMachine, StateMachineConfig,
    )

    cfg = StateMachineConfig(enter_threshold=0.15, exit_threshold=0.10,
                             t_enter=1.0, t_confirm=5.0, t_exit=3.0, cooldown=30.0)
    ours = HysteresisStateMachine("arm_displacement", cfg)
    base = SingleThresholdStateMachine("arm_displacement", 0.15)

    random.seed(0)
    confirmed = 0
    for i in range(1200):                       # 120 秒 @10FPS
        t = i * 0.1
        if 40.0 <= t <= 70.0:                   # 真事件：30 秒漸進漂移
            v = 0.10 + 0.012 * (t - 40.0)
        else:                                   # 其餘：2% 機率雜訊尖峰
            v = 0.05 + (0.25 if random.random() < 0.02 else 0.0)
        if ours.update(t, v) is not None:
            confirmed += 1
        base.update(t, v)

    n_base = len(base.confirmed_events())
    caught = confirmed >= 1
    reduced = confirmed < n_base / 3

    record("對照組（單閾值）告警", True, f"{n_base} 次")
    record("實驗組（時序版）告警", True, f"{confirmed} 次")
    record("真事件有抓到", caught)
    record("偽陽性大幅下降", reduced,
           f"降幅 {100 * (1 - confirmed / n_base):.1f}%" if n_base else "")
    return caught and reduced


def test_fast_channel() -> bool:
    section("4. 快通道 — 突發偵測 vs 偵測跳點 ★")
    from src.temporal.fast_channel import FastChannel, FastChannelConfig

    cfg = FastChannelConfig(window_s=1.0, amplitude_threshold=0.12,
                            min_samples=5, t_persist=0.8, cooldown=15.0)

    def drive(shape) -> tuple[int, int]:
        """回傳 (確認的事件數, 被當成跳點擋下的次數)。"""
        fc = FastChannel(cfg)
        n = 0
        for i in range(600):                 # 60 秒 @10FPS
            t = i * 0.1
            if fc.update(t, shape(t)) is not None:
                n += 1
        return n, fc.report()["glitch_rejected"]

    # (a) 真實突發：20 秒時手臂跳到新位置，然後停在那裡
    real, real_rej = drive(lambda t: 0.20 if t >= 20.0 else 0.02)

    # (b) 偵測跳點：單格暴衝，下一格就回來
    def glitch(t):
        return 0.30 if abs(t - 20.0) < 0.05 else 0.02
    fake, fake_rej = drive(glitch)

    # (c) 緩慢漂移：60 秒走完 0.20，快通道**不該**叫（那是慢通道的事）
    slow, _ = drive(lambda t: 0.02 + 0.003 * t)

    # (d) ★ 回歸測試：參考值必須取自振幅窗「之前」，不能取窗內前半段。
    #
    #     實際踩過的 bug：觸發時機偏晚時，振幅窗已經橫跨跳變點，
    #     前半段中位數落在跳變前後之間（實測 0.2269，真值 0.13），
    #     signed 位移因此算小 → 真實的持續位移被算進 glitch_rejected。
    #
    #     直接檢查機制，不靠時序湊巧：讓振幅窗內**完全沒有**跳變前的值。
    #     參考值若是從窗內算的，必然 ≥ 0.30；只有從窗前的參考區取，
    #     才會得到真正的靜止水準 0.13。任何「從窗內取參考值」的寫法都會紅。
    fc = FastChannel(FastChannelConfig(window_s=1.0, amplitude_threshold=0.12,
                                       min_samples=5, min_ref_samples=4,
                                       ref_window_s=2.0, t_persist=0.8))
    REST = 0.13

    def feed(fc, t, v):
        """餵一格，並在「剛觸發驗證」的那一刻回傳當時的參考值。"""
        before = fc._pending
        fc.update(t, v)
        return (fc._pending.reference
                if before is None and fc._pending is not None else None)

    captured = None
    for i in range(40):                       # 0.0–3.9 秒靜止，填滿參考區
        feed(fc, i * 0.1, REST)

    # ★ 關鍵：觸發要被延後到振幅窗內已經沒有跳變前的值。
    #   真實世界造成延後的原因是前一次事件的冷卻期 —— 這裡直接設定
    #   冷卻結束時間來模擬那個情境（這就是實際出 bug 的條件）。
    fc._cooldown_until = 5.0

    # 4.0 秒起手臂已經在外側並持續往外移（0.30 → 0.45）
    for n, i in enumerate(range(40, 51)):
        r = feed(fc, i * 0.1, 0.30 + 0.015 * n)
        if r is not None and captured is None:
            captured = r
    for i in range(51, 75):                   # 維持在外側
        feed(fc, i * 0.1, 0.45)

    ref_ok = captured is not None and abs(captured - REST) < 1e-6
    ref_got = f"{captured:.4f}" if captured is not None else "未觸發"
    post_rej = fc.report()["glitch_rejected"]

    record("真實突發有抓到", real >= 1, f"{real} 次")
    record("偵測跳點被擋下 ★", fake == 0 and fake_rej >= 1,
           f"告警 {fake} 次，擋下 {fake_rej} 次")
    record("緩慢漂移不誤觸", slow == 0,
           f"{slow} 次（這段該由慢通道處理）")
    record("參考值取自振幅窗之前 ★", ref_ok,
           f"ref={ref_got}（應為 {REST}；從窗內取必 ≥ 0.30）")
    record("持續位移不算跳點", post_rej == 0, f"誤判 {post_rej} 次")

    return (real >= 1 and fake == 0 and fake_rej >= 1
            and slow == 0 and ref_ok and post_rej == 0)


def test_fusion() -> bool:
    section("5. 融合層 — 遮蔽時說「不知道」而非「正常」★")
    from src.fusion import ConsensusFusion, FusionConfig, Reliability, default_signals

    fuse = ConsensusFusion(FusionConfig(enabled=True, signals=default_signals(False)))

    # ★ 閘門是「每個特徵自己依賴的關鍵點」的可見率，不是全身 17 點。
    #   躺著蓋被子的病人膝蓋腳踝永遠看不到，用全身可見率會永遠判成不可信。
    full = {"arm_displacement_visibility": 1.0, "torso_angle_visibility": 1.0}

    clear_normal = fuse.update({"arm_displacement": 0.02, "torso_angle": 2.0, **full})
    clear_alarm = fuse.update({"arm_displacement": 0.30, "torso_angle": 35.0, **full})
    # 全部遮蔽：兩個特徵的關鍵點都不見了
    occluded = fuse.update({"arm_displacement": float("nan"),
                            "torso_angle": float("nan"),
                            "arm_displacement_visibility": 0.0,
                            "torso_angle_visibility": 0.0})
    # 被子蓋住手臂：手腕不見，軀幹四點還在 → 軀幹照常投票
    partial = fuse.update({"arm_displacement": float("nan"),
                           "torso_angle": 30.0,
                           "arm_displacement_visibility": 0.5,
                           "torso_angle_visibility": 1.0})

    ok_normal = clear_normal.reliability is Reliability.OK and clear_normal.risk < 0.2
    ok_alarm = clear_alarm.reliability is Reliability.OK and clear_alarm.risk > 0.8
    # ★ 最重要的一條：遮蔽時不可以回報「正常」
    ok_unknown = (occluded.reliability is Reliability.UNRELIABLE
                  and not occluded.usable)
    ok_partial = partial.reliability is not Reliability.OK and partial.usable

    record("清楚畫面 · 正常", ok_normal,
           f"risk={clear_normal.risk:.2f} conf={clear_normal.confidence:.2f}")
    record("清楚畫面 · 異常", ok_alarm,
           f"risk={clear_alarm.risk:.2f} conf={clear_alarm.confidence:.2f}")
    record("全遮蔽 → UNRELIABLE ★", ok_unknown,
           f"{occluded.reliability.value}（不是 normal）")
    record("被子蓋手臂 → 軀幹照常投票", ok_partial,
           f"{partial.reliability.value} conf={partial.confidence:.2f}")

    # required 開關：主訊號不可用時直接判為 UNRELIABLE（預設關閉）
    sigs = default_signals(False)
    sigs[0].required = True
    strict = ConsensusFusion(FusionConfig(enabled=True, signals=sigs))
    s_covered = strict.update({"arm_displacement": float("nan"),
                               "torso_angle": 30.0,
                               "arm_displacement_visibility": 0.0,
                               "torso_angle_visibility": 1.0})
    s_clear = strict.update({"arm_displacement": 0.30, "torso_angle": 30.0, **full})
    ok_req = (s_covered.reliability is Reliability.UNRELIABLE
              and s_clear.reliability is Reliability.OK)
    record("required 開關可改成嚴格模式", ok_req,
           "開啟後蓋住手臂即判定不可信（預設關閉，待 10/9 實測後決定）")

    return ok_normal and ok_alarm and ok_unknown and ok_partial and ok_req


def test_subject() -> bool:
    section("6. 受試者選擇 — 多人畫面中認出病人")
    from src.inference.base import NUM_KEYPOINTS, KP, Keypoint
    from src.inference.subject import BedROI, SubjectConfig, SubjectSelector

    def person(sx, sy, hx, hy):
        k = [Keypoint(0.0, 0.0, 0.0) for _ in range(NUM_KEYPOINTS)]
        k[int(KP.LEFT_SHOULDER)] = Keypoint(sx - .03, sy, .9)
        k[int(KP.RIGHT_SHOULDER)] = Keypoint(sx + .03, sy, .9)
        k[int(KP.LEFT_HIP)] = Keypoint(hx - .03, hy, .9)
        k[int(KP.RIGHT_HIP)] = Keypoint(hx + .03, hy, .9)
        return k

    sel = SubjectSelector(SubjectConfig(
        roi=BedROI(0.15, 0.35, 0.85, 0.75), max_torso_angle_deg=45.0))

    patient = person(.30, .52, .60, .55)        # 橫躺
    nurse = person(.90, .25, .90, .62)          # 站立，床區外
    leaning = person(.55, .20, .58, .50)        # 彎腰，髖部進床區

    cases = [
        ("只有病人", [patient], True),
        ("病人 + 站立護理師", [patient, nurse], True),
        ("病人 + 彎腰護理師", [patient, leaning], True),
        ("只有護理師（病人離床）", [nurse], False),
        ("沒有人", [], False),
    ]
    ok = True
    for label, people, should_find in cases:
        kps, _ = sel.select(people)
        got = kps is not None
        ok &= (got == should_find)
        record(label, got == should_find, "選中病人" if got else "回傳 None")
    return ok


def test_color() -> bool:
    section("7. 滲血偵測 — 單調性鑑別器")
    try:
        import cv2
        import numpy as np
    except ImportError:
        record("需要 OpenCV", None, "跳過")
        return True

    from src.inference.base import NUM_KEYPOINTS, KP, FrameObservation, Keypoint
    from src.temporal.color import BleedingMonitor, ColorConfig

    H, W = 240, 320

    def frame(blood=0.0, cover=False):
        img = np.full((H, W, 3), (40, 45, 50), np.uint8)
        cv2.rectangle(img, (50, 100), (260, 140), (120, 150, 190), -1)
        if blood > 0:
            ov = img.copy(); cv2.circle(ov, (215, 120), 13, (60, 60, 200), -1)
            img = cv2.addWeighted(ov, blood, img, 1 - blood, 0)
        if cover:
            ov = img.copy(); cv2.rectangle(ov, (160, 95), (270, 145), (70, 70, 190), -1)
            img = cv2.addWeighted(ov, .85, img, .15, 0)
        return img

    def obs(t, **kw):
        k = [Keypoint(0, 0, 0.0) for _ in range(NUM_KEYPOINTS)]
        k[int(KP.RIGHT_SHOULDER)] = Keypoint(70 / W, 120 / H, .9)
        k[int(KP.RIGHT_ELBOW)] = Keypoint(155 / W, 120 / H, .9)
        k[int(KP.RIGHT_WRIST)] = Keypoint(240 / W, 120 / H, .9)
        return FrameObservation(int(t * 10), t, k, raw_frame=frame(**kw))

    def run(fn):
        m = BleedingMonitor(ColorConfig(wrist_side="right"), baseline_frames=100)
        out = []
        for i in range(900):
            t = i * 0.1
            f = m.update(obs(t, **fn(t)))
            if f["roi_redness"] == f["roi_redness"]:
                out.append(f)
        return out[-1] if out else None

    bleed = run(lambda t: {"blood": min(.6, max(0, (t - 30) * .012))})
    blanket = run(lambda t: {"cover": t > 40})

    ok = True
    if bleed and blanket:
        mono_sep = bleed["redness_monotonic"] > 0.8 and blanket["redness_monotonic"] < 0.7
        record("真實滲血", True,
               f"紅度 {bleed['roi_redness']:.1f}  單調性 {bleed['redness_monotonic']:.2f}")
        record("被子蓋前臂（持續）", True,
               f"紅度 {blanket['roi_redness']:.1f}  單調性 {blanket['redness_monotonic']:.2f}")
        record("單調性能區分兩者 ★", mono_sep,
               "被子紅度更高但單調性低" if mono_sep else "")
        ok = mono_sep
    else:
        record("顏色量測", False, "沒有有效輸出")
        ok = False
    return ok


def test_sink() -> bool:
    section("8. 事件輸出 — 影像不出床邊的程式碼保證")
    from src.sink import JSONLSink, PayloadTooLarge, event_payload, payload_size
    from src.temporal.state_machine import Event

    ev = Event(feature="arm_displacement", start_time=77.4, end_time=98.4,
               peak_value=0.3172, confirmed_at=82.4, channel="slow")
    p = event_payload(ev, "Bed07", "S1")
    size = payload_size(p)

    record("單筆 payload 大小", size < 300, f"{size} bytes")

    # 寫入
    with tempfile.TemporaryDirectory() as d:
        with JSONLSink(Path(d) / "ev.jsonl") as sink:
            sink.emit(p)
        lines = (Path(d) / "ev.jsonl").read_text(encoding="utf-8").strip().split("\n")
        record("JSONL 寫入", len(lines) == 1, f"{len(lines)} 行")

    # 保護機制：夾帶座標陣列要被擋下
    #
    # ⚠️ close() 一定要放在 finally。emit() 擋下壞 payload 時會直接拋例外，
    #    寫在 emit 後面的 close() 永遠跑不到，檔案句柄就留著沒關。
    #    Linux 可以刪開著的檔案所以看不出問題，Windows 會在暫存資料夾
    #    清理時噴 WinError 32，把真正的 PayloadTooLarge 蓋掉。
    blocked = False
    bad = dict(p)
    bad["keypoints"] = [[0.1, 0.2, 0.9]] * 17
    with tempfile.TemporaryDirectory() as d:
        try:
            # EventSink 本身就支援 with，用它就不會漏關
            with JSONLSink(Path(d) / "x.jsonl") as s:
                s.emit(bad)
        except PayloadTooLarge:
            blocked = True
    record("夾帶座標被擋下 ★", blocked, "程式強制，不靠自律")

    # 30 床推估
    per_bed_hour = 3600 / 5 + 3                 # 心跳每 5 秒 + 約 3 事件
    total = size * per_bed_hour * 30
    kbps = total * 8 / 3600 / 1000
    record("30 床推估流量", True,
           f"{kbps:.1f} kbps（對照 30 路 1080p ≈ 120000 kbps）")
    return size < 300 and blocked


def test_pipeline_end_to_end() -> bool:
    section("9. 端到端管線 ★ 事件真的有落到檔案上")

    from src.inference.base import NUM_KEYPOINTS, KP, Keypoint
    from src.pipeline import Pipeline

    # 造一段假的關鍵點序列：前 40 秒安靜，之後手腕漸進外移 30 秒。
    # 用 replay backend 跑，不需要影片、不需要模型。
    fps = 10.0
    frames = []
    for i in range(900):                         # 90 秒
        t = i / fps
        drift = 0.0 if t < 40.0 else min(0.22, 0.009 * (t - 40.0))
        k = [[0.0, 0.0, 0.0] for _ in range(NUM_KEYPOINTS)]
        k[int(KP.LEFT_SHOULDER)] = [0.30, 0.47, 0.9]
        k[int(KP.RIGHT_SHOULDER)] = [0.30, 0.53, 0.9]
        k[int(KP.LEFT_HIP)] = [0.60, 0.48, 0.9]
        k[int(KP.RIGHT_HIP)] = [0.60, 0.54, 0.9]
        k[int(KP.RIGHT_ELBOW)] = [0.42, 0.56, 0.9]
        k[int(KP.RIGHT_WRIST)] = [0.42 + drift, 0.58, 0.9]
        frames.append({"frame_idx": i, "timestamp": t, "keypoints": k})

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        kp_json = d / "kp.json"
        kp_json.write_text(json.dumps({"fps": fps, "frames": frames}),
                           encoding="utf-8")

        cfg = {
            "inference": {"backend": "replay", "keypoints_json": str(kp_json)},
            "filter": {"min_confidence": 0.5, "min_visibility_ratio": 0.0},
            "features": {"wrist_side": "right",
                         "enabled": ["arm_displacement", "torso_angle"]},
            "baseline": {"duration_s": 20.0, "min_valid_frames": 50},
            "smooth": {"default": {"method": "median", "window": 7}},
            "windows": {"short": 5.0, "medium": 60.0, "long": 900.0},
            "state_machine": {"enter_threshold": 0.08, "exit_threshold": 0.05,
                              "t_enter": 1.0, "t_confirm": 5.0,
                              "t_exit": 3.0, "cooldown": 30.0},
            "fast_channel": {"enabled": True},
            "fusion": {"enabled": True, "drive_state_machine": False},
            "color": {"enabled": False},
            "sink": {"bed_id": "TestBed",
                     "jsonl": str(d / "events_{bed}.jsonl"),
                     "status_interval_s": 5.0},
        }

        # try/finally：跑到一半出錯時 sink 也要關掉。
        # 不然 Windows 清理暫存資料夾會噴 WinError 32，把真正的錯誤蓋掉。
        pipe = Pipeline(cfg, fps_hint=fps)
        n_frames = 0
        saw_fusion = False
        try:
            for r in pipe.run(None):
                n_frames += 1
                if r.fusion is not None:
                    saw_fusion = True
            summary = pipe.summary()
        finally:
            pipe.close()

        out = d / "events_TestBed.jsonl"
        lines = (out.read_text(encoding="utf-8").strip().split("\n")
                 if out.exists() else [])
        records = [json.loads(l) for l in lines if l]

    kinds = {r.get("type", "event") for r in records}
    n_event = sum(1 for r in records if r.get("type") is None)
    n_status = sum(1 for r in records if r.get("type") == "status")

    # 每一筆都必須是扁平的純量 —— 這就是「影像不出床邊」的實證
    flat = all(
        not isinstance(v, (dict, list, tuple))
        for r in records for v in r.values()
    )
    biggest = max((len(json.dumps(r, ensure_ascii=False)) for r in records),
                  default=0)

    ok_run = n_frames == 900
    ok_baseline = summary["baseline"]["ready"]
    ok_alert = summary["alerts"] >= 1
    ok_file = n_event >= 1 and n_status >= 1 and "session_end" in kinds

    record("管線跑完全部影格", ok_run, f"{n_frames} 格")
    record("基準線建立（秒為單位）", ok_baseline,
           f"duration_s={summary['baseline']['duration_s']}")
    record("漸進事件有抓到", ok_alert,
           f"慢 {summary['alerts_slow']} / 快 {summary['alerts_fast']}")
    record("事件落到 JSONL ★", ok_file,
           f"{n_event} 事件 + {n_status} 心跳 + 收尾摘要")
    record("融合層有輸出", saw_fusion,
           f"不可信比例 {summary['fusion']['unreliable_rate'] * 100:.1f}%")
    record("每筆都是扁平純量 ★", flat, f"最大 {biggest} bytes")

    return ok_run and ok_baseline and ok_alert and ok_file and saw_fusion and flat


def test_render() -> bool:
    section("10. 視覺化")
    try:
        import cv2
        import numpy as np
    except ImportError:
        record("需要 OpenCV", None, "跳過")
        return True

    from src.inference.base import NUM_KEYPOINTS, KP, FrameObservation, Keypoint
    from src.temporal.state_machine import State
    from src.visualize import DemoRenderer, LayoutConfig

    H, W = 240, 320
    k = [Keypoint(0, 0, 0.0) for _ in range(NUM_KEYPOINTS)]
    k[int(KP.RIGHT_SHOULDER)] = Keypoint(.25, .5, .9)
    k[int(KP.LEFT_SHOULDER)] = Keypoint(.25, .44, .9)
    k[int(KP.RIGHT_ELBOW)] = Keypoint(.5, .5, .9)
    k[int(KP.RIGHT_WRIST)] = Keypoint(.75, .5, .9)
    k[int(KP.RIGHT_HIP)] = Keypoint(.28, .63, .9)
    k[int(KP.LEFT_HIP)] = Keypoint(.28, .58, .9)
    frame = np.full((H, W, 3), (40, 45, 50), np.uint8)

    r = DemoRenderer(layout=LayoutConfig(), thresholds={"enter": .15, "exit": .10})
    canvas = None
    for i in range(60):
        t = i * 0.1
        canvas = r.render(FrameObservation(i, t, k, raw_frame=frame),
                          {"arm_displacement": .05 + t * .01}, State.NORMAL, None, t)

    ok = canvas is not None and canvas.shape == (720, 1280, 3)
    out = Path("results/selftest_render.png")
    if ok:
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), canvas)
    record("合成畫面", ok, f"{canvas.shape if canvas is not None else '—'} → {out}")
    return ok


def test_report() -> bool:
    section("11. 事件紀錄範本")
    from src.report import session_report
    from src.temporal.state_machine import Event

    evs = [
        Event("arm_displacement", 77.4, 98.4, .317, 82.4, "slow",
              {"outcome": "resolved"}),
        Event("arm_displacement", 5000.0, 5000.6, .402, 5000.0, "fast",
              {"outcome": "confirmed"}),
        Event("arm_displacement", 9200.0, 14400.0, .289, 9205.0, "slow",
              {"outcome": "open_at_session_end"}),
    ]
    text = session_report(evs, 14400.0, "Bed 07")

    ok_count = "事件總數：3" in text
    ok_label = "上肢姿態異常" in text
    ok_chan = "漸進" in text and "突發" in text
    ok_sub = "不足 1 秒" in text               # 快通道事件不能寫成「持續 0 秒」
    ok_open = "治療結束時仍持續" in text         # ★ 未解除的事件要標出來
    ok_len = "4.0 小時" in text

    record("事件計數與分類", ok_count and ok_chan, "漸進 2、突發 1")
    record("秒級事件不寫成 0 秒", ok_sub, "顯示「不足 1 秒」")
    record("未解除事件有標記 ★", ok_open, "不等於 resolved")
    record("治療時長單位正確", ok_len, "4.0 小時")

    ok = ok_count and ok_label and ok_chan and ok_sub and ok_open and ok_len
    if ok:
        print("\n" + "\n".join("    " + l for l in text.split("\n")[:10]) + "\n    ...")
    return ok


# --------------------------------------------------------------------------

def test_records() -> bool:
    section("12. 紀錄草稿的數字核對 ★ 幻覺與簽名之間的那道牆")
    from src.station import records as R

    # 合成一個床次：4 小時、3 筆漸進 + 2 筆突發、觀察 2 次、無法判定 3 分鐘。
    # unreliable_n 乘上心跳間隔要剛好等於 3 分鐘，unrel_min 才會是 3。
    start, dur = 1_700_000_000.0, 14400.0
    ev = []
    for i, (ch, off, peak) in enumerate([
            ("slow", 1200.0, 0.21), ("slow", 4800.0, 0.26), ("slow", 9000.0, 0.31),
            ("fast", 2400.0, 0.44), ("fast", 7200.0, 0.52)]):
        ev.append({"channel": ch, "feature": "arm_displacement", "peak": peak,
                   "duration": 21.0 if ch == "slow" else None,
                   "eid": i + 1, "t_offset": off})
    s = {
        "bed": "Bed07", "first": start, "last": start + dur,
        "events": ev,
        "end": {"duration": dur, "dismissed": 2},
        "watch_eps": [], "unrel_eps": [],
        "unreliable_n": int(3 * 60 / R.HEARTBEAT_S),      # → 3 分鐘
        "status_n": 2880, "pauses": 0,
    }
    d = R.build_draft("s1", s, [])
    claims, facts = d["claims"], d["facts"]

    record("草稿的 claims 正確", claims == {"alerts": 5, "slow": 3, "fast": 2,
                                           "dismissed": 2, "unrel_min": 3},
           str(claims))

    # ★ 自我一致性：範本自己寫出來的數字，必須通得過自己的核對。
    #   範本若吐出一個沒登記成事實的數字，LLM 的改寫會被冤枉退回。
    own = R.fact_check(d["headline"], facts)
    record("範本自己通過自己的核對 ★", not own,
           "全部對得上" if not own else f"漏登記：{own}")

    def verdict(text: str):
        return R.check_llm_text(text, facts, claims)

    clean = "本次治療告警 5 次，其中漸進 3、突發 2；約 3 分鐘無法判定。"
    record("通順的改寫可以採用", verdict(clean) is None, verdict(clean) or "通過")

    # ★ 這一條就是 fact_check 原本的漏洞：
    #   事實集合因為「3 分鐘無法判定」而含有 "3"，所以「告警 3 次」
    #   每個 token 都找得到 —— 存在性檢查會放它過去。
    hole = "本次治療告警 3 次，其中漸進 3、突發 2；約 3 分鐘無法判定。"
    record("舊檢查放過借用的數字", not R.fact_check(hole, facts),
           "每個 token 都在事實集合裡")
    record("主張檢查抓到數字用錯位置 ★", verdict(hole) is not None,
           verdict(hole) or "沒抓到")

    cases = [
        ("編出來的數字被擋下", "告警 5 次，最大偏離 0.97。"),
        ("中文數字被擋下", "本次治療告警五次。"),
        ("臨床建議被擋下", "告警 5 次，建議加強巡視。"),
        ("過長被擋下", "告警 5 次。" + "治療過程平穩。" * 30),
    ]
    for name, text in cases:
        record(name, verdict(text) is not None, verdict(text) or "沒擋下")

    # ★ 送進模型的只有事件文字 —— 這是 UI 上那句「沒有影像、沒有座標」的程式保證
    prompt = R.llm_prompt(d)
    leaked = [w for w in ("keypoint", "座標", "x=", "frame", "jpg", "base64")
              if w in prompt.lower() or w in prompt]
    record("prompt 不含影像或座標 ★", not leaked,
           f"{len(prompt)} 字" if not leaked else f"外洩：{leaked}")

    return all(m == PASS for m, _, _ in results[-11:])


# --------------------------------------------------------------------------

def test_cause() -> bool:
    section("13. 不可信的原因分類 —— 說得出「為什麼看不到」")
    import numpy as np

    from src.temporal import cause as K

    def c(n_det, n_pass, luma=None, found=None):
        m = {"n_detected": n_det, "n_passed": n_pass}
        if found is not None:
            m["subject_found"] = found
        return K.classify(m, luma)

    record("沒有人 → 偵測不到人", c(0, 0) == K.NO_PERSON, K.label(c(0, 0)))
    record("有人但沒人符合病人判別", c(1, 0) == K.PERSON_NOT_PATIENT,
           K.label(c(1, 0)))
    record("一人・光線足 → 歸入未分類遮蔽", c(1, 1, 180.0) == K.OCCLUDED,
           K.label(c(1, 1, 180.0)))
    record("一人・太暗 → 光線不足", c(1, 1, 12.0) == K.LOW_LIGHT,
           K.label(c(1, 1, 12.0)))
    record("兩人・光線足 → 他人遮擋", c(2, 1, 180.0) == K.OTHER_PERSON,
           K.label(c(2, 1, 180.0)))

    # ★ metadata 不足時不要猜 —— 沒有資料不等於沒有人
    record("meta 缺欄位 → 原因未知 ★",
           K.classify({}) == K.UNKNOWN
           and K.classify(None) == K.UNKNOWN
           and K.classify({"n_detected": 1}) == K.UNKNOWN,
           "舊的 keypoint dump 或 subject 判別沒開時走這條")

    # ★ 優先序是刻意的，不是巧合
    record("太暗勝過他人遮擋 ★", c(2, 1, 12.0) == K.LOW_LIGHT,
           f"兩人且太暗 → {K.label(c(2, 1, 12.0))}（暗會解釋關鍵點為何不穩）")
    record("沒有人勝過太暗 ★", c(0, 0, 12.0) == K.NO_PERSON,
           f"沒人且太暗 → {K.label(c(0, 0, 12.0))}")

    # ★ 只吃類別化的人數：兩個後端的 NMS 不同，精確人數可能差一個
    same = {c(n, 1, 180.0) for n in (2, 3, 5)}
    record("人數只分 0/1/≥2 ★", len(same) == 1,
           f"2、3、5 人都給 {K.label(c(3, 1, 180.0))} —— 對後端差異免疫")

    # subject_found 明確給 False 時要蓋過 n_passed
    record("subject_found=False 優先", c(2, 1, 180.0, found=False)
           == K.PERSON_NOT_PATIENT, "明確說沒選到就是沒選到")

    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = 100
    img[0:240] = 20
    lum = K.frame_luma(img)
    record("亮度取樣正確", abs(lum - 60.0) < 1e-6,
           f"一半 20 一半 100 → {lum:.1f}")
    record("沒有影格時回 None", K.frame_luma(None) is None, "不要假造亮度")

    h = K.histogram([K.OCCLUDED, K.NO_PERSON, K.OCCLUDED, "", K.OCCLUDED, None])
    record("直方圖依數量排序並忽略空值",
           list(h) == [K.OCCLUDED, K.NO_PERSON] and h[K.OCCLUDED] == 3, str(h))
    record("未知代碼不被吞掉", K.label("something_new") == "something_new",
           "標籤表查不到就原樣回傳")

    # ★ 標籤只能描述「觀測到什麼」，不能描述推論。
    #
    #   NO_PERSON 原本標成「離床」，而系統只知道「偵測不到人」——
    #   分不出「床是空的」與「病人被蓋住」。clip2 實測：病人全程在被子下、
    #   從沒離床，卻有 396 格（該片不可信影格的 99.7%）落在這個原因。
    #   標成離床會讓護理師去找一個沒離床的病人，也會讓簡報聲稱一個
    #   我們沒有的能力。這一條把它釘住，改回去就會失敗。
    zh, en = K.label(K.NO_PERSON), K.label(K.NO_PERSON, "en")
    bad_zh = ("離床", "下床", "起身")
    bad_en = ("out of bed", "left the bed", "bed empty", "empty bed")
    record("「偵測不到人」不可以標成「離床」★",
           not any(b in zh for b in bad_zh)
           and not any(b in en.lower() for b in bad_en),
           f"zh={zh!r}　en={en!r} —— 系統分不出空床與被遮蔽的病人")
    record("中英標籤表的鍵完全一致",
           set(K.LABEL_ZH) == set(K.LABEL_EN),
           f"{len(K.LABEL_ZH)} 個原因代碼，兩種語言都要有")
    record("英文標籤可取用（簡報與護理站是英文）",
           K.label(K.OCCLUDED, "en") == "occluded, unclassified"
           and K.label("something_new", "en") == "something_new",
           "未知代碼同樣原樣回傳")

    return all(m == PASS for m, _, _ in results[-16:])


# --------------------------------------------------------------------------

def test_subject_wiring() -> bool:
    section("14. 病人判別的接線 ★ 預設關閉，不改既有行為")
    from src.inference.base import NUM_KEYPOINTS, KP, Keypoint
    from src.inference.replay_backend import _meta
    from src.inference.subject import config_from, select_with_meta
    from src.temporal import cause as K

    def person(sx, sy, hx, hy):
        k = [Keypoint(0.0, 0.0, 0.0) for _ in range(NUM_KEYPOINTS)]
        k[int(KP.LEFT_SHOULDER)] = Keypoint(sx - .03, sy, .9)
        k[int(KP.RIGHT_SHOULDER)] = Keypoint(sx + .03, sy, .9)
        k[int(KP.LEFT_HIP)] = Keypoint(hx - .03, hy, .9)
        k[int(KP.RIGHT_HIP)] = Keypoint(hx + .03, hy, .9)
        return k

    patient = person(.30, .52, .60, .55)        # 橫躺在床區內
    nurse = person(.90, .25, .90, .62)          # 站立，床區外

    roi_cfg = {"subject": {"enabled": True,
                           "roi": {"x_min": .15, "y_min": .35,
                                   "x_max": .85, "y_max": .75},
                           "require_lying": True,
                           "max_torso_angle_deg": 45.0}}

    record("預設（沒有 enabled）→ 不啟用", config_from({"subject": {}}) is None
           and config_from({}) is None and config_from(None) is None,
           "維持原本「取面積最大」")
    record("enabled: true → 讀得到 ROI",
           config_from(roi_cfg) is not None
           and config_from(roi_cfg).roi.x_min == .15, "0.15–0.85 / 0.35–0.75")

    # ★ 不啟用時必須原樣交回呼叫端的規則 —— 這就是「不改既有行為」的保證
    idx, m = select_with_meta([nurse, patient], None, fallback_index=0)
    record("不啟用時沿用呼叫端選的人 ★", idx == 0,
           "fallback_index 原樣回傳，所以兩個後端的選人規則不變")
    record("不啟用時仍回報人數", m["n_detected"] == 2 and not m["subject_filter"],
           "純觀測。no_person 與 other_person 兩個原因只需要這個數字")

    # 啟用後行為「會」改變 —— 這正是要掛開關的理由
    idx_on, m_on = select_with_meta([nurse, patient], config_from(roi_cfg), 0)
    record("啟用後站著的護理師不會被選成病人 ★", idx_on == 1,
           f"不啟用選 0（護理師），啟用選 {idx_on}（病人）")
    record("啟用後回報被擋下的原因", m_on["n_out_of_roi"] == 1
           and m_on["n_passed"] == 1, f"床區外 {m_on['n_out_of_roi']} 人")

    # ★ 兩條路徑的欄位必須完全一樣，否則 cause 會因設定或後端而異
    record("兩條路徑的 meta 欄位一致 ★", set(m) == set(m_on),
           " ".join(sorted(m)))

    # 空畫面
    idx_e, m_e = select_with_meta([], None, None)
    record("沒有人時不硬選", idx_e is None and m_e["n_detected"] == 0,
           f"cause → {K.label(K.classify(m_e))}")

    # replay：舊的 dump 沒有 subject 欄位，不可以補預設值
    old = _meta({"frame_idx": 0, "keypoints": []})
    new = _meta({"frame_idx": 0, "keypoints": [], "subject": [2, 1, 1, 0, True]})
    record("舊 dump → 原因未知，不誤判成「偵測不到人」★",
           K.classify(old) == K.UNKNOWN,
           "沒有資料不等於沒有人")
    record("新 dump → 還原選人結果",
           new["n_detected"] == 2 and new["subject_filter"] is True
           and K.classify(new, 180.0) == K.OTHER_PERSON,
           f"cause → {K.label(K.classify(new, 180.0))}")

    return all(m == PASS for m, _, _ in results[-10:])


# --------------------------------------------------------------------------

def test_arm_vector() -> bool:
    section("15. 手臂偏離量的二維化 ★ 長度對繞肩旋轉是盲的")

    import math

    from src.inference.base import NUM_KEYPOINTS, KP, Keypoint  # noqa: F401
    from src.pipeline import Pipeline

    # 這一節存在的理由（2026-11-30）：
    #
    #   arm_displacement 原本回傳「手腕相對肩膀的向量長度」。減掉肩膀是對的
    #   （病人整個下滑不會誤判），但接著取長度就把方向丟掉了 —— 手臂繞著
    #   肩膀擺動時距離不變，特徵完全不動。
    #
    #   補拍的 clip1「手臂緩慢外移」就是這樣漏掉的：手腕絕對位移 0.225，
    #   長度偏離只有 0.0775（門檻的 52%），整支片 0 告警，連超敏感的
    #   對照組也是 0。那支片是為了驗證核心主張才拍的。
    #
    #   前面 88 個測試全部通過 —— 因為它們的假手腕都是沿直線平移，
    #   那種運動長度看得到。下面三個案例把這個盲點釘住。

    fps = 10.0
    R = 0.125                      # 手腕到肩膀的距離，取 clip1 量到的基準值
    SX, SY = 0.42, 0.52            # 右肩位置

    def build(mode: str, *, sweep_deg: float = 0.0, radial: float = 0.0,
              slide: float = 0.0):
        """造一段 90 秒序列並跑完整管線，回傳告警數。

        sweep_deg  繞肩旋轉的角度（半徑不變）→ 長度版看不到
        radial     沿基準方向外移的距離（角度不變）→ 兩版都看得到
        slide      整個人（肩＋腕一起）平移 → 兩版都該忽略
        """
        frames = []
        for i in range(900):
            t = i / fps
            # 前 40 秒安靜建基準，之後 30 秒漸進變化
            p = 0.0 if t < 40.0 else min(1.0, (t - 40.0) / 30.0)
            a = math.radians(sweep_deg * p)
            r = R + radial * p
            off = slide * p
            k = [[0.0, 0.0, 0.0] for _ in range(NUM_KEYPOINTS)]
            k[int(KP.RIGHT_SHOULDER)] = [SX + off, SY, 0.9]
            k[int(KP.RIGHT_WRIST)] = [SX + off + r * math.cos(a),
                                      SY + r * math.sin(a), 0.9]
            k[int(KP.LEFT_SHOULDER)] = [SX + off, SY - 0.06, 0.9]
            k[int(KP.LEFT_HIP)] = [SX + off + 0.30, SY - 0.06, 0.9]
            k[int(KP.RIGHT_HIP)] = [SX + off + 0.30, SY, 0.9]
            k[int(KP.RIGHT_ELBOW)] = [SX + off + r * 0.5 * math.cos(a),
                                      SY + r * 0.5 * math.sin(a), 0.9]
            frames.append({"frame_idx": i, "timestamp": t, "keypoints": k})

        with tempfile.TemporaryDirectory() as d:
            kp = Path(d) / "kp.json"
            kp.write_text(json.dumps({"fps": fps, "frames": frames}),
                          encoding="utf-8")
            cfg = {
                "inference": {"backend": "replay", "keypoints_json": str(kp)},
                "filter": {"min_confidence": 0.5, "min_visibility_ratio": 0.0},
                "features": {"wrist_side": "right", "arm_mode": mode,
                             "enabled": ["arm_displacement", "torso_angle"]},
                "baseline": {"duration_s": 20.0, "min_valid_frames": 50},
                "smooth": {"default": {"method": "median", "window": 7}},
                "windows": {"short": 5.0, "medium": 60.0, "long": 900.0},
                "state_machine": {"enter_threshold": 0.08,
                                  "exit_threshold": 0.05, "t_enter": 1.0,
                                  "t_confirm": 5.0, "t_exit": 3.0,
                                  "cooldown": 30.0},
                "fast_channel": {"enabled": True},
                "fusion": {"enabled": True, "drive_state_machine": False},
                "color": {"enabled": False},
            }
            pipe = Pipeline(cfg, enable_sink=False, fps_hint=fps)
            try:
                peak = 0.0
                for r_ in pipe.run(None):
                    v = r_.deviations.get("arm_displacement", float("nan"))
                    if v == v:
                        peak = max(peak, v)
                return pipe.summary()["alerts"], peak
            finally:
                pipe.close()

    # ---- 案例 1：純旋轉。弦長 2·R·sin(30°) = 0.125，遠超門檻 0.08 -------
    a_len, p_len = build("length", sweep_deg=60.0)
    a_vec, p_vec = build("vector", sweep_deg=60.0)
    record("繞肩旋轉 60°：長度版量到 0 ★ 這就是 clip1 漏掉的原因",
           a_len == 0 and p_len < 1e-6,
           f"半徑不變 → 偏離量恆為 {p_len:.5f}，告警 {a_len}")
    record("繞肩旋轉 60°：向量版抓到 ★",
           a_vec >= 1 and p_vec > 0.10,
           f"弦長 {2 * R * math.sin(math.radians(30)):.3f} → "
           f"峰值 {p_vec:.4f}，告警 {a_vec}")

    # ---- 案例 2：純徑向外移。向量版不可以把原本看得到的弄丟 -------------
    a_len2, p_len2 = build("length", radial=0.12)
    a_vec2, p_vec2 = build("vector", radial=0.12)
    record("純徑向外移：兩版都抓到 ★ 二維化沒有弄丟原本的能力",
           a_len2 >= 1 and a_vec2 >= 1,
           f"長度峰值 {p_len2:.4f}／向量峰值 {p_vec2:.4f}")

    # ---- 案例 3：整個人平移。相對肩膀的設計就是為了這個 -----------------
    a_len3, p_len3 = build("length", slide=0.25)
    a_vec3, p_vec3 = build("vector", slide=0.25)
    record("整個人下滑 0.25：兩版都忽略 ★ 相對肩膀的好處保留住了",
           a_len3 == 0 and a_vec3 == 0 and p_vec3 < 0.01,
           f"肩腕一起動 → 向量峰值 {p_vec3:.5f}，告警 {a_len3}/{a_vec3}")

    return (a_len == 0 and a_vec >= 1 and a_len2 >= 1 and a_vec2 >= 1
            and a_len3 == 0 and a_vec3 == 0)


def test_shared_vdevice() -> bool:
    section("16. 共享 VDevice ★ 一張卡服務多床的前提")

    from src.inference import hailo_backend as hb

    # 量測過的事實（2026-11-30）：一條管線一個 VDevice 時，第 2 路會拿到
    # HAILO_OUT_OF_PHYSICAL_DEVICES(74)「requested: 1, found: 0」——
    # thread 與 process 兩種模式都一樣，所以不是 GIL 也不是 IPC。
    # 下面測的是引用計數：裝置必須活到最後一條管線結束。
    # 錯的話症狀是第一條 close() 把卡從其他還在跑的管線底下抽走，
    # 而那只在多路時出現，單路測不出來。

    class FakeParams:
        pass

    class FakeVDevice:
        created = 0

        def __init__(self, params):
            FakeVDevice.created += 1
            self.params = params
            self.shut = False

        @staticmethod
        def create_params():
            return FakeParams()

        def shutdown(self):
            self.shut = True

    class FakeHp:                      # 故意不給 HailoSchedulingAlgorithm，
        VDevice = FakeVDevice          # 測 hasattr 那條分支

    def reset():
        hb._VD_OBJ, hb._VD_REFS = None, 0
        FakeVDevice.created = 0

    # ---- 共享：三條管線拿到同一個裝置 -------------------------------
    reset()
    a = hb._acquire_vdevice(FakeHp, shared=True)
    b = hb._acquire_vdevice(FakeHp, shared=True)
    c = hb._acquire_vdevice(FakeHp, shared=True)
    record("三條管線共用一個 VDevice ★", a is b is c and FakeVDevice.created == 1,
           f"只建立了 {FakeVDevice.created} 個裝置")

    # ---- 前兩次歸還不可以關掉裝置 -----------------------------------
    r1 = hb._release_vdevice(a)
    r2 = hb._release_vdevice(b)
    record("還有人在用時不關掉 ★", r1 is None and r2 is None,
           "前兩次歸還回 None —— 呼叫端就不會去關它")
    record("裝置還活著", not a.shut, "沒有被 shutdown")

    # ---- 最後一次歸還才交還裝置 -------------------------------------
    r3 = hb._release_vdevice(c)
    record("最後一個使用者拿回裝置 ★", r3 is a, "回傳非 None = 請關掉")
    hb._shutdown(r3)
    record("關得掉", a.shut, "_shutdown 找到 shutdown()")

    # ---- 全部歸還後，下一次要建新的 ---------------------------------
    d = hb._acquire_vdevice(FakeHp, shared=True)
    record("歸還完畢後重新建立", d is not a and FakeVDevice.created == 2,
           "不會沿用已經關掉的裝置")
    hb._shutdown(hb._release_vdevice(d))

    # ---- 不共享時各自獨立 -------------------------------------------
    reset()
    x = hb._acquire_vdevice(FakeHp, shared=False)
    y = hb._acquire_vdevice(FakeHp, shared=False)
    record("share_device: false → 各自獨立", x is not y and FakeVDevice.created == 2,
           "保留舊行為的退路")
    record("不共享時歸還即交還", hb._release_vdevice(x) is x,
           "沒進共享池的裝置原樣回傳，呼叫端自己關")

    # ---- group_id：設得上要帶過去，設不上不能讓管線起不來 -----------
    reset()

    class ParamsWithGroup:
        group_id = None

    class HpWithGroup:
        VDevice = type("V", (FakeVDevice,),
                       {"create_params": staticmethod(lambda: ParamsWithGroup())})

    g = hb._acquire_vdevice(HpWithGroup, shared=True, group_id="BEDS")
    record("group_id 有帶到參數上", g.params.group_id == "BEDS",
           "跨行程共享要靠這個（還需要 hailort service）")
    hb._shutdown(hb._release_vdevice(g))

    reset()

    class StrictParams:                # __slots__ → 設 group_id 會丟 AttributeError
        __slots__ = ("scheduling_algorithm",)

    class HpStrict:
        VDevice = type("V", (FakeVDevice,),
                       {"create_params": staticmethod(lambda: StrictParams())})

    try:
        s = hb._acquire_vdevice(HpStrict, shared=True, group_id="BEDS")
        ok = s is not None
        hb._shutdown(hb._release_vdevice(s))
    except Exception:
        ok = False
    record("舊版沒有 group_id 欄位時照樣起得來 ★", ok,
           "一個選用欄位不該讓整條管線掛掉")

    # ---- _shutdown 的容錯 -------------------------------------------
    class NoMethods:
        pass

    class Angry:
        def shutdown(self):
            raise RuntimeError("nope")

        def release(self):
            self.released = True

    ang = Angry()
    try:
        hb._shutdown(None)
        hb._shutdown(NoMethods())
        hb._shutdown(ang)
        ok = getattr(ang, "released", False)
    except Exception:
        ok = False
    record("_shutdown 不會因為物件不配合而爆炸", ok,
           "shutdown() 丟例外就換 release()")

    # ---- 共享 configured model ---------------------------------------
    #
    # 量測到的事實：每條管線各自 configure() 時，2 路可以（42.0 FPS，
    # 每路 21.0，對單路 1.85 倍），第 3 路卡死在 async job timeout
    # (10000ms)。原因是同一個 HEF 在卡上變成 N 個 network group，
    # 排程器得切換裝置 context，而那個切換很貴。
    # 共用一個配置就不需要切換 —— 下面測它的引用計數。
    class FakeOut:
        def __init__(self, n):
            self.name, self.shape = n, (1, 1, 1)

        def set_format_type(self, t):
            pass

    class FakeConfigured:
        def __init__(self):
            self.shut = False

        def create_bindings(self):
            return object()

        def shutdown(self):
            self.shut = True

    class FakeInferModel:
        built = 0

        def __init__(self):
            FakeInferModel.built += 1
            self.outputs = [FakeOut("o1")]

        def set_batch_size(self, n):
            pass

        def input(self):
            return FakeOut("i")

        def configure(self):
            return FakeConfigured()

    class FakeVD:
        def create_infer_model(self, path):
            return FakeInferModel()

    class HpFmt:
        class FormatType:
            FLOAT32 = "f32"
            UINT8 = "u8"

    hb._MODELS.clear()
    FakeInferModel.built = 0
    vd = FakeVD()
    im1, c1 = hb._acquire_model(HpFmt, vd, "a.hef", shared=True)
    im2, c2 = hb._acquire_model(HpFmt, vd, "a.hef", shared=True)
    record("同一個 HEF 只配置一次 ★", c1 is c2 and FakeInferModel.built == 1,
           f"configure() 的次數：{FakeInferModel.built} —— 卡上只有一個 context")

    record("第一次歸還不關掉", hb._release_model(c1) is None,
           "還有另一條管線在用")
    record("最後一次歸還才交還 ★", hb._release_model(c2) is c1,
           "回傳非 None = 請關掉")

    # 不同 HEF、不同裝置，都要各自配置
    hb._MODELS.clear()
    FakeInferModel.built = 0
    _, ca = hb._acquire_model(HpFmt, vd, "a.hef", shared=True)
    _, cb = hb._acquire_model(HpFmt, vd, "b.hef", shared=True)
    _, cc = hb._acquire_model(HpFmt, FakeVD(), "a.hef", shared=True)
    record("不同 HEF／不同裝置各自配置", len({id(ca), id(cb), id(cc)}) == 3
           and FakeInferModel.built == 3, "鍵含裝置身分與 HEF 路徑")

    hb._MODELS.clear()
    FakeInferModel.built = 0
    _, n1 = hb._acquire_model(HpFmt, vd, "a.hef", shared=False)
    _, n2 = hb._acquire_model(HpFmt, vd, "a.hef", shared=False)
    record("share_model: false → 各自配置", n1 is not n2
           and FakeInferModel.built == 2 and not hb._MODELS,
           "退路保留，而且不進共享池")
    record("不共享時歸還即交還", hb._release_model(n1) is n1,
           "呼叫端自己關")

    hb._MODELS.clear()
    reset()
    return True


def test_pacing() -> bool:
    section("17. 輸入節流 ★ 幀率必須是選定的，不是負載決定的")

    import numpy as np

    from src.inference.base import NUM_KEYPOINTS, FrameObservation, Keypoint
    from src.inference.base import InferenceBackend

    # 為什麼有這一節：偵測正確性對幀率**不單調**。demo.mp4 在 10/12/13/14
    # FPS 下都正確（慢 1 + 快 2），但 13.78/15/18.42 會多出一個偽陽性 ——
    # 而 13.78 正是 8 路並行時每條管線的處理能力。
    # 所以「處理拿到的每一格、來不及就丟」會讓有效幀率隨負載漂移到會誤報
    # 的值上。輸入必須以驗證過的目標幀率確定性地取樣。

    class Counting(InferenceBackend):
        """只數 infer() 被呼叫幾次。"""

        def __init__(self, target=None):
            self.calls = []
            self._init_pacing({"target_fps": target} if target else {})

        def infer(self, frame, frame_idx, timestamp):
            self.calls.append((frame_idx, round(timestamp, 4)))
            return FrameObservation(
                frame_idx=frame_idx, timestamp=timestamp,
                keypoints=[Keypoint(0.0, 0.0, 0.0)
                           for _ in range(NUM_KEYPOINTS)])

    # ---- gate 邏輯（純函式，不需要影片）-----------------------------
    b = Counting(target=None)
    record("沒設 target_fps → 每格都過", all(b._pacer()(t / 30.0)
                                         for t in range(50)),
           "舊行為保留")

    g = Counting(target=10.0)._pacer()
    kept = [i for i in range(90) if g(i / 30.0)]
    record("30 FPS 源 + 目標 10 → 每 3 格取 1 ★", kept == list(range(0, 90, 3)),
           f"取了 {len(kept)} 格：{kept[:5]}…")

    g = Counting(target=10.0)._pacer()
    record("第一格一定過（定錨）", g(17.25) is True,
           "時間戳不從 0 開始也要對 —— 攝影機就是這樣")

    # 非整數分頻：13.78 不是 30 的整數分之一
    g = Counting(target=13.78)._pacer()
    kept = [i for i in range(900) if g(i / 30.0)]
    eff = len(kept) / ((kept[-1] - kept[0]) / 30.0)
    record("非整數幀率的平均速率正確 ★", abs(eff - 13.78) < 0.1,
           f"取 {len(kept)} 格 → 實得 {eff:.2f} FPS（間隔不規則但平均對）")

    g1, g2 = Counting(target=7.0)._pacer(), Counting(target=7.0)._pacer()
    a = [i for i in range(300) if g1(i / 30.0)]
    c = [i for i in range(300) if g2(i / 30.0)]
    record("確定性：同樣的輸入取到同一批格 ★", a == c,
           "用時間戳而非牆鐘，所以可重現")

    # ---- 真的走一遍 stream()，確認在 infer() 之前丟格 ----------------
    import cv2
    with tempfile.TemporaryDirectory() as d:
        vid = str(Path(d) / "v.mp4")
        w = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"),
                            30.0, (64, 48))
        for i in range(90):                 # 3 秒 @30 FPS
            w.write(np.full((48, 64, 3), i * 2 % 256, np.uint8))
        w.release()

        full = Counting(target=None)
        n_full = sum(1 for _ in full.stream(vid))
        paced = Counting(target=10.0)
        n_paced = sum(1 for _ in paced.stream(vid))

        record("節流後產出的影格數變少", n_full > n_paced and n_paced > 0,
               f"不節流 {n_full} 格 → 節流 {n_paced} 格")
        # ★ 這是關鍵：infer() 的呼叫次數要跟著降下來。
        #   如果節流發生在 infer() 之後，推論還是跑滿 —— 吞吐一點都沒省。
        record("infer() 真的只被呼叫那麼多次 ★",
               len(paced.calls) == n_paced and len(paced.calls) < n_full,
               f"infer() {len(paced.calls)} 次（不節流是 {len(full.calls)} 次）"
               " —— 丟格發生在推論之前")
        record("frame_idx 保持原片編號，不重新編號 ★",
               [i for i, _ in paced.calls] == list(range(0, n_paced * 3, 3)),
               f"{[i for i, _ in paced.calls][:5]}… —— dump 還對得回原片")

        # ---- 循環播放（長時間負載量測用）---------------------------
        #
        # 踩過的坑：worker 跑到影片結束就停，而不是跑滿時間預算。
        # 24 段 × 300 秒的設定實際每段只有 153 秒，負載從 8 路衰減到
        # 1 路，合計吞吐因此虛高（120.8 vs 穩態 110.2）。
        class Looping(Counting):
            def __init__(self, n_stop):
                super().__init__(target=None)
                self._stop = n_stop

        lp = Looping(0)
        lp.loop_source = True
        got = []
        for obs in lp.stream(vid):
            got.append(obs.timestamp)
            if len(got) >= n_full * 2 + 5:      # 繞過兩圈多一點就夠
                break
        record("循環播放：跑得比原片長 ★", len(got) > n_full,
               f"原片 {n_full} 格 → 取到 {len(got)} 格才自己停下")
        record("時間戳持續累加，不歸零 ★",
               all(b > a for a, b in zip(got, got[1:])),
               f"最後一格 {got[-1]:.2f}s（原片只有 {n_full / 30.0:.2f}s）"
               " —— 時間倒退會讓窗與等待整個錯亂")

        noloop = Counting(target=None)          # 預設關閉
        record("預設不循環", noloop.loop_source is False
               and sum(1 for _ in noloop.stream(vid)) == n_full,
               "一般分析不能循環，不然 stream() 永遠不結束")

    return True


def test_rate_audit() -> bool:
    section("18. 幀率稽核 ★ 時間戳是合成的，即時來源會騙人")

    import contextlib
    import io
    import time as _time

    from src.inference.base import InferenceBackend

    # 為什麼有這一節 —— 兩個不同的問題，第二個比較嚴重。
    #
    # 一、節流的意義是「幀率是選定的，不是負載決定的」。那就要有東西去確認
    #     交付出來的真的是選定那個值（A4：13.78 會多報一次，10 不會）。
    #
    # 二、★ stream() 的時間戳是 `idx / fps`，**合成值**。對檔案是對的，而且
    #     刻意如此（可重現）。但對攝影機它假設每一格都被讀到 —— 主機跟不上
    #     而驅動丟格時，idx 走得比真實時間慢，合成時間戳就落後於真實時間。
    #     時序層的 1 秒進入、5 秒確認、60 秒與 15 分鐘窗全部建在那上面：
    #     丟一半的影格，「5 秒確認」實際上變 10 秒，而系統不會說。
    #     所有既有數字都來自檔案，所以這個失效模式從來沒有被量到過。

    class Bare(InferenceBackend):
        def infer(self, frame, frame_idx, timestamp):      # 不會被呼叫
            raise AssertionError
        def __init__(self, target=None):
            self.target_fps = target
            self.loop_source = False

    def feed(bk, a, n=100, step=0.1):
        for i in range(n):
            bk._audit_tick(a, i * step)
        return a

    bk = Bare(target=10.0)

    record("攝影機編號認得出是即時來源 ★",
           bk._audit(0)["live"] is True and bk._audit("3")["live"] is True,
           "int 與全數字字串都是攝影機（dump_keypoints 也是這樣判的）")
    record("影片檔不是即時來源",
           bk._audit("data/clips/demo.mp4")["live"] is False,
           "檔案跑得比真實時間快，拿牆鐘去比會一直誤報")
    record("樣本不足時不回報",
           bk.audit_state(bk._audit("f.mp4")) == {},
           "不要用 1 個樣本算幀率")

    # ---- 有效幀率算得對，而且在容許範圍內不吵 ----
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        a = feed(bk, bk._audit("f.mp4"))
    st = bk.audit_state(a)
    record("有效幀率由時間戳算出", st.get("effective_fps") == 10.0,
           f"100 格橫跨 9.9 秒 → {st.get('effective_fps')} FPS")
    record("符合目標時不警告", err.getvalue() == "",
           "正常情況要安靜，不然警告會被當成背景噪音")

    # ---- 偏離目標就警告，而且只警告一次 ----
    bad = Bare(target=13.78)                 # 交付 10，目標 13.78 → 偏 27%
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        a = feed(bad, bad._audit("f.mp4"), n=300)
    msg = err.getvalue()
    record("偏離目標會警告 ★", "[rate]" in msg and "13.78" in msg,
           msg.strip().splitlines()[0][:52] if msg else "（沒有警告）")
    record("同一個問題只講一次", msg.count("有效幀率") == 1,
           f"300 格 → {msg.count('有效幀率')} 次（每 100 格檢查一次）")

    # ---- ★ 牆鐘比對：只對即時來源，而且要抓到丟格 ----
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        a = bk._audit(0)
        a["wall0"] = _time.monotonic() - 10.0      # 牆鐘走了 10 秒
        feed(bk, a)                                # 時間戳走了 9.9 秒
    record("即時來源・時間戳跟得上牆鐘 → 不警告",
           "時間戳走了" not in err.getvalue(),
           "9.9 秒對 10.0 秒，比值 0.99")

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        a = bk._audit(0)
        a["wall0"] = _time.monotonic() - 20.0      # 牆鐘走了 20 秒
        feed(bk, a)                                # 時間戳只走了 9.9 秒
    record("即時來源・丟掉一半影格 → 警告 ★",
           "時間戳走了" in err.getvalue(),
           "9.9 秒對 20.0 秒 —— 「5 秒確認」實際上是 10 秒")
    st = bk.audit_state(a)
    record("比值進得了 meta", abs(st.get("ts_per_wall", 1) - 0.495) < 0.02,
           f"ts_per_wall={st.get('ts_per_wall')}（< 1 代表時間戳落後）")

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        a = bk._audit("f.mp4")
        a["wall0"] = _time.monotonic() - 20.0
        feed(bk, a)
    record("檔案來源不做牆鐘比對 ★", "時間戳走了" not in err.getvalue(),
           "檔案本來就跑得比真實時間快，比了只會天天誤報")

    return True


def test_luma_path() -> bool:
    section("19. 亮度的來路 ★ 不給影片，low_light 就永遠是 0")

    import numpy as np

    from src.inference.replay_backend import ReplayBackend
    from src.temporal import cause as K

    # 為什麼有這一節 —— 一個安靜的失效，而且它污染了一個結論。
    #
    #   `cause.classify()` 的亮度來自 `frame_luma(obs.raw_frame)`，而亮度
    #   **不在 keypoint dump 裡**（dump 只存關鍵點）。run_clips 原本用
    #   `pipe.run(None)` replay，raw_frame 是 None → luma 是 None →
    #   classify() 跳過 low_light → 暗影格落進「遮蔽·未分類」兜底類別。
    #
    #   clip6 實測：中位亮度 19.21、100% 影格低於門檻 40.0，卻跑出
    #   `low_light` **0**、`occluded_unclassified` 3，而腳本接著印
    #   「未分類遮蔽佔 17.6%，CLIP 邊際價值低」—— 結論建立在一個
    #   吸收了低光影格的桶子上。
    #
    #   第二個 bug 藏在修法裡：replay 原本**循序**讀影片，而節流過的
    #   dump 只有原片三分之一（clip6：1182 取自 2796）。循序讀會讓第 n
    #   筆關鍵點配到第 n 格影像，而它其實是原片第 3n 格 —— 亮度對到
    #   錯的影格，不報錯。所以要用 frame_idx 對齊。

    import cv2

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        vid = d / "ramp.mp4"
        # 亮度 = i*4，節流步長 3 → 錯 3 格會差 12，而編碼偏差只有 ~3
        w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"),
                            30.0, (64, 64))
        N = 60
        for i in range(N):
            w.write(np.full((64, 64, 3), min(255, i * 4), np.uint8))
        w.release()

        kept = list(range(0, N, 3))
        dump = {"video_path": str(vid), "fps": 10.0, "source_fps": 30.0,
                "provenance": {"backend": "test"},
                "frames": [{"frame_idx": i, "timestamp": i / 30.0,
                            "keypoints": [[0.5, 0.5, 0.9]] * 17}
                           for i in kept]}
        kj = d / "k.json"
        kj.write_text(json.dumps(dump), encoding="utf-8")
        cfg = {"inference": {"keypoints_json": str(kj)}}

        # ---- 不給影片：raw_frame 是 None，亮度拿不到 ----
        obs = list(ReplayBackend(cfg).stream(None))
        record("不給影片 → raw_frame 是 None",
               len(obs) == len(kept)
               and all(o.raw_frame is None for o in obs),
               "replay 本來就能不靠影片跑（純時序層測試）")
        record("★ 所以 low_light 不可能成立",
               K.classify({"n_detected": 1, "n_passed": 1,
                           "subject_found": True},
                          K.frame_luma(None)) == K.OCCLUDED,
               "luma 是 None → 跳過 low_light → 落進兜底的「遮蔽·未分類」")

        # ---- 給影片：亮度要對到 frame_idx 指的那一格 ----
        rows = [(o.frame_idx, K.frame_luma(o.raw_frame))
                for o in ReplayBackend(cfg).stream(str(vid))]
        record("給影片 → 每一格都量到亮度",
               len(rows) == len(kept)
               and all(lu is not None for _, lu in rows),
               f"{len(rows)} 格都有值")

        off = [(fi, round(lu, 1), fi * 4) for fi, lu in rows
               if abs(lu - fi * 4) > 6]
        record("★ 亮度對齊 frame_idx，不是循序讀",
               not off,
               f"frame_idx 3 量到 {rows[1][1]:.1f}（對齊應 ~12，"
               f"循序讀會是 ~0）")
        # 判別力：量到的值要明顯更靠近「對齊」而非「落後 3 格」
        near_aligned = sum(1 for fi, lu in rows[1:]
                           if abs(lu - fi * 4) < abs(lu - (fi - 3) * 4))
        record("對齊與落後 3 格分得開 ★",
               near_aligned == len(rows) - 1,
               f"{near_aligned}／{len(rows) - 1} 筆更靠近對齊值")

        # ---- 有了亮度，暗影格就會被標成 low_light ----
        dark = {"n_detected": 1, "n_passed": 1, "subject_found": True}
        record("暗影格 → low_light",
               K.classify(dark, 19.21) == K.LOW_LIGHT,
               "clip6 實測中位亮度 19.21，門檻 40.0")
        record("亮影格 → 不是 low_light",
               K.classify(dark, 98.45) == K.OCCLUDED,
               "clip5 實測中位亮度 98.45")
        record("clip4 的 75 不算暗 ★",
               K.classify(dark, 75.0) == K.OCCLUDED,
               "所以 clip4 不是低光測試 —— 門檻一次都沒被查詢到")

    return True


def test_clip_resolution() -> bool:
    section("20. 素材解析 ★ 不可以安靜地換掉一支影片")

    import importlib.util
    import tempfile

    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "_rc", str(here / "run_clips.py"))
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)

    # 為什麼有這一節：12/06 補拍的 clip4_lowlight2.mp4 讓 `clip4` 這個前綴
    # 同時命中兩支影片。舊的 find_clip 回 sorted(hits)[0]，而 '.' < '2'，
    # 所以它**剛好**還是回舊的那支 —— 簡報 clip4 那一列的數字是靠 ASCII
    # 排序湊巧沒錯的。而且前綴比對解不開這一組：`clip4_lowlight` 本身
    # 也是 `clip4_lowlight2.mp4` 的前綴。

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for n in rc.FILES.values():
            (d / n).write_bytes(b"")

        hit = {k: (find.name if (find := rc.find_clip(k, d)) else None)
               for k in rc.FILES}
        record("每個 key 都解析到指定的那支檔案",
               all(hit[k] == v for k, v in rc.FILES.items()),
               f"clip4 → {hit['clip4']}　clip6 → {hit['clip6']}")
        record("clip4 與 clip4_lowlight2 不互相搶 ★",
               hit["clip4"] == "clip4_lowlight.mp4"
               and hit["clip6"] == "clip4_lowlight2.mp4",
               "明確指定，不靠排序 —— 簡報第 8 頁那一列就是這支")

        record("每個 key 都在 FILES 裡",
               all(k in rc.FILES for k, _, _ in rc.CLIPS),
               f"{len(rc.CLIPS)} 支片，{len(rc.FILES)} 個檔名")

        # 前綴比對本來就解不開的那一組 → 必須丟例外，不可以挑一支
        try:
            rc.find_clip("clip4_lowlight", d)
            ok = False
        except rc.AmbiguousClip:
            ok = True
        record("前綴多重命中丟 AmbiguousClip ★", ok,
               "clip4_lowlight 命中兩支 —— 寧可停下來也不要猜")

        # 改名後的退路：精確檔名不在，前綴只命中一支 → 可以用
        (d / "clip1_drift.mp4").rename(d / "clip1_drift_v2.mp4")
        got = rc.find_clip("clip1", d)
        record("檔案被改名時退回前綴比對",
               got is not None and got.name == "clip1_drift_v2.mp4",
               "只命中一支時沿用，不要逼人改程式")

        (d / "clip1_drift_v3.mp4").write_bytes(b"")
        try:
            rc.find_clip("clip1", d)
            ok = False
        except rc.AmbiguousClip:
            ok = True
        record("改名後命中兩支也要丟例外", ok, "退路一樣不猜")

        (d / "clip4_lowlight.mp4").unlink()
        (d / "clip4_lowlight2.mp4").unlink()
        record("檔案不在時回 None 而不是丟例外",
               rc.find_clip("clip4", d) is None,
               "「沒拍」和「有兩支」是不同的問題，呼叫端要分得開")

    return True


def _load_script(name: str):
    import importlib.util
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(f"_st_{name}", str(here / f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_station_link() -> bool:
    section("21. 護理站連線 ★ 告警送不到護理站時，床邊要說出來")

    # 為什麼有這一節：12/07 實測，護理站沒開時床邊畫面一切正常、結尾還印
    # 「✓ 事件輸出」，但 sent 0 / failed 7 / pending 31 —— 事件全卡在記憶體，
    # 而且沒有任何東西大聲說。床邊偵測沒壞，壞的是「告警送不到護理師」。
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from src.sink import CompositeSink, HTTPSink, JSONLSink, station_link

    def free_port() -> int:
        with socket.socket() as so:
            so.bind(("127.0.0.1", 0))
            return so.getsockname()[1]

    def wait_state(sink, want, timeout=4.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if sink.link()["state"] == want:
                return True
            time.sleep(0.05)
        return False

    payload = {"type": "status", "bed": "Bed00", "state": "normal"}

    dead = HTTPSink(f"http://127.0.0.1:{free_port()}/ingest",
                    timeout=0.5, retry_interval=0.2)
    first = dead.link()["state"]
    dead.emit(payload)
    went_down = wait_state(dead, "down")
    lk = dead.link()
    dead.close()
    record("還沒送過時是 connecting", first == "connecting", "不是 ok，也不是 down")
    record("連不上時變成 down ★", went_down and lk["pending"] >= 1,
           f"pending {lk['pending']}　failed {lk['failed']}")

    class OK(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), OK)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    live = HTTPSink(f"http://127.0.0.1:{srv.server_address[1]}/ingest",
                    timeout=1.0, retry_interval=0.2)
    live.emit(payload)
    ok = wait_state(live, "ok")
    lk2 = live.link()
    record("送得出去時是 ok", ok and lk2["sent"] >= 1 and lk2["pending"] == 0,
           f"sent {lk2['sent']}")

    with tempfile.TemporaryDirectory() as td:
        comp = CompositeSink([JSONLSink(Path(td) / "e.jsonl"), live])
        record("station_link 找得到組合裡的 HTTP",
               (station_link(comp) or {}).get("state") == "ok", "")
        jl = JSONLSink(Path(td) / "f.jsonl")
        record("沒有 HTTP 時回 None",
               station_link(jl) is None and station_link(None) is None,
               "沒有護理站就不畫，不是畫一個假的狀態")
        jl.close()
    live.close()
    srv.shutdown()

    rd = _load_script("run_demo")
    closed = {"sink": {"http": f"http://127.0.0.1:{free_port()}/ingest"}}
    srv2 = ThreadingHTTPServer(("127.0.0.1", 0), OK)
    threading.Thread(target=srv2.serve_forever, daemon=True).start()
    opened = {"sink": {"http": f"http://127.0.0.1:{srv2.server_address[1]}/ingest"}}
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        a = rd.station_preflight(closed, require=False)
        b = rd.station_preflight(opened, require=False)
        try:
            rd.station_preflight(closed, require=True)
            refused = False
        except SystemExit:
            refused = True
    srv2.shutdown()
    record("開跑前檢查：連不到回 False", a is False and b is True, "")
    record("--require-station 連不到就拒絕啟動 ★", refused, "現場 demo 用這個")

    import numpy as np
    from src.inference.base import NUM_KEYPOINTS, FrameObservation, Keypoint
    from src.temporal.state_machine import State
    from src.visualize import DemoRenderer, LayoutConfig
    r = DemoRenderer(layout=LayoutConfig(language="en"),
                     thresholds={"enter": .15, "exit": .10})
    k = [Keypoint(0, 0, 0.0) for _ in range(NUM_KEYPOINTS)]
    obs = FrameObservation(0, 1.0, k, raw_frame=np.full((240, 320, 3), 40, np.uint8))
    base = r.render(obs, {"arm_displacement": .05}, State.NORMAL, None, 1.0)
    r.set_station_link(lambda: {"state": "down", "pending": 31, "sent": 0,
                                "failed": 7, "dropped": 0, "url": "x"})
    down = r.render(obs, {"arm_displacement": .05}, State.NORMAL, None, 1.0)
    r.set_station_link(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    broken = r.render(obs, {"arm_displacement": .05}, State.NORMAL, None, 1.0)
    record("斷線時畫面上確實多了東西",
           base.shape == down.shape and int(np.abs(base.astype(int) - down.astype(int)).sum()) > 0,
           "頂端紅色晶片 + 底部待送筆數")
    record("讀連線狀態出錯時照常算繪", broken.shape == base.shape,
           "輔助資訊讀不到就不畫，算繪不能因此中斷")
    return True


def test_offline_alarm() -> bool:
    section("22. 離線以告警呈現 ★ 一盒掛掉＝八床同時沒人看")

    ns = _load_script("nurse_station")
    with tempfile.TemporaryDirectory() as td:
        st = ns.Store(Path(td) / "log.jsonl", Path(td) / "rec.jsonl")
        now = time.time()
        hb = {"type": "status", "bed": "Bed01", "session": "s1", "state": "normal",
              "value": 0.02, "visibility": 0.9, "uptime": 60}

        def row(bed):
            return next((b for b in st.snapshot()["beds"] if b["bed"] == bed), None)

        st.ingest(hb, 120, at=now - ns.OFFLINE_AFTER_S - 5)
        r1 = row("Bed01")
        record("20 秒沒心跳 → 離線，並帶離線資訊",
               r1["display"] == "offline" and r1["offline"] is not None
               and not r1["offline"]["escalated"],
               f"since {r1['offline']['since_s'] if r1['offline'] else None} s")

        st.beds["Bed01"]["_seen"] = now - ns.OFFLINE_AFTER_S - ns.ESCALATE_AFTER_S - 5
        r2 = row("Bed01")
        record("離線超過 60 秒沒人處理 → 升級 ★",
               r2["offline"]["escalated"] is True, "跟告警同一套：每 20 秒重複提示")

        ok = st.ack_offline("Bed01", "護理師 A")["ok"]
        r3 = row("Bed01")
        record("已知悉之後不再升級，但仍是離線",
               ok and r3["display"] == "offline" and r3["offline"]["acked"]
               and not r3["offline"]["escalated"],
               "只關提示音，紅色留著")

        st.ingest(hb, 120)                      # 回來了
        r4 = row("Bed01")
        st.beds["Bed01"]["_seen"] = now - ns.OFFLINE_AFTER_S - 5   # 又掉了
        r5 = row("Bed01")
        record("恢復連線後已知悉作廢 ★",
               r4["display"] != "offline" and r5["offline"]["acked"] is None,
               "下一次離線是新的事件，不能被上一次的已知悉蓋掉")

        st.ingest(hb, 120)
        record("在線的床不能按已知悉",
               st.ack_offline("Bed01", "護理師 A")["ok"] is False, "")

        st.expected = ["Bed01", "Bed09"]
        st.started = now
        r6 = row("Bed09")
        st.started = now - ns.NEVER_GRACE_S - 1
        r7 = row("Bed09")
        st.started = now - ns.NEVER_GRACE_S - ns.ESCALATE_AFTER_S - 5
        r8 = row("Bed09")
        record("名單上沒心跳的床：寬限期內是等待連線",
               r6 is not None and r6["display"] == "awaiting" and r6["offline"] is None,
               "先開護理站、再開床邊是正常順序")
        record("寬限期過了 → 從未上線，以告警呈現 ★",
               r7["display"] == "never" and r7["offline"] is not None
               and r8["offline"]["escalated"],
               "以前從沒開機的床邊主機在護理站上根本不存在")
        record("從未上線的床也能按已知悉",
               st.ack_offline("Bed09", "護理師 A")["ok"]
               and row("Bed09")["offline"]["acked"] is not None, "")
        record("不在名單也沒心跳的床：拒絕",
               st.ack_offline("Bed77", "護理師 A")["ok"] is False, "")

    html = (Path(__file__).resolve().parents[1] / "src/station/dashboard.html"
            ).read_text(encoding="utf-8")
    record("離線不再跟無法判定共用灰色虛線框",
           ".bed.s-unreliable,.bed.s-offline" not in html
           and ".bed.s-offline,.bed.s-never{border:1.5px solid var(--alert)" in html,
           "無法判定是看不清楚；離線是沒有人在看")
    new = ["從未上線", "等待連線", "床邊主機從未連上", "確認床邊主機有開機、網址設定正確",
           "護理站剛啟動，等待床邊主機", "床邊主機開機後會自動出現", "已知悉 · 去確認床邊主機"]
    missing = [t for t in new if f'"{t}":' not in html]
    record("新字串都有英文", not missing, f"缺 {missing}" if missing else f"{len(new)} 句")
    return True


def test_claims_english() -> bool:
    section("23. 英文草稿的主張檢查 ★ 數字真實但放錯位置")

    from src.station.records import check_claims
    c = {"alerts": 5, "slow": 2, "fast": 3, "dismissed": 4, "unrel_min": 3}
    good = ("5 alerts (2 gradual, 3 sudden); 4 watches, none escalated to an alert; "
            "about 3 min with no reading (access-side arm not visible).")
    record("翻譯後的正確英文通過", check_claims(good, c) == [], "")
    record("英文的告警次數放錯被抓到 ★",
           check_claims("3 alerts (2 gradual, 3 sudden).", c) != [],
           "以前英文模式下這層完全不會觸發")
    record("英文的無法判定分鐘數放錯被抓到",
           check_claims("Access-side arm not visible for ~5 min.", c) != [], "")
    record("時間不會被讀成次數 ★",
           check_claims("10:42 Alert · 10:55 Alert · 5 alerts.", c) == [],
           "「10:42 Alert」不是 42 次告警")
    record("中文規則照常運作",
           check_claims("告警 3 次（漸進 2、突發 3）", c) != [], "")
    return True


def test_bench_hardware() -> bool:
    section("24. 硬體量測腳本 ★ 讀不到就記成讀不到，不補估計值")

    bh = _load_script("bench_hardware")
    record("百分位數", bh.pct(list(range(1, 101)), 50) == 50.5
           and bh.pct([], 50) is None, "")

    rd = bh.DeviceReader().bind()
    record("沒有卡時溫度與功耗都是 None ★",
           rd.temperature() is None and rd.power() is None
           and rd.how["temperature"] is None and rd.note,
           "不是 0，也不是估計值")

    class T:
        ts0_temperature = 61.5
        ts1_temperature = 63.25
    record("溫度解析：多個感測器取最高",
           bh._temp_value(T()) == 63.25 and bh._temp_value(85.35) == 85.35
           and bh._temp_value(object()) is None, "")

    with tempfile.TemporaryDirectory() as td:
        lf = Path(td) / "hailort.log"
        lf.write_text("[HailoRT] [warning] Device x throttling state is now: THROTTLING_LIGHT\n",
                      encoding="utf-8")
        lw = bh.LogWatch()
        lw.files = [lf]
        lw.start()
        with open(lf, "a", encoding="utf-8") as fh:
            fh.write("[HailoRT] [warning] Device x throttling state is now: THROTTLING_HEAVY\n"
                     "[HailoRT] [info] nothing\n")
        got = lw.collect()
        record("只算量測期間新增的節流警告",
               got["throttling_count"] == 1 and "HEAVY" in got["throttling_lines"][0],
               "開始前就在 log 裡的那行不算")

    dump = Path(__file__).resolve().parents[1] / "results/clips/clip1.json"
    if not dump.is_file():
        record("故障注入（重播）", None, "沒有 results/clips/clip1.json")
        return True
    import copy
    import threading
    import yaml
    base = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/default.yaml"
                           ).read_text(encoding="utf-8"))
    cfg = copy.deepcopy(base)
    cfg["inference"] = {"backend": "replay", "keypoints_json": str(dump),
                        "target_fps": base["inference"].get("target_fps")}
    for kind in ("soft", "hard"):
        stop, fail = threading.Event(), threading.Event()
        fail.set()                                   # 第一格就故障
        s0 = bh.Stream(0, cfg, None, stop, fail, kind)
        s1 = bh.Stream(1, cfg, None, stop)
        s0.start(); s1.start()
        s0.join(20); s1.join(60)
        leaked = bh.release_leaked()
        want = "crashed" if kind == "soft" else "died_holding_resources"
        record(f"故障注入 {kind}：其他路不受影響",
               s0.state == want and s1.error is None and s1.frames > 100
               and not leaked,
               f"第 0 路 {s0.state}　第 1 路 {s1.frames} 格")

    r = bh._llm("http://127.0.0.1:9", "auto", 0, timeout=2.0)
    record("switch：連不上 hailo-ollama 記成失敗，不補數字",
           r["ok"] is False and "error" in r and "chars" not in r, r.get("error", "")[:40])
    return True


def test_continuity() -> bool:
    section("25. 偵測不到人的細分 ★ 可能仍在床上，還是可能已離開床位")

    # 為什麼有這一節：不可信影格裡 93% 是「偵測不到人」，而系統分不出床是空的
    # 還是病人被蓋住。12/17 用時序連續性補上：消失前最後幾秒的軀幹位置。
    from src.sink import BedStatus, validate_payload
    from src.temporal.cause import (NO_PERSON, NO_PERSON_IN_BED, NO_PERSON_LEFT,
                                    OCCLUDED, Continuity, label)
    roi = {"x_min": .15, "y_min": .35, "x_max": .85, "y_max": .75}

    def kps(x, y, c=.9):
        k = [[0.0, 0.0, 0.0] for _ in range(17)]
        for i in (5, 6, 11, 12):
            k[i] = [x, y, c]
        return k

    def run(path, c=None):
        c = c or Continuity(roi)
        t = getattr(c, "_t", 0.0)
        for x, y in path:
            c.observe(t, kps(x, y), 1)
            t += .1
        c.observe(t, kps(0, 0, 0), 0)
        c._t = t + .1
        return c, c.refine(NO_PERSON)

    _, a = run([(.5, .55)] * 30)
    record("床區中間原地消失 → 可能仍在床上", a == NO_PERSON_IN_BED, "clip2、clip6 的樣子")
    _, b = run([(.5 + .02 * i, .55) for i in range(25)])
    record("移出床區後消失 → 可能已離開床位 ★", b == NO_PERSON_LEFT, "demo 結尾的樣子")
    c0 = Continuity(roi)
    c0.observe(0.0, kps(0, 0, 0), 0)
    record("消失前沒有位置 → 無法判斷", c0.refine(NO_PERSON) == NO_PERSON,
           "沒有資料就不猜")
    _, d = run([(.62 + .0105 * i, .55) for i in range(21)])
    _, e = run([(.83, .55)] * 21)
    record("貼著邊界：往外移才算離開", d == NO_PERSON_LEFT and e == NO_PERSON,
           "停在邊界上不動 → 無法判斷")
    record("其他原因原樣回傳", Continuity(roi).refine(OCCLUDED) == OCCLUDED, "")
    cc, first = run([(.5 + .02 * i, .55) for i in range(25)])
    _, second = run([(.5, .55)] * 25, cc)
    record("再看到人之後重新判斷", first == NO_PERSON_LEFT and second == NO_PERSON_IN_BED,
           "上一段的判斷不延續到下一段")
    nr = Continuity(None)
    nr.observe(0.0, kps(.5, .5), 1)
    nr.observe(.1, kps(0, 0, 0), 0)
    record("沒有床區就不細分", nr.refine(NO_PERSON) == NO_PERSON and not nr.enabled, "")
    record("標籤以觀測開頭",
           label(NO_PERSON_IN_BED, "en").startswith("no person detected")
           and label(NO_PERSON_LEFT).startswith("偵測不到人")
           and "可能" in label(NO_PERSON_LEFT), "推論放後面，而且寫「可能」")

    kw = dict(bed="Bed07", session="s", state="unreliable", baseline_ready=True,
              subject_found=False, visibility=0.0, primary_value=float("nan"),
              events_total=0, uptime_s=1.0)
    p1 = BedStatus(**kw, cause=NO_PERSON_IN_BED).to_payload()
    p0 = BedStatus(**kw).to_payload()
    ok = True
    try:
        validate_payload(p1)
    except Exception:
        ok = False
    record("心跳只在有原因時帶 cause",
           ok and p1.get("cause") == NO_PERSON_IN_BED and "cause" not in p0,
           "扁平字串，不是座標；平常的心跳一個位元組都不多")

    ns = _load_script("nurse_station")
    with tempfile.TemporaryDirectory() as td:
        st = ns.Store(Path(td) / "l.jsonl", Path(td) / "r.jsonl")
        hb = {"type": "status", "bed": "Bed07", "session": "s1", "state": "unreliable",
              "visibility": 0.0, "uptime": 60, "cause": NO_PERSON_LEFT}
        st.ingest(hb, 100)
        c1 = next(b for b in st.snapshot()["beds"] if b["bed"] == "Bed07")["cause"]
        st.ingest({**{k: v for k, v in hb.items() if k != "cause"}, "state": "normal"}, 100)
        st.ingest({**{k: v for k, v in hb.items() if k != "cause"}}, 100)
        c2 = next(b for b in st.snapshot()["beds"] if b["bed"] == "Bed07")["cause"]
    record("護理站顯示原因，而且不留過期的原因 ★", c1 == NO_PERSON_LEFT and c2 is None,
           "恢復正常的心跳沒帶 cause，update() 不會自己清掉")

    html = (Path(__file__).resolve().parents[1] / "src/station/dashboard.html"
            ).read_text(encoding="utf-8")
    need = ["偵測不到人 · 可能仍在床上", "偵測不到人 · 可能已離開床位",
            "最後看到時已移出床區 · 請確認病人位置"]
    miss = [t for t in need if f'"{t}":' not in html]
    record("護理站的新字串都有英文", not miss, f"缺 {miss}" if miss else "")

    clips = Path(__file__).resolve().parents[1] / "results/clips"
    if not (clips / "clip2.json").is_file() or not (clips / "demo.json").is_file():
        record("兩支片的實際結果", None, "沒有 results/clips 的 dump")
        return True
    import copy
    import yaml
    from src.pipeline import Pipeline
    base = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/default.yaml"
                           ).read_text(encoding="utf-8"))
    got = {}
    for clip in ("clip2", "demo"):
        cfg = copy.deepcopy(base)
        cfg["inference"] = {"backend": "replay", "keypoints_json": str(clips / f"{clip}.json"),
                            "target_fps": base["inference"].get("target_fps")}
        pipe = Pipeline(cfg, enable_sink=False, fps_hint=30.0)
        for _ in pipe.run(None):
            pass
        n_ev = len(pipe.machine.confirmed_events()) + (
            len(pipe.fast.confirmed_events()) if pipe.fast is not None else 0)
        got[clip] = (n_ev, pipe.summary().get("cause_histogram") or {})
        pipe.close()
    c2h, dmh = got["clip2"][1], got["demo"][1]
    record("clip2（蓋被沒離床）：396 格全是可能仍在床上",
           c2h.get(NO_PERSON_IN_BED) == 396 and not c2h.get(NO_PERSON_LEFT)
           and not c2h.get(NO_PERSON), f"{c2h}")
    record("demo（結尾離床）：90 格可能已離開床位",
           dmh.get(NO_PERSON_LEFT) == 90 and dmh.get(NO_PERSON_IN_BED) == 2, f"{dmh}")
    record("告警數不變 ★", got["clip2"][0] == 0 and got["demo"][0] == 3,
           "原因標籤不在告警路徑上；7 支片逐一比對見 results/cause_continuity/")
    return True


def test_handover() -> bool:
    section("26. 交班摘要 ★ 範本隨時可用；AI 只在所有床都停止後")

    ns = _load_script("nurse_station")
    from src.station import handover as HO

    class FakeLLM:
        model_name = model = "fake"

        def __init__(self, reply=None):
            self.calls, self.reply = [], reply
            self.lock = threading.Lock()

        def resolve_model(self):
            return "fake"

        def chat(self, system, user, keep_alive=None):
            self.calls.append(keep_alive)
            return self.reply(user) if self.reply else user

    with tempfile.TemporaryDirectory() as td:
        st = ns.Store(Path(td) / "log.jsonl", Path(td) / "rec.jsonl")
        now = time.time()
        for bed, sid, state in (("Bed01", "s1", "normal"), ("Bed02", "s2", "unreliable"),
                                ("Bed03", "s3", "normal")):
            hb = {"type": "status", "bed": bed, "session": sid, "state": state,
                  "value": 0.03, "visibility": 0.9, "uptime": 600}
            if bed == "Bed02":
                hb["cause"] = "no_person_in_bed"
            st.ingest(hb, 120, at=now)
        st.ingest({"type": "event", "bed": "Bed01", "session": "s1", "kind": "alert",
                   "channel": "slow", "t_offset": 300.0, "peak": 0.2,
                   "ts": ns._iso(now)}, 200, at=now)

        h = st.handover()
        zh = h["text_zh"]
        record("範本：待處理排最前，未確認告警第一條",
               zh.split("待處理\n")[1].startswith("・Bed 01 告警未確認"),
               zh.split("待處理\n")[1].splitlines()[0])
        record("範本：無法判定帶出原因（可能仍在床上）",
               "Bed 02 目前無法判定（可能仍在床上）" in zh, "")
        record("範本：中英文各一份，床位一致",
               all(f"Bed 0{i}" in h["text_en"] for i in (1, 2, 3)), "")
        record("範本不寫建議用語", "建議" not in zh, "只陳述狀態")
        record("不到一分鐘不寫成 0 分", "未滿 1 分" in zh and "共 0 分" not in zh, "")

        ok, why, _ = st.idle_for_ai()
        record("還有床在監測 → 卡不讓給 LLM", ok is False and "3 床沒結束" in why, why[:40])

        st.llm = FakeLLM()
        r = st.handover_ai("zh")
        d = st.draft("s1")
        record("監測中按 AI 改寫 → 拒絕，而且完全沒呼叫 LLM ★",
               r["status"] == "waiting" and st.llm.calls == [], r["status"])
        record("監測中打開紀錄草稿 → 用範本，不呼叫 LLM ★",
               d["llm"]["status"] == "fallback" and st.llm.calls == []
               and "s1" not in st._llm_cache, "也不寫進快取，停止後再打開會正常起草")

        st.ingest({"type": "session_end", "bed": "Bed03", "session": "s3"}, 80, at=now)
        record("部分床結束仍然不行", st.idle_for_ai()[0] is False, "")

        st.beds["Bed01"]["_seen"] = now - ns.OFFLINE_AFTER_S - 5
        record("離線不算結束（網路斷了，床邊可能還在用卡）",
               st.idle_for_ai()[0] is False, "")

        for bed, sid in (("Bed01", "s1"), ("Bed02", "s2")):
            st.ingest({"type": "session_end", "bed": bed, "session": sid}, 80, at=now)
        time.sleep(0.3)                     # 最後一床結束會在背景起草紀錄
        st.expected = ["Bed01", "Bed02", "Bed03", "Bed09"]
        record("全部結束 → 可以改寫（名單上從沒上線的床不擋）",
               st.idle_for_ai()[0] is True, "")

        st.llm.calls.clear()
        r = st.handover_ai("zh")
        record("AI 改寫成功，呼叫時帶 keep_alive=0（用完讓出卡）★",
               r["status"] == "ok" and st.llm.calls == [0], f"calls {st.llm.calls}")

        st.llm = FakeLLM(lambda u: u + "\n另外 Bed 01 告警 7 次。")
        r = st.handover_ai("zh")
        record("改寫多出數字 → 退回範本", r["status"] == "fallback"
               and r["text"] == st.handover()["text_zh"], r.get("reason_zh", "")[:30])
        st.llm = FakeLLM(lambda u: u.replace("・Bed 03", "・"))
        r = st.handover_ai("zh")
        record("改寫漏掉床位 → 退回範本", r["status"] == "fallback", r.get("reason_zh", "")[:30])
        st.llm = FakeLLM(lambda u: u + "\n建議 Bed 01 再評估。")
        record("改寫加了建議用語 → 退回範本", st.handover_ai("zh")["status"] == "fallback", "")

        def boom(u):
            raise TimeoutError("timed out")
        st.llm = FakeLLM(boom)
        r = st.handover_ai("en")
        record("LLM 逾時 → 範本照樣給", r["status"] == "fallback"
               and r["text"].startswith("Handover"), "")

    tmpl = "交班摘要 · 13:00\n・Bed 01 告警 1 次"
    record("核對器：中文數字擋下", HO.check_rewrite("・Bed 01 告警一次", tmpl) is not None, "")
    return True


def test_local_llm() -> bool:
    section("27. 本地 LLM ★ Hailo Python 介面、摘要新寫法、補充文字分欄")

    from src.station import hailo_llm as H
    from src.station import records as R

    # ---- 接法 ----
    record("輸出清理：結束符號與思考段落都拿掉",
           H.clean_output("<think>先想一下 123</think>測試成功！<|im_end|>") == "測試成功！", "")
    record("思考段落沒收尾（被字數上限截斷）也不會漏進輸出",
           H.clean_output("好的。<think>還在想 45") == "好的。", "")
    busy = RuntimeError("libhailort failed with error: 74 (HAILO_OUT_OF_PHYSICAL_DEVICES)")
    record("錯誤 74 認得出是卡被占用", H._is_busy(busy) and not H._is_busy(RuntimeError("HEF 版本不符")), "")
    c = H.HailoGenAIClient("no_such_dir/none.hef")
    try:
        c.chat("s", "u")
        msg = ""
    except RuntimeError as e:
        msg = str(e)
    record("找不到模型檔：講清楚，而且不會去碰卡", "找不到模型檔" in msg, msg[:40])

    # ---- 一個床次：1 筆已確認的漸進告警、觀察 2 次、無法判定 3 分鐘 ----
    start, dur = 1_700_000_000.0, 14520.0

    def session(events):
        return {"bed": "Bed03", "first": start, "last": start + dur, "events": events,
                "end": {"duration": dur, "dismissed": 2}, "watch_eps": [], "unrel_eps": [],
                "unreliable_n": int(3 * 60 / R.HEARTBEAT_S), "status_n": 2900, "pauses": 0}

    one = [{"channel": "slow", "feature": "arm_displacement", "peak": 0.21, "duration": 18.0,
            "eid": 1, "t_offset": 7860.0, "ack_after_s": 42, "ack_by": "護理師 A"}]
    d = R.build_draft("s1", session(one), [])
    t1 = d["alert_times"][0]
    prompt = R.llm_prompt(d)

    # ★ 舊版把範本寫好的那句摘要一起送給模型，模型就照抄。新版不送。
    record("送給模型的內容不含範本寫好的摘要 ★", d["headline"] not in prompt
           and "程式整理的摘要" not in prompt, f"{len(prompt)} 字")
    record("每一筆告警時間都在事實清單裡", all(x in R.llm_facts(d) for x in d["alert_times"]), t1)
    stray = R.fact_check(R.llm_facts(d), d["facts"])
    record("事實清單的每個數字都對得回事件紀錄 ★", not stray, f"多出 {stray}" if stray else "")
    record("不送床號、不送歷史比較", "Bed03" not in prompt and "前幾次" not in prompt, "")

    # ★ 實機量到的失效模式：示範是 1 筆告警時，3 筆告警的場次只寫第 1 筆；
    #   沒有告警的場次把示範的時間抄過來。示範要跟這一次同一個形狀、數字全部不同。
    three = [dict(one[0], eid=i + 1, t_offset=1800.0 * (i + 1),
                  **({} if i != 1 else {"ack_after_s": None})) for i in range(3)]
    d3 = R.build_draft("s3", session(three), [])
    sf3, so3 = R.llm_shot(d3)
    record("示範的告警筆數跟這一次相同 ★", sf3.count("告警：") == 3 and "尚未確認" in sf3
           and "共 3 次告警" in so3, sf3.splitlines()[0])
    clash = [x for x in R.numbers_in(sf3 + so3) if x in d3["facts"] and x != "3"]
    record("示範的數字都不在這一次的事實裡（抄了會被擋）★", not clash, f"撞到 {clash}" if clash else "")
    sf0, so0 = R.llm_shot(R.build_draft("s0", session([]), []))
    record("沒有告警的場次：示範也是沒有告警", so0.startswith("本次未告警") and "告警：" not in sf0, so0[:20])
    own = R.build_draft("s9", session(three), [])
    real = R._sentences(own["alerts_detail"], own["claims"]["dismissed"], own["claims"]["unrel_min"])
    why = R.check_llm_text(real, own["facts"], own["claims"], own["alert_times"], R.llm_limits(own)[0])
    record("照示範的句型寫這一次的事實 → 通過核對 ★", why is None, why or f"{len(real)} 字")

    good = f"{t1} 發生 1 次告警，持續 18 秒，護理師於 42 秒後確認。另有 2 次觀察未升級為告警，約 3 分鐘無法判定。"

    def rewrite(reply):
        return R.llm_rewrite(d, H.MockLLMClient(lambda s, u: reply), wait_s=0.0)

    r = rewrite(good + "<|im_end|>")
    record("照規則寫的兩句可以採用", r["status"] == "ok" and r["text"] == good, r.get("reason", ""))
    r = rewrite("本次治療有 1 次告警，持續 18 秒，42 秒後確認。")
    record("漏掉告警時間 → 退回範本 ★", r["status"] == "fallback" and "漏掉告警時間" in r["reason"], r.get("reason", ""))
    for word, text in (("及時", good + "處理及時。"), ("穩定", good.replace("。另有", "，系統運作穩定。另有")),
                       ("未造成", good + "未造成重大影響。")):
        r = rewrite(text)
        record(f"自己加的評價「{word}」→ 退回範本 ★", r["status"] == "fallback" and word in r["reason"], r.get("reason", ""))
    r = rewrite("09:20 發生 1 次告警，持續 12 秒。")
    record("把示範裡的數字抄過來 → 退回範本", r["status"] == "fallback", r.get("reason", "")[:30])
    r = rewrite(f"{t1} 發生 1 次告警，持續 18 秒，護理師於 42 秒後確認。")
    record("漏掉觀察與無法判定 → 退回範本", r["status"] == "fallback" and "漏掉" in r["reason"], r.get("reason", ""))
    d0 = R.build_draft("s0", session([]), [])
    r0 = R.llm_rewrite(d0, H.MockLLMClient(lambda s, u: "治療過程中沒有特別的狀況。"), wait_s=0.0)
    record("沒有數字的空話 → 退回範本 ★", r0["status"] == "fallback", r0.get("reason", ""))
    r = rewrite(R.llm_facts(d))
    record("把輸入照抄回來 → 退回範本 ★", r["status"] == "fallback" and "照抄" in r["reason"], r.get("reason", ""))

    # 告警多的場次：上限跟著放寬，否則「每筆時間都要寫」跟「字數上限」會互相打架
    many = [dict(one[0], eid=i + 1, t_offset=1800.0 * (i + 1)) for i in range(6)]
    dm = R.build_draft("s2", session(many), [])
    record("6 筆告警：字數與 token 上限跟著放寬",
           R.llm_limits(dm)[0] > R.llm_limits(d)[0] and R.llm_limits(dm)[1] > R.llm_limits(d)[1],
           f"{R.llm_limits(d)} → {R.llm_limits(dm)}")

    # ---- 卡被占用 ----
    class Busy(H.MockLLMClient):
        def __init__(self, fail_times, reply):
            super().__init__(reply)
            self.left = fail_times

        def chat(self, system, user, keep_alive=None, max_tokens=None):
            if self.left > 0:
                self.left -= 1
                raise H.DeviceBusy("UGen300 正被別的程式使用")
            return super().chat(system, user, keep_alive, max_tokens)

    real_sleep, R.time.sleep = R.time.sleep, lambda s: None
    try:
        r = R.llm_rewrite(d, Busy(2, lambda s, u: good), wait_s=60.0)
        record("卡被占用 → 等一下再試，空出來就起草 ★", r["status"] == "ok", r.get("reason", ""))
        r = R.llm_rewrite(d, Busy(10 ** 6, lambda s, u: good), wait_s=0.0)
        record("卡一直被占用 → 退回範本並寫明原因", r["status"] == "fallback" and "UGen300" in r["reason"], r.get("reason", ""))
    finally:
        R.time.sleep = real_sleep

    # ---- 補充文字分欄 ----
    note = "病人說右手有點麻，已重新固定膠帶，固定後病人說比較不麻了。"
    segs = R.split_note(note)
    record("切段：每一段都是原文的連續片段", len(segs) == 3 and all(x in note for x in segs), " / ".join(segs))
    record("代號解析：單一個合法字母才算數",
           R.parse_note_label(" s \n") == "S" and R.parse_note_label("A。") == "A"
           and R.parse_note_label("SAR") is None and R.parse_note_label("X") is None, "")
    record("模型回一句話而不是代號 → 不算數 ★", R.parse_note_label("病人狀況穩定") is None, "")

    # ★ 實機量到的失效模式：示範答案是 SAR 時，模型不管內容都回 SAR。
    #   現在一段一個請求、四類示範各兩則 —— 沒有哪個答案可以整串照抄。
    labs = [lab for _, lab in R.NOTE_SHOTS]
    record("示範四類各兩則，沒有單一的「示範答案」★",
           all(labs.count(k) == 2 for k in "SARO") and len(set(labs[:4])) == 4, "".join(labs))
    req = R.note_request(segs[1])
    record("一段一個請求，補充文字的其他段不在裡面",
           req[-1] == ("user", f"文字：{segs[1]}") and segs[0] not in str(req), f"{len(req)} 則訊息")

    by_seg = {segs[0]: "S", segs[1]: "A<|im_end|>", segs[2]: " R "}

    def seg_reply(system, user):
        return by_seg[user.rsplit("文字：", 1)[-1].split("\n")[0]]

    # 先測模型這條路本身：把規則關掉，每一段都問模型
    R.NOTE_RULES = False
    mk1 = H.MockLLMClient(seg_reply)
    r = R.classify_note(note, mk1)
    record("分欄成功", r["status"] == "ok" and r["fields"]["complaint"] == segs[0]
           and r["fields"]["actions"] == segs[1] and r["fields"]["response"] == segs[2], str(r.get("labels")))
    record("三段 = 三個請求，一次載入", len(mk1.calls) == 3 and len(mk1.last["each_s"]) == 3, "")
    joined = "".join(r["fields"].values()) if r["status"] == "ok" else ""
    record("欄位裡的字全部是護理師的原文 ★", bool(joined) and all(ch in note + "；" for ch in joined), "")
    r = R.classify_note(note, H.MockLLMClient(lambda s, u: "病人狀況穩定，未造成重大影響。"))
    record("模型自己寫句子 → 整筆不採用，沒有任何欄位 ★", r["status"] == "fallback" and "fields" not in r, r.get("reason", ""))
    r = R.classify_note(note, H.MockLLMClient(lambda s, u: "A" if "膠帶" in u.rsplit("文字：", 1)[-1] else "我覺得是主訴"))
    record("只有一段答得出代號 → 其餘放「其他」，原文都還在 ★",
           r["status"] == "ok" and r["labels"] == "OAO" and r["unsure"] == [0, 2]
           and r["fields"]["other"] == segs[0] + "；" + segs[2], str(r.get("labels")))
    r = R.classify_note(note, mk1, variant="inline")
    record("另一種示範寫法（同一則訊息）也走得通", r["status"] == "ok" and r["labels"] == "SAR", "")
    R.NOTE_RULES = True

    # ★ 12/18 實機：「重新固定右手繃帶 病人主訴右手麻」整段被模型放進其他。
    #   兩個原因各自補上：空白也切段；用語明確的段落由規則決定，不問模型。
    hard = "重新固定右手繃帶 病人主訴右手麻"
    record("中文字之間的空白也切段；英文單字之間不切 ★",
           R.split_note(hard) == ["重新固定右手繃帶", "病人主訴右手麻"]
           and R.split_note("Bed 07 已通知醫師") == ["Bed 07 已通知醫師"], " / ".join(R.split_note(hard)))
    wrong = H.MockLLMClient(lambda s, u: "O")
    r = R.classify_note(hard, wrong)
    record("用語明確的段落由規則歸欄，完全沒呼叫模型 ★",
           r["status"] == "ok" and r["labels"] == "AS" and len(wrong.calls) == 0
           and r["by_rule"] == 2 and r["by_model"] == 0, str(r.get("labels")))
    record("規則：處置後的變化、仍／還是 → 反應；認不出來的回 None 交給模型",
           R.note_rule("固定後病人說比較不麻了") == "R" and R.note_rule("病人說還是有點麻") == "R"
           and R.note_rule("之後重新確認管路位置") == "A" and R.note_rule("病人睡著翻身") is None
           and R.note_rule("稍後再評估") is None, "")
    mixed = H.MockLLMClient(lambda s, u: "O")
    r = R.classify_note("已把被子拉開，病人睡著翻身", mixed)
    record("規則認不出來的那一段才問模型",
           r["status"] == "ok" and r["labels"] == "AO" and len(mixed.calls) == 1 and r["by"] == ["rule", "model"], str(r.get("by")))
    r = R.classify_note("。" * 3, H.MockLLMClient(lambda s, u: "S"))
    record("沒有內容 → 不呼叫模型", r["status"] == "fallback", r.get("reason", ""))
    mk = H.MockLLMClient(H.mock_reply)
    r = R.classify_note(note, mk)
    record("--llm mock 的假模型回得出合格的代號（排練用）", r["status"] == "ok", str(r.get("labels") or r.get("reason")))

    # ---- 護理站 ----
    ns = _load_script("nurse_station")
    with tempfile.TemporaryDirectory() as td:
        st = ns.Store(Path(td) / "log.jsonl", Path(td) / "rec.jsonl")
        st.llm = H.MockLLMClient(lambda s, u: seg_reply(s, u) if s == R.NOTE_SYSTEM else good)
        now = time.time()
        for bed, sid in (("Bed01", "a1"), ("Bed02", "a2")):
            st.ingest({"type": "status", "bed": bed, "session": sid, "state": "normal",
                       "value": 0.03, "visibility": 0.9, "uptime": 600}, 120, at=now)
        st.ingest({"type": "session_end", "bed": "Bed01", "session": "a1"}, 80, at=now)
        time.sleep(0.2)
        st.llm.calls.clear()
        r = st.classify("a1", "病人睡著翻身，蓋被子遮住手臂")       # 規則認不出來，要問模型
        record("還有床在監測 → 要問模型的補充不分欄，而且完全沒呼叫 LLM ★",
               r["ok"] is False and r["status"] == "waiting" and not st.llm.calls, r.get("reason", "")[:30])
        r = st.classify("a1", note)                              # 每一段都是規則認得的用語
        record("還有床在監測 → 規則認得的補充照樣分欄，仍然沒呼叫 LLM ★",
               r["ok"] is True and r["by_model"] == 0 and not st.llm.calls, str(r.get("labels")))
        st.ingest({"type": "session_end", "bed": "Bed02", "session": "a2"}, 80, at=now)
        time.sleep(0.3)
        r = st.classify("a1", note)
        record("所有床結束 → 分欄", r["ok"] is True and r["fields"]["actions"] == segs[1], "")
        log_text = (Path(td) / "log.jsonl").read_text(encoding="utf-8")
        record("護理站的紀錄檔不留護理師打的原文", "llm_note" in log_text and segs[1] not in log_text, "")
        f = r["fields"]
        ok = st.sign("a1", st.draft("a1", start_llm=False)["headline"], f["actions"], f["complaint"],
                     "護理師 A", f["response"], f["other"], r["model"])["ok"]
        rec = json.loads((Path(td) / "rec.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        record("簽核的紀錄分三欄，並記下是哪個模型分的 ★", ok and rec["response"] == segs[2]
               and rec["complaint"] == segs[0] and rec["supplement_sorted_by"] == "mock", "")
        ok = st.sign("a2", "x", "整段補充", "", "護理師 A")["ok"]
        rec = json.loads((Path(td) / "rec.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        record("沒分欄照舊可以簽核（舊的呼叫方式不變）", ok and rec["actions"] == "整段補充"
               and rec["supplement_sorted_by"] == "", "")

    html = (Path(__file__).resolve().parents[1] / "src/station/dashboard.html").read_text(encoding="utf-8")
    need = ["✦ AI 分欄", "AI 分欄中…", "取消分欄", "病人主訴", "護理處置", "處置後反應",
            "先在上面打補充內容"]
    miss = [x for x in need if f'"{x}":' not in html]
    record("護理站的新字串都有英文", not miss, f"缺 {miss}" if miss else f"{len(need)} 句")
    return True


def main() -> None:
    print("=" * 62)
    print("  DialySight 自我測試 — 不需要影片，不需要硬體")
    print("=" * 62)

    t0 = time.perf_counter()
    checks = [test_imports, test_window, test_state_machine,
              test_fast_channel, test_fusion, test_subject,
              test_color, test_sink, test_pipeline_end_to_end,
              test_render, test_report, test_records, test_cause,
              test_subject_wiring, test_arm_vector, test_shared_vdevice,
              test_pacing, test_rate_audit, test_luma_path,
              test_clip_resolution, test_station_link, test_offline_alarm,
              test_claims_english, test_bench_hardware, test_continuity,
              test_handover, test_local_llm]
    all_ok = True
    for fn in checks:
        try:
            all_ok &= bool(fn())
        except Exception as e:
            record(f"{fn.__name__} 發生例外", False, str(e)[:48])
            all_ok = False

    n_pass = sum(1 for m, _, _ in results if m == PASS)
    n_fail = sum(1 for m, _, _ in results if m == FAIL)
    n_skip = sum(1 for m, _, _ in results if m == SKIP)

    print("\n" + "=" * 62)
    print(f"  通過 {n_pass}　失敗 {n_fail}　跳過 {n_skip}"
          f"　（{time.perf_counter() - t0:.1f}s）")
    print("=" * 62)

    if all_ok and n_fail == 0:
        print("""
  核心邏輯全部正常 —— 而且這一趟不需要我們的影片，也不需要 UGen300。

  要重現簡報裡的實測數字，才需要素材與硬體：

    # 兩個後端產出同一批事件（CPU 3 = Hailo 3，對照組 19／22）
    python scripts/verify_equivalence.py --video data/clips/demo.mp4

    # 六支片的事件數與原因分布
    python scripts/run_clips.py --backend hailo

    # 多路串流能撐幾床（單一程序・8 執行緒・共用 VDevice）
    python scripts/bench_streams.py --probe
    python scripts/bench_streams.py --sweep --seconds 60

    # 看畫面
    python scripts/run_demo.py --video data/clips/demo.mp4 --backend hailo --show
""")
    else:
        print("\n  有項目失敗，先修掉再往下走。\n")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
