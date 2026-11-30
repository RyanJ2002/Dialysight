#!/usr/bin/env python3
"""
自我測試 —— 不需要影片、不需要硬體，驗證整套系統有沒有裝對。

用法：
    python scripts/selftest.py

跑完會告訴你哪些子系統正常、哪些缺套件。
全部通過代表程式碼沒問題，接下來只差素材。

★ 這支腳本也是給評審看的：它證明核心邏輯可以在任何機器上重現，
  不依賴我們的影片或硬體。
"""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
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

    record("沒有人 → 離床", c(0, 0) == K.NO_PERSON, K.label(c(0, 0)))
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

    return all(m == PASS for m, _, _ in results[-13:])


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
    record("舊 dump → 原因未知，不誤判成離床 ★",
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


def main() -> None:
    print("=" * 62)
    print("  DialySight 自我測試 — 不需要影片，不需要硬體")
    print("=" * 62)

    t0 = time.perf_counter()
    checks = [test_imports, test_window, test_state_machine,
              test_fast_channel, test_fusion, test_subject,
              test_color, test_sink, test_pipeline_end_to_end,
              test_render, test_report, test_records, test_cause,
              test_subject_wiring, test_arm_vector]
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
  程式碼全部正常。接下來只差素材：

    1. 拍 5 分鐘粗拍（手機即可，相機要固定）
    2. python scripts/dump_keypoints.py --video <影片> --out <json>
    3. python scripts/plot_feature.py --json <json> --out results/diag.png
    4. python scripts/run_demo.py --video <影片> --show
""")
    else:
        print("\n  有項目失敗，先修掉再往下走。\n")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
