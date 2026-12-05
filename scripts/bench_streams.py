#!/usr/bin/env python3
"""
多路串流吞吐量測 —— 「一張卡顧幾床」的那個數字。

用法（在有卡的那台）：
    # 1. 先探測架構限制。幾秒鐘，先跑這個。
    python scripts/bench_streams.py --probe

    # 2. 再跑掃描（依探測結果選 mode）
    python scripts/bench_streams.py --sweep 1,2,3,4,6,8 --mode thread  --seconds 60
    python scripts/bench_streams.py --sweep 1,2,3,4,6,8 --mode process --seconds 60

    # 不用卡也能驗腳本本身（用既有的 dump）
    python scripts/bench_streams.py --sweep 1,2,4 --mode thread --backend replay \
        --replay-dumps results/clips/clip1.json,results/clips/clip4.json

----------------------------------------------------------------------
這支要回答什麼
----------------------------------------------------------------------
每床需要 10 FPS（量測結果：抽格到 10 FPS 完全複現原生的 1 慢 + 2 快；
3 FPS 時快通道整個崩掉；15 FPS 會冒出偽陽性，所以行為對幀率不單調，
選定的幀率必須自己驗）。

那麼床數 = 總吞吐 ÷ 10。而已知的兩端是：

    卡（4 小時持續）   142.97 FPS  →  14 床
    主機（單行程）      29.6 FPS  →   3 床   ← 瓶頸在主機，不在卡

單路 33.7 ms 裡只有約 6 ms 在卡上（18%），其餘 82% 是主機端 Python。
所以把主機端並行化**應該**能把吞吐拉向卡的上限。這支腳本量「應該」
到底成不成立，以及在第幾路飽和。

★ 不要只報總吞吐。要同時報每路 FPS —— 總吞吐上升但每路掉到 10 FPS
  以下的話，那不是「顧了更多床」，是每一床都顧不好。這支會同時印兩個，
  並標出最後一個每路仍 ≥ 目標 FPS 的路數。

----------------------------------------------------------------------
架構的未知數
----------------------------------------------------------------------
HailoRT 的 VDevice 已經設了 ROUND_ROBIN 排程，但：

  thread  —— N 個 Pipeline 在同一個行程。省掉 IPC，但主機端那 82% 若是
             純 Python 就會被 GIL 鎖住（cv2 解碼與 numpy 後處理會釋放
             GIL，純 Python 的時序層不會）。
  process —— 真正的平行，但多個行程要共享同一張卡通常需要 VDevice 的
             group_id 與 hailort service；開不起來會在這裡直接失敗。

--probe 用幾秒鐘把這兩件事問清楚，不要用 6 分鐘的掃描去撞牆。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import yaml

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGET_FPS = 10.0          # 每床需要的幀率（見上方說明）


# --------------------------------------------------------------------------
# worker —— 必須是模組層級函式，Windows 的 spawn 才 pickle 得動
# --------------------------------------------------------------------------

def worker(idx: int, cfg: dict, video: str, seconds: float,
           result_q=None) -> dict:
    """跑一條完整管線（推論 + 時序層），回報跑了幾格。

    ★ 要跑**完整**管線，不是只跑推論 —— 聲稱的是「顧幾床」，
      而時序層是每床成本的一部分。只量推論會高估床數。
    """
    sys.path.insert(0, str(ROOT))
    from src.pipeline import Pipeline

    out = {"idx": idx, "video": Path(video).name, "frames": 0,
           "seconds": 0.0, "fps": 0.0, "error": None}
    pipe = None
    try:
        src = None if cfg["inference"]["backend"] == "replay" else video
        pipe = Pipeline(cfg, enable_sink=False, fps_hint=30.0)
        t0 = time.monotonic()
        n = 0
        for _ in pipe.run(src):
            n += 1
            # 每 20 格看一次時間就夠，monotonic() 本身也有成本
            if n % 20 == 0 and time.monotonic() - t0 >= seconds:
                break
        dt = time.monotonic() - t0
        out.update(frames=n, seconds=round(dt, 2),
                   fps=round(n / dt, 2) if dt > 0 else 0.0)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        if pipe is not None:
            try:
                pipe.close()
            except Exception:
                pass
    if result_q is not None:
        result_q.put(out)
    return out


# --------------------------------------------------------------------------

def make_cfg(base: dict, backend: str, hef: str | None,
             replay_dump: str | None, loop: bool = True) -> dict:
    c = copy.deepcopy(base)
    if backend == "replay":
        c["inference"] = {"backend": "replay", "keypoints_json": replay_dump}
    else:
        c["inference"]["backend"] = backend
        if hef:
            c["inference"]["hef"] = hef
        # ★ 預設循環播放。這支腳本的語意是「N 路跑 T 秒」，
        #   影片放完就離場的話量到的不是 N 路。
        #   踩過一次：24 段 × 300 秒只跑了每段 153 秒，負載從 8 路
        #   衰減到 1 路，合計吞吐因此虛高（120.8 vs 穩態 110.2）。
        c["inference"]["loop_source"] = bool(loop)
    return c


def run_group(n: int, mode: str, cfgs: list[dict], videos: list[str],
              seconds: float) -> tuple[list[dict], float, float | None]:
    """同時跑 n 條，回傳 (每條結果, 牆鐘秒數, 平均 CPU%)。"""
    cpu_samples: list[float] = []
    try:
        import psutil
        psutil.cpu_percent(None)          # 先丟掉第一次（它回 0）
    except Exception:
        psutil = None

    t0 = time.monotonic()
    if mode == "thread":
        import threading
        results: list[dict] = []
        lock = threading.Lock()

        def run_one(i):
            r = worker(i, cfgs[i], videos[i], seconds)
            with lock:
                results.append(r)

        ts = [threading.Thread(target=run_one, args=(i,)) for i in range(n)]
        for t in ts:
            t.start()
        while any(t.is_alive() for t in ts):
            if psutil:
                cpu_samples.append(psutil.cpu_percent(0.5))
            else:
                time.sleep(0.5)
        for t in ts:
            t.join()
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")     # Windows 只有 spawn
        q = ctx.Queue()
        ps = [ctx.Process(target=worker,
                          args=(i, cfgs[i], videos[i], seconds, q))
              for i in range(n)]
        for p in ps:
            p.start()
        while any(p.is_alive() for p in ps):
            if psutil:
                cpu_samples.append(psutil.cpu_percent(0.5))
            else:
                time.sleep(0.5)
        results = []
        for _ in range(n):
            try:
                results.append(q.get(timeout=30))
            except Exception:
                results.append({"idx": -1, "error": "worker 沒有回報結果",
                                "frames": 0, "fps": 0.0, "seconds": 0.0,
                                "video": "?"})
        for p in ps:
            p.join(timeout=10)
    wall = time.monotonic() - t0
    cpu = round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else None
    return results, wall, cpu


def _power() -> str | None:
    """讀一次卡的功耗。讀不到就回 None —— 這是輔助資訊，不值得讓量測失敗。"""
    try:
        p = subprocess.run(["hailortcli", "measure-power"],
                           capture_output=True, text=True, timeout=20,
                           encoding="utf-8", errors="replace")
        for line in (p.stdout or "").splitlines():
            if "W" in line and any(c.isdigit() for c in line):
                return line.strip()[:40]
    except Exception:
        pass
    return None


def _fade(rows: list[dict]) -> None:
    """分段模式的衰減判讀。只有同一個路數的多段才有意義。"""
    by_n: dict = {}
    for r in rows:
        if "error" not in r:
            by_n.setdefault(r["workers"], []).append(r)
    for n, segs in by_n.items():
        if len(segs) < 2:
            continue
        first, last = segs[0]["total_fps"], segs[-1]["total_fps"]
        peak = max(s["total_fps"] for s in segs)
        trough = min(s["total_fps"] for s in segs)
        drop = (first - last) / first * 100 if first else 0.0
        secs = len(segs) * segs[0]["wall_s"]
        span = f"{secs / 60.0:.0f} 分鐘" if secs >= 60 else f"{secs:.0f} 秒"
        print(f"\n{n} 路・{len(segs)} 段・約 {span}")
        print(f"  首段 {first:.1f} → 末段 {last:.1f} FPS"
              f"（衰減 {drop:+.1f}%）　峰 {peak:.1f} / 谷 {trough:.1f}")
        # 每路掉破目標才是真正重要的事 —— 合計吞吐撐住但某一路餓死也不行
        bad = [s for s in segs if s["min_fps"] < segs[0].get("_target", 0)]
        # 注意 drop 可以是負的（吞吐上升）。負值不是「沒有衰減」，
        # 是另一件事 —— 不要讓它掉進 else 分支變成自相矛盾的結論。
        if drop > 10:
            print("  ⚠ 衰減超過 10% —— 很可能是熱節流。"
                  "裸卡在 M2_2 曾經到 115°C，散熱不是選配。")
        elif drop > 3:
            print("  衰減 3–10%：與先前純推論 4 小時量到的 4.2% 同量級，合理。")
        elif drop >= -3:
            print("  衰減在 ±3% 以內：這段時間內沒有觀察到節流。")
        else:
            print(f"  吞吐**上升** {-drop:.1f}% —— 不是衰減。"
                  "可能是暖機、或者段數太少／每段太短而雜訊蓋過趨勢。"
                  "\n    長時間判讀至少要 10 段、每段 5 分鐘以上。")
        if bad:
            print(f"  ⚠ 有 {len(bad)} 段的最低路掉破目標幀率。")


def probe(cfgs, videos, backend: str) -> None:
    print("=" * 70)
    print("架構探測 —— 兩路能不能同時跑")
    print("=" * 70)
    print("\n每個模式跑 5 秒。失敗不是壞事，是資訊。\n")
    ok = {}
    for mode in ("thread", "process"):
        print(f"--- {mode} ---", flush=True)
        try:
            res, wall, cpu = run_group(2, mode, cfgs[:2], videos[:2], 5.0)
        except Exception as e:
            print(f"    ✗ 啟動就失敗：{type(e).__name__}: {e}"[:200])
            ok[mode] = False
            continue
        errs = [r for r in res if r.get("error")]
        if errs:
            print(f"    ✗ {len(errs)}/2 條失敗")
            for r in errs[:2]:
                print(f"      {r['error']}")
            ok[mode] = False
        else:
            tot = sum(r["fps"] for r in res)
            print(f"    ✓ 兩路都跑起來　合計 {tot:.1f} FPS"
                  + (f"　CPU {cpu}%" if cpu is not None else ""))
            ok[mode] = True
        print()

    print("=" * 70)
    if ok.get("thread") and ok.get("process"):
        print("兩種都可行 → 兩種都掃一遍，比誰擴展得好。")
    elif ok.get("thread"):
        print("只有 thread 可行 → 多行程共享這張卡不成立（大概是缺\n"
              "VDevice group_id 或 hailort service）。用 --mode thread 掃描。")
    elif ok.get("process"):
        print("只有 process 可行 → 同行程開不了第二個 VDevice。\n"
              "用 --mode process 掃描。")
    else:
        print("兩種都開不起來 → 這張卡目前只支援單一消費者。\n"
              "那本身就是個要寫進簡報的發現：床數上限由此決定，\n"
              "而不是由吞吐決定。把上面的錯誤訊息貼出來再往下談。")
    if backend == "replay":
        print("\n⚠ 這次用的是 replay 後端 —— 只驗了腳本的並行機制，\n"
              "  沒有碰到卡。真正的結論要用 --backend hailo 重跑。")


def main() -> None:
    ap = argparse.ArgumentParser(description="多路串流吞吐量測")
    ap.add_argument("--probe", action="store_true",
                    help="只探測 2 路能否同時跑，約 10 秒")
    ap.add_argument("--sweep", default="1,2,3,4,6,8",
                    help="要測的路數，逗號分隔")
    ap.add_argument("--mode", choices=["thread", "process"], default="thread")
    ap.add_argument("--seconds", type=float, default=60.0,
                    help="每個路數跑幾秒（預設 60）")
    ap.add_argument("--backend", choices=["hailo", "ultralytics", "replay"],
                    default="hailo")
    ap.add_argument("--hef", default=None)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--clips-dir", default="data/clips")
    ap.add_argument("--replay-dumps", default=None,
                    help="--backend replay 時用的 dump，逗號分隔")
    ap.add_argument("--target-fps", type=float, default=TARGET_FPS,
                    help=f"每床需要的幀率（預設 {TARGET_FPS}）")
    ap.add_argument("--repeat", type=int, default=1,
                    help="每個路數重複幾段，每段各自報一個數字。"
                         "長時間持續用這個：--sweep 8 --seconds 300 --repeat 24"
                         "＝8 路跑 2 小時，分 24 段，吞吐衰減就在段與段之間顯現。")
    ap.add_argument("--power", action="store_true",
                    help="每段之間讀一次 hailortcli measure-power")
    ap.add_argument("--no-loop", action="store_true",
                    help="影片放完就讓該路結束（預設是循環播放，"
                         "否則短片會提早離場，量到的不是 N 路恆定負載）")
    ap.add_argument("--out", default="results/streams.json")
    args = ap.parse_args()

    base = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    # 來源：六支不同內容的片，循環分配給各路。
    # ★ 不要用同一支複製 N 份 —— 那會被問「是不是被快取了」，而且
    #   解碼同一支片在作業系統層面真的會共用快取，數字會偏樂觀。
    if args.backend == "replay":
        if not args.replay_dumps:
            raise SystemExit("--backend replay 需要 --replay-dumps")
        sources = [s.strip() for s in args.replay_dumps.split(",") if s.strip()]
        missing = [s for s in sources if not Path(s).is_file()]
        if missing:
            raise SystemExit(f"找不到 dump：{missing}")
    else:
        d = Path(args.clips_dir)
        sources = sorted(str(p) for p in d.glob("*.mp4"))
        if not sources:
            raise SystemExit(f"{d} 裡沒有 .mp4")
    print(f"來源 {len(sources)} 支：" + "、".join(Path(s).name for s in sources))

    levels = sorted({int(x) for x in args.sweep.split(",") if x.strip()})
    maxn = max(levels) if not args.probe else 2

    def pick(i):
        return sources[i % len(sources)]

    cfgs = [make_cfg(base, args.backend, args.hef,
                     pick(i) if args.backend == "replay" else None,
                     loop=not args.no_loop)
            for i in range(maxn)]
    videos = [pick(i) for i in range(maxn)]

    if args.probe:
        probe(cfgs, videos, args.backend)
        return

    print("=" * 78)
    print(f"吞吐掃描　mode={args.mode}　backend={args.backend}"
          f"　每級 {args.seconds:g} 秒　目標 {args.target_fps:g} FPS/床")
    print("=" * 78)
    print(f"{'路數':>4}{'合計FPS':>10}{'每路FPS':>10}{'最低路':>9}"
          f"{'CPU%':>7}{'床數':>7}   判讀")
    print("-" * 78)

    rows = []
    best_ok = 0
    stop = False
    for n in levels:
        if stop:
            break
        for seg in range(args.repeat):
            res, wall, cpu = run_group(n, args.mode, cfgs[:n], videos[:n],
                                       args.seconds)
            errs = [r for r in res if r.get("error")]
            if errs:
                print(f"{n:>4}　{len(errs)}/{n} 條失敗："
                      f"{errs[0]['error'][:60]}")
                rows.append({"workers": n, "segment": seg,
                             "error": errs[0]["error"]})
                stop = True
                break
            fps = [r["fps"] for r in res]
            tot, per, lo = sum(fps), sum(fps) / n, min(fps)
            beds = tot / args.target_fps
            if lo >= args.target_fps:
                best_ok = max(best_ok, n)
                note = "每路仍達標"
            else:
                note = f"★ 每路已低於 {args.target_fps:g} FPS —— 這一級不算數"
            if args.repeat > 1:
                # 分段模式：印累計分鐘數，衰減看得出來在第幾分鐘開始
                mins = (seg + 1) * args.seconds / 60.0
                note = f"第 {seg + 1}/{args.repeat} 段・累計 {mins:.0f} 分"
                pw = _power() if args.power else None
                if pw:
                    note += f"・{pw}"
            label = f"{n}" if args.repeat == 1 else f"{n}#{seg + 1}"
            print(f"{label:>4}{tot:>10.1f}{per:>10.1f}{lo:>9.1f}"
                  + (f"{cpu:>7.0f}" if cpu is not None else f"{'—':>7}")
                  + f"{beds:>7.1f}   {note}", flush=True)
            rows.append({"workers": n, "segment": seg,
                         "total_fps": round(tot, 2),
                         "per_stream_fps": round(per, 2),
                         "min_fps": round(lo, 2),
                         "cpu_pct": cpu, "beds_equiv": round(beds, 2),
                         "wall_s": round(wall, 1),
                         "streams": [{"video": r["video"], "fps": r["fps"],
                                      "frames": r["frames"]} for r in res]})

    good = [r for r in rows if "error" not in r]
    print("\n" + "=" * 78)
    if args.repeat > 1:
        for r in rows:
            r["_target"] = args.target_fps
        _fade(rows)
        for r in rows:
            r.pop("_target", None)
    if good:
        peak = max(good, key=lambda r: r["total_fps"])
        print(f"峰值合計吞吐　{peak['total_fps']:.1f} FPS"
              f"（{peak['workers']} 路）")
        print(f"★ 每路仍 ≥ {args.target_fps:g} FPS 的最大路數：**{best_ok}**"
              "　← 這才是能聲稱的床數")
        # 只有「吞吐還在漲、但每路已經掉破目標」時這段才成立。
        # 峰值落在比 best_ok 更少的路數時是另一回事（見下方的負收益）。
        if best_ok and peak["workers"] > best_ok:
            print(f"   （{peak['workers']} 路的合計吞吐更高，但每路掉到"
                  f" {peak['min_fps']:.1f} FPS —— 那是每床都顧不好，不是顧更多床）")

        # 負收益：合計吞吐隨路數下降。這是結論，不是雜訊 ——
        # 表示並行的收益被爭用吃光，該換另一個 mode 或改架構。
        if len(good) >= 2:
            first, last = good[0], good[-1]
            if last["total_fps"] < first["total_fps"] * 0.95:
                print(f"   ⚠ 合計吞吐從 {first['total_fps']:.1f}"
                      f"（{first['workers']} 路）掉到 {last['total_fps']:.1f}"
                      f"（{last['workers']} 路）—— **並行是負收益**。")
                print(f"      {args.mode} 模式下爭用吃掉了全部好處。"
                      + ("換 --mode process 再量一次。"
                         if args.mode == "thread"
                         else "多行程也沒用的話，瓶頸在卡或在共享資源上。"))
        cpus = [r["cpu_pct"] for r in good if r.get("cpu_pct") is not None]
        if cpus:
            # 用印出來的那個數字做判斷，不要用原值 ——
            # 否則 84.6 會顯示成 85% 卻走到「還有餘裕」那一支，
            # 訊息跟它自己印的數字互相矛盾。
            hi = round(max(cpus))
            if hi >= 85:
                print(f"   CPU 最高 {hi}% → 瓶頸在**主機**。"
                      "卡還有餘裕，換更強的主機或再並行化可以往上推。")
            else:
                print(f"   CPU 最高 {hi}% → 主機還有餘裕，"
                      "瓶頸可能在**卡**或在單條管線的序列化部分。")
    else:
        print("沒有一級成功 —— 先看上面的錯誤，不要調參數硬試。")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"mode": args.mode, "backend": args.backend,
         "seconds_per_level": args.seconds, "target_fps": args.target_fps,
         "sources": [Path(s).name for s in sources],
         "max_streams_at_target": best_ok, "rows": rows},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✓ {out}")
    if args.backend == "replay":
        print("\n⚠ replay 後端：只驗了腳本，沒有碰卡。結論要用 "
              "--backend hailo 重跑。")


if __name__ == "__main__":
    main()
