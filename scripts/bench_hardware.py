"""
硬體量測 —— 補齊 Stage II 沒量到的部分。全部在單一行程裡跑。

用法（在有卡的那台，venv 裡）：

    python scripts/bench_hardware.py probe                       # 先跑，15 秒
    python scripts/bench_hardware.py thermal --minutes 30        # 8 路下的卡溫
    python scripts/bench_hardware.py latency                     # 1 路與 8 路的單格延遲
    python scripts/bench_hardware.py power                       # 搭配插座型電力計
    python scripts/bench_hardware.py fault --kind soft           # 一路崩潰，其他七路呢
    python scripts/bench_hardware.py fault --kind hard           # 一路帶著資源死掉
    python scripts/bench_hardware.py camera --camera 0           # 即時攝影機的主機 CPU
    python scripts/bench_hardware.py switch                      # 卡的分時：姿態 ⇄ LLM（要先開 hailo-ollama）
    python scripts/bench_hardware.py switch --conflict           # 加測兩邊撞在一起時會怎樣（最後跑）

不用卡也能驗腳本本身（溫度、功耗會記成讀不到，這是正確的）：

    python scripts/bench_hardware.py thermal --backend replay --minutes 0.2 \\
        --replay-dumps results/clips/clip1.json,results/clips/clip4.json

結果寫在 results/hardware/。

----------------------------------------------------------------------
為什麼要有這支
----------------------------------------------------------------------
Stage II 的吞吐量測（bench_streams.py）只記了 FPS 與主機 CPU。
以下幾件事從來沒在**我們的管線、8 路負載**下量過：

  · 卡的溫度 —— 85°C 是單路純推論 300 秒（hailortcli run2），
    「8 床沒有熱節流」目前是從吞吐平穩**推**出來的
  · 單格延遲 —— 11/17 的 33.7 ms／卡約 6 ms 是共用模型之前的舊管線
  · 功耗 —— 只有標籤值 8.58 W
  · 一路崩潰時其他路會不會跟著掛 —— 簡報自己說了「一盒掛掉 = 八床」
  · 即時攝影機的主機 CPU —— 11.6–12.0% 是解碼影片檔量的

----------------------------------------------------------------------
為什麼一定要單一行程
----------------------------------------------------------------------
出貨架構是一個行程、八條執行緒、共用一個 VDevice。多行程開卡會拿到
HAILO_OUT_OF_PHYSICAL_DEVICES(74)，所以**不能**另開 hailortcli 一邊讀溫度
一邊跑管線。這支在同一個行程裡開一條取樣執行緒，透過共用的 VDevice
（src.inference.hailo_backend._VD_OBJ）去讀。

HailoRT 各版本、各模組支援的 API 不一樣（M.2 模組常常沒有功耗感測器），
所以每一種讀法都試，記下哪一種成功。**讀不到就記成讀不到**，不讓整輪失敗，
也絕不補一個估計值。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import statistics
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGET_FPS = 10.0
OUT_DIR = ROOT / "results" / "hardware"

# 「帶著資源死掉」的串流把管線物件留在這裡，避免被垃圾回收順手關掉 ——
# 那樣就不是在模擬硬當了。量測結束時才統一關，讓卡乾淨地交還。
_LEAKED: list = []


# ======================================================================
# 小工具
# ======================================================================

def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 2) if xs else None


def stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def save(name: str, data: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ 寫入 {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")
    return p


def need_hailo() -> None:
    try:
        import hailo_platform  # noqa: F401
    except Exception as e:
        print(f"✗ 匯入不了 hailo_platform（{type(e).__name__}）")
        print(f"  目前的 Python：{sys.executable}")
        print("  這個專案已經三次把套件裝在一個環境、從另一個環境執行。"
              "先 activate 裝了 HailoRT wheel 的那個 venv。")
        raise SystemExit(1)


# ======================================================================
# 讀卡的狀態：溫度、節流、功耗
# ======================================================================

def _as_float(v) -> float | None:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _temp_value(r) -> float | None:
    """從各版本的回傳物件裡撈出溫度（°C）。多個感測器取最高。"""
    f = _as_float(r)
    if f is not None:
        return f
    vals = []
    for name in dir(r):
        if name.startswith("_"):
            continue
        if "temp" in name.lower() or name.lower() in ("ts0", "ts1"):
            v = _as_float(getattr(r, name, None))
            if v is not None and -40.0 < v < 200.0:
                vals.append(v)
    return max(vals) if vals else None


class DeviceReader:
    """把各種讀法收在一起。bind() 之後，每個量只用第一個成功的讀法。"""

    TEMP = ("get_chip_temperature",)
    THROTTLE = ("get_throttling_state",)
    POWER = ("power_measurement", "get_power_measurement", "measure_power")

    def __init__(self) -> None:
        self.temp_fn = self.throttle_fn = self.power_fn = None
        self.how: dict[str, str | None] = {"temperature": None,
                                           "throttling": None, "power": None}
        self.tried: list[str] = []
        self.note: str | None = None
        self.attrs: dict[str, list[str]] = {}
        # ★ get_physical_devices() 回來的 Device 物件要有人拿著。12/18 實機：只留 .control 的話，
        #   bind() 一結束 Device 就被回收並釋放，之後每一次讀溫度都是
        #   「The device in use has been released」→ 整輪 thermal 的溫度欄都是空的。
        self._devs: list = []

    def bind(self) -> "DeviceReader":
        try:
            from src.inference import hailo_backend as hb
        except Exception as e:
            self.note = f"匯入不了 hailo_backend：{type(e).__name__}"
            return self
        vd = getattr(hb, "_VD_OBJ", None)
        if vd is None:
            self.note = ("沒有共用的 VDevice —— 不是 hailo 後端，"
                         "或 inference.share_device 關閉")
            return self

        devs = []
        fn = getattr(vd, "get_physical_devices", None)
        if callable(fn):
            try:
                devs = list(fn() or [])
                self._devs = devs
            except Exception as e:
                self.tried.append(f"vdevice.get_physical_devices: "
                                  f"{type(e).__name__}: {e}"[:160])

        targets = []
        for i, d in enumerate(devs):
            ctl = getattr(d, "control", None)
            if ctl is not None:
                targets.append((f"physical[{i}].control", ctl))
            targets.append((f"physical[{i}]", d))
        targets.append(("vdevice", vd))

        # 留一份「這個物件上有什麼方法」，讀不到時貼回來就知道該試哪個
        for label, obj in targets:
            self.attrs[label] = sorted(
                a for a in dir(obj)
                if not a.startswith("_") and any(
                    k in a.lower() for k in ("temp", "power", "throttl",
                                             "health", "sensor", "monitor")))

        for label, obj in targets:
            for meth in self.TEMP:
                if self.temp_fn is not None:
                    break
                self._try(obj, label, meth, "temperature", _temp_value)
            for meth in self.THROTTLE:
                if self.throttle_fn is not None:
                    break
                self._try(obj, label, meth, "throttling", lambda r: str(r))
            for meth in self.POWER:
                if self.power_fn is not None:
                    break
                self._try(obj, label, meth, "power", _as_float)
        return self

    def _try(self, obj, label, meth, kind, parse) -> None:
        f = getattr(obj, meth, None)
        if not callable(f):
            return
        try:
            v = parse(f())
        except Exception as e:
            self.tried.append(f"{label}.{meth}(): {type(e).__name__}: {e}"[:160])
            return
        if v is None:
            self.tried.append(f"{label}.{meth}(): 有回傳但解析不出數值")
            return

        def call(f=f, parse=parse):
            try:
                return parse(f())
            except Exception:
                return None

        setattr(self, {"temperature": "temp_fn", "throttling": "throttle_fn",
                       "power": "power_fn"}[kind], call)
        self.how[kind] = f"{label}.{meth}()"

    def temperature(self):
        return self.temp_fn() if self.temp_fn else None

    def throttling(self):
        return self.throttle_fn() if self.throttle_fn else None

    def power(self):
        return self.power_fn() if self.power_fn else None

    def describe(self) -> dict:
        return {"how": self.how, "note": self.note,
                "tried_and_failed": self.tried, "related_attributes": self.attrs}


class LogWatch:
    """HailoRT 會把節流狀態寫進 hailort.log（預設在工作目錄）。

    11/17 就是靠這行抓到降頻的：
      [HailoRT] [warning] Device ... throttling state is now: THROTTLING_LIGHT
    開始時記下每個候選檔的長度，結束時只讀新增的部分。
    """

    def __init__(self) -> None:
        cands = [Path.cwd() / "hailort.log", ROOT / "hailort.log"]
        env = os.environ.get("HAILORT_LOGGER_PATH")
        if env:
            cands.append(Path(env) / "hailort.log")
        self.files = list(dict.fromkeys(p.resolve() for p in cands))
        self.offsets: dict[Path, int] = {}

    def start(self) -> None:
        self.offsets = {p: (p.stat().st_size if p.is_file() else 0)
                        for p in self.files}

    def collect(self) -> dict:
        lines = []
        for p in self.files:
            if not p.is_file():
                continue
            with open(p, "rb") as fh:
                fh.seek(self.offsets.get(p, 0))
                lines += fh.read().decode("utf-8", "replace").splitlines()
        thr = [ln.strip()[:200] for ln in lines if "throttl" in ln.lower()]
        warn = sum(1 for ln in lines if "[warning]" in ln.lower())
        err = sum(1 for ln in lines if "[error]" in ln.lower())
        return {"log_files": [str(p) for p in self.files if p.is_file()],
                "new_lines": len(lines), "warnings": warn, "errors": err,
                "throttling_lines": thr[:50],
                "throttling_count": len(thr)}


# ======================================================================
# 一條串流
# ======================================================================

class Stream(threading.Thread):
    """一床：一條完整管線（推論 + 時序層），跟出貨時一模一樣。

    ★ 跑完整管線，不是只跑推論 —— 時序層是每床成本的一部分。
    """

    def __init__(self, idx: int, cfg: dict, source, stop: threading.Event,
                 fail: threading.Event | None = None, fail_kind: str = "soft"):
        super().__init__(daemon=True, name=f"bed{idx}")
        self.idx, self.cfg, self.source = idx, cfg, source
        self.stop, self.fail, self.fail_kind = stop, fail, fail_kind
        self.frames = 0
        self.infer_ms: list[float] = []
        self.state = "starting"
        self.error: str | None = None
        self.close_error: str | None = None
        self.t_start = time.monotonic()
        self.t_first: float | None = None

    def run(self) -> None:
        from src.pipeline import Pipeline
        pipe, leak = None, False
        try:
            pipe = Pipeline(self.cfg, enable_sink=False, fps_hint=30.0)
            self.state = "running"
            ended = True
            for r in pipe.run(self.source):
                if self.t_first is None:
                    self.t_first = time.monotonic()
                self.frames += 1
                meta = getattr(getattr(r, "obs", None), "meta", None) or {}
                ms = meta.get("infer_ms")
                if ms is not None:
                    self.infer_ms.append(float(ms))
                if self.fail is not None and self.fail.is_set():
                    if self.fail_kind == "hard":
                        # 不關、不釋放、不讓 GC 碰它 —— 模擬執行緒帶著
                        # VDevice 與模型的引用直接死掉
                        leak = True
                        _LEAKED.append(pipe)
                        self.state = "died_holding_resources"
                        return
                    raise RuntimeError("注入的故障：模擬這一床的串流崩潰")
                if self.stop.is_set():
                    ended = False
                    break
            self.state = "source_ended" if ended else "stopped"
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"[:300]
            self.state = "crashed"
        finally:
            if pipe is not None and not leak:
                try:
                    pipe.close()
                except Exception as e:
                    self.close_error = f"{type(e).__name__}: {e}"[:300]


def sample(get_streams, reader: DeviceReader, seconds: float, interval: float,
           label: str = "", hook=None, quiet: bool = False) -> list[dict]:
    """每 interval 秒取一次樣：每路 FPS、溫度、節流、功耗、主機 CPU。"""
    try:
        import psutil
        psutil.cpu_percent(None)
    except Exception:
        psutil = None

    rows: list[dict] = []
    t0 = last_t = time.monotonic()
    last = {id(s): s.frames for s in get_streams()}
    nxt = t0 + interval
    while True:
        now = time.monotonic()
        if now - t0 >= seconds:
            break
        streams = get_streams()
        if streams and not any(s.is_alive() for s in streams):
            break
        if now < nxt:
            time.sleep(min(0.25, nxt - now))
            continue
        nxt += interval
        dt = now - last_t
        per = {}
        for s in streams:
            prev = last.get(id(s), 0)
            per[s.idx] = round((s.frames - prev) / dt, 2) if dt > 0 else 0.0
            last[id(s)] = s.frames
        last_t = now
        alive = [s for s in streams if s.is_alive()]
        alive_fps = [per.get(s.idx, 0.0) for s in alive]
        row = {
            "t": round(now - t0, 1),
            "temp_c": reader.temperature(),
            "throttling": reader.throttling(),
            "power_w": reader.power(),
            "cpu_pct": psutil.cpu_percent(None) if psutil else None,
            "alive": len(alive),
            "total_fps": round(sum(alive_fps), 2),
            "min_fps": round(min(alive_fps), 2) if alive_fps else None,
            "per_stream_fps": per,
        }
        rows.append(row)
        if not quiet:
            tc = f"{row['temp_c']:.1f}°C" if row["temp_c"] is not None else "溫度 —"
            print(f"  {label}{row['t']:>7.0f}s  {tc:>9}  合計 {row['total_fps']:>6.1f}"
                  f"  最低路 {row['min_fps'] if row['min_fps'] is not None else '—':>6}"
                  f"  CPU {row['cpu_pct'] if row['cpu_pct'] is not None else '—':>5}%"
                  f"  存活 {row['alive']}")
        if hook:
            hook(now - t0)
    return rows


# ======================================================================
# 設定與來源
# ======================================================================

def load_cfg(args) -> dict:
    return yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))


def stream_cfg(base: dict, args, replay_dump: str | None) -> dict:
    c = copy.deepcopy(base)
    if args.backend == "replay":
        c["inference"] = {"backend": "replay", "keypoints_json": replay_dump,
                          "target_fps": base.get("inference", {}).get("target_fps")}
    else:
        c["inference"]["backend"] = args.backend
        if args.hef:
            c["inference"]["hef"] = args.hef
        # 循環播放：語意是「N 路跑 T 秒」，片子放完就離場量到的就不是 N 路
        c["inference"]["loop_source"] = True
    return c


def sources(args) -> list[str]:
    if args.backend == "replay":
        if not args.replay_dumps:
            raise SystemExit("--backend replay 需要 --replay-dumps")
        s = [x.strip() for x in args.replay_dumps.split(",") if x.strip()]
    else:
        s = sorted(str(p) for p in Path(args.clips_dir).glob("*.mp4"))
    if not s:
        raise SystemExit(f"沒有來源：{args.clips_dir} 裡沒有 .mp4")
    return s


def make_streams(n: int, base: dict, args, stop, fail_for: dict | None = None,
                 fail_kind: str = "soft") -> list[Stream]:
    src = sources(args)
    out = []
    for i in range(n):
        s = src[i % len(src)]
        cfg = stream_cfg(base, args, s if args.backend == "replay" else None)
        feed = None if args.backend == "replay" else s
        out.append(Stream(i, cfg, feed, stop,
                          (fail_for or {}).get(i), fail_kind))
    return out


def start_all(streams: list[Stream], stagger: float = 0.3) -> None:
    # 錯開一點啟動：八條同時 configure 會把開卡那一刻的錯誤混在一起
    for s in streams:
        s.start()
        time.sleep(stagger)


def stop_all(streams: list[Stream], stop: threading.Event, timeout=30.0) -> None:
    stop.set()
    for s in streams:
        s.join(timeout=timeout)


def release_leaked() -> list[str]:
    errs = []
    while _LEAKED:
        p = _LEAKED.pop()
        try:
            p.close()
        except Exception as e:
            errs.append(f"{type(e).__name__}: {e}"[:200])
    return errs


def stream_summary(s: Stream) -> dict:
    src = ("replay" if s.source is None else
           f"camera {s.source}" if isinstance(s.source, int) else Path(s.source).name)
    return {"idx": s.idx, "video": src,
            "frames": s.frames, "state": s.state, "error": s.error,
            "close_error": s.close_error,
            "infer_ms_p50": pct(s.infer_ms, 50), "infer_ms_p95": pct(s.infer_ms, 95)}


def make_reader(args) -> "DeviceReader":
    """--no-device-read 時不碰卡的控制介面，溫度與功耗都記成讀不到。

    保險：如果讀溫度的呼叫在 8 路推論中途造成不穩（只有實機上測得出來），
    關掉它照樣拿得到吞吐、延遲與 hailort.log 的節流紀錄。
    """
    r = DeviceReader()
    if getattr(args, "no_device_read", False):
        r.note = "使用者以 --no-device-read 關閉"
        return r
    return r.bind()


def header(args, cmd: str) -> dict:
    import platform
    h = {"command": cmd, "started": stamp(), "backend": args.backend,
         "host": platform.node(), "python": sys.version.split()[0],
         "target_fps": TARGET_FPS}
    try:
        import hailo_platform
        h["hailort"] = getattr(hailo_platform, "__version__", None)
    except Exception:
        h["hailort"] = None
    return h


def warm_window(rows: list[dict], warmup: float) -> list[dict]:
    w = [r for r in rows if r["t"] >= warmup]
    return w or rows


# ======================================================================
# 子命令
# ======================================================================

def cmd_probe(args) -> None:
    """開一路、等基準線前幾秒，把每一種讀法試一遍。"""
    if args.backend == "hailo":
        need_hailo()
    base = load_cfg(args)
    stop = threading.Event()
    streams = make_streams(1, base, args, stop)
    start_all(streams)
    t0 = time.monotonic()
    while streams[0].frames < 5 and time.monotonic() - t0 < 60 and streams[0].is_alive():
        time.sleep(0.2)
    reader = make_reader(args)
    vals = {"temperature_c": reader.temperature(),
            "throttling": reader.throttling(),
            "power_w": reader.power()}
    stop_all(streams, stop)
    d = reader.describe()

    print("=" * 70)
    print("探測：這張卡在這版 HailoRT 上讀得到什麼")
    print("=" * 70)
    if streams[0].error:
        print(f"✗ 管線起不來：{streams[0].error}")
    for k, label in (("temperature", "溫度"), ("throttling", "節流狀態"),
                     ("power", "功耗")):
        how = d["how"][k]
        v = vals[{"temperature": "temperature_c", "throttling": "throttling",
                  "power": "power_w"}[k]]
        print(f"  {label:<8} {'✓ ' + str(v) + '　← ' + how if how else '✗ 讀不到'}")
    if d["note"]:
        print(f"  註：{d['note']}")
    if d["tried_and_failed"]:
        print("\n  試過但失敗的：")
        for t in d["tried_and_failed"]:
            print(f"    · {t}")
    if any(d["related_attributes"].values()):
        print("\n  物件上相關的方法（讀不到時把這段貼回來）：")
        for label, attrs in d["related_attributes"].items():
            if attrs:
                print(f"    {label}: {', '.join(attrs)}")
    print("\n判讀：")
    print("  溫度讀不到 → thermal 仍會跑，改用 hailort.log 的節流警告作佐證")
    print("  功耗讀不到 → 正常（M.2 模組多半沒有感測器），用 power 子命令搭電力計")
    save("probe", {**header(args, "probe"), "reader": d, "values": vals,
                   "stream": stream_summary(streams[0])}, args.out)


def cmd_thermal(args) -> None:
    """N 路跑 T 分鐘，每 interval 秒記一次溫度、節流、FPS、CPU。"""
    if args.backend == "hailo":
        need_hailo()
    base = load_cfg(args)
    stop = threading.Event()
    streams = make_streams(args.streams, base, args, stop)
    log = LogWatch()
    log.start()
    print(f"熱量測：{args.streams} 路 × {args.minutes:g} 分鐘，"
          f"每 {args.interval:g} 秒取樣（開頭 {args.warmup:g} 秒視為暖機）")
    start_all(streams)
    # 等到真的有格數再綁 —— 那時共用的 VDevice 一定已經建好了
    t0 = time.monotonic()
    while not any(s.frames for s in streams) and time.monotonic() - t0 < 60:
        time.sleep(0.5)
    reader = make_reader(args)
    print(f"  溫度讀法：{reader.how['temperature'] or '讀不到（改看 hailort.log）'}")

    rows = sample(lambda: streams, reader, args.minutes * 60, args.interval)
    stop_all(streams, stop)
    lg = log.collect()

    w = warm_window(rows, args.warmup)
    temps = [r["temp_c"] for r in w if r["temp_c"] is not None]
    tot = [r["total_fps"] for r in w]
    mins = [r["min_fps"] for r in w if r["min_fps"] is not None]
    half = len(w) // 2
    fh, sh = mean([r["total_fps"] for r in w[:half]]), mean([r["total_fps"] for r in w[half:]])
    all_ms = [m for s in streams for m in s.infer_ms]
    tail = max(1, int(300 / args.interval))         # 最後 5 分鐘
    summary = {
        "streams": args.streams, "minutes": args.minutes, "warmup_s": args.warmup,
        "temp_c": {"min": min(temps) if temps else None,
                   "mean": mean(temps), "max": max(temps) if temps else None,
                   "first_5min_mean": mean([r["temp_c"] for r in w[:tail]]),
                   "last_5min_mean": mean([r["temp_c"] for r in w[-tail:]]),
                   "how": reader.how["temperature"]},
        "throttling_states_seen": sorted({str(r["throttling"]) for r in w
                                          if r["throttling"] is not None}),
        "hailort_log": lg,
        "total_fps": {"mean": mean(tot), "min": min(tot) if tot else None,
                      "max": max(tot) if tot else None,
                      "first_half_mean": fh, "second_half_mean": sh,
                      "change_pct": round((sh - fh) / fh * 100, 2) if fh and sh else None},
        "worst_stream_fps": min(mins) if mins else None,
        "headroom_pct_vs_10fps": (round((min(mins) / TARGET_FPS - 1) * 100, 1)
                                  if mins else None),
        "cpu_pct": {"mean": mean([r["cpu_pct"] for r in w]),
                    "max": max((r["cpu_pct"] for r in w if r["cpu_pct"] is not None),
                               default=None)},
        "infer_ms": {"p50": pct(all_ms, 50), "p95": pct(all_ms, 95),
                     "p99": pct(all_ms, 99), "n": len(all_ms)},
        "failed_streams": [stream_summary(s) for s in streams
                           if s.error or s.state == "crashed"],
    }
    print("\n" + "=" * 70)
    t = summary["temp_c"]
    print(f"卡溫  {t['min']} ~ {t['max']} °C（平均 {t['mean']}；"
          f"前 5 分鐘 {t['first_5min_mean']} → 最後 5 分鐘 {t['last_5min_mean']}）"
          if temps else "卡溫  讀不到 —— 見下方 hailort.log 的節流紀錄")
    print(f"節流  log 裡 {lg['throttling_count']} 行"
          + (f"；API 回報 {summary['throttling_states_seen']}"
             if summary["throttling_states_seen"] else ""))
    f = summary["total_fps"]
    print(f"吞吐  平均 {f['mean']}（{f['min']} ~ {f['max']}）"
          f"　前半 → 後半 {f['change_pct']}%")
    print(f"最差單路 {summary['worst_stream_fps']} FPS"
          f"（對 10 FPS 餘裕 {summary['headroom_pct_vs_10fps']}%）")
    i = summary["infer_ms"]
    print(f"單格延遲 p50 {i['p50']} / p95 {i['p95']} / p99 {i['p99']} ms（{i['n']} 格）")
    if summary["failed_streams"]:
        print(f"⚠ {len(summary['failed_streams'])} 路失敗："
              f"{summary['failed_streams'][0]['error']}")
    save(f"thermal_{args.streams}x", {**header(args, "thermal"), "summary": summary,
                                      "reader": reader.describe(),
                                      "streams": [stream_summary(s) for s in streams],
                                      "samples": rows}, args.out)


def _run_level(n: int, base, args, seconds: float, label: str) -> dict:
    stop = threading.Event()
    streams = make_streams(n, base, args, stop)
    start_all(streams)
    reader = make_reader(args)
    rows = sample(lambda: streams, reader, seconds, args.interval, label=label)
    stop_all(streams, stop)
    w = warm_window(rows, min(args.warmup, seconds / 3))
    ms = [m for s in streams for m in s.infer_ms]
    mins = [r["min_fps"] for r in w if r["min_fps"] is not None]
    return {"streams": n, "seconds": seconds,
            "infer_ms": {"p50": pct(ms, 50), "p95": pct(ms, 95),
                         "p99": pct(ms, 99), "max": pct(ms, 100), "n": len(ms)},
            "total_fps_mean": mean([r["total_fps"] for r in w]),
            "worst_stream_fps": min(mins) if mins else None,
            "cpu_pct_mean": mean([r["cpu_pct"] for r in w]),
            "errors": [s.error for s in streams if s.error]}


def _hailortcli_latency(hef: str | None) -> dict:
    """卡本身的延遲（合成輸入，不經過我們的程式）。必須在開卡之前跑。"""
    import subprocess
    if not hef or not Path(hef).is_file():
        return {"skipped": f"找不到 HEF：{hef}"}
    try:
        p = subprocess.run(["hailortcli", "run", str(hef), "--measure-latency"],
                           capture_output=True, text=True, timeout=300,
                           encoding="utf-8", errors="replace")
        lines = [ln.strip() for ln in (p.stdout + p.stderr).splitlines()
                 if any(k in ln.lower() for k in ("latency", "fps"))]
        return {"returncode": p.returncode, "lines": lines[:20]}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def cmd_latency(args) -> None:
    """1 路與 N 路的單格推論延遲（letterbox + 卡 + 解碼，含排隊）。"""
    if args.backend == "hailo":
        need_hailo()
    base = load_cfg(args)
    hef = args.hef or base.get("inference", {}).get("hef")
    card = _hailortcli_latency(hef) if args.backend == "hailo" else {"skipped": "非 hailo"}
    if card.get("lines"):
        print("卡本身（hailortcli，合成輸入）：")
        for ln in card["lines"]:
            print(f"  {ln}")
    levels = []
    for n in (1, args.streams):
        print(f"\n{n} 路 × {args.seconds:g} 秒")
        levels.append(_run_level(n, base, args, args.seconds, f"{n}路 "))
        time.sleep(5)
    print("\n" + "=" * 70)
    print(f"{'路數':>4}{'p50':>9}{'p95':>9}{'p99':>9}   ms　　最差單路 FPS")
    def f(v):
        return "—" if v is None else str(v)
    for lv in levels:
        i = lv["infer_ms"]
        print(f"{lv['streams']:>4}{f(i['p50']):>9}{f(i['p95']):>9}{f(i['p99']):>9}"
              f"　　　{f(lv['worst_stream_fps'])}")
    print("\n註：延遲含 letterbox、卡上推論與解碼；多路時也含排隊等共用裝置的時間。")
    save("latency", {**header(args, "latency"), "hailortcli": card,
                     "levels": levels}, args.out)


def _ask_watts(prompt: str) -> float | None:
    try:
        s = input(prompt).strip()
    except EOFError:
        return None
    try:
        return float(s) if s else None
    except ValueError:
        print("  （不是數字，記成空白）")
        return None


def cmd_power(args) -> None:
    """搭配插座型電力計：沒跑 → 1 路 → N 路 → 再沒跑，每段由你輸入讀數。

    這量的是**整機**的功耗增量，不是卡本身。簡報要寫成 system power。
    """
    if args.backend == "hailo":
        need_hailo()
    base = load_cfg(args)
    print("=" * 70)
    print("功耗量測：把電腦的電源插在電力計上。每一段會等讀數穩定再問你。")
    print("讀數請看「W」，看不到或不確定就直接按 Enter（記成空白，不估）。")
    print("=" * 70)
    stages = []

    def idle(name):
        print(f"\n[{name}] 推論程式沒有在跑。等 {args.settle:g} 秒讓讀數穩定…")
        time.sleep(args.settle)
        w = _ask_watts(f"  [{name}] 電力計讀數（W）：")
        stages.append({"stage": name, "streams": 0, "watts": w, "at": stamp()})

    def load(name, n):
        stop = threading.Event()
        streams = make_streams(n, base, args, stop)
        start_all(streams)
        reader = make_reader(args)
        print(f"\n[{name}] {n} 路推論中。等 {args.settle:g} 秒讓讀數穩定…")
        rows = sample(lambda: streams, reader, args.settle, args.interval,
                      label=f"{name} ", quiet=False)
        # 問的時候負載**還在跑** —— 讀數要在負載下讀
        w = _ask_watts(f"  [{name}] 電力計讀數（W），負載仍在跑：")
        card_w = reader.power()
        stop_all(streams, stop)
        stages.append({"stage": name, "streams": n, "watts": w, "at": stamp(),
                       "total_fps_mean": mean([r["total_fps"] for r in rows]),
                       "card_power_api_w": card_w,
                       "errors": [s.error for s in streams if s.error]})
        time.sleep(10)

    idle("A 沒跑")
    load("B 1路", 1)
    load(f"C {args.streams}路", args.streams)
    idle("D 沒跑（回到原點，檢查漂移）")

    a = [s["watts"] for s in stages if s["streams"] == 0 and s["watts"] is not None]
    w0 = mean(a)
    b = next((s["watts"] for s in stages if s["streams"] == 1), None)
    c = next((s["watts"] for s in stages if s["streams"] == args.streams), None)
    summary = {
        "idle_w": w0,
        "idle_drift_w": round(a[-1] - a[0], 2) if len(a) == 2 else None,
        "one_stream_delta_w": round(b - w0, 2) if b is not None and w0 is not None else None,
        "n_stream_delta_w": round(c - w0, 2) if c is not None and w0 is not None else None,
        "watts_per_bed_at_n": (round((c - w0) / args.streams, 2)
                               if c is not None and w0 is not None else None),
        "marginal_w_per_added_bed": (round((c - b) / (args.streams - 1), 2)
                                     if b is not None and c is not None else None),
        "what_this_is": "整機插座功耗（電力計），不是卡本身",
    }
    print("\n" + "=" * 70)
    for k, v in summary.items():
        print(f"  {k:<26} {v}")
    save("power", {**header(args, "power"), "stages": stages,
                   "summary": summary}, args.out)


def cmd_fault(args) -> None:
    """N 路跑起來，讓第 0 路故障，看其他路會不會跟著掛、故障那床能不能回來。

    soft —— 第 0 路拋例外，照正常流程 close()（像攝影機斷線、解碼出錯）
    hard —— 第 0 路帶著 VDevice 與模型的引用直接死掉，不 close()
            （像執行緒被硬殺）。這比較接近最壞情況。
    """
    if args.backend == "hailo":
        need_hailo()
    base = load_cfg(args)
    stop = threading.Event()
    fail0 = threading.Event()
    streams = make_streams(args.streams, base, args, stop, {0: fail0}, args.kind)
    log = LogWatch()
    log.start()
    phases = {"warmup": args.warmup, "after_fail": args.observe,
              "after_restart": args.after}
    print(f"故障隔離：{args.streams} 路，第 0 路在 {args.warmup:g} 秒時故障"
          f"（{args.kind}），觀察 {args.observe:g} 秒，"
          f"{'再重啟第 0 路觀察 ' + str(args.after) + ' 秒' if args.restart else '不重啟'}")
    start_all(streams)
    reader = make_reader(args)
    live = list(streams)

    before = sample(lambda: live, reader, args.warmup, args.interval, label="故障前 ")
    print(f"\n  >>> 第 0 路注入故障（{args.kind}）")
    fail0.set()
    t_fail = stamp()
    after = sample(lambda: live, reader, args.observe, args.interval, label="故障後 ")
    s0 = streams[0]
    s0.join(timeout=15)

    restarted = None
    after_r: list[dict] = []
    if args.restart:
        print("\n  >>> 重新啟動第 0 路")
        src = sources(args)[0]
        cfg = stream_cfg(base, args, src if args.backend == "replay" else None)
        restarted = Stream(0, cfg, None if args.backend == "replay" else src, stop)
        restarted.start()
        live = [s for s in streams[1:]] + [restarted]
        after_r = sample(lambda: live, reader, args.after, args.interval,
                         label="重啟後 ")

    stop_all(streams[1:] + ([restarted] if restarted else []), stop)
    leaked_close = release_leaked()
    lg = log.collect()

    def others_fps(rows):
        v = []
        for r in rows:
            for k, f in r["per_stream_fps"].items():
                if k != 0 and k != "0":
                    v.append(f)
        return mean(v)

    tail_before = before[-max(1, int(30 / args.interval)):]
    others = streams[1:]
    o_bad = [stream_summary(s) for s in others if s.error or s.state == "crashed"]
    fb, fa = others_fps(tail_before), others_fps(after)
    summary = {
        "kind": args.kind, "streams": args.streams, "failed_at": t_fail,
        "failed_stream_state": s0.state, "failed_stream_error": s0.error,
        "failed_stream_close_error": s0.close_error,
        "others_survived": not o_bad,
        "others_failed": o_bad,
        "others_fps_before": fb, "others_fps_after": fa,
        "others_fps_change_pct": round((fa - fb) / fb * 100, 1) if fb and fa else None,
        "restart": (None if restarted is None else {
            "frames": restarted.frames, "state": restarted.state,
            "error": restarted.error,
            "fps": mean([r["per_stream_fps"].get(0) for r in after_r
                         if r["per_stream_fps"].get(0) is not None]),
            "came_back": restarted.frames > 0 and not restarted.error}),
        "leaked_pipeline_close_errors": leaked_close,
        "hailort_log": lg,
    }
    print("\n" + "=" * 70)
    print(f"其餘 {len(others)} 路持續運作：{'是' if summary['others_survived'] else '否'}"
          f"　每路 FPS {fb} → {fa}（{summary['others_fps_change_pct']}%）")
    if o_bad:
        print(f"  ✗ 跟著出事的：{[x['idx'] for x in o_bad]}　{o_bad[0]['error']}")
    if restarted is not None:
        r = summary["restart"]
        print(f"故障床重新上線：{'是' if r['came_back'] else '否'}"
              f"　{r['frames']} 格，{r['fps']} FPS"
              + (f"　錯誤：{r['error']}" if r["error"] else ""))
    if args.kind == "hard":
        print("帶著資源死掉的那條管線，量測結束時才關："
              + ("乾淨" if not leaked_close else f"出錯 {leaked_close[0]}"))
    print(f"hailort.log：{lg['warnings']} 個 warning、{lg['errors']} 個 error")
    save(f"fault_{args.kind}", {**header(args, f"fault --kind {args.kind}"),
                                "phases_s": phases, "summary": summary,
                                "samples": {"before": before, "after_fail": after,
                                            "after_restart": after_r}}, args.out)


def cmd_camera(args) -> None:
    """一路即時攝影機：主機 CPU、實際幀率、單格延遲。"""
    if args.backend == "hailo":
        need_hailo()
    if args.backend == "replay":
        raise SystemExit("camera 子命令需要真的攝影機，不能用 replay")
    base = load_cfg(args)
    stop = threading.Event()
    cfg = stream_cfg(base, args, None)
    cfg["inference"]["loop_source"] = False
    s = Stream(0, cfg, int(args.camera), stop)
    s.start()
    reader = make_reader(args)
    print(f"即時攝影機 {args.camera} × {args.seconds:g} 秒")
    rows = sample(lambda: [s], reader, args.seconds, args.interval, label="cam ")
    stop_all([s], stop)
    w = warm_window(rows, min(args.warmup, args.seconds / 3))
    summary = {"camera": args.camera, "seconds": args.seconds,
               "fps_mean": mean([r["total_fps"] for r in w]),
               "cpu_pct_mean": mean([r["cpu_pct"] for r in w]),
               "cpu_pct_max": max((r["cpu_pct"] for r in w if r["cpu_pct"] is not None),
                                  default=None),
               "temp_c_max": max((r["temp_c"] for r in w if r["temp_c"] is not None),
                                 default=None),
               "infer_ms": {"p50": pct(s.infer_ms, 50), "p95": pct(s.infer_ms, 95)},
               "stream": stream_summary(s)}
    print("\n" + "=" * 70)
    print(f"實際幀率 {summary['fps_mean']} FPS　主機 CPU 平均 {summary['cpu_pct_mean']}%"
          f"（最高 {summary['cpu_pct_max']}%）　延遲 p50 {summary['infer_ms']['p50']} ms")
    if s.error:
        print(f"✗ {s.error}")
    print("註：這是一路即時攝影機。8 路即時攝影機沒有量過，不要從這個數字乘 8。")
    save("camera", {**header(args, "camera"), "summary": summary,
                    "samples": rows}, args.out)


# ======================================================================

# ======================================================================
# switch：卡的分時（姿態 ⇄ LLM）
# ======================================================================
# 護理站的交班摘要／紀錄草稿可以請 hailo-ollama 改寫，條件是所有床都停止。
# 設計上的假設，**全部要在實機上驗**：
#   1. 床邊關掉之後，卡真的空出來，hailo-ollama 拿得到
#   2. 請求帶 keep_alive=0，回應後 hailo-ollama 真的卸載模型、放掉卡
#   3. 放掉之後，床邊重新開卡成功（不會卡在 HAILO_OUT_OF_PHYSICAL_DEVICES）
#   4. 反覆切換幾輪都一樣
# --conflict 另外看兩種撞車（設計上不該發生，但要知道發生時長什麼樣）：
#   A. 姿態在跑時送 LLM 請求 —— 會被拒絕？排隊？還是拖垮姿態？
#   B. LLM 模型還載著時開床 —— 床邊開得起來嗎？錯誤訊息是什麼？
#      （對應現場：AI 正在改寫時，有人開了新的一床）
# ★ --conflict 可能讓串流卡住或 hailo-ollama 需要重啟，所以放最後、分開跑。

def _llm(url: str, model: str, keep_alive, timeout: float,
         prompt: str = "用一句話說明血液透析是什麼。") -> dict:
    from src.station.records import LLMClient
    c = LLMClient(url, model, timeout=timeout)
    t0 = time.monotonic()
    try:
        out = c.chat("Answer in one short sentence.", prompt, keep_alive=keep_alive)
        return {"ok": True, "ms": round((time.monotonic() - t0) * 1000),
                "chars": len(out), "model": c.model_name, "keep_alive": keep_alive}
    except Exception as e:
        return {"ok": False, "ms": round((time.monotonic() - t0) * 1000),
                "error": f"{type(e).__name__}: {e}"[:300], "keep_alive": keep_alive}


def _vd_released() -> bool | None:
    try:
        from src.inference import hailo_backend as hb
        return hb._VD_OBJ is None
    except Exception:
        return None                       # 沒有 hailo_platform（replay 驗腳本時）


def _pose(base, args, seconds: float, label: str, during=None) -> dict:
    """開 N 路姿態跑 seconds 秒再關。during(elapsed_streams) 會在中途被呼叫一次。"""
    stop = threading.Event()
    streams = make_streams(args.streams, base, args, stop)
    t0 = time.monotonic()
    start_all(streams, stagger=0.1)
    extra = None
    if during is not None:
        time.sleep(min(5.0, seconds / 2))
        f0 = [s.frames for s in streams]
        extra = during()
        extra["frames_during"] = [s.frames - a for s, a in zip(streams, f0)]
    time.sleep(max(0.0, seconds - (time.monotonic() - t0)))
    stop_all(streams, stop)
    elapsed = time.monotonic() - t0
    leak = release_leaked()
    errs = [s.error for s in streams if s.error]
    out = {"label": label, "streams": args.streams, "seconds": round(elapsed, 1),
           "frames": [s.frames for s in streams], "states": [s.state for s in streams],
           "errors": errs, "close_errors": [s.close_error for s in streams if s.close_error],
           "leak_close_errors": leak, "vdevice_released": _vd_released(),
           "ok": not errs and all(s.frames > 0 for s in streams)}
    if extra is not None:
        out["llm_during"] = extra
    return out


def _mark(ok) -> str:
    return "✓" if ok else ("—" if ok is None else "✗")


def cmd_switch(args) -> None:
    from src.station.records import LLMClient
    base = load_cfg(args)
    data = header(args, "switch")
    data.update({"llm_url": args.llm, "llm_model": args.llm_model, "cycles": args.cycles,
                 "pose_seconds": args.pose_seconds, "steps": []})
    steps = data["steps"]

    try:
        models = LLMClient(args.llm, args.llm_model).models()
        data["llm_models"] = models
        print(f"hailo-ollama：{args.llm}，模型 {models}")
    except Exception as e:
        data["llm_unreachable"] = f"{type(e).__name__}: {e}"[:300]
        print(f"✗ 連不上 hailo-ollama（{args.llm}）：{data['llm_unreachable']}")
        print("  先啟動 hailo-ollama 再跑；這一項量不到就記成量不到。")
        save("switch", data, args.out)
        return

    print(f"\n── 反覆切換 {args.cycles} 輪：姿態 {args.pose_seconds:g} 秒 → 關 → LLM（keep_alive=0）")
    for i in range(args.cycles):
        p = _pose(base, args, args.pose_seconds, f"cycle{i + 1}_pose")
        steps.append(p)
        print(f"  {i + 1}. 姿態 {_mark(p['ok'])} 幀數 {p['frames']}"
              f"  卡已釋放 {_mark(p['vdevice_released'])}"
              + (f"  錯誤 {p['errors'][0][:80]}" if p["errors"] else ""))
        q = _llm(args.llm, args.llm_model, 0, args.llm_timeout)
        q["label"] = f"cycle{i + 1}_llm"
        steps.append(q)
        print(f"     LLM  {_mark(q['ok'])} {q['ms']} ms"
              + (f"  {q['error'][:80]}" if not q["ok"] else f"  {q['chars']} 字"))
    p = _pose(base, args, args.pose_seconds, "final_pose")
    steps.append(p)
    print(f"  最後再開一次姿態 {_mark(p['ok'])} 幀數 {p['frames']}"
          + (f"  錯誤 {p['errors'][0][:80]}" if p["errors"] else ""))

    if args.conflict:
        print("\n── 撞車 A：姿態在跑時送 LLM 請求")
        a = _pose(base, args, max(20.0, args.pose_seconds), "conflict_A_pose_running",
                  during=lambda: _llm(args.llm, args.llm_model, 0, min(60.0, args.llm_timeout)))
        steps.append(a)
        d = a["llm_during"]
        print(f"  LLM {_mark(d['ok'])} {d['ms']} ms" + (f"  {d.get('error', '')[:80]}" if not d["ok"] else "")
              + f"；請求期間各路幀數 {d['frames_during']}；姿態 {_mark(a['ok'])}"
              + (f"  錯誤 {a['errors'][0][:80]}" if a["errors"] else ""))

        print("\n── 撞車 B：LLM 模型還載著（keep_alive=5m）時開床")
        q = _llm(args.llm, args.llm_model, "5m", args.llm_timeout)
        q["label"] = "conflict_B_llm_keep_loaded"
        steps.append(q)
        print(f"  LLM（保持載入）{_mark(q['ok'])} {q['ms']} ms")
        b = _pose(base, args, 10.0, "conflict_B_pose_while_llm_loaded")
        steps.append(b)
        print(f"  開床 {_mark(b['ok'])} 幀數 {b['frames']}"
              + (f"  錯誤 {b['errors'][0][:100]}" if b["errors"] else ""))
        q = _llm(args.llm, args.llm_model, 0, args.llm_timeout)
        q["label"] = "conflict_B_llm_unload"
        steps.append(q)
        print(f"  再送一次 keep_alive=0 卸載 {_mark(q['ok'])} {q['ms']} ms")
        r = _pose(base, args, 10.0, "conflict_B_pose_after_unload")
        steps.append(r)
        print(f"  卸載後開床 {_mark(r['ok'])} 幀數 {r['frames']}"
              + (f"  錯誤 {r['errors'][0][:100]}" if r["errors"] else ""))

    poses = [x for x in steps if x["label"].startswith(("cycle", "final")) and "frames" in x]
    llms = [x for x in steps if x["label"].startswith("cycle") and x["label"].endswith("_llm")]
    data["summary"] = {
        "pose_reopen_ok": sum(1 for x in poses if x["ok"]), "pose_runs": len(poses),
        "llm_ok": sum(1 for x in llms if x["ok"]), "llm_runs": len(llms),
        "llm_ms": [x["ms"] for x in llms if x["ok"]],
    }
    path = save("switch", data, args.out)
    S = data["summary"]
    print(f"\n姿態重開成功 {S['pose_reopen_ok']}/{S['pose_runs']}　LLM 成功 {S['llm_ok']}/{S['llm_runs']}"
          f"　LLM 耗時 {S['llm_ms']} ms")
    print(f"→ {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, streams=True):
        p.add_argument("--backend", choices=["hailo", "ultralytics", "replay"],
                       default="hailo")
        p.add_argument("--config", default="config/default.yaml")
        p.add_argument("--hef", default=None)
        p.add_argument("--clips-dir", default="data/clips")
        p.add_argument("--replay-dumps", default=None)
        p.add_argument("--interval", type=float, default=10.0,
                       help="取樣間隔（秒）")
        p.add_argument("--warmup", type=float, default=60.0,
                       help="統計時跳過的開頭秒數")
        p.add_argument("--out", type=Path, default=OUT_DIR)
        p.add_argument("--no-device-read", action="store_true",
                       help="不讀卡的溫度／功耗（萬一讀取造成不穩時用）")
        if streams:
            p.add_argument("--streams", type=int, default=8)

    p = sub.add_parser("probe", help="試一遍讀溫度／節流／功耗的各種 API")
    common(p, streams=False)
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("thermal", help="N 路負載下的卡溫與吞吐")
    common(p)
    p.add_argument("--minutes", type=float, default=30.0)
    p.set_defaults(fn=cmd_thermal)

    p = sub.add_parser("latency", help="1 路與 N 路的單格延遲")
    common(p)
    p.add_argument("--seconds", type=float, default=60.0)
    p.set_defaults(fn=cmd_latency)

    p = sub.add_parser("power", help="搭配電力計量整機功耗")
    common(p)
    p.add_argument("--settle", type=float, default=90.0,
                   help="每段等讀數穩定的秒數")
    p.set_defaults(fn=cmd_power)

    p = sub.add_parser("fault", help="一路故障時其他路會不會跟著掛")
    common(p)
    p.add_argument("--kind", choices=["soft", "hard"], default="soft")
    p.add_argument("--observe", type=float, default=60.0)
    p.add_argument("--after", type=float, default=60.0)
    p.add_argument("--no-restart", dest="restart", action="store_false")
    p.set_defaults(fn=cmd_fault)

    p = sub.add_parser("camera", help="一路即時攝影機的主機 CPU")
    common(p, streams=False)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--seconds", type=float, default=120.0)
    p.set_defaults(fn=cmd_camera)

    p = sub.add_parser("switch", help="卡的分時：姿態 ⇄ hailo-ollama")
    common(p)
    p.add_argument("--llm", default="http://localhost:8000")
    p.add_argument("--llm-model", default="auto")
    p.add_argument("--llm-timeout", type=float, default=120.0)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--pose-seconds", type=float, default=20.0)
    p.add_argument("--conflict", action="store_true",
                   help="加測撞車（可能需要重啟 hailo-ollama，最後跑）")
    p.set_defaults(fn=cmd_switch, streams=1)

    args = ap.parse_args()
    if getattr(args, "cmd", None) == "fault" and args.warmup < 2 * args.interval:
        print(f"⚠ --warmup {args.warmup:g} 小於兩個取樣間隔，"
              f"故障前的基準只有不到兩個樣本")
    try:
        args.fn(args)
    finally:
        errs = release_leaked()
        if errs:
            print(f"⚠ 收尾關閉殘留管線時出錯：{errs[0]}")


if __name__ == "__main__":
    main()
