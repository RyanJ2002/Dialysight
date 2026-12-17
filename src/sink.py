"""
事件輸出層 —— 把事件寫到本地、送到護理站。

★ 這個模組存在的理由是提案的核心主張：
  「影像不出床邊，網路上只跑事件文字。」

  沒有這一層，那句話只是口號。有了這一層，我們可以量給評審看：
  一筆事件的 JSON payload 是多少 bytes，30 床一小時總共多少。

  對照：30 路 1080p 串流約 120 Mbps 持續佔用。

三種 sink，可以疊加：

    JSONLSink     寫本地檔案，一行一個 JSON。離線可查、進 git 可重現
    HTTPSink      POST 到護理站。失敗自動排隊重送，不阻塞推論
    CompositeSink 同時寫多個目的地

設計原則：
  1. **絕對不送影像。** payload 只有文字與數字，上限 1 KB
  2. **送出失敗不能影響推論。** HTTPSink 用背景執行緒 + 佇列
  3. **本地永遠先寫一份。** 網路斷掉時事件不會遺失
"""

from __future__ import annotations

import json
import queue
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .temporal.state_machine import Event

# payload 大小上限。超過代表有人把不該送的東西塞進來了
MAX_PAYLOAD_BYTES = 1024


# --------------------------------------------------------------------------
# payload
# --------------------------------------------------------------------------

def event_payload(
    ev: Event,
    bed_id: str,
    session_id: str,
    extra: Optional[dict] = None,
) -> dict:
    """把 Event 轉成要送出去的 payload。

    ★ 這裡決定了「網路上到底跑什麼」。
      只有文字與數字 —— 沒有影像、沒有關鍵點座標、沒有任何可還原畫面的東西。

    典型大小約 180 bytes。
    """
    payload = {
        "v": 1,                                  # schema 版本
        "bed": bed_id,
        "session": session_id,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "t_offset": round(ev.start_time, 1),     # 治療開始後第幾秒
        "feature": ev.feature,
        "channel": ev.channel,                   # fast / slow
        "duration": round(ev.duration, 1) if ev.duration else None,
        "peak": round(ev.peak_value, 4),
        "outcome": ev.meta.get("outcome"),
    }
    if extra:
        payload.update(extra)
    return payload


def payload_size(payload: dict) -> int:
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())


class PayloadTooLarge(ValueError):
    pass


# payload 的值只允許這些型別。任何巢狀結構都視為可疑。
_SCALAR = (str, int, float, bool, type(None))
MAX_FLAT_LIST = 8


def validate_payload(payload: dict) -> int:
    """確認 payload 沒有夾帶不該送的東西。

    ★ 這個檢查是刻意的 —— 它讓「影像不出床邊」變成**程式碼強制的規則**，
      而不是靠開發者自律。有人不小心把關鍵點座標塞進來，程式會直接拋例外。

    三道關卡：
      1. 值只能是純量（字串、數字、布林、None）
      2. 巢狀結構（list of list / dict）一律拒絕 —— 那是座標或影像的形狀
      3. 扁平陣列長度上限 8，且總大小上限 1 KB
    """
    for key, value in payload.items():
        if isinstance(value, (bytes, bytearray)):
            raise PayloadTooLarge(f"欄位 {key} 是二進位資料，不允許送出")

        if isinstance(value, dict):
            raise PayloadTooLarge(
                f"欄位 {key} 是巢狀物件。payload 只接受扁平的純量欄位")

        if isinstance(value, (list, tuple)):
            if len(value) > MAX_FLAT_LIST:
                raise PayloadTooLarge(
                    f"欄位 {key} 是長度 {len(value)} 的陣列（上限 {MAX_FLAT_LIST}），"
                    "疑似座標或序列資料")
            for item in value:
                if not isinstance(item, _SCALAR):
                    raise PayloadTooLarge(
                        f"欄位 {key} 含巢狀元素 {type(item).__name__}，"
                        "疑似關鍵點座標。影像相關資料不得離開床邊")
            continue

        if not isinstance(value, _SCALAR):
            raise PayloadTooLarge(
                f"欄位 {key} 的型別 {type(value).__name__} 不允許送出")

    size = payload_size(payload)
    if size > MAX_PAYLOAD_BYTES:
        raise PayloadTooLarge(
            f"payload {size} bytes 超過上限 {MAX_PAYLOAD_BYTES}。"
            "檢查是否誤把影像或關鍵點陣列塞進去了。")
    return size


# --------------------------------------------------------------------------
# sink
# --------------------------------------------------------------------------

class EventSink(ABC):
    @abstractmethod
    def emit(self, payload: dict) -> None:
        ...

    def close(self) -> None:
        return None

    def stats(self) -> dict:
        return {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class JSONLSink(EventSink):
    """寫本地 JSONL，一行一個事件。

    為什麼用 JSONL 而非資料庫：
      - 床邊主機不該跑資料庫，多一個會壞的東西
      - 一行一筆，追加寫入，斷電最多掉最後一筆
      - 可以直接 grep、可以進 git、評審可重現
    """

    def __init__(self, path: str | Path, flush_each: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        self._flush_each = flush_each
        self._count = 0
        self._bytes = 0

    def emit(self, payload: dict) -> None:
        size = validate_payload(payload)
        self._fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        if self._flush_each:
            self._fh.flush()
        self._count += 1
        self._bytes += size

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    def stats(self) -> dict:
        return {
            "sink": "jsonl",
            "path": str(self.path),
            "events": self._count,
            "payload_bytes_total": self._bytes,
            "payload_bytes_mean": round(self._bytes / self._count, 1) if self._count else 0,
        }


class HTTPSink(EventSink):
    """POST 到護理站的收集器。

    ★ 背景執行緒 + 佇列。網路慢或斷掉時推論不會被拖住 ——
      床邊的即時偵測比送出去重要。

    失敗的事件會留在佇列裡重試。佇列滿了就丟掉最舊的，
    因為 JSONLSink 已經有完整紀錄，HTTP 只是即時通報。
    """

    def __init__(
        self,
        url: str,
        timeout: float = 2.0,
        max_queue: int = 500,
        retry_interval: float = 5.0,
    ):
        self.url = url
        self.timeout = timeout
        self.retry_interval = retry_interval

        self._q: queue.Queue[dict] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._sent = 0
        self._failed = 0
        self._dropped = 0
        self._bytes = 0
        self._healthy = True                  # 最近一次送出是否成功

        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def emit(self, payload: dict) -> None:
        self._bytes += validate_payload(payload)
        try:
            self._q.put_nowait(payload)
        except queue.Full:
            try:
                self._q.get_nowait()          # 丟最舊的
                self._dropped += 1
                self._q.put_nowait(payload)
            except queue.Empty:
                pass

    def _run(self) -> None:
        import urllib.error
        import urllib.request

        while not self._stop.is_set():
            try:
                payload = self._q.get(timeout=0.5)
            except queue.Empty:
                continue

            data = json.dumps(payload, ensure_ascii=False).encode()
            req = urllib.request.Request(
                self.url, data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout):
                    self._sent += 1
                    self._healthy = True
            except (urllib.error.URLError, OSError, TimeoutError):
                self._failed += 1
                self._healthy = False
                try:
                    self._q.put_nowait(payload)      # 放回去重試
                except queue.Full:
                    self._dropped += 1
                self._stop.wait(self.retry_interval)

    def close(self) -> None:
        # ★ 先把佇列送完再停 —— 最後一筆通常是 session_end，
        #   沒送到護理站就不知道這床治療結束了。護理站連不上時不等，免得拖住結束。
        deadline = time.monotonic() + self.timeout + 1.0
        while self._healthy and not self._q.empty() and time.monotonic() < deadline:
            time.sleep(0.05)
        self._stop.set()
        self._worker.join(timeout=3.0)

    def stats(self) -> dict:
        return {
            "sink": "http",
            "url": self.url,
            "sent": self._sent,
            "failed": self._failed,
            "dropped": self._dropped,
            "pending": self._q.qsize(),
            "payload_bytes_total": self._bytes,
        }

    def link(self) -> dict:
        """給畫面看的連線狀態。唯讀，不影響送出。

        ★ 這個方法存在的理由：護理站沒開的時候，床邊畫面一切正常、
          結尾還印「✓ 事件輸出」，但 31 筆事件全卡在記憶體裡，
          而且沒有任何東西大聲說（12/07 實測：sent 0 / failed 7 / pending 31）。
          床邊的即時偵測沒壞，壞的是「告警送不到護理師」—— 那正是這個
          系統存在的理由，所以要畫在畫面上。

        state：
          connecting —— 還沒嘗試過（啟動後第一個心跳之前）
          ok         —— 最近一次送出成功
          down       —— 最近一次送出失敗，事件在佇列裡等重試
        """
        if self._sent == 0 and self._failed == 0:
            state = "connecting"
        elif self._healthy:
            state = "ok"
        else:
            state = "down"
        return {"state": state, "url": self.url, "sent": self._sent,
                "failed": self._failed, "pending": self._q.qsize(),
                "dropped": self._dropped}


class CompositeSink(EventSink):
    """同時寫多個目的地。任一失敗不影響其他。"""

    def __init__(self, sinks: list[EventSink]):
        self.sinks = sinks

    def emit(self, payload: dict) -> None:
        for s in self.sinks:
            try:
                s.emit(payload)
            except Exception as e:                # 一個 sink 掛掉不能拖垮推論
                print(f"[sink] {type(s).__name__} 失敗：{e}")

    def close(self) -> None:
        for s in self.sinks:
            s.close()

    def stats(self) -> dict:
        return {"sinks": [s.stats() for s in self.sinks]}


def station_link(sink: "EventSink | None") -> dict | None:
    """找出送往護理站的那個 HTTPSink，回傳它的連線狀態。沒有就回 None。"""
    if sink is None:
        return None
    if isinstance(sink, HTTPSink):
        return sink.link()
    for s in getattr(sink, "sinks", None) or []:
        r = station_link(s)
        if r is not None:
            return r
    return None


# --------------------------------------------------------------------------
# 床邊狀態心跳
# --------------------------------------------------------------------------

@dataclass
class BedStatus:
    """床邊主機定期回報的狀態。

    這不是事件，是心跳 —— 護理站需要知道每一床的系統是不是活著。
    沒有心跳的床在總覽上會變灰，代表「這床現在沒在監測」。
    """
    bed: str
    session: str
    state: str                       # normal / watching / alert / cooldown
    baseline_ready: bool
    subject_found: bool              # 這一格有沒有認出病人
    visibility: float                # 關鍵點可見率
    primary_value: float             # 主特徵的當前偏離量
    events_total: int
    uptime_s: float
    ts: str = field(default_factory=lambda:
                    datetime.now(timezone.utc).isoformat(timespec="seconds"))
    cause: str = ""                  # 無法判定時的原因代碼（扁平字串，不是座標）

    def to_payload(self) -> dict:
        return {
            "v": 1, "type": "status",
            "bed": self.bed, "session": self.session, "ts": self.ts,
            "state": self.state,
            "baseline_ready": self.baseline_ready,
            "subject_found": self.subject_found,
            "visibility": round(self.visibility, 3),
            "value": round(self.primary_value, 4) if self.primary_value == self.primary_value else None,
            "events": self.events_total,
            "uptime": round(self.uptime_s, 1),
            # 只在有原因時才送，平常的心跳一個位元組都不多
            **({"cause": self.cause} if self.cause else {}),
        }


class StatusReporter:
    """按固定間隔送出床邊狀態心跳。

    用法（在主迴圈裡每格呼叫，內部自己節流）：
        reporter.maybe_report(timestamp, status)
    """

    def __init__(self, sink: EventSink, interval_s: float = 5.0):
        self.sink = sink
        self.interval_s = interval_s
        self._last = -1e9

    def maybe_report(self, now: float, status: BedStatus) -> bool:
        if now - self._last < self.interval_s:
            return False
        self._last = now
        self.sink.emit(status.to_payload())
        return True


# --------------------------------------------------------------------------
# 工廠
# --------------------------------------------------------------------------

def make_sink(cfg: dict, bed_id: str) -> EventSink:
    """依 config 建立 sink。

    config/default.yaml:
        sink:
          jsonl: results/events_{bed}.jsonl    # {bed} 會被替換
          http: http://nurse-station.local:8420/ingest   # 可省略
          status_interval_s: 5.0
    """
    scfg = cfg.get("sink", {})
    sinks: list[EventSink] = []

    jsonl = scfg.get("jsonl")
    if jsonl:
        sinks.append(JSONLSink(str(jsonl).replace("{bed}", bed_id)))

    http = scfg.get("http")
    if http:
        sinks.append(HTTPSink(http))

    if not sinks:
        sinks.append(JSONLSink(f"results/events_{bed_id}.jsonl"))

    return CompositeSink(sinks) if len(sinks) > 1 else sinks[0]