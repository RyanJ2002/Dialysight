# 本地 LLM 的另外兩種接法，介面跟 records.LLMClient 相同（url、model、model_name、lock、
# resolve_model()、models()、chat(system, user, keep_alive=None)），護理站其餘程式不用分辨是哪一種。
#
#   HailoGenAIClient：用 Hailo 官方的 GenAI Python 介面（hailo_platform.genai）在護理站行程裡
#                     直接載入 HEF。不需要 hailo-ollama，也不開任何 port。
#   MockLLMClient   ：沒有卡時用的假模型，給 selftest、離線排練用。
#
# ★ 卡一次只給一個行程。床邊（姿態）還開著卡時，這裡建立 VDevice 會拿到
#   HAILO_OUT_OF_PHYSICAL_DEVICES(74)。這種情況拋 DeviceBusy，呼叫端可以等一下再試。
#   所以每次 chat 都是：開卡 → 載入模型 → 生成 → 釋放模型 → 釋放卡。模型不常駐。
#
# ★ hailo_platform 只在真的要生成時才 import。沒有裝也不影響護理站啟動與 selftest。

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Optional

DEFAULT_HEF = str(Path.home() / ".cache" / "UGen-Utility" / "model" / "LLM"
                  / "Qwen3-1.7B-Instruct.hef")
END_TOKENS = ("<|im_end|>", "<|endoftext|>")
_THINK = re.compile(r"<think>.*?</think>", re.S)
_THINK_OPEN = re.compile(r"<think>.*", re.S)      # 沒有收尾的思考段落（被字數上限截斷）


class DeviceBusy(RuntimeError):
    # 卡被別的行程占著（錯誤 74）
    pass


def clean_output(raw: str) -> str:
    # 去掉結束符號與思考段落，只留模型的回答
    text = _THINK.sub("", raw or "")
    text = _THINK_OPEN.sub("", text)
    for tok in END_TOKENS:
        text = text.replace(tok, "")
    return text.strip()


def _is_busy(err: Exception) -> bool:
    s = f"{type(err).__name__} {err}"
    return "OUT_OF_PHYSICAL_DEVICES" in s or "error: 74" in s or s.strip().endswith(" 74")


def _msg(role: str, text: str) -> dict:
    return {"role": role, "content": [{"type": "text", "text": text}]}


class HailoGenAIClient:
    def __init__(self, hef: Optional[str] = None, max_tokens: int = 160,
                 temperature: float = 0.1, seed: int = 42):
        self.hef = str(hef or DEFAULT_HEF)
        self.url = "hailo-genai（護理站行程內，不開 port）"
        self.model = Path(self.hef).stem
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed
        self.lock = threading.Lock()
        # 最近一次生成的量測，給實測工具與紀錄用
        self.last: dict = {}

    @property
    def model_name(self) -> str:
        return self.model

    def resolve_model(self) -> str:
        return self.model

    def models(self, timeout: float = 3.0) -> list[str]:
        if not Path(self.hef).is_file():
            raise RuntimeError(f"找不到模型檔 {self.hef}")
        return [self.model]

    def _generate(self, llm, messages, max_tokens: int) -> str:
        # 這版 HailoRT 不認得的參數就拿掉再試，不讓一個參數名稱擋住整個功能
        kw = dict(prompt=messages, max_generated_tokens=max_tokens,
                  temperature=self.temperature, seed=self.seed)
        while True:
            try:
                return llm.generate_all(**kw)
            except TypeError as e:
                bad = [k for k in list(kw) if k != "prompt" and k in str(e)]
                if not bad:
                    raise
                for k in bad:
                    kw.pop(k)

    def chat(self, system: str, user: str, keep_alive=None,
             max_tokens: Optional[int] = None) -> str:
        return self.chat_many([[("system", system), ("user", user)]], max_tokens)[0]

    def chat_many(self, requests: list, max_tokens: Optional[int] = None) -> list[str]:
        # 一次開卡、載入一次模型，連續回答好幾個互相獨立的請求，最後才釋放。
        # 每個請求是 [(角色, 文字), ...]，角色是 system／user／assistant；
        # 請求之間會清掉對話內容，前一個請求不會影響下一個。
        #
        # 補充文字分欄是一段一個請求。每段都重新載入模型的話，光載入就要好幾個 7 秒。
        if not Path(self.hef).is_file():
            raise RuntimeError(f"找不到模型檔 {self.hef}（用 --llm-hef 指定）")
        try:
            from hailo_platform import VDevice
            from hailo_platform.genai import LLM
        except Exception as e:
            raise RuntimeError(f"這個環境不能用 Hailo GenAI（{type(e).__name__}: {e}）")

        t0 = time.perf_counter()
        try:
            vdevice = VDevice(VDevice.create_params())
        except Exception as e:
            if _is_busy(e):
                raise DeviceBusy("UGen300 正被別的程式使用（床邊程式或 UGen Utility）")
            raise RuntimeError(f"開不了 UGen300（{type(e).__name__}: {e}）")
        llm = None
        try:
            llm = LLM(vdevice, self.hef)
            t_loaded = time.perf_counter()
            n = max_tokens or self.max_tokens
            outs, raws, each = [], [], []
            for req in requests:
                msgs = [list(m) for m in req]
                # Qwen3 的 /no_think 放在最後一則 user 的結尾：關掉思考段落
                if "/no_think" not in msgs[-1][1]:
                    msgs[-1][1] = msgs[-1][1] + " /no_think"
                t1 = time.perf_counter()
                raw = self._generate(llm, [_msg(r, t) for r, t in msgs], n)
                each.append(round(time.perf_counter() - t1, 2))
                raws.append(raw)
                outs.append(clean_output(raw))
                try:
                    llm.clear_context()
                except Exception:
                    pass
            self.last = {
                "load_s": round(t_loaded - t0, 2),
                "generate_s": round(sum(each), 2),
                "each_s": each,
                "had_think": any("<think>" in (r or "") for r in raws),
                "max_tokens": n,
                "raw": raws[0] if len(raws) == 1 else raws,
            }
            return outs
        finally:
            # 先放模型再放卡；任何一步出錯都要繼續往下放，卡不能留在這個行程手上
            for obj in (llm, vdevice):
                if obj is None:
                    continue
                try:
                    obj.release()
                except Exception:
                    pass


class MockLLMClient:
    # 假模型。reply 是 (system, user) -> str；沒給就回一個固定句子。
    def __init__(self, reply=None, name: str = "mock"):
        self.url = "mock（假模型，沒有用到卡）"
        self.model = name
        self.reply = reply
        self.lock = threading.Lock()
        self.calls: list[tuple[str, str]] = []
        self.last: dict = {}

    @property
    def model_name(self) -> str:
        return self.model

    def resolve_model(self) -> str:
        return self.model

    def models(self, timeout: float = 3.0) -> list[str]:
        return [self.model]

    def chat(self, system: str, user: str, keep_alive=None,
             max_tokens: Optional[int] = None) -> str:
        return self.chat_many([[("system", system), ("user", user)]], max_tokens)[0]

    def chat_many(self, requests: list, max_tokens: Optional[int] = None) -> list[str]:
        outs = []
        for req in requests:
            system = next((t for r, t in req if r == "system"), "")
            user = req[-1][1]
            self.calls.append((system, user))
            outs.append(self.reply(system, user) if self.reply else "本次未告警。")
        self.last = {"load_s": 0.0, "generate_s": 0.0, "each_s": [0.0] * len(outs),
                     "had_think": False, "max_tokens": max_tokens,
                     "raw": outs[0] if len(outs) == 1 else list(outs)}
        return [clean_output(o) for o in outs]


def mock_reply(system: str, user: str) -> str:
    # --llm mock 用：看得出是哪一種請求，回一個合格的答案，方便沒有卡時排練畫面
    from . import records as R
    if system == R.NOTE_SYSTEM:
        t = user.rsplit("文字：", 1)[-1].split("\n")[0].strip()
        if any(w in t for w in ("後", "仍", "還是", "改善")) and not t.startswith("已"):
            return "R"
        if t.startswith(("已", "重新", "協助")):
            return "A"
        if any(w in t for w in ("病人說", "病人表示", "主訴", "家屬說")):
            return "S"
        return "O"
    # 摘要：把事實清單照規則組成兩句（假模型，只為了排練時畫面上看得到「採用」的樣子）
    facts = user.rsplit("事實：", 1)[-1].splitlines()
    alerts = [ln[3:] for ln in facts if ln.startswith("告警：")]
    watch = next((ln.split("：", 1)[1] for ln in facts if ln.startswith("觀察未升級：")), None)
    unrel = next((ln.split("：", 1)[1] for ln in facts if ln.startswith("無法判定：")), None)
    if alerts:
        parts = []
        for a in alerts:
            f = a.split("，")
            parts.append(f[0] + " " + "，".join(x for x in f[2:]))
        first = f"發生 {len(alerts)} 次告警：" + "；".join(parts) + "。"
    else:
        first = "本次未告警。"
    second = "，".join(x for x in (f"另有 {watch}觀察未升級為告警" if watch else "",
                                  f"{unrel}無法判定" if unrel else "") if x)
    return first + (second + "。" if second else "")
