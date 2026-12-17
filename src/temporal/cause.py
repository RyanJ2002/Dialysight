"""
不可信的「原因」分類 —— 把 `UNRELIABLE` 變成 `UNRELIABLE（遮蔽·未分類）`。

現在系統說得出「我看不到」，說不出「為什麼看不到」。
護理師收到「7 床 不可信」沒有動作可做；收到「7 床 手臂被蓋住」就有。

----------------------------------------------------------------------
為什麼獨立一個模組，不寫進 fusion.py
----------------------------------------------------------------------
三個理由，第二個最重要：

1. `ConsensusFusion` 刻意無狀態、而且刻意只認識「特徵名 → 數值」的字典
   （它自己的註解寫了「保持無狀態讓它好測、好解釋」）。
   餵它亮度和人數會破壞那個契約。

2. ★ **原因分類不可以改變 UNRELIABLE 的判定。**
   放在融合層外面是結構上的保證，不是口頭承諾 ——
   這個模組拿不到 reliability 的決策權，想改也改不了。
   既有的等價驗證與 Stage I 數字因此完全不受影響。

3. 它是純函式，可以用合成輸入測完，不需要影片也不需要硬體。

`FusionResult` 已經有 `reason` 欄位，但那講的是**機制**
（「可信度 0.22 低於 0.35（缺 2 個訊號）」）；這裡講的是**原因**。
兩個並存，不互相取代。

----------------------------------------------------------------------
刻意只吃類別化的輸入
----------------------------------------------------------------------
人數用 0 / 1 / ≥2 三個桶，不用精確值。

因為 `UltralyticsBackend` 與 `HailoBackend` 的 NMS 不是同一套，
邊緣畫面上偵測到的人數可能差一個。分類結果如果對精確人數敏感，
兩個後端就會給出不同的原因 —— 那會變成另一個等價驗證問題。
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

# 原因代碼。扁平字串，可以直接進 payload（validate_payload 擋巢狀結構）。
NONE = ""                                  # 沒有問題，或沒有被問
UNKNOWN = "unknown"                        # metadata 不足，無法判斷
NO_PERSON = "no_person"                    # 畫面上沒有人
PERSON_NOT_PATIENT = "person_not_patient"  # 有人但沒人符合病人判別
LOW_LIGHT = "low_light"                    # 畫面太暗
OTHER_PERSON = "other_person_present"      # 有選到病人，但畫面上還有別人
OCCLUDED = "occluded_unclassified"         # 以上皆非 —— 被子、肢體出框之類
# NO_PERSON 的細分（見下方 Continuity）。偵測不到人仍是觀測，後半句是推論。
NO_PERSON_IN_BED = "no_person_in_bed"      # 最後看到時在床區內，原地消失
NO_PERSON_LEFT = "no_person_left_bed"      # 最後看到時已在床區外，或正往外移

# ★ 標籤只能說「觀測到什麼」，不能說「發生了什麼」。
#
#   原本 NO_PERSON 標成「離床」，而那是資料支撐不了的推論 ——
#   系統只知道「偵測不到人」，分不出「床是空的」與「病人被蓋住」。
#   clip2 實測：病人全程在被子下、從沒離床，卻有 396 格（該片不可信影格的
#   99.7%）被歸到這個原因。標成「離床」會讓護理師去找一個沒離床的病人，
#   也會讓簡報聲稱一個我們沒有的能力。
#
#   要分開那兩件事需要**時序連續性**（一秒前還在追蹤的人不會瞬間消失：
#   離床是漸進地移出 ROI，遮蔽是關鍵點原地消失），不是語意模型。
#   12/17 實作在下方的 Continuity。標籤仍以「偵測不到人」開頭 ——
#   觀測放前面，推論放後面，而且推論寫「可能」。
LABEL_ZH = {
    NONE: "",
    UNKNOWN: "原因未知",
    NO_PERSON: "偵測不到人",
    NO_PERSON_IN_BED: "偵測不到人 · 可能仍在床上",
    NO_PERSON_LEFT: "偵測不到人 · 可能已離開床位",
    PERSON_NOT_PATIENT: "床上未辨識到病人",
    LOW_LIGHT: "光線不足",
    OTHER_PERSON: "他人遮擋",
    OCCLUDED: "遮蔽·未分類",
}

# 簡報與護理站介面都是英文，所以英文標籤也要一致地「只描述觀測」。
LABEL_EN = {
    NONE: "",
    UNKNOWN: "cause unknown",
    NO_PERSON: "no person detected",      # 不是 "out of bed"
    NO_PERSON_IN_BED: "no person detected · likely still in bed",
    NO_PERSON_LEFT: "no person detected · likely left the bed",
    PERSON_NOT_PATIENT: "patient not identified in bed",
    LOW_LIGHT: "insufficient light",
    OTHER_PERSON: "occluded by another person",
    OCCLUDED: "occluded, unclassified",
}

# 「暗」的門檻（0–255 的平均亮度）。
# ⚠️ 這個數字是**暫定值，尚未標定**。要用 clip4（關燈版）實測之後才算有依據。
# 標定之前 low_light 這一類的數字不要引用進簡報。
DEFAULT_DARK_LUMA = 40.0

# 需要哪些 meta 欄位才判斷得出來。少了就回 UNKNOWN，不要猜。
REQUIRED_KEYS = ("n_detected", "n_passed")


def frame_luma(frame, stride: int = 8) -> Optional[float]:
    """影格的平均亮度（0–255）。

    每 stride 個像素取一個，成本約為全圖的 1/stride² ——
    主機端已經是瓶頸（約 82% 的時間在 Python），逐格全圖平均付不起。
    """
    if frame is None:
        return None
    try:
        sub = frame[::stride, ::stride]
        return float(sub.mean())
    except Exception:
        return None


def classify(meta: Optional[dict], luma: Optional[float] = None,
             dark_luma: float = DEFAULT_DARK_LUMA) -> str:
    """判斷這一格「為什麼看不清楚」。

    只在 reliability 不是 ok 的時候呼叫才有意義 ——
    這個函式不知道也不該知道 reliability 是什麼。

    順序是刻意的，第一個命中就回傳：

      1. no_person            —— 最確定的一種：根本沒有人可看
      2. person_not_patient   —— 有人，但沒人符合病人判別（不在床位或非躺姿）
      3. low_light            —— 整張畫面的性質，而且它會「解釋」關鍵點為何不穩，
                                 所以排在遮蔽之前
      4. other_person_present —— 有選到病人，但畫面上還有別人（彎腰的護理師會遮）
      5. occluded             —— 兜底。★ CLIP 要接手的就是這一類
    """
    if not meta or any(meta.get(k) is None for k in REQUIRED_KEYS):
        # replay 舊的 keypoint dump、或 subject 判別沒開 → 資訊不足。
        # 回 UNKNOWN 而不是 NO_PERSON：沒有資料不等於沒有人。
        return UNKNOWN

    n_detected = int(meta["n_detected"])
    n_passed = int(meta["n_passed"])
    found = bool(meta.get("subject_found", n_passed > 0))

    if n_detected <= 0:
        return NO_PERSON
    if not found or n_passed <= 0:
        return PERSON_NOT_PATIENT
    if luma is not None and luma < dark_luma:
        return LOW_LIGHT
    if n_detected >= 2:
        return OTHER_PERSON
    return OCCLUDED


def label(cause: str, lang: str = "zh") -> str:
    """給 UI 用的標籤。未知代碼原樣回傳，不要吞掉。

    lang="en" 給英文（簡報與護理站介面用）。
    兩種語言都只描述**觀測到什麼**，不描述推論 —— 見 LABEL_ZH 上方的說明。
    """
    table = LABEL_EN if lang == "en" else LABEL_ZH
    return table.get(cause, cause)


def histogram(causes) -> dict[str, int]:
    """原因直方圖。

    ★ 這是整個模組存在的主要目的：量出 occluded_unclassified 佔多少。

      九成落在前四類  → CLIP 不值得做，而且這個數字就是「已評估」的證據
      一半落在未分類  → CLIP 的價值有數據支撐，不是臆測

    用量的決定要不要做下一步，而不是先做了再說。
    """
    out: dict[str, int] = {}
    for c in causes:
        if c:
            out[c] = out.get(c, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))



# --------------------------------------------------------------------------
# 時序連續性：細分「偵測不到人」
# --------------------------------------------------------------------------
#
# classify() 是逐格的純函式，只知道「這一格沒有人」。但空床與被蓋住的病人
# 在**消失之前**看起來完全不同：
#
#   被子蓋上、光線太暗 —— 最後看到時軀幹在床區中間，原地消失
#   離開床位           —— 最後看到時軀幹已經移出床區，或正往外移
#
# 所以這裡記住病人消失前幾秒的軀幹位置，在**消失的那一刻**做一次判斷，
# 整段無人區間沿用同一個判斷，直到再看到人為止。
#
# ★ 為什麼是獨立的類別，不寫進 classify()：classify() 刻意無狀態（見模組
#   開頭的三個理由），這個需要記憶。兩個分開，classify() 的契約一個字都不變。
#
# ★ 它跟 classify() 一樣改不了任何判定。它只把 NO_PERSON 換成更細的代碼，
#   拿不到 state、event 或 reliability 的寫入權。告警數因此不受影響 ——
#   7 支片的事件在改動前後逐一比對過（selftest 第 25 節）。
#
# 12/17 在現有素材上的結果（results/cause_continuity/）：
#   clip2  蓋被、全程沒離床   最後位置離床區邊界 0.11 ～ 0.15（在內）
#   clip6  低光、人在床上     0.08 ～ 0.12（在內）
#   demo   280 秒、297 秒     −0.08 ～ −0.10（**在外**），消失前 2 秒位移 0.29 ～ 0.38
# 兩群之間的間隔很大，但**離床只有 demo 的兩段**。參數是在這三支片上看過
# 才選的，不是校準過的結果。
#
# ⚠️ 依賴 subject.roi（床區）。判別關閉時 ROI 仍然有定義、也仍然要標定 ——
#   攝影機一動，床區就要重標，這個判斷也跟著失準。

TORSO = (5, 6, 11, 12)      # COCO：左右肩、左右髖


def torso_centroid(keypoints, min_conf: float = 0.5) -> Optional[tuple[float, float]]:
    """軀幹中心（正規化座標）。軀幹點不夠就退回所有可信點的平均。"""
    def conf(k):
        return getattr(k, "confidence", None) if not isinstance(k, (list, tuple)) else k[2]

    def xy(k):
        return (k[0], k[1]) if isinstance(k, (list, tuple)) else (k.x, k.y)

    pts = [xy(k) for i, k in enumerate(keypoints or [])
           if i in TORSO and (conf(k) or 0.0) >= min_conf]
    if len(pts) < 2:
        pts = [xy(k) for k in keypoints or [] if (conf(k) or 0.0) >= min_conf]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def edge_distance(pt: tuple[float, float], roi: dict) -> float:
    """到床區邊界的距離。在床區內為正，在外為負。"""
    x, y = pt
    return min(x - roi["x_min"], roi["x_max"] - x, y - roi["y_min"], roi["y_max"] - y)


class Continuity:
    """記住病人消失前最後幾秒在哪裡，用來細分 NO_PERSON。

    判斷規則（照順序，第一個命中就用）：

      1. 消失前 window_s 秒內沒有任何位置          → NO_PERSON（無法判斷）
      2. 最後位置在床區外                          → NO_PERSON_LEFT
      3. 最後位置在床區內，離邊界至少 edge_margin  → NO_PERSON_IN_BED
      4. 貼著邊界：往外移、位移至少 leave_disp     → NO_PERSON_LEFT
                   否則                            → NO_PERSON（無法判斷）

    最主要的依據是第 2、3 條（位置），位移只處理剛好在邊界上的情況。
    """

    def __init__(self, roi: Optional[dict], window_s: float = 2.0,
                 edge_margin: float = 0.03, leave_disp: float = 0.15,
                 min_conf: float = 0.5):
        self.roi = roi if roi and all(k in roi for k in
                                      ("x_min", "y_min", "x_max", "y_max")) else None
        self.window_s = float(window_s)
        self.edge_margin = float(edge_margin)
        self.leave_disp = float(leave_disp)
        self.min_conf = float(min_conf)
        self._hist: deque = deque()
        self._in_gap = False
        self._gap_cause: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.roi is not None

    def observe(self, timestamp: float, keypoints, n_detected) -> None:
        """每一格都要呼叫，包括基準線期間。n_detected 是 None 就不動（沒有資料）。"""
        if self.roi is None or n_detected is None:
            return
        if int(n_detected) > 0:
            c = torso_centroid(keypoints, self.min_conf)
            if c is not None:
                self._hist.append((float(timestamp), c[0], c[1]))
            while self._hist and self._hist[0][0] < timestamp - self.window_s:
                self._hist.popleft()
            self._in_gap, self._gap_cause = False, None
        elif not self._in_gap:
            self._in_gap = True
            self._gap_cause = self._decide(float(timestamp))

    def refine(self, cause: str) -> str:
        """只細分 NO_PERSON，其他原因原樣回傳。"""
        if cause != NO_PERSON or self.roi is None:
            return cause
        return self._gap_cause or NO_PERSON

    def _decide(self, t_gap: float) -> str:
        recent = [h for h in self._hist if h[0] >= t_gap - self.window_s]
        if not recent:
            return NO_PERSON
        _, xa, ya = recent[0]
        _, xb, yb = recent[-1]
        d = edge_distance((xb, yb), self.roi)
        if d < 0:
            return NO_PERSON_LEFT
        if d >= self.edge_margin:
            return NO_PERSON_IN_BED
        cx = (self.roi["x_min"] + self.roi["x_max"]) / 2
        cy = (self.roi["y_min"] + self.roi["y_max"]) / 2
        dx, dy = xb - xa, yb - ya
        outward = dx * (xb - cx) + dy * (yb - cy) > 0
        if outward and math.hypot(dx, dy) >= self.leave_disp:
            return NO_PERSON_LEFT
        return NO_PERSON
