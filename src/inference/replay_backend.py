"""
重播後端：從事先 dump 好的 JSON 讀關鍵點。

★ 開發時優先用這個。不用每次重跑推論，迭代速度差一個量級。

流程：
    1. python scripts/dump_keypoints.py --video clip.mp4 --out clip.json
    2. config 的 backend 設成 replay，指向那個 JSON
    3. 之後調時序層參數時，一秒就跑完整支影片
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .base import FrameObservation, InferenceBackend, Keypoint


def _meta(rec: dict | None) -> dict:
    """還原 dump 當下的選人結果。

    選人發生在 dump 的時候，JSON 裡只剩選中那個人的關鍵點 ——
    所以「畫面上有幾個人」必須從檔案讀回來，重算不出來。

    舊的 dump 沒有 `subject` 欄位，這時候**不要補預設值**：
    回傳只有 backend 的 meta，原因分類器會給 unknown。
    沒有資料不等於沒有人。
    """
    m = {"backend": "replay"}
    s = (rec or {}).get("subject")
    if isinstance(s, (list, tuple)) and len(s) >= 2:
        m.update({
            "n_detected": int(s[0]),
            "n_passed": int(s[1]),
            "subject_found": int(s[1]) > 0,
            "n_out_of_roi": int(s[2]) if len(s) > 2 else 0,
            "n_not_lying": int(s[3]) if len(s) > 3 else 0,
            "subject_filter": bool(s[4]) if len(s) > 4 else False,
        })
    return m


class ReplayBackend(InferenceBackend):
    def __init__(self, cfg: dict):
        path = Path(cfg["inference"]["keypoints_json"])
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)

        self.fps: float = payload.get("fps", 30.0)
        self.video_path = payload.get("video_path")
        self._frames: list[dict] = payload["frames"]
        self._index = {fr["frame_idx"]: fr for fr in self._frames}
        # replay 也要節流 —— 驗證路徑必須跟部署路徑用同一個幀率，
        # 不然「我們驗過 10 FPS」這句話驗的不是會上線的那個東西。
        self._init_pacing(cfg["inference"])

    def infer(self, frame, frame_idx: int, timestamp: float) -> FrameObservation:
        rec = self._index.get(frame_idx)
        kps = (
            [Keypoint(*k) for k in rec["keypoints"]] if rec
            else [Keypoint(0.0, 0.0, 0.0) for _ in range(17)]
        )
        return FrameObservation(
            frame_idx=frame_idx,
            timestamp=timestamp,
            keypoints=kps,
            raw_frame=frame,
            meta=_meta(rec),
        )

    def stream(self, source=None):
        """不需要影片檔也能跑（純時序層測試）。

        若要同時顯示影片，傳入影片路徑即可；否則 raw_frame 為 None。
        """
        import cv2

        cap = cv2.VideoCapture(str(source)) if source else None
        gate = self._pacer()
        try:
            for rec in self._frames:
                frame = None
                if cap is not None:
                    # 影片要**每格都讀**，不然影像會跟關鍵點脫拍 ——
                    # 節流只決定哪些格往下送，不決定讀不讀。
                    ok, frame = cap.read()
                    if not ok:
                        frame = None
                if not gate(rec["timestamp"]):
                    continue
                yield FrameObservation(
                    frame_idx=rec["frame_idx"],
                    timestamp=rec["timestamp"],
                    keypoints=[Keypoint(*k) for k in rec["keypoints"]],
                    raw_frame=frame,
                    meta=_meta(rec),
                )
        finally:
            if cap is not None:
                cap.release()
