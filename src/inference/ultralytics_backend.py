"""
開發期推論後端：ultralytics YOLOv8-pose，跑在筆電 CPU/GPU 上。

★ 這個後端只在 Stage I 用。10/26 拿到 UGen300 後換成 HailoBackend，
  下游程式碼一行都不用改。

⚠️ 授權提醒：
  Ultralytics YOLOv8 採 AGPL-3.0。競賽規則要求得獎作品永久無償
  授權給 ASUS / Intel / Hailo 做商業使用，兩者可能衝突。
  見提案討論稿待決事項 #1，10/7 前要有結論。
  備案：改用 centerpose_regnetx_800mf（AP 43.1、125 FPS）。
"""

from __future__ import annotations

import time

import numpy as np

from .base import NUM_KEYPOINTS, FrameObservation, InferenceBackend, Keypoint
from .subject import config_from, select_with_meta


class UltralyticsBackend(InferenceBackend):
    def __init__(self, cfg: dict):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                "需要 ultralytics：pip install ultralytics"
            ) from e

        ic = cfg["inference"]
        self._init_pacing(ic)            # 輸入節流，見 base._init_pacing
        self.model = YOLO(ic.get("model", "yolov8s-pose.pt"))
        self.device = ic.get("device", "cpu")
        self.imgsz = int(ic.get("imgsz", 640))
        self.conf = float(ic.get("conf", 0.25))
        # None = 不做病人判別，沿用「取面積最大」。見 config 的 subject.enabled。
        self.subject_cfg = config_from(cfg)

    def infer(self, frame: np.ndarray, frame_idx: int, timestamp: float) -> FrameObservation:
        h, w = frame.shape[:2]
        t0 = time.perf_counter()

        results = self.model.predict(
            frame, imgsz=self.imgsz, conf=self.conf,
            device=self.device, verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # 先把每個人都正規化 —— 病人判別的 ROI 是 0~1 座標，
        # 而且要知道「偵測到幾個人」就不能只處理選中的那一個。
        people: list[list[Keypoint]] = []
        areas: list[float] = []

        if results and results[0].keypoints is not None and len(results[0].keypoints) > 0:
            kp = results[0].keypoints
            for p in range(len(kp)):
                xy = kp.xy[p].cpu().numpy()                     # (17, 2) 像素座標
                cf = (kp.conf[p].cpu().numpy() if kp.conf is not None
                      else np.ones(len(xy), dtype=np.float32))
                one = [Keypoint(0.0, 0.0, 0.0) for _ in range(NUM_KEYPOINTS)]
                for i in range(min(NUM_KEYPOINTS, len(xy))):
                    one[i] = Keypoint(
                        x=float(xy[i][0]) / w,      # 正規化到 0~1
                        y=float(xy[i][1]) / h,
                        confidence=float(cf[i]),
                    )
                people.append(one)
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                areas = (boxes.xywh[:, 2] * boxes.xywh[:, 3]).tolist()

        # 判別未啟用時的規則與原本完全相同：取 bbox 面積最大者
        fallback = int(np.argmax(areas)) if areas else (0 if people else None)
        idx, smeta = select_with_meta(people, self.subject_cfg, fallback)

        keypoints = (people[idx] if idx is not None
                     else [Keypoint(0.0, 0.0, 0.0) for _ in range(NUM_KEYPOINTS)])

        return FrameObservation(
            frame_idx=frame_idx,
            timestamp=timestamp,
            keypoints=keypoints,
            raw_frame=frame,
            meta={"backend": "ultralytics", "infer_ms": round(elapsed_ms, 2),
                  **smeta},
        )
