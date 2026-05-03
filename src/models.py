"""
Core data models shared across all components.

These dataclasses define the contract between components:
- Frame: decoded video frame flowing through the pipeline
- BBox: bounding box detection from model inference
- AlarmEvent: structured alarm pushed to backend
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
import numpy as np


@dataclass
class BBox:
    """Bounding box with detection metadata."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str
    track_id: int = -1

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0, self.width) * max(0, self.height)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def normalized_center(self, img_w: int, img_h: int) -> Tuple[float, float]:
        cx, cy = self.center
        return (cx / img_w, cy / img_h)


@dataclass
class Frame:
    """Decoded video frame with metadata."""
    channel_id: str
    frame_id: int
    timestamp_ms: int
    data: np.ndarray
    width: int
    height: int

    @classmethod
    def create_test_frame(cls, channel_id: str = "test_cam",
                          frame_id: int = 0,
                          width: int = 1920,
                          height: int = 1080) -> "Frame":
        return cls(
            channel_id=channel_id,
            frame_id=frame_id,
            timestamp_ms=int(time.time() * 1000),
            data=np.zeros((height, width, 3), dtype=np.uint8),
            width=width, height=height,
        )


@dataclass
class AlarmEvent:
    """Structured alarm event pushed to backend via Kafka."""
    alarm_id: str
    channel_id: str
    algorithm_type: str
    zone_id: str
    timestamp_ms: int
    confidence: float
    detections: List[BBox]
    metadata: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "alarm_id": self.alarm_id,
            "channel_id": self.channel_id,
            "algorithm_type": self.algorithm_type,
            "zone_id": self.zone_id,
            "timestamp_ms": self.timestamp_ms,
            "confidence": self.confidence,
            "detections": [
                {"x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2,
                 "label": d.label, "confidence": d.confidence,
                 "track_id": d.track_id}
                for d in self.detections
            ],
            "metadata": self.metadata,
        }
