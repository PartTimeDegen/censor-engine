from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from censor_engine.typing import Frame


@dataclass(slots=True)
class VideoInformation:
    # Paths
    file_path: Path

    folder: Path = field(init=False)
    temp_name: str = field(init=True, default="_temp_video")
    temp_video_path: Path = field(init=False)

    # CV2 Wrappers
    video_capture: cv2.VideoCapture = field(init=False)
    video_writer: cv2.VideoWriter = field(init=False)

    # Dimensions
    width: int = field(init=False)
    height: int = field(init=False)

    # Frames
    total_frames: int = field(init=False)
    frame_rate: int = field(init=False)

    # Misc
    fourcc: Any = field(init=False, default=cv2.VideoWriter_fourcc(*"mp4v"))  # type: ignore

    def __post_init__(self):
        # Capture
        self.video_capture = cv2.VideoCapture(str(self.file_path))
        # Check if Can Open Video File
        if not self.video_capture.isOpened():
            msg = f"Could not open video: {self.file_path}"
            raise ValueError(msg)

        # Properties Found
        self.width = int(self.video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(
            self.video_capture.get(cv2.CAP_PROP_FRAME_COUNT),
        )
        self.frame_rate = int(self.video_capture.get(cv2.CAP_PROP_FPS))

        # Folders
        self.folder = self.file_path.parent
        self.temp_video_path = self.folder / f"{self.temp_name}.mp4"

        # Writer
        if self.temp_video_path.exists():
            self.temp_video_path.unlink()
        self.video_writer = cv2.VideoWriter(
            str(self.temp_video_path),
            self.fourcc,
            self.frame_rate,
            (self.width, self.height),
        )

    def write_frame(self, frame: Frame) -> None:
        self.video_writer.write(frame)

    def close_video(self) -> None:
        self.video_capture.release()
        self.video_writer.release()
