from pathlib import Path

from ._video import VideoInformation


class VideoHandler:
    def open_video(self, file_path: Path) -> VideoInformation:
        return VideoInformation(file_path)
