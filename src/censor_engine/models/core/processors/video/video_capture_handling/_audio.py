import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2


@dataclass(slots=True)
class AudioInformation:
    # Paths
    input_file_path: Path
    output_file_path: Path

    # Minimum
    ffmpeg: str = field(init=False)
    has_audio: bool = field(init=False)
    is_webm: bool = field(init=False)

    # Inherent
    temp_name: str = field(init=True, default="temp_audio")
    subprocess_settings: dict = field(
        init=True,
        default={
            "check": True,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        },
    )

    # Private
    _output_folder: Path = field(init=False)
    _temp_audio_path: Path = field(init=False)

    def __post_init__(self):
        self.ffmpeg = os.environ.get("FFMPEG_BINARY", "ffmpeg")
        self.has_audio = self._has_audio(self.input_file_path)
        self.is_webm = self.input_file_path.suffix.lower() == ".webm"

        # Folder & Files
        self._output_folder = self.output_file_path.parent
        self._temp_audio_path = self.output_file_path / (
            f"{self.temp_name}.opus"
            if self.is_webm
            else f"{self.temp_name}.aac"
        )

    def _has_audio(self, path: Path) -> bool:
        p = subprocess.run(
            [self.ffmpeg, "-i", str(path)],
            check=False,
            stderr=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            text=True,
        )
        return "Audio:" in p.stderr

    def extract_audio_to_temp_file(self) -> Path:
        # NOTE: This is to ensure Opus/Vorbis stays intact (TODO: research)
        audio_cmd = "-c:a copy" if self.is_webm else "-c:a aac -b:a 128k"
        cmd = (
            f"{self.ffmpeg} -y"
            f" -i {self.input_file_path}"
            f" -vn {audio_cmd} {self._temp_audio_path}"
        )

        # Run Extraction Process
        subprocess.run(cmd.split(" "), **self.subprocess_settings)
        return self._temp_audio_path

    def mux_audio_and_video(self, temp_video_path: Path) -> None:
        # Remove Original Video
        if self.output_file_path.exists():
            self.output_file_path.unlink()

        # Base Command
        cmd = f"{self.ffmpeg} -y -i {temp_video_path}"
        if self.has_audio:
            cmd += f" -i {self._temp_audio_path}"

        # Video
        cpus = os.cpu_count() if os.cpu_count() is not None else 1
        cmd += (
            (
                " -c:v libvpx-vp9"
                " -lossless 1"
                f" -cpu-used {cpus}"
                " -row-mt 1"
                " -tile-columns 2"
                " -frame-parallel 1"
            )
            if self.is_webm
            else " -c:v copy"
        )

        # Audio
        if self.has_audio:
            cmd += " -c:a libopus" if self.is_webm else " -c:a copy"
            cmd += " -shortest"

        cmd += f" {self.output_file_path}"

        # Run Mux Process
        subprocess.run(cmd.split(" "), **self.subprocess_settings)
