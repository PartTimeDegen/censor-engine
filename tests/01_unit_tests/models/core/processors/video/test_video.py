from pathlib import Path

from censor_engine.models.core.processors.video.video_capture_handling._video import (
    VideoInformation,
)
from tests.helpers.controls import USE_NSFW_VIDEOS


class TestVideoInformation:
    class TestLive:
        def test_base_video(self):
            if not USE_NSFW_VIDEOS:
                return

            path = "tests/00_test_data/_live_videos/base_video/_video.mp4"
            vi = VideoInformation(Path(path))

            print(vi)
            assert vi.width == 1080
            assert vi.height == 1920
            assert vi.total_frames == 129
            assert vi.frame_rate == 30
