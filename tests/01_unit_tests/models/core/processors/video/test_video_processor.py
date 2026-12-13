from pathlib import Path
from uuid import uuid4

from natsort import natsorted
from numpy.random import randint

from censor_engine.models.core.processors.image.model_manager import (
    ModelManager,
)
from censor_engine.models.core.processors.video.video_capture_handling._video import (
    VideoInformation,
)
from censor_engine.models.core.processors.video.video_processor import (
    VideoProcessor,
)
from censor_engine.models.libraries.configs.config import Config
from tests.helpers.controls import USE_NSFW_VIDEOS


class TestVideoProcessor:
    class TestLive:
        def test_base_video(self):
            if not USE_NSFW_VIDEOS:
                return

            paths = [
                path
                for path in Path(
                    # "tests/00_test_data/_live_videos/videos/favs"
                    "tests/00_test_data/_live_videos/base_video"
                ).glob("*")
                if not (
                    str(path).endswith("censored")
                    or str(path).endswith("Identifier")
                    or str(path).endswith("_temp_video.mp4")
                )
            ]
            paths_sorted_by_frames = sorted(
                paths,
                key=lambda x: VideoInformation(x).total_frames,
            )

            mm = ModelManager(
                Config.model_validate(
                    {
                        # "engine_settings": {
                        #     "extra_ai_model_features": {
                        #         "skin_segmentation": True
                        #     }
                        # },
                        "detection": {
                            "enabled_parts": [
                                "NEVERMORE_face",
                                "YOLOSEG_PERSON_MASK",
                            ],
                            "default_settings": {
                                "censors": [
                                    {"pixelate": {"factor": 32}},
                                    "dither",
                                    "Posterise",
                                    {"gamma": {"value": 0.8}},
                                    "scanlines",
                                    # "duotone",
                                    # "Palette",
                                    # "Crystallise",
                                    # "Crystallise",
                                    {"outline": {"colour": "dark_grey"}},
                                ],
                            },
                            "part_settings": {
                                "NEVERMORE_face": {
                                    "state": "revealed",
                                    "mask": "Ellipse",
                                    "margins": 0.2,
                                },
                            },
                        },
                    }
                )
            )
            # paths_sorted_by_frames = paths_sorted_by_frames[49:]
            print(paths_sorted_by_frames)
            for index, path in enumerate(paths_sorted_by_frames):
                vp = VideoProcessor().start_video_process(
                    path,
                    mm,
                    uuid4(),
                    file_indexing=(index + 1, len(paths_sorted_by_frames) + 1),
                )

            assert False
