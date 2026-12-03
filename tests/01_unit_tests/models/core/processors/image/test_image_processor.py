from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import pytest

from censor_engine.models.core.processors.image.image_processor import (
    ImageProcessor,
)
from censor_engine.models.core.processors.image.model_manager import (
    ModelManager,
)
from censor_engine.models.libraries.configs.config import Config
from tests.fixtures.censor_images import DO_SETS
from tests.fixtures.configs import PROCESSOR_DICT
from tests.helpers.controls import USE_NSFW_IMAGES
from tests.helpers.nsfw_images import get_images, read, write
from tests.helpers.test_data_handler import handle_test_data

file_path = Path(__file__)
file_path_parts = file_path.parts
test_folder_index = file_path_parts.index("tests")
easy_file_path = Path(*file_path_parts[: test_folder_index + 1])


class TestImageProcessor:
    class TestStartImageProcess:
        @pytest.mark.parametrize("name", DO_SETS.keys())
        def test_working(
            self,
            mocker,
            name,
            mock_images,
            mock_config_no_reverse,
        ):
            ip = ImageProcessor()
            # Setup Mock
            mock_model_manager = mocker.patch(
                "censor_engine.models.core.processors.image.image_processor.ModelManager"
            )
            mock_model_manager.return_value.config = mock_config_no_reverse
            mocker.patch(
                "censor_engine.models.core.processors.image.image_processor.DetectionManager.run_detection_pipeline",
                return_value=DO_SETS[name],
            )

            output = ip.start_image_process(
                mock_images[name],
                mock_model_manager(mock_config_no_reverse),
            )
            handle_test_data(
                Path(f"image_processor/working/{name}"),
                image=output,
                file_path=file_path,
            )

        @pytest.mark.parametrize("config", PROCESSOR_DICT.keys())
        def test_live(self, config: dict):
            if not USE_NSFW_IMAGES:
                return
            ip = ImageProcessor()

            model_manager = ModelManager(
                Config.model_validate(PROCESSOR_DICT[config])
            )

            # folder_length = ["tests/00_nsfw_images/10475887_014_30bb.jpg"]
            for image_path in get_images():
                input_image = read(image_path)

                output = ip.start_image_process(input_image, model_manager)

                fixed_image_path = easy_file_path / Path(
                    f"00_test_data/nsfw_output/image_processor/{config}"
                )
                fixed_image_path.mkdir(parents=True, exist_ok=True)
                fixed_image_path = (
                    fixed_image_path / Path(image_path).parts[-1]
                )
                write(str(fixed_image_path), output)
                # print(str(fixed_image_path))
                # raise
