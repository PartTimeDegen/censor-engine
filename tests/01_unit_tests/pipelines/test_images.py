from pathlib import Path

import cv2
import pytest

from censor_engine.models.libraries.configs.config import Config
from censor_engine.pipelines.images import ImagePipeline
from tests.fixtures.censor_images import DO_SETS
from tests.helpers.nsfw_images import get_images
from tests.helpers.test_data_handler import handle_test_data

file_path = Path(__file__)
file_path_parts = file_path.parts
test_folder_index = file_path_parts.index("tests")
easy_file_path = Path(*file_path_parts[: test_folder_index + 1])


@pytest.fixture
def config():
    return Config.model_validate({})


@pytest.fixture
def config_with_file_changes():
    return Config.model_validate(
        {"file_handling": {"files": {"prefix": "pre", "suffix": "suf"}}}
    )


class TestImagePipeline:
    def test_working(self, config: Config):
        ip = ImagePipeline(config)

        assert ip

    class TestRunPipeline:
        @pytest.mark.parametrize("name", DO_SETS.keys())
        def test_working(
            self,
            mocker,
            name,
            mock_config_no_reverse: Config,
            mock_images,
        ):
            # Setup
            original_imread = cv2.imread
            mock_model_manager = mocker.patch(
                "censor_engine.pipelines.images.ModelManager"
            )
            mock_model_manager.return_value.config = mock_config_no_reverse

            mocker.patch(
                "censor_engine.models.core.processors.image.image_processor.DetectionManager.run_detection_pipeline",
                return_value=DO_SETS[name],
            )

            mocker.patch(
                "censor_engine.pipelines.images.cv2.imread",
                return_value=mock_images[name],
            )

            mock_pipeline_helper = mocker.patch(
                "censor_engine.pipelines.images.PipelineHelper"
            )
            output_folder = easy_file_path / Path(
                "00_test_data/_temp_images/image_pipeline"
            )
            output_folder.mkdir(parents=True, exist_ok=True)
            output_file = output_folder / f"{name}.png"
            mock_pipeline_helper.return_value.get_censored_path.return_value = output_file

            # Execute
            output = ImagePipeline(mock_config_no_reverse).run_pipeline(
                ["test.jpg"]
            )

            assert output_file == output[0]

            handle_test_data(
                Path(f"image_pipeline/working/{name}"),
                image=original_imread(str(output[0])),
                file_path=file_path,
            )

        def test_working_live(self, mocker):
            output_folder = easy_file_path / Path(
                "00_test_data/_live_images/image_pipeline"
            )
            mock_pipeline_helper = mocker.patch(
                "censor_engine.pipelines.images.PipelineHelper"
            )
            images = get_images()
            output_folder.mkdir(parents=True, exist_ok=True)
            mock_pipeline_helper.return_value.get_censored_path.side_effect = [
                output_folder / Path(image).name for image in images
            ]

            image_pipeline_live = ImagePipeline(
                Config.from_dict(
                    {
                        "detection": {
                            "default_settings": {
                                "censors": [
                                    {"Pixelate": {"factor": 24}},
                                    "Outline",
                                ],
                                "mask": "Ellipse",
                            },
                            "part_settings": {
                                "NUDENET_ANUS_EXPOSED": {"state": "revealed"},
                            },
                        },
                        "image": {
                            "reverse_censor": [{"Glow": {"strength": 0.5}}]
                        },
                    },
                )
            )

            outputs = image_pipeline_live.run_pipeline(images)
            print(outputs)
            assert False
