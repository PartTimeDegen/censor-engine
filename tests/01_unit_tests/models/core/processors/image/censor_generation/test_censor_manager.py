from pathlib import Path

import cv2
import pytest

from censor_engine.models.core.detection_part.detection_part import Part
from censor_engine.models.core.processors.image.censor_generation.censor_manager import (
    CensorManager,
)
from censor_engine.typing import Image
from tests.fixtures.censor_images import NAMES
from tests.helpers.test_data_handler import handle_test_data

file_path = Path(__file__)


@pytest.mark.parametrize("name", NAMES)
class TestApplyCensorsFromListOfParts:
    def test_working(self, name: str, mock_parts, mock_images):
        list_of_parts = mock_parts[name]
        if not list_of_parts:
            return
        output = CensorManager()._apply_censors_from_list_of_parts(
            mock_images[name], list_of_parts[0]
        )

        handle_test_data(
            Path(f"censor_manager/apply_censor_from_list_of_parts/{name}"),
            image=output,
            file_path=file_path,
        )


@pytest.mark.parametrize("name", NAMES)
class TestReverseCensor:
    def test_working(self, name: str, mock_parts, mock_images):
        list_of_parts = mock_parts[name]
        if not list_of_parts:
            return
        output = CensorManager()._handle_reverse_censor(
            mock_images[name], list_of_parts
        )

        handle_test_data(
            Path(f"censor_manager/reverse_censor/working/{name}"),
            image=output[0],
            file_path=file_path,
        )

    def test_no_censor(self, name: str, mock_parts, mock_images):
        list_of_parts = mock_parts[name]
        if not list_of_parts:
            return
        list_of_parts[0].config.image.reverse_censor = []
        output = CensorManager()._handle_reverse_censor(
            mock_images[name], list_of_parts
        )

        handle_test_data(
            Path(f"censor_manager/reverse_censor/no_censors/{name}"),
            image=output[0],
            file_path=file_path,
        )


@pytest.mark.parametrize("name", NAMES)
class TestNormalCensor:
    def test_working(self, name: str, mock_parts, mock_images):
        list_of_parts = mock_parts[name]
        if not list_of_parts:
            return
        output = CensorManager()._handle_normal_censor(
            mock_images[name], list_of_parts
        )

        handle_test_data(
            Path(f"censor_manager/normal_censor/{name}"),
            image=output,
            file_path=file_path,
        )


@pytest.mark.parametrize("name", NAMES)
class TestRunCensorGenerationPipeline:
    def test_working(self, name: str, mock_parts_just_censor, mock_images):
        list_of_parts = mock_parts_just_censor[name]
        if not list_of_parts:
            return
        output = CensorManager().run_censor_generation_pipeline(
            mock_images[name], list_of_parts
        )

        handle_test_data(
            Path(f"censor_manager/pipeline/{name}"),
            image=output,
            file_path=file_path,
        )
