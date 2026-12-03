from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.fixtures._dimensions import CANVAS_SIZE
from tests.fixtures.censor_images import DO_SETS, generate_image, generate_mask
from tests.helpers.test_data_handler import handle_test_data

file_path = Path(__file__)


@pytest.mark.parametrize("name", DO_SETS.keys())
def test_image_creation(name: str):
    image = generate_image(f"{name}")

    handle_test_data(Path(f"image/{name}"), image, file_path)


@pytest.mark.parametrize("name", DO_SETS.keys())
def test_mask_creation(name: str):
    image = generate_mask(f"{name}")
    handle_test_data(Path(f"mask/{name}"), image, file_path)
