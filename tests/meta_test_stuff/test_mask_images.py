from pathlib import Path

import pytest

from tests.fixtures.censor_images import DO_SETS, generate_mask
from tests.helpers.test_data_handler import handle_test_data

file_path = Path(__file__)


@pytest.mark.parametrize("mask_name", DO_SETS, ids=DO_SETS)
def test_mask_fixture_images(mask_name):
    handle_test_data(
        test_name=mask_name,
        image=generate_mask(mask_name),
        file_path=file_path,
    )
