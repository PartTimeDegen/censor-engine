from pathlib import Path

import pytest

from censor_engine.models.libraries.ai_models.output_schemas import (
    AbsoluteBBox,
)
from censor_engine.models.libraries.masks.enums import MaskType
from censor_engine.models.libraries.masks.schemas import MaskContext
from tests.helpers.image_test_handlers import general_image_library_test
from tests.helpers.masks import get_masks

file_path = Path(__file__)

names = [
    "horizontal",
    "vertical",
    "single",
    "diagonal",
    "quad",
]


@pytest.mark.parametrize("shape_cls", get_masks(MaskType.BLANKET))
class TestShapes:
    parent_folder = Path("shapes")

    @pytest.mark.parametrize(
        "name", names, ids=lambda value: "-".join(value.split("-")[::-1])
    )
    def test_standard(self, shape_cls, name, mock_mask_contexts_merge):
        general_image_library_test(
            shape_cls,
            mock_mask_contexts_merge[name][0],
            file_path=file_path,
            method_used="internal_generate_mask",
            prefix=self.parent_folder,
            suffix=name,
        )
