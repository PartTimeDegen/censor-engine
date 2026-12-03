from pathlib import Path

import pytest

from censor_engine.libraries.registries import MaskRegistry
from censor_engine.models.libraries.ai_models.output_schemas import (
    AbsoluteBBox,
)
from censor_engine.models.libraries.masks._base_mask import Mask
from censor_engine.models.libraries.masks.enums import MaskType
from censor_engine.models.libraries.masks.schemas import MaskContext
from tests.helpers.image_test_handlers import general_image_library_test
from tests.helpers.masks import get_masks

file_path = Path(__file__)
names = [
    "horizontal",
    "vertical",
    "single",
]


@pytest.mark.parametrize("shape_cls", get_masks(MaskType.JOINT))
class TestMechanisms:
    class TestThickness:
        parent_folder = Path("thickness")

        @pytest.mark.parametrize(
            "name", names, ids=lambda value: "-".join(value.split("-")[::-1])
        )
        def test_thickness(self, shape_cls, name, mock_mask_contexts_joint):
            """
            TODO: THIS IS EXPERIMENTAL.
            """
            pytest.raises("error")
            mc = mock_mask_contexts_joint[name][0]
            mc.settings.thickness = 0.5
            general_image_library_test(
                shape_cls,
                mc,
                file_path=file_path,
                method_used="internal_generate_mask",
                prefix=self.parent_folder,
                suffix=name,
            )
