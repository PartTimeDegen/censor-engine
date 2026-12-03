from copy import deepcopy
from functools import reduce
from pathlib import Path
from uuid import uuid4

import cv2
import pytest

from censor_engine.libraries.masks.bar import Bar
from censor_engine.models.libraries.masks._base_mask import Mask
from censor_engine.models.libraries.masks.bar_structs import (
    BarInfo,
    BoundingInfo,
)
from censor_engine.models.libraries.masks.enums import MaskType
from censor_engine.models.libraries.masks.schemas import MaskContext
from tests.helpers.image_test_handlers import general_image_library_test
from tests.helpers.masks import get_masks
from tests.helpers.test_data_handler import handle_test_data

file_path = Path(__file__)


@pytest.fixture
def bounding_info(mask_context_inline_two_parts):
    mask_obj = Mask()
    mask_obj.joint_mask = "JointEllipse"
    new_mask = mask_obj.generate_joint_mask(mask_context_inline_two_parts)
    cnt, _ = cv2.findContours(
        new_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    input_contours = max(cnt, key=cv2.contourArea)

    bi = BarInfo(False, False, False, False)
    return BoundingInfo.create_bounding_info(
        contours=input_contours, bar_info=bi
    )


names = [
    "horizontal",
    "vertical",
    "single",
    "diagonal",
    "quad",
]


@pytest.mark.parametrize("shape_cls", get_masks(MaskType.BAR))
class TestShapes:
    parent_folder = Path("shape")

    @pytest.mark.parametrize(
        "name",
        names,
        ids=lambda value: "-".join(value.split("-")[::-1]),
    )
    def test_standard(
        self,
        shape_cls,
        name,
        mock_mask_contexts_merge: dict[str, list[MaskContext]],
    ):
        mc = mock_mask_contexts_merge
        general_image_library_test(
            shape_cls,
            mc[name][0],
            file_path=file_path,
            method_used="internal_generate_mask",
            prefix=self.parent_folder / name,
        )


class TestModelInternals:
    parent_folder = Path("bar_edge_cases")

    def test_save_angle(
        self,
        mock_mask_contexts_merge: dict[str, MaskContext],
        mock_mask_contexts: dict[str, MaskContext],
    ):
        diagonal = mock_mask_contexts_merge["diagonal"][0]
        middle = mock_mask_contexts["offset"][0]

        # Angle Persistance
        old_uuid = uuid4()
        diagonal.file_uuid = old_uuid
        middle.file_uuid = old_uuid

        top_mask = Bar().internal_generate_mask(deepcopy(diagonal))
        bottom_mask = Bar().internal_generate_mask(deepcopy(middle))
        mask_both = cv2.add(top_mask, bottom_mask)

        handle_test_data(
            test_name=str(self.parent_folder / "angle_persistance"),
            image=mask_both,
            file_path=file_path,
        )

        # Angle Reset
        new_uuid = uuid4()
        diagonal.file_uuid = new_uuid
        general_image_library_test(
            Bar,  # type: ignore
            middle,
            file_path=file_path,
            method_used="internal_generate_mask",
            prefix=str(self.parent_folder / "angle_reset"),
            include_shape_name=False,
        )
