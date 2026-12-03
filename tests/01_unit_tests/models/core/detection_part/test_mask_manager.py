import numpy as np
import pytest

from censor_engine.models.core.detection_part._mask_manager import MaskManager
from censor_engine.models.libraries.masks.enums import MaskType
from censor_engine.models.libraries.masks.schemas import MaskContext
from censor_engine.typing import MaskImage
from tests.fixtures._dimensions import CANVAS_SIZE


@pytest.fixture
def mask_context(mock_mask_contexts) -> MaskContext:
    return mock_mask_contexts["quad"][0]


@pytest.fixture
def mask_manager(mask_context) -> MaskManager:
    return MaskManager("BOX", mask_context)


@pytest.fixture
def mask_image(mock_masks) -> MaskImage:
    return mock_masks["quad"]


class TestMaskManager:
    def test_working(self, mask_context: MaskContext):
        MaskManager("BOX", mask_context)

    class TestPostInitVariables:
        def test_working(self, mask_context: MaskContext):
            mm = MaskManager("BOX", mask_context)

            # Created
            assert mm.image_shape == (CANVAS_SIZE, CANVAS_SIZE)

            # Generated
            assert type(mm._obj_mask) == type(
                MaskManager.get_mask_class(mm.mask_name)
            )

    class TestMethods:
        def test_get_mask_class(self, mask_manager: MaskManager):
            mask_class = mask_manager.get_mask_class("BOX")

            assert type(mask_class).__name__ == "Box"
            assert mask_class.mask_type == MaskType.BASIC

        def test_add_to_current_mask(
            self,
            mask_manager: MaskManager,
            mask_image,
        ):
            base_mask = mask_manager.current_mask.copy()
            mask_manager.add_to_current_mask(mask_image)

            assert not np.array_equal(base_mask, mask_manager.current_mask)
            assert not np.array_equal(mask_image, mask_manager.current_mask)

        def test_subtract_from_current_mask(self, mask_manager: MaskManager):
            mask_manager.subtract_from_current_mask(mask_manager.current_mask)

            assert np.count_nonzero(mask_manager.current_mask) == 0

        def test_compile_base_masks(
            self, mask_manager: MaskManager, mask_image
        ):
            mask_manager.layers_of_mask += [mask_image]
            base_mask = mask_manager.current_mask.copy()

            assert len(mask_manager.layers_of_mask) == 1
            mask_manager.compile_base_masks()
            assert not np.array_equal(base_mask, mask_manager.current_mask)
            assert not np.array_equal(mask_image, mask_manager.current_mask)
