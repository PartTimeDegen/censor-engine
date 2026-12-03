from pathlib import Path

import cv2
import pytest

from censor_engine.models.core.detection_part._effect_manager import (
    EffectManager,
)
from censor_engine.models.core.detection_part._part_properties import (
    PartProperties,
)
from censor_engine.models.libraries.effects.schemas.schemas import (
    EffectContext,
)
from censor_engine.structs.censors import Censor
from censor_engine.typing import Image, MaskImage
from tests.helpers.test_data_handler import handle_test_data

file_path = Path(__file__)


@pytest.fixture
def effect_context(mock_images, mock_masks, mock_part_properties):
    thing = "body"
    return EffectContext(
        image=mock_images[thing],
        mask=mock_masks[thing],
        part_properties=mock_part_properties[thing],
    )


class TestEffectManager:
    def test_working(self):
        EffectManager([], [])

    class TestApplyCensor:
        def test_working(self, effect_context: EffectContext):
            em = EffectManager([], [])
            ec_output = em._apply_censor_effect(effect_context, Censor("Blur"))

            handle_test_data("apply_censor", ec_output.image, file_path)

    class TestApplyListCensors:
        def test_working(self, effect_context: EffectContext):
            em = EffectManager([Censor("Blur"), Censor("Outline")], [])
            image = em.apply_effects_from_list_of_censors(
                effect_context.image,
                effect_context.mask,
                effect_context.part_properties,
            )

            handle_test_data("apply_list_of_censors_working", image, file_path)

        def test_empty(self, effect_context: EffectContext):
            em = EffectManager([], [])
            image = em.apply_effects_from_list_of_censors(
                effect_context.image,
                effect_context.mask,
                effect_context.part_properties,
            )

            handle_test_data("apply_list_of_censors_empty", image, file_path)

    class TestApplyListReverseCensors:
        def test_working(self, effect_context: EffectContext):
            em = EffectManager([], [Censor("Blur"), Censor("Outline")])

            inverse_mask = cv2.bitwise_not(effect_context.mask)
            image = em.apply_effects_from_list_of_reverse_censors(
                effect_context.image,
                inverse_mask,
                effect_context.part_properties,
            )

            handle_test_data(
                "apply_list_of_reverse_censors_working", image, file_path
            )

        def test_empty(self, effect_context: EffectContext):
            em = EffectManager([], [])
            image = em.apply_effects_from_list_of_censors(
                effect_context.image,
                effect_context.mask,
                effect_context.part_properties,
            )

            handle_test_data(
                "apply_list_of_reverse_censors_empty", image, file_path
            )
