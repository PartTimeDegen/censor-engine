# Replace these imports with your actual test factories/classes
from uuid import uuid4

import pytest

from censor_engine.models.core.detection_part.detection_part import Part
from censor_engine.models.core.processors.image.part_generation._merge_mechanism import (
    MergeMechanismManager,
)
from censor_engine.models.enums import MergeMethod
from censor_engine.models.libraries.configs.config import Config
from tests.fixtures._dimensions import CANVAS_SIZE
from tests.fixtures.censor_images import DO_SETS, LIST_OF_ENABLED_PARTS

groups = [
    LIST_OF_ENABLED_PARTS[i : i + 3]
    for i in range(0, len(LIST_OF_ENABLED_PARTS), 3)
]
used_config = Config.model_validate(
    {
        "detection": {
            "enabled_parts": LIST_OF_ENABLED_PARTS,
            "default_settings": {
                "censors": ["Overlay"],
                "mask": "circle",
            },
        },
        "groups": {"merging": groups},
    }
)
parts_used = {
    name: [
        Part(do, used_config, uuid4(), (CANVAS_SIZE, CANVAS_SIZE))
        for do in do_list
    ]
    for name, do_list in DO_SETS.items()
}


class TestMergeMechanismManager:
    def test_initiate(self):
        MergeMechanismManager()

    @pytest.mark.parametrize("name", parts_used.keys())
    class TestMergePartsBasedOnMergeMethod:
        def test_baseline(self, name: str):
            mm = MergeMechanismManager()
            parts = parts_used[name]
            mm.merge_parts_based_on_merge_method(
                parts,
                MergeMethod.PARTS,
                groups,
            )
