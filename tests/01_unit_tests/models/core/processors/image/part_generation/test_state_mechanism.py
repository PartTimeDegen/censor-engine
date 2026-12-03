from copy import deepcopy
from itertools import product
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest

from censor_engine.models.core.detection_part.detection_part import Part
from censor_engine.models.core.processors.image.part_generation._state_mechanism import (
    PartPair,
    PartStateMechanism,
    StateHandlingStrategy,
    _combine_parts,
    _subtract_masks,
)
from censor_engine.models.enums import MergeMethod, PartState
from censor_engine.models.libraries.configs.config import Config
from tests.fixtures._dimensions import CANVAS_SIZE
from tests.fixtures.censor_images import LIST_OF_ENABLED_PARTS
from tests.helpers.test_data_handler import handle_test_data

file_path = Path(__file__)


@pytest.fixture
def part_list(mock_parts) -> list[Part]:
    parts = deepcopy(mock_parts["intersect"])
    for part in parts:
        if "_UNPROTECTED" in part.get_name():
            part.properties.settings.state = PartState.UNPROTECTED
        if "_PROTECTED" in part.get_name():
            part.properties.settings.state = PartState.PROTECTED
        if "_REVEALED" in part.get_name():
            part.properties.settings.state = PartState.REVEALED

    return parts


@pytest.fixture
def protected_parts(mock_parts):
    return [part for part in mock_parts if "_PROTECTED" in part.get_name()]


@pytest.fixture
def unprotected_parts(mock_parts):
    return [part for part in mock_parts if "_UNPROTECTED" in part.get_name()]


@pytest.fixture
def revealed_parts(mock_parts):
    return [part for part in mock_parts if "_REVEALED" in part.get_name()]


@pytest.fixture
def part_pairs(part_list):
    return [PartPair(*pair) for pair in (product(part_list, part_list))]


@pytest.fixture
def custom_parts(mock_do_sets):
    return [
        Part(
            do,
            Config.model_validate(
                {
                    "detection": {
                        "enabled_parts": LIST_OF_ENABLED_PARTS,
                        "default_settings": {
                            "censors": ["Outline"],  # Not Overlay
                            "mask": "circle",
                            "state": f"{part.name}",
                        },
                    },
                }
            ),
            uuid4(),
            (CANVAS_SIZE, CANVAS_SIZE),
        )
        for do in mock_do_sets["intersect"]
        for part in PartState
    ]


@pytest.fixture
def different_censors_parts(mock_do_sets):
    return [
        Part(
            do,
            Config.model_validate(
                {
                    "detection": {
                        "enabled_parts": LIST_OF_ENABLED_PARTS,
                        "default_settings": {
                            "censors": [censor],  # Not Overlay
                            "mask": "circle",
                            "state": f"{state.name}",
                        },
                    },
                }
            ),
            uuid4(),
            (CANVAS_SIZE, CANVAS_SIZE),
        )
        for do, state, censor in zip(
            mock_do_sets["intersect"],
            [
                PartState.UNPROTECTED,
                PartState.PROTECTED,
                PartState.UNPROTECTED,
                PartState.REVEALED,
            ],
            ["Outline", "Overlay", "Greyscale", "blur"],
        )
    ]


@pytest.fixture
def different_pair(part_list, custom_parts):
    return [
        PartPair(part, other_part)
        for part in part_list
        for other_part in custom_parts
    ]


def filter_pairs(
    part_pairs: list[PartPair],
    type_a: PartState | None = None,
    type_b: PartState | None = None,
    is_bigger: bool = False,
    is_lower: bool = False,
    is_same: bool = False,
):
    pairs = []

    for pair in part_pairs:
        if pair.state_a == type_a and type_b is None:
            pairs.append(pair)
        if pair.state_b == type_b and type_a is None:
            pairs.append(pair)
        if pair.state_a == type_a and pair.state_b == type_b:
            pairs.append(pair)
        if is_bigger and (pair.state_a > pair.state_b):
            pairs.append(pair)
        if is_lower and (pair.state_a < pair.state_b):
            pairs.append(pair)
        if is_same and (pair.state_a == pair.state_b):
            pairs.append(pair)

    return pairs


def test_subtract_masks(part_list: list[Part]):
    _subtract_masks(part_list[0], part_list[0])
    assert np.all(part_list[0].mask_manager.current_mask == 0)


def test_combine_parts(part_list: list[Part], part_pairs: PartPair):
    before_count = len(part_list)
    removed_list = []
    part_pair = part_pairs[0]
    _combine_parts(part_pair.part_a, part_pair.part_b, part_list, removed_list)

    assert len(removed_list) == 1
    assert len(part_list) == before_count - 1
    assert np.any(part_list[0].mask_manager.current_mask != 0)


# TODO: I can't be asked to properly test this, one day I might
class TestStateHandlingStrategy:
    class TestMatchingState:
        def test_variables(
            self, part_list: list[Part], part_pairs: list[PartPair]
        ):

            for pair in part_pairs:
                list_used = part_list.copy()
                before_count = len(list_used)
                removed_list = []

                if not pair.matching_state:
                    print("match")
                    continue

                StateHandlingStrategy.matching_state(
                    pair, list_used, removed_list
                )

                assert len(removed_list) == 1
                assert len(list_used) == before_count - 1
                assert np.any(list_used[0].mask_manager.current_mask != 0)
                assert not np.array_equal(
                    list_used[0].mask_manager.current_mask,
                    list_used[0].mask_manager.create_empty_mask(),
                )

            answers = [
                handle_test_data(
                    Path(
                        f"part_generation/state_mechanism/matching/{index}_{part.properties.settings.state.name}"
                    ),
                    image=part.mask_manager.current_mask,
                    file_path=file_path,
                    multiple_test_mode=True,
                )
                for index, part in enumerate(list_used)
            ]

            assert all(answers)

    class TestProtectedState:
        def test_matching_censors(self, part_list, part_pairs):
            filtered_pairs = filter_pairs(
                part_pairs, PartState.PROTECTED, PartState.PROTECTED
            )
            for pair in filtered_pairs:
                list_used = part_list.copy()
                before_count = len(list_used)
                removed_list = []

                StateHandlingStrategy.protected_state(
                    pair, list_used, removed_list
                )
                assert len(removed_list) == 1
                assert len(list_used) == before_count - 1
                assert np.any(list_used[0].mask_manager.current_mask != 0)
                assert not np.array_equal(
                    list_used[0].mask_manager.current_mask,
                    list_used[0].mask_manager.create_empty_mask(),
                )

            if len(filtered_pairs) == 0:
                raise ValueError

            answers = [
                handle_test_data(
                    Path(
                        f"part_generation/state_mechanism/protected/matching/{index}_{part.properties.settings.state.name}"
                    ),
                    image=part.mask_manager.current_mask,
                    file_path=file_path,
                    multiple_test_mode=True,
                )
                for index, part in enumerate(list_used)
            ]

            assert all(answers)

        def test_not_matching_censors(
            self, part_list, different_pair, custom_parts
        ):
            filtered_pairs: list[PartPair] = filter_pairs(
                different_pair, PartState.PROTECTED, PartState.PROTECTED
            )
            for pair in filtered_pairs:
                list_used = part_list.copy() + custom_parts.copy()
                before_count = len(list_used)
                removed_list = []

                StateHandlingStrategy.protected_state(
                    pair, list_used, removed_list
                )
                assert len(removed_list) == 0
                assert len(list_used) == before_count
                assert np.any(list_used[0].mask_manager.current_mask != 0)
                assert not np.array_equal(
                    list_used[0].mask_manager.current_mask,
                    list_used[0].mask_manager.create_empty_mask(),
                )

            if len(filtered_pairs) == 0:
                raise ValueError

            answers = [
                handle_test_data(
                    Path(
                        f"part_generation/state_mechanism/protected/not_matching/{index}_{part.properties.settings.state.name}"
                    ),
                    image=part.mask_manager.current_mask,
                    file_path=file_path,
                    multiple_test_mode=True,
                )
                for index, part in enumerate(list_used)
            ]

            assert all(answers)

    class TestRevealedState:
        def test_a_is_protected(self, part_pairs):
            filtered_pairs = filter_pairs(part_pairs, is_bigger=True)
            assert len(filtered_pairs) != 0

            for pair in filtered_pairs:
                before_a = (pair.part_a.mask_manager.current_mask).copy()
                before_b = (pair.part_b.mask_manager.current_mask).copy()

                StateHandlingStrategy.revealed_state(pair)

                assert np.array_equal(
                    pair.part_a.mask_manager.current_mask, before_a
                )
                assert not np.array_equal(
                    pair.part_b.mask_manager.current_mask, before_b
                )

        def test_a_is_unprotected(self, part_pairs):
            filtered_pairs = filter_pairs(part_pairs, is_lower=True)
            assert len(filtered_pairs) != 0

            for pair in filtered_pairs:
                before_a = (pair.part_a.mask_manager.current_mask).copy()
                before_b = (pair.part_b.mask_manager.current_mask).copy()
                StateHandlingStrategy.revealed_state(pair)

                assert not np.array_equal(
                    pair.part_a.mask_manager.current_mask, before_a
                )
                assert np.array_equal(
                    pair.part_b.mask_manager.current_mask, before_b
                )

    class TestUnprotectedState:
        def test_combine_masks(self): ...
        def test_a_has_higher_state(self): ...
        def test_neither(self): ...


class TestPartStateMechanism:
    def test_working(self, part_list: list[Part]):
        output = PartStateMechanism().handle_mask_overlaps_based_on_part_state(
            part_list
        )
        assert len(output) == 1

    def test_no_parts(self):
        output = PartStateMechanism().handle_mask_overlaps_based_on_part_state(
            []
        )

        assert output == []

    def test_merge_method_set_to_none(self, part_list: list[Part]):
        new_list = part_list
        for part in new_list:
            part.properties.config.image.merging.method == MergeMethod.NONE
        output = PartStateMechanism().handle_mask_overlaps_based_on_part_state(
            new_list
        )
        assert len(output) == len(part_list)

    def test_image_same_censors(self, part_list: list[Part]):
        output = PartStateMechanism().handle_mask_overlaps_based_on_part_state(
            part_list
        )
        handle_test_data(
            Path("part_generation/state_mechanism/same_censors"),
            image=output[0].mask_manager.current_mask,
            file_path=file_path,
        )

    def test_image_different_censors(
        self, different_censors_parts: list[Part]
    ):
        output = PartStateMechanism().handle_mask_overlaps_based_on_part_state(
            different_censors_parts
        )
        answers = [
            handle_test_data(
                Path(
                    f"part_generation/state_mechanism/different_censors/{index}_{part.properties.settings.state.name}"
                ),
                image=part.mask_manager.current_mask,
                file_path=file_path,
                multiple_test_mode=True,
            )
            for index, part in enumerate(output)
        ]

        assert all(answers)
