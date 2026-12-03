import hashlib
from copy import deepcopy
from typing import TypedDict
from uuid import uuid4

import cv2
import numpy as np
import pytest

from censor_engine.libraries.registries import MaskRegistry
from censor_engine.models.core.detection_part._part_properties import (
    PartProperties,
)
from censor_engine.models.core.detection_part.detection_part import Part
from censor_engine.models.libraries.ai_models._enums import OutputType
from censor_engine.models.libraries.ai_models.output_schemas import (
    AbsoluteBBox,
    DetectorOutput,
)
from censor_engine.models.libraries.configs.config import Config
from censor_engine.models.libraries.masks._base_mask import Mask
from censor_engine.models.libraries.masks.enums import MaskType
from censor_engine.models.libraries.masks.schemas import MaskContext
from tests.fixtures._dimensions import CANVAS_SIZE

# Bae Image
np.random.seed(42)
base_image = np.random.randint(
    0, 256, (CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8
)

# Coordinates
GAP = 40
CENTRE = 250
v_coords = {}
v_coords["head"] = GAP * 1.5
v_coords["centre"] = CENTRE

v_coords["torso_u"] = v_coords["head"] + GAP
v_coords["torso_m"] = v_coords["torso_u"] + GAP
v_coords["torso_uu"] = v_coords["torso_m"] - GAP // 4
v_coords["torso_ud"] = v_coords["torso_m"] + GAP // 4
v_coords["torso_l"] = v_coords["torso_m"] + GAP * 2

v_coords["arse"] = v_coords["torso_l"] + GAP * 2
v_coords["pussy"] = v_coords["arse"] - GAP // 3
v_coords["anus"] = v_coords["arse"] + GAP // 3

v_coords["foot"] = v_coords["arse"] + GAP * 3
v_coords["foot_u"] = v_coords["foot"] + GAP // 2
v_coords["foot_d"] = v_coords["foot"] - GAP // 2

v_coords["top"] = 100
v_coords["bottom"] = 400


h_coords = {}
h_coords["centre"] = CENTRE
h_coords["left"] = 100
h_coords["right"] = 400

h_coords["chest_l"] = CENTRE - GAP
h_coords["shoulder_l"] = h_coords["chest_l"] - GAP * 2
h_coords["arm_l"] = h_coords["shoulder_l"] + GAP // 2

h_coords["chest_r"] = CENTRE + GAP
h_coords["shoulder_r"] = h_coords["chest_r"] + GAP * 2
h_coords["arm_r"] = h_coords["shoulder_r"] - GAP // 2


sizes = {
    "full": CANVAS_SIZE,
    "massive": GAP * 6,
    "huge": GAP * 4,
    "large": GAP * 3,
    "medium": GAP * 2,
    "small": GAP,
    "tiny": GAP // 2,
}

parts = {
    # Face
    "face": ("centre", "head", "medium"),
    # Breasts
    "breast-left": ("chest_l", "torso_uu", "small"),
    "breast-right": ("chest_r", "torso_ud", "small"),
    # Armpits
    "armpit-left": ("shoulder_l", "torso_m", "small"),
    "armpit-right": ("shoulder_r", "torso_m", "small"),
    # Belly
    "belly": ("centre", "torso_l", "medium"),
    # Groin
    "arse": ("centre", "arse", "medium"),
    "vag": ("centre", "pussy", "tiny"),
    "arsehole": ("centre", "anus", "tiny"),
    # Feet
    "foot-left": ("arm_l", "foot_u", "medium"),
    "foot-right": ("arm_r", "foot_d", "medium"),
    # Tests
    # Diagonal
    "breast-test-diagonal-left": ("arm_l", "torso_uu", "massive"),
    "breast-test-diagonal-right": ("arm_r", "torso_l", "massive"),
    # Intersect
    "intersect-unprotected-state": ("chest_l", "torso_u", "massive"),
    "intersect-protected-state": ("chest_r", "torso_u", "massive"),
    "intersect-unprotected-state-2": ("chest_r", "torso_l", "massive"),
    "intersect-revealed-state": ("chest_l", "torso_l", "massive"),
    # Parts
    "full": ("centre", "centre", "full"),
    "top": ("centre", "top", "medium"),
    "bottom": ("centre", "bottom", "medium"),
    "left": ("left", "centre", "medium"),
    "right": ("right", "centre", "medium"),
    "top_left": ("left", "top", "medium"),
    "top_right": ("right", "top", "medium"),
    "bottom_left": ("left", "bottom", "medium"),
    "bottom_right": ("right", "bottom", "medium"),
    "part-test": ("centre", "centre", "massive"),
}


# Origins
class Origin(TypedDict):
    origin: str
    output_type: OutputType


nude_net: Origin = {"origin": "NUDENET", "output_type": OutputType.PART}


def format_name(x: str) -> str:
    return (
        x.replace("-left", "").replace("-right", "").replace("-", "_").upper()
    )


# Generators
def gen_bbox(horizontal: str, vertical: str, size: str) -> AbsoluteBBox:

    bbox = (
        h_coords[horizontal],
        v_coords[vertical],
        sizes[size],
        sizes[size],
    )
    return AbsoluteBBox.from_cxcywh(bbox)


def gen_features(name: str) -> dict:
    return {
        "label": format_name(name),
        "bbox": gen_bbox(*parts[name]),
    }


# Detector Sets
DO_SETS = {
    "body": [
        DetectorOutput(**nude_net, **gen_features(part))
        for part in [
            "face",
            "breast-left",
            "breast-right",
            "armpit-left",
            "armpit-right",
            "belly",
            "arse",
            "vag",
            "arsehole",
            "foot-left",
            "foot-right",
        ]
    ],
    "intersect": [
        DetectorOutput(**nude_net, **gen_features(part))
        for part in [
            "intersect-unprotected-state",
            "intersect-unprotected-state-2",
            "intersect-revealed-state",
            "intersect-protected-state",
        ]
    ],
    "empty": [],
    "full": [DetectorOutput(**nude_net, **gen_features("full"))],
    "single": [DetectorOutput(**nude_net, **gen_features("belly"))],
    "horizontal": [
        DetectorOutput(**nude_net, **gen_features(part))
        for part in ["left", "right"]
    ],
    "vertical": [
        DetectorOutput(**nude_net, **gen_features(part))
        for part in ["top", "bottom"]
    ],
    "diagonal": [
        DetectorOutput(**nude_net, **gen_features(part))
        for part in ["top_left", "bottom_right"]
    ],
    "triangle_top": [
        DetectorOutput(**nude_net, **gen_features(part))
        for part in ["top_left", "bottom_right", "bottom_left"]
    ],
    "triangle_bottom": [
        DetectorOutput(**nude_net, **gen_features(part))
        for part in ["top_left", "bottom_right", "top_right"]
    ],
    "quad": [
        DetectorOutput(**nude_net, **gen_features(part))
        for part in ["top_left", "bottom_right", "top_right", "bottom_left"]
    ],
    "offset": [
        DetectorOutput(**nude_net, **gen_features(part)) for part in ["top"]
    ],
}


parts = {
    format_name(f"{nude_net['origin']}_{name}"): value
    for name, value in parts.items()
}  # Change me if the method changes


# Images
def label_to_bgr(label: str) -> tuple[int, int, int]:
    digest = hashlib.md5(str(label).encode()).digest()
    hue = int.from_bytes(digest[:4], "big") % 180
    hsv = np.array([[[hue, 255, 255]]], dtype=np.uint8)
    return tuple(map(int, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]))  # type: ignore


# Helper Functions
def generate_image(name: str):
    base = base_image.copy()
    for part in DO_SETS[name]:
        if part.bbox is None or part.bbox.xywh is None:
            raise

        centre = part.bbox.centre
        diameter = part.bbox.width // 2

        cv2.circle(
            base,
            centre,
            diameter,
            color=(0, 0, 0),
            thickness=-1,
        )
        cv2.circle(
            base,
            centre,
            diameter - 2,
            color=label_to_bgr(part.label),
            thickness=-1,
        )
    return base


def generate_mask(name: str):
    base = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    for part in DO_SETS[name]:
        if part.bbox is None or part.bbox.xyxy is None:
            raise

        centre = part.bbox.centre
        diameter = part.bbox.width // 2

        cv2.circle(
            base,
            centre,
            diameter,
            color=255,
            thickness=-1,
        )
    return base


# Helper Parts
LIST_OF_ENABLED_PARTS = [
    x.replace("-LEFT", "").replace("-RIGHT", "") for x in list(parts.keys())
]

empty_mask = generate_mask("empty")


# Used Parts
NAMES = DO_SETS.keys()


@pytest.fixture
def mock_base_config():
    return Config.model_validate(
        {
            "detection": {
                "enabled_parts": LIST_OF_ENABLED_PARTS,
                "default_settings": {
                    "censors": ["Overlay"],
                    "mask": "circle",
                },
            },
            "image": {"reverse_censor": ["Overlay"]},
        }
    )


@pytest.fixture
def mock_do_sets():
    return deepcopy(DO_SETS)


@pytest.fixture
def mock_images(mock_do_sets):
    return {name: generate_image(name) for name in mock_do_sets}


@pytest.fixture
def mock_masks(mock_do_sets):
    return {name: generate_mask(name) for name in mock_do_sets}


@pytest.fixture
def mock_part_properties(mock_do_sets, mock_base_config):
    return {
        name: [
            PartProperties(detector_output=do, config=mock_base_config)
            for do in do_list
        ]
        for name, do_list in mock_do_sets.items()
    }


@pytest.fixture
def mock_mask_contexts(mock_masks, mock_part_properties):
    return {
        name: [
            MaskContext(name, pp, mock_masks[name], empty_mask)
            for pp in mock_part_properties[name]
        ]
        for name in DO_SETS
    }


@pytest.fixture
def mock_parts(mock_do_sets, mock_base_config):
    return {
        name: [
            Part(do, mock_base_config, uuid4(), (CANVAS_SIZE, CANVAS_SIZE))
            for do in do_list
        ]
        for name, do_list in mock_do_sets.items()
    }


# Other Used
@pytest.fixture
def mock_config_no_reverse():
    return Config.model_validate(
        {
            "detection": {
                "enabled_parts": LIST_OF_ENABLED_PARTS,
                "default_settings": {
                    "censors": ["Overlay"],
                    "mask": "circle",
                },
            },
            # "image": {"reverse_censor": ["Overlay"]},
        }
    )


@pytest.fixture
def mock_parts_just_censor(mock_do_sets, mock_config_no_reverse):
    return {
        name: [
            Part(
                do, mock_config_no_reverse, uuid4(), (CANVAS_SIZE, CANVAS_SIZE)
            )
            for do in do_list
        ]
        for name, do_list in mock_do_sets.items()
    }


@pytest.fixture
def mock_config_bars():
    return Config.model_validate(
        {
            "detection": {
                "enabled_parts": LIST_OF_ENABLED_PARTS,
                "default_settings": {
                    "censors": ["Overlay"],
                    "mask": "circle",
                },
            },
            "image": {"merging": {"method": "all"}},
        }
    )


@pytest.fixture
def mock_part_properties(mock_do_sets, mock_config_bars):
    return {
        name: [
            PartProperties(detector_output=do, config=mock_config_bars)
            for do in do_list
        ]
        for name, do_list in mock_do_sets.items()
    }


@pytest.fixture
def mock_mask_contexts_merge(mock_masks, mock_do_sets, mock_config_bars):
    return {
        name: [
            MaskContext(
                name,
                PartProperties(detector_output=do, config=mock_config_bars),
                mock_masks[name],
                empty_mask,
            )
            for do in mock_do_sets[name]
        ]
        for name in mock_do_sets
    }


@pytest.fixture
def mock_mask_contexts_joint(mock_masks, mock_do_sets):
    return {
        name: [
            MaskContext(
                name,
                PartProperties(
                    detector_output=do,
                    config=Config.model_validate(
                        {
                            "detection": {
                                "enabled_parts": LIST_OF_ENABLED_PARTS,
                                "default_settings": {
                                    "censors": ["Overlay"],
                                    "mask": "JointBox",
                                },
                            },
                            "image": {"merging": {"method": "all"}},
                        }
                    ),
                ),
                mock_masks[name],
                empty_mask,
            )
            for do in mock_do_sets[name]
        ]
        for name in mock_do_sets
    }


# @pytest.fixture
# def mock_mask_contexts_joined(
#     mock_mask_contexts_merge: dict[str, list[MaskContext]],
#     mock_config_bars,
#     mock_do_sets,
# ):
#     new_list = {}
#     masks = MaskRegistry.get_all()
#     for name, list_of_mask_context in mock_mask_contexts_merge.items():
#         if len(list_of_mask_context) == 0:
#             continue
#         base_mask_name = list_of_mask_context[0].part_properties.settings.mask
#         init_obj: Mask = masks[base_mask_name]()
#         if init_obj.mask_type != MaskType.JOINT:
#             continue
#         method = init_obj.generate_joint_mask(list_of_mask_context[0])
#         output = method(list_of_mask_context[0])  # type: ignore

#         new_list[name] = [
#             MaskContext(
#                 name,
#                 PartProperties(detector_output=do, config=mock_config_bars),
#                 output,
#                 empty_mask,
#             )
#             for do in mock_do_sets[name]
#         ]
#     return new_list
