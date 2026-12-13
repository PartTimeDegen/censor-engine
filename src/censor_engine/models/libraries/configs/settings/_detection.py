from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from censor_engine.libraries.registries import AIModelRegistry
from censor_engine.models.enums import PartState
from censor_engine.models.libraries.configs._constants import DEFAULT_MASK
from censor_engine.models.libraries.configs._helper_types import (
    BoundPercentage,
    ListOfCensors,
)
from censor_engine.models.libraries.configs._validators import (
    convert_state,
    normalise_censors,
    normalise_margins,
)
from censor_engine.models.libraries.configs.settings.schemas import Margins

# NOTE: I just pulled these from a printout, turns out a property needs an
#       instance to be called so I couldn't automate it.
DEFAULT_ENABLED_PARTS = (
    "NUDENET_FACE_FEMALE",
    "NUDENET_ARMPITS_EXPOSED",
    "NUDENET_ARMPITS_COVERED",
    "NUDENET_FEMALE_BREAST_EXPOSED",
    "NUDENET_FEMALE_BREAST_COVERED",
    "NUDENET_BELLY_EXPOSED",
    "NUDENET_BELLY_COVERED",
    "NUDENET_BUTTOCKS_EXPOSED",
    "NUDENET_BUTTOCKS_COVERED",
    "NUDENET_ANUS_EXPOSED",
    "NUDENET_ANUS_COVERED",
    "NUDENET_FEMALE_GENITALIA_EXPOSED",
    "NUDENET_FEMALE_GENITALIA_COVERED",
    "NUDENET_FEET_EXPOSED",
    "NUDENET_FEET_COVERED",
    "NUDENET_FACE_MALE",
    "NUDENET_MALE_GENITALIA_EXPOSED",
    "NUDENET_MALE_BREAST_EXPOSED",
)

DEFAULT_MODEL = "NUDENET"


class PartSettings(BaseModel):
    """
    _summary_.

    Notes:
        -   It might be worth to make masks a model that generates from the
            register.

    """

    mask: str = DEFAULT_MASK

    minimum_score: BoundPercentage = 0.0
    state: PartState = PartState.UNPROTECTED
    fade: BoundPercentage = 0.0

    use_global_area: bool = True

    censors: ListOfCensors = Field(default_factory=list)
    margins: Margins = Field(default_factory=Margins)
    tracking_margin: Margins = Field(default_factory=Margins)

    _normalise_censor = field_validator("censors", mode="before")(
        normalise_censors
    )
    _normalise_margins = field_validator(
        "margins", "tracking_margin", mode="before"
    )(normalise_margins)

    _convert_sate = field_validator("state", mode="before")(convert_state)

    @field_validator("mask", mode="before")
    @classmethod
    def convert_mask_to_upper(cls, value: str) -> str:
        return value.upper()


class DetectionSettings(BaseModel):
    enabled_parts: list[str] | Literal["all"] | None = None
    default_settings: PartSettings = Field(default_factory=PartSettings)
    part_settings: dict[str, PartSettings] = Field(default_factory=dict)

    @model_validator(mode="after")
    def normalise_part_settings_key(self):
        self.part_settings = {
            key.upper(): value for key, value in self.part_settings.items()
        }
        return self

    @model_validator(mode="after")
    def apply_enabled_parts(self):
        # Handle when Parts are not Specified
        if self.enabled_parts is None:
            self.enabled_parts = AIModelRegistry.get(
                DEFAULT_MODEL
            ).get_formatted_model_classifiers()
            return self

        # Missing Parts (If only Reversed Censor is used)
        if self.enabled_parts == []:
            return self

        # Handle if "all" is used
        if (
            isinstance(self.enabled_parts, list)
            and self.enabled_parts[0].upper() == "ALL"
        ) or (
            isinstance(self.enabled_parts, str)
            and self.enabled_parts.upper() == "ALL"
        ):
            list_of_labels: list[list[str]] = [
                model.get_formatted_model_classifiers()
                for model in AIModelRegistry.get_all().values()
            ]
            self.enabled_parts = [
                item for sublist in list_of_labels for item in sublist
            ]
            return self

        # Handle Model-wide Parts
        models = AIModelRegistry.get_all()
        self.enabled_parts = [part.upper() for part in self.enabled_parts]
        parts: list[str] = []
        for part in self.enabled_parts:
            if part in models:
                parts += models[part].get_formatted_model_classifiers()
            else:
                parts.append(part)
        self.enabled_parts = parts

        return self

    @model_validator(mode="after")
    def check_enabled_parts_exist(self):
        labels = [
            value.get_formatted_model_classifiers()
            for value in AIModelRegistry.get_all().values()
        ]
        set_labels = {item for sublist in labels for item in sublist}
        difference = set(self.enabled_parts) - set_labels
        filtered_diff = {
            diff
            for diff in difference
            if not (
                diff.startswith(("INFERRED_", "TESTING_"))
                or diff.endswith("_MASK")
            )
        }
        if len(filtered_diff) != 0:
            msg = f"Some labels were miswritten: {filtered_diff}"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def check_part_settings_exist(self):

        difference = set(self.part_settings) - set(self.enabled_parts)
        filtered_diff = {
            diff
            for diff in difference
            if not (diff.startswith("INFERRED_") or diff.endswith("_MASK"))
        }
        if len(filtered_diff) != 0:
            msg = f"Some labels were miswritten: {filtered_diff}"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def sort_parts(self):
        self.enabled_parts = sorted(self.enabled_parts)
        return self

    @model_validator(mode="after")
    def apply_defaults(self):
        resolved_parts: dict[str, PartSettings] = {}

        if self.enabled_parts is None:
            msg = "Validators didn't work"
            raise TypeError(msg)

        for part in self.enabled_parts:
            # Check if Part was Mentioned
            custom_part_config = self.part_settings.get(part)

            # Use Default if Not
            if custom_part_config is None:
                resolved_parts[part] = self.default_settings.model_copy(
                    deep=True
                )
                continue

            # Update Defaults with Found settings
            resolved_parts[part] = PartSettings.model_validate(
                {
                    **self.default_settings.model_dump(),
                    **custom_part_config.model_dump(exclude_unset=True),
                }
            )

            # Handle Revealed State Having no Censor by Default
            # NOTE: If this isn't done then the revealed part just inherits the
            #       default censors which re-censors it.
            if (
                custom_part_config.state == PartState.REVEALED
                and custom_part_config.censors == []
            ):
                resolved_parts[part].censors = []

        self.part_settings = resolved_parts
        return self
