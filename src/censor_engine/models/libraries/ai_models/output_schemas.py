from __future__ import annotations

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, model_validator

from censor_engine.models.libraries.configs.settings.schemas import Margins
from censor_engine.typing import MaskImage

from ._enums import OutputType


class AbsoluteBBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int

    @classmethod
    def from_xyxy(
        cls,
        bbox: tuple[int, int, int, int],
    ) -> AbsoluteBBox:
        """
        Create a bounding box from absolute coordinates.

        :param bbox: (x1, y1, x2, y2)
        """
        return cls(x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3])

    @classmethod
    def from_xywh(
        cls,
        bbox: tuple[int, int, int, int],
    ) -> AbsoluteBBox:
        """
        Create a bounding box from absolute coordinates.

        :param bbox: (x1, y1,w, h)
        """
        return cls(
            x1=bbox[0],
            y1=bbox[1],
            x2=bbox[0] + bbox[2],
            y2=bbox[1] + bbox[3],
        )

    @classmethod
    def from_cxcywh(
        cls, bbox: tuple[float, float, float, float]
    ) -> AbsoluteBBox:
        """
        Create a bounding box from normalized YOLO coordinates.

        :param bbox: (center_x, center_y, width, height)
        """
        cx, cy, w, h = bbox

        return cls(
            x1=round(cx - (w / 2)),
            y1=round(cy - (h / 2)),
            x2=round(cx + (w / 2)),
            y2=round(cy + (h / 2)),
        )

    @classmethod
    def from_cxcy_pcwh(
        cls,
        bbox: tuple[float, float, float, float],
        image_width: int,
        image_height: int,
    ) -> AbsoluteBBox:
        """
        Create a bounding box from normalized YOLO coordinates.
        This uses percentage width and height.

        :param bbox: (center_x, center_y, width, height)
        :param image_width: Image width in pixels.
        :param image_height: Image height in pixels.
        """
        cx, cy, w, h = bbox

        cx *= image_width
        cy *= image_height
        w *= image_width
        h *= image_height

        return cls(
            x1=round(cx - (w / 2)),
            y1=round(cy - (h / 2)),
            x2=round(cx + (w / 2)),
            y2=round(cy + (h / 2)),
        )

    # Information
    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def centre(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) >> 1, (self.y1 + self.y2) >> 1)

    @property
    def radius(self) -> tuple[int, int]:
        return (self.width >> 1, self.height >> 1)

    # Outputs
    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def xywh(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.width, self.height)

    @property
    def points(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return ((self.x1, self.y1), (self.x2, self.y2))

    @property
    def axes(self) -> tuple[int, int]:
        return (self.width >> 1, self.height >> 1)

    # Methods
    def to_cxcywh(
        self,
        image_width: int,
        image_height: int,
    ) -> tuple[float, float, float, float]:
        """
        Convert to normalized YOLO coordinates.

        :param image_width: Image width in pixels.
        :param image_height: Image height in pixels.
        :returns: (center_x, center_y, width, height)
        """
        cx, cy = self.centre

        return (
            cx / image_width,
            cy / image_height,
            self.width / image_width,
            self.height / image_height,
        )

    def rescale_bbox(self, margins: Margins) -> AbsoluteBBox:
        """
        Expand a bounding box according to relative margin values.

        Margins may be provided as a single scalar applied to both
        dimensions or as a dictionary containing separate `width`
        and `height` factors.

        Args:
            input_bbox (AbsoluteBBox): Bounding box to expand.

            margins (float | dict[str, float]): Relative expansion
                factors.

        Returns:
            AbsoluteBBox: Expanded bounding box.

        """
        # Get the Margin Data Depending on Type
        w_margin = margins.width
        h_margin = margins.height

        # Get The Differences in Width and Height
        x, y, width, height = self.xywh
        dw = int(width * w_margin)
        dh = int(height * h_margin)

        return AbsoluteBBox.from_xywh(
            (x - dw // 2, y - dh // 2, width + dw, height + dh)
        )


class DetectorOutput(BaseModel):
    model_config = {
        "arbitrary_types_allowed": True,
        "json_encoders": {
            np.ndarray: lambda v: v.tolist(),
        },
    }

    origin: str
    output_type: OutputType

    # Internal
    part_id: int = 0

    # Meta
    score: float = 1.0
    label: str | None = None

    # Data Used for Information
    bbox: AbsoluteBBox | None = None  # XYXY
    mask: MaskImage | None = None  # np.uint8
    depth_map: npt.NDArray[np.float32] | None = None  # Depth Data

    def set_part_id(self, number: int) -> None:
        self.part_id = number

    @model_validator(mode="after")
    def generate_bbox(self):
        if self.bbox is not None or self.mask is None:
            return self

        ys, xs = np.where(self.mask > 0)
        if len(xs) > 0:
            self.bbox = AbsoluteBBox.from_xyxy(
                (
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max()) + 1,
                    int(ys.max()) + 1,
                )
            )

        return self

    @staticmethod
    def format_label(label: str, origin: str):
        if label.startswith(f"{origin}_".upper()):
            return label

        return f"{origin}_{label}".upper()

    @model_validator(mode="before")
    @classmethod
    def redefine_label(self, data: dict):
        if (
            isinstance(data, dict)
            and data.get("label") is None
            and data.get("origin") is None
        ):
            return self

        origin = data["origin"]
        label = data["label"]

        data["label"] = DetectorOutput.format_label(label, origin)
        return data
