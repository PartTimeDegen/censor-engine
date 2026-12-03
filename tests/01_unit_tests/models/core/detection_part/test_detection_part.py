from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from censor_engine.models.core.detection_part.detection_part import Part
from censor_engine.models.libraries.ai_models.output_schemas import (
    DetectorOutput,
)
from censor_engine.models.libraries.configs.config import Config
from censor_engine.typing import Image


class TestPart:
    def test_initiate(self, mock_do_sets, mock_base_config, mock_images):
        do_set = mock_do_sets["body"]
        image = mock_images["body"]
        Part(
            detector_output=do_set[0],
            config=mock_base_config,
            file_uuid=uuid4(),
            image_shape=image.shape[0:2],
        )
