from censor_engine.models.core.output_caching.crud import (
    add_detection,
    read_detection,
)
from censor_engine.models.core.processors.image.model_manager import (
    ModelManager,
)
from censor_engine.models.libraries.ai_models.output_schemas import (
    DetectorOutput,
)
from censor_engine.typing import Image

from ._advanced_masks import InferredDetectionParts


class DetectionManager:
    def run_detection_pipeline(
        self,
        input_image: Image,
        model_manager: ModelManager,
        media_id: int,
        frame: int,
        *,
        existing_cache: bool,
    ) -> list[DetectorOutput]:
        # Predict the Image with the Models
        predictions: list[DetectorOutput] = []
        for model in model_manager.running_models:
            # Check Cache if not get from Models
            missing_data = False
            output = (
                read_detection(
                    media_id=media_id,
                    model=model.model_name,
                    frame=frame,
                )
                if existing_cache
                else None
            )
            if output is None:
                missing_data = True
                output = model.predict(input_image)

            if output is None:
                msg = "This shouldn't happen"
                raise ValueError(msg)

            # Save to Cache if Needed
            if missing_data:
                add_detection(
                    media_id=media_id,
                    model=model.model_name,
                    frame=frame,
                    outputs=output,
                )

            predictions += output

        # Infer addition stuff
        inferred = InferredDetectionParts()

        # # Skin
        if model_manager.extra_settings.skin_segmentation:
            predictions += inferred.generate_skin_part(predictions)

        # Cleanup Disabled Features
        return [
            pred
            for pred in predictions
            if pred.origin not in model_manager.subtraction_models
        ]
