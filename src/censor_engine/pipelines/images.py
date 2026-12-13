from pathlib import Path

import cv2
from tqdm import tqdm

from censor_engine.models.core.output_caching.helpers import file_sha256
from censor_engine.models.core.processors.image.image_processor import (
    ImageProcessor,
)
from censor_engine.models.core.processors.image.model_manager import (
    ModelManager,
)
from censor_engine.models.libraries.configs.config import Config
from censor_engine.pipelines._helper import PipelineHelper

MAX_NAME_WIDTH = 15


class ImagePipeline:
    def __init__(self, config: Config):
        self.model_manager = ModelManager(config)
        self.pipeline_helper = PipelineHelper(config)
        self.image_processor = ImageProcessor()

    def process_image(
        self,
        base_dir: Path,
        image_file: str,
        progress_bar: tqdm,
        *,
        test_mode: bool = False,
    ) -> Path:

        # Handle Name
        file_name = Path(image_file).name
        if len(file_name) > MAX_NAME_WIDTH:
            file_name = f"{file_name[:6]}...{file_name[-6:]} "
        else:
            spaces = MAX_NAME_WIDTH - len(file_name)
            spaces_str = " " * spaces
            file_name = f"{file_name}{spaces_str} "
        progress_bar.set_description(f"Processing Image [{file_name}]")

        # Get Censored Path
        censored_folder_path = self.pipeline_helper.get_censored_path(
            Path(image_file)
        )

        # Test Mode Skip
        if test_mode:
            return censored_folder_path

        # Generate Image
        image = cv2.imread(image_file)
        output = self.image_processor.start_image_process(
            image,
            self.model_manager,
            file_hash=file_sha256(input_video_path),
        )

        cv2.imwrite(str(censored_folder_path), output)

        return censored_folder_path

    def run_pipeline(
        self,
        base_dir: Path,
        images: list[str],
        test_mode: bool = False,
    ) -> list[Path]:

        progress_bar = tqdm(
            images,
            desc="Processing Images",
            unit=" image",
            dynamic_ncols=True,
            colour="cyan",
            smoothing=0.1,
        )

        return [
            self.process_image(
                base_dir,
                image,
                progress_bar,
                test_mode=test_mode,
            )
            for image in progress_bar
        ]
