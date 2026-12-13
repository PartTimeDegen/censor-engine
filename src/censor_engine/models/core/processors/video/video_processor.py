from dataclasses import dataclass
from uuid import UUID

import cv2
from tqdm import tqdm

from censor_engine.models.core.output_caching.helpers import file_sha256
from censor_engine.models.core.processors.image.image_processor import (
    ImageProcessor,
)
from censor_engine.models.core.processors.image.model_manager import (
    ModelManager,
)
from censor_engine.models.core.processors.video.video_capture_handling._video import (
    VideoInformation,
)
from censor_engine.typing import Frame, Image, VideoPath

MAX_NAME_WIDTH = 15


@dataclass(slots=True)
class VideoProcessor:
    def start_video_process(
        self,
        input_video_path: VideoPath,  # Too large to put into memory
        model_manager: ModelManager,
        file_uuid: UUID,
        file_indexing: tuple[int, int] = (1, 1),  # Index / Length
    ) -> VideoPath:

        # Get Video Information
        video_information = VideoInformation(input_video_path)

        # Handle Name
        file_name = input_video_path.name
        if len(file_name) > MAX_NAME_WIDTH:
            file_name = f"{file_name[:6]}...{file_name[-6:]} "
        else:
            spaces = MAX_NAME_WIDTH - len(file_name)
            spaces_str = " " * spaces
            file_name = f"{file_name}{spaces_str} "

        # Create ProcessBar
        index_percent = f"{file_indexing[0] / file_indexing[1]:6.1f}%"
        index_text = f"{file_indexing[0]}/{file_indexing[1]} [{index_percent}]"
        progress_bar = tqdm(
            range(video_information.total_frames + 1),
            desc=f"Processing Videos ({index_text}) [{file_name}]",
            unit=" frame",
            dynamic_ncols=True,
            colour="cyan",
            smoothing=0.1,
            initial=1,
        )

        # Frame Loop
        image_processor = ImageProcessor()
        for frame_counter in progress_bar:
            # Read Video Capture
            read_info = video_information.video_capture.read()
            if not read_info[0]:  # Return Value
                break

            # Get Frame Data
            frame: Frame = read_info[1]  # type: ignore

            # Run Image Processor
            processed_frame = image_processor.start_image_process(
                input_image=frame,
                model_manager=model_manager,
                file_uuid=file_uuid,
                file_hash=file_sha256(input_video_path),
                frame=frame_counter,
            )

            # Write Frame
            video_information.write_frame(processed_frame)

        # Release Video Wrappers
        video_information.close_video()

        # Finalise Videos
        final_path = (
            video_information.file_path.parent
            / "censored"
            / video_information.file_path.name
        )
        video_information.temp_video_path.rename(final_path)

        return input_video_path
