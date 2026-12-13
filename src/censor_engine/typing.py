from pathlib import Path
from typing import Annotated

import numpy as np
from numpy.typing import NDArray

# Images
Image = Annotated[
    NDArray[np.uint8], ("H", "W", "C")
]  # generic color image (HWC)
GrayImage = Annotated[NDArray[np.uint8], ("H", "W")]  # grayscale
ProcessedImage = Annotated[NDArray[np.float32], ("H", "W", "C")]

# Video
VideoPath = Path
Frame = Image

# Masks
MaskImage = Annotated[NDArray[np.uint8], ("H", "W")]  # logical mask
DepthImage = Annotated[NDArray[np.float32], ("H", "W")]  # logical mask

# OpenCV-style mask (0/255)
OpenCVMask = Annotated[NDArray[np.uint32], ("H", "W")]

# Bounding box
BBox = tuple[int, int, int, int]  # [x1, y1, x2, y2]

# Shapes
ImageShape = tuple[int, int]

# Constants
Alpha = int  # 0-255
