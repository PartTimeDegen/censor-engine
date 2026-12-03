from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

from censor_engine.models.core.tools.debugger.enums import DebugLevel
from censor_engine.models.libraries.configs.config import Config


class FileType(StrEnum):
    IMAGE = "image"
    VIDEO = "video"
    PREVIEW = "preview"


@dataclass(slots=True, frozen=True)
class IndexedFile:
    index: int
    path: Path
    file_type: FileType

    def get_index(self, max_file_index: int) -> str:
        width = len(str(max_file_index))
        fraction = self.index / max_file_index

        return f"{self.index:>{width}}/{max_file_index} ({fraction:>6.1%})"


class EngineFlags(BaseModel):
    show_stat_metrics: bool = False
    pad_individual_items: bool = False
    dev_tools: bool = False
    show_full_output_path: bool = False
    using_test_data: bool = False
    example_preview: bool = False
    using_shortcut: bool = False


class ParsedArguments(BaseModel):
    flags: EngineFlags
    uncensored_location_override: Path | None
    debug_level: DebugLevel
    config: Config | None
