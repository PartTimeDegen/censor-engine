from dataclasses import dataclass, field
from pathlib import Path

from censor_engine.models.libraries.configs.config import Config
from censor_engine.models.libraries.configs.settings._file_handling import (
    _Files,
    _Folders,
)


@dataclass(slots=True)
class PipelineHelper:
    config: Config
    _file_settings: _Files = field(init=False)
    _folder_settings: _Folders = field(init=False)

    def __post_init__(self):
        self._file_settings = self.config.file_handling.files
        self._folder_settings = self.config.file_handling.folders

    def get_censored_path(
        self,
        image_path: Path,
        force_png: bool = False,
    ) -> Path:
        # Change Folder from Uncensored to Censored
        str_censored = str(image_path.parent).replace(
            self._folder_settings.uncensored,
            self._folder_settings.censored,
        )

        # Handle File Name
        name_components = [
            substring
            for substring in (
                self._file_settings.prefix,
                image_path.stem,
                self._file_settings.suffix,
            )
            if substring != ""
        ]
        new_file_name = "_".join(name_components)

        # Handle Suffix
        suffix = ".png" if force_png else image_path.suffix
        file_name = new_file_name + suffix
        return Path(str_censored) / file_name
