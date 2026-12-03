from pathlib import Path, PosixPath

from censor_engine.models.libraries.configs.settings._file_handling import (
    FileHandlingSettings,
)


def test_str_to_path():
    fh = FileHandlingSettings.model_validate(
        {"folders": {"uncensored": "something"}}
    )  # type: ignore

    assert fh.folders.uncensored == "something"
