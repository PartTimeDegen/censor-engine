from pathlib import Path

import pytest

from censor_engine.models.libraries.configs.config import Config
from censor_engine.pipelines._helper import PipelineHelper


@pytest.fixture
def config():
    return Config.model_validate(
        {
            "file_handling": {
                "folders": {"uncensored": "uncensored", "censored": "changed"}
            }
        }
    )


@pytest.fixture
def config_with_file_changes():
    return Config.model_validate(
        {"file_handling": {"files": {"prefix": "pre", "suffix": "suf"}}}
    )


@pytest.fixture
def pipeline_helper(config: Config):
    return PipelineHelper(config)


OLD_PATH = Path("thing/bit/uncensored/change/thing/file.jpg")
CHANGED_PATH = Path("thing/bit/changed/change/thing/file.jpg")
PNG_PATH = Path("thing/bit/changed/change/thing/file.png")
FIX_PATH = Path("thing/bit/censored/change/thing/pre_file_suf.jpg")


class TestPipelineHelper:
    def test_working(self, config: Config):
        ph = PipelineHelper(config)

        assert ph._file_settings == config.file_handling.files
        assert ph._folder_settings == config.file_handling.folders

    class TestGetCensoredPath:
        def test_working(self, pipeline_helper: PipelineHelper):
            pipeline_helper.get_censored_path(Path())

        def test_output_folder(self, pipeline_helper: PipelineHelper):
            output = pipeline_helper.get_censored_path(OLD_PATH)

            assert isinstance(output, Path)
            assert output == CHANGED_PATH

        def test_force_png(self, pipeline_helper: PipelineHelper):
            output = pipeline_helper.get_censored_path(
                OLD_PATH, force_png=True
            )
            assert output == PNG_PATH

        def test_fixes(self, config_with_file_changes: Config):
            ph = PipelineHelper(config_with_file_changes)
            output = ph.get_censored_path(OLD_PATH)
            assert output == FIX_PATH
