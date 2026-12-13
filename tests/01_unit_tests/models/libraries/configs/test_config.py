# tests/test_config.py

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import __main__
from censor_engine.models.core.tools.debugger.enums import DebugLevel
from censor_engine.models.libraries.configs.config import Config


def write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture
def main_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a fake project containing main.py."""
    project = tmp_path / "project"
    project.mkdir()

    main_file = project / "main.py"
    main_file.touch()

    monkeypatch.setattr(__main__, "__file__", str(main_file))

    return project


@pytest.fixture
def merge_config_base():
    return {
        "detection": {
            "enabled_parts": ["nudenet"],
        },
    }


class TestConfig:
    class TestClassMethods:
        class TestFromDict:
            def test_baseline(self):
                config = Config.from_dict({})
                assert isinstance(config, Config)

            def test_values(self):
                config = Config.from_dict(
                    {
                        "version": 123,
                        "development": {"debug_level": "DETAILED"},
                    }
                )
                assert config.version == 123
                assert config.development.debug_level == DebugLevel.DETAILED

        class TestFromYAML:
            def test_builtin_config(self):
                config = Config.from_yaml("basic/default.yml")
                assert config.version == 2

            def test_custom_config(self, main_dir: Path):
                config_path = main_dir / "config.yml"
                write_yaml(config_path, {"version": 99})

                config = Config.from_yaml("config.yml")
                assert config.version == 99

            def test_duplicates_prefer_builtin(self, main_dir: Path):
                config_path = main_dir / "basic/default.yml"
                config_path.parent.mkdir(exist_ok=True)
                write_yaml(config_path, {"version": 99})

                config = Config.from_yaml("basic/default.yml")

                assert config.version == 2

            def test_missing_yaml(self, main_dir: Path):
                with pytest.raises(FileNotFoundError):
                    Config.from_yaml("missing.yaml")

    class TestValidators:
        class TestApplyMergeGroups:
            # Baseline
            def test_base(self, merge_config_base):
                config = Config.from_dict(merge_config_base)
                assert config.groups.merging == []

            # Types
            def test_all_or_full(self, merge_config_base):
                new_config = merge_config_base

                new_config["image"] = {"merging": {"method": "all"}}
                config = Config.from_dict(new_config)
                assert config.groups.merging == [
                    config.detection.enabled_parts
                ]

                new_config["image"] = {"merging": {"method": "full"}}
                config = Config.from_dict(new_config)
                assert config.groups.merging == [
                    config.detection.enabled_parts
                ]

            def test_categories(self, merge_config_base):
                new_config = merge_config_base

                new_config["image"] = {"merging": {"method": "categories"}}
                config = Config.from_dict(new_config)
                print(config.groups.merging)
                assert config.groups.merging == [
                    ["NUDENET_ANUS_COVERED", "NUDENET_ANUS_EXPOSED"],
                    ["NUDENET_ARMPITS_COVERED", "NUDENET_ARMPITS_EXPOSED"],
                    ["NUDENET_BELLY_COVERED", "NUDENET_BELLY_EXPOSED"],
                    ["NUDENET_BUTTOCKS_COVERED", "NUDENET_BUTTOCKS_EXPOSED"],
                    ["NUDENET_FACE_FEMALE"],
                    ["NUDENET_FACE_MALE"],
                    ["NUDENET_FEET_COVERED", "NUDENET_FEET_EXPOSED"],
                    [
                        "NUDENET_FEMALE_BREAST_COVERED",
                        "NUDENET_FEMALE_BREAST_EXPOSED",
                    ],
                    [
                        "NUDENET_FEMALE_GENITALIA_COVERED",
                        "NUDENET_FEMALE_GENITALIA_EXPOSED",
                    ],
                    ["NUDENET_MALE_BREAST_EXPOSED"],
                    ["NUDENET_MALE_GENITALIA_EXPOSED"],
                ]  # Print Out

            def test_parts(self, merge_config_base):
                new_config = merge_config_base

                new_config["image"] = {"merging": {"method": "parts"}}
                config = Config.from_dict(new_config)
                assert config.groups.merging == [
                    [part]
                    for part in sorted(set(config.detection.enabled_parts))
                ]

            def test_groups_or_none(self, merge_config_base):
                new_config = merge_config_base

                new_config["image"] = {"merging": {"method": "groups"}}
                config = Config.from_dict(new_config)
                assert config.groups.merging == []

                new_config["image"] = {"merging": {"method": "none"}}
                config = Config.from_dict(new_config)
                assert config.groups.merging == []

            # Safety
            def test_maintain_current_parts_if_made(self, merge_config_base):
                new_config = merge_config_base

                new_config["image"] = {"merging": {"method": "all"}}
                new_config["groups"] = {"merging": [["thing"]]}
                config = Config.from_dict(new_config)
                assert config.groups.merging == [["thing"]]
