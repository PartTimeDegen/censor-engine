import pytest
from pydantic import ValidationError

from censor_engine.libraries.registries import AIModelRegistry
from censor_engine.models.enums import PartState
from censor_engine.models.libraries.configs._constants import DEFAULT_MASK
from censor_engine.models.libraries.configs.settings._detection import (
    DetectionSettings,
    PartSettings,
)
from censor_engine.models.libraries.configs.settings.schemas import Margins
from censor_engine.structs.censors import Censor


class TestPartSettings:
    def test_initiate(self):
        PartSettings()

    class TestFields:
        class TestMask:
            def test_baseline(self):
                assert PartSettings().mask == DEFAULT_MASK

        class TestMinimumScore:
            def test_baseline(self):
                assert PartSettings().minimum_score == 0.0

            def test_custom(self):
                assert PartSettings(minimum_score=0.5).minimum_score == 0.5

            def test_over_limit(self):
                with pytest.raises(ValidationError):
                    PartSettings(minimum_score=1.1)

            def test_under_limit(self):
                with pytest.raises(ValidationError):
                    PartSettings(minimum_score=-0.1)

        class TestState:
            def test_baseline(self):
                assert PartSettings().state == PartState.UNPROTECTED

            def test_custom(self):
                for part in PartState:
                    assert PartSettings(state=str(part.name)).state == part  # type: ignore

            def test_missing_state(self):
                with pytest.raises(AttributeError):
                    PartSettings(state="doesn't exist").state  # type: ignore

        class TestFade:
            def test_baseline(self):
                assert PartSettings().fade == 0.0

            def test_custom(self):
                assert PartSettings(fade=0.5).fade == 0.5

            def test_over_limit(self):
                with pytest.raises(ValidationError):
                    PartSettings(fade=1.1)

            def test_under_limit(self):
                with pytest.raises(ValidationError):
                    PartSettings(fade=-0.1)

        class TestUseGlobalArea:
            def test_baseline(self):
                assert PartSettings().use_global_area

            def test_false(self):
                assert not PartSettings(use_global_area=False).use_global_area

        class TestCensors:
            def test_baseline(self):
                ps = PartSettings(censors=[{"effect": "blur"}])
                assert ps.censors == [Censor(effect="blur")]

        class TestMargins:
            def test_baseline(self):
                ps = PartSettings()
                assert isinstance(ps.margins, Margins)
                assert ps.margins == Margins()

            def test_float(self):
                ps = PartSettings(margins=0.2)
                assert isinstance(ps.margins, Margins)
                assert ps.margins == Margins(width=0.2, height=0.2)

            def test_int(self):
                ps = PartSettings(margins=1)
                assert isinstance(ps.margins, Margins)
                assert ps.margins == Margins(width=1.0, height=1.0)

            def test_dict(self):
                ps = PartSettings(margins={"width": 0.2, "height": 0.2})
                assert isinstance(ps.margins, Margins)
                assert ps.margins == Margins(width=0.2, height=0.2)

        class TestTrackingMargins:
            def test_baseline(self):
                ps = PartSettings()
                assert isinstance(ps.tracking_margin, Margins)
                assert ps.tracking_margin == Margins()

            def test_float(self):
                ps = PartSettings(tracking_margin=0.2)
                assert isinstance(ps.tracking_margin, Margins)
                assert ps.tracking_margin == Margins(width=0.2, height=0.2)

            def test_int(self):
                ps = PartSettings(tracking_margin=1)
                assert isinstance(ps.tracking_margin, Margins)
                assert ps.tracking_margin == Margins(width=1.0, height=1.0)

            def test_dict(self):
                ps = PartSettings(
                    tracking_margin={"width": 0.2, "height": 0.2}
                )
                assert isinstance(ps.tracking_margin, Margins)
                assert ps.tracking_margin == Margins(width=0.2, height=0.2)


class TestDetectionSettings:
    def test_initiate(self):
        DetectionSettings()

    class TestEnabledParts:
        def test_baseline(self):
            ds = DetectionSettings(enabled_parts=["FEMALE_FACE"])
            assert ds.enabled_parts == ["FEMALE_FACE"]

        def test_no_enabled_parts(self):
            ds = DetectionSettings()
            assert (
                ds.enabled_parts
                == AIModelRegistry.get(
                    "NUDENET"
                ).get_formatted_model_classifiers()
            )

        def test_model_wide_parts(self):
            ds = DetectionSettings(
                enabled_parts=[
                    "nudenet",
                    "nevermore",
                    "humanparse_hair",
                    "YOLOSEG_PERSON",
                ]
            )
            assert sorted(ds.enabled_parts) == sorted(
                AIModelRegistry.get(
                    "NUDENET"
                ).get_formatted_model_classifiers()
                + AIModelRegistry.get(
                    "NEVERMORE"
                ).get_formatted_model_classifiers()
                + ["HUMANPARSE_HAIR", "YOLOSEG_PERSON"]
            ), ds.enabled_parts

        def test_models_all(self):
            all_models = [
                model.get_formatted_model_classifiers()
                for model in AIModelRegistry.get_all().values()
            ]

            all_models = sorted(
                [item for sublist in all_models for item in sublist]
            )

            ds = DetectionSettings(enabled_parts=["all"])
            assert sorted(ds.enabled_parts) == all_models

            ds = DetectionSettings(enabled_parts="all")
            assert sorted(ds.enabled_parts) == all_models

        def test_check_labels_exist(self):
            DetectionSettings(enabled_parts=["YOLOSEG_PERSON"])
            DetectionSettings(enabled_parts=["YOLOSEG_PERSON_MASK"])
            DetectionSettings(enabled_parts=["INFERRED_SKIN"])
            with pytest.raises(ValueError):
                DetectionSettings(enabled_parts=["thing"])

    class TestDefaultSettings:
        def test_baseline(self):
            ds = DetectionSettings(
                default_settings={
                    "mask": "Circle",
                    "state": "protected",
                    "fade": 0.5,
                }  # type: ignore
            )
            assert ds.default_settings.mask == "CIRCLE"
            assert ds.default_settings.state == PartState.PROTECTED
            assert ds.default_settings.fade == 0.5

    class TestParts:
        def test_baseline(self):
            ds = DetectionSettings(
                enabled_parts=["Thing"],
                part_settings={
                    "Thing": {
                        "mask": "Circle",
                        "state": "protected",
                        "fade": 0.5,
                    }
                },  # type: ignore
            )
            assert len(ds.part_settings) == 1
            assert ds.part_settings["THING"].mask == "CIRCLE"
            assert ds.part_settings["THING"].state == PartState.PROTECTED
            assert ds.part_settings["THING"].fade == 0.5

        def test_default_enabled_parts(self):
            ds = DetectionSettings()
            assert len(ds.part_settings) == 18

        def test_missing_enabled_parts(self):
            ds = DetectionSettings(enabled_parts=[])
            assert len(ds.part_settings) == 0

        def test_defaults(self):
            ds = DetectionSettings(
                enabled_parts=["Thing"],
                part_settings={"Thing": {}},  # type: ignore
            )
            assert len(ds.part_settings) == 1
            assert ds.part_settings["THING"].mask == DEFAULT_MASK
            assert ds.part_settings["THING"].state == PartState.UNPROTECTED
            assert ds.part_settings["THING"].fade == 0.0

        def test_empty(self):
            ds = DetectionSettings(part_settings={})  # type: ignore
            assert len(ds.part_settings) == 18

        def test_multiple_parts(self):
            ds = DetectionSettings(
                enabled_parts=["Thing", "Thing2"],
                part_settings={
                    "Thing": {
                        "mask": "Circle",
                        "state": "protected",
                        "fade": 0.5,
                    },
                    "Thing2": {},
                },  # type: ignore
            )
            assert len(ds.part_settings) == 2
            assert ds.part_settings["THING"].mask == "CIRCLE"
            assert ds.part_settings["THING"].state == PartState.PROTECTED
            assert ds.part_settings["THING"].fade == 0.5
            assert ds.part_settings["THING2"].mask == DEFAULT_MASK
            assert ds.part_settings["THING2"].state == PartState.UNPROTECTED
            assert ds.part_settings["THING2"].fade == 0.0
