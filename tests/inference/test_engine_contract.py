"""Model contract (plan 4.2, docs/MODEL_CONTRACT.md): engine.validate_contract
on good and broken dummy ONNX models, and the error the annotator sees."""

from __future__ import annotations

import numpy as np
import pytest

from profannotate.config import skeleton
from profannotate.core.inference.engine import (
    CONTRACT_HEADLINE,
    InferenceEngine,
    ModelContractError,
    model_info,
)
from profannotate.core.inference.postprocess import postprocess


def _problems(path) -> list[str]:
    eng = InferenceEngine(path, num_threads=1)
    with pytest.raises(ModelContractError) as info:
        eng.load()
    assert not eng.is_loaded, "a refused model leaves no session"
    assert str(info.value).startswith(CONTRACT_HEADLINE)
    return info.value.problems


def test_good_model_loads_runs_and_selects_its_schema(dummy_model) -> None:
    eng = InferenceEngine(dummy_model(k=19), num_threads=1)
    eng.load()
    try:
        assert eng.layout.keypoints == 19 and eng.layout.nc == 1 and eng.layout.nm == 32
        assert eng.layout.combined_name == "combined" and eng.layout.proto_name == "proto"
        assert skeleton.get_active_schema().count == 19
        out = eng.run(np.zeros((480, 640, 3), dtype=np.uint8))
        anns = postprocess(out, 640, 480)
        assert len(anns) == 1 and len(anns[0].keypoints) == 19
        assert all(k.visibility == 2 for k in anns[0].keypoints)
        assert anns[0].mask is not None
    finally:
        eng.unload()


def test_133_keypoint_model_selects_wholebody(dummy_model) -> None:
    eng = InferenceEngine(dummy_model(k=133), num_threads=1)
    eng.load()
    eng.unload()
    assert skeleton.get_active_schema().count == 133


def test_other_output_names_are_matched_by_rank(dummy_model) -> None:
    eng = InferenceEngine(dummy_model(output_names=("output0", "output1")), num_threads=1)
    eng.load()
    try:
        assert (eng.layout.combined_name, eng.layout.proto_name) == ("output0", "output1")
    finally:
        eng.unload()


def test_fixed_640_input_is_accepted(dummy_model) -> None:
    eng = InferenceEngine(dummy_model(input_shape=(1, 3, 640, 640)), num_threads=1)
    eng.load()
    eng.unload()


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"drop_metadata": ("kpt_shape",)}, "'kpt_shape' is missing"),
        ({"drop_metadata": ("nc",)}, "'nc' is missing"),
        ({"drop_metadata": ("nm",)}, "'nm' is missing"),
        ({"metadata": {"nc": "one"}}, "'nc' is not a whole number"),
        ({"metadata": {"kpt_shape": "[19, 2]"}}, "must be [K, 3]"),
        ({"metadata": {"kpt_shape": "nonsense"}}, "not a [K, 3] list"),
        ({"k": 7}, "no keypoint schema is registered for K=7"),
        ({"combined_channels": 100}, "need 4 + nc + nm + 3K = 94"),
        ({"proto_channels": 16}, "has 16 prototypes; nm is 32"),
        ({"outputs": "combined"}, "output 'proto'"),
        ({"outputs": "proto"}, "output 'combined'"),
        ({"input_shape": (1, 3, 320, 320)}, "fixed at 320x320"),
        ({"input_shape": (1, 1, "h", "w")}, "must have 3 channels"),
        ({"input_shape": ("batch", 3, 640)}, "must be [batch, 3, height, width]"),
    ],
)
def test_broken_models_are_refused_with_the_reason(dummy_model, kwargs, expected) -> None:
    problems = _problems(dummy_model(**kwargs))
    assert any(expected in p for p in problems), problems


def test_every_problem_is_listed(dummy_model) -> None:
    problems = _problems(dummy_model(k=7, proto_channels=8, drop_metadata=("nc",)))
    assert len(problems) >= 3
    assert any("'nc' is missing" in p for p in problems)
    assert any("K=7" in p for p in problems)
    assert any("prototypes" in p for p in problems)


def test_refused_model_keeps_the_active_schema(dummy_model) -> None:
    before = skeleton.get_active_schema().name
    _problems(dummy_model(k=19, combined_channels=99))
    assert skeleton.get_active_schema().name == before


def test_model_info_reports_the_contract(dummy_model) -> None:
    good = model_info(dummy_model("good.onnx"))
    assert good["contract"] == [] and good["keypoints"] == 19
    bad = model_info(dummy_model("bad.onnx", k=7))
    assert bad["contract"] and "K=7" in " ".join(bad["contract"])


def test_failure_message_points_at_settings(dummy_model) -> None:
    from profannotate.ui.controllers.inference_controller import failure_message

    try:
        InferenceEngine(dummy_model(k=7), num_threads=1).load()
    except ModelContractError as exc:
        text = failure_message(str(exc))
    assert "Settings → Model" in text and "MODEL_CONTRACT.md" in text and "K=7" in text
    assert failure_message("Model not found: /x.onnx").startswith("The model file is gone")
    assert "boom" in failure_message("boom")


@pytest.mark.slow
def test_bundled_model_meets_the_contract() -> None:
    from profannotate.config.constants import ONNX_MODEL_PATH

    if not ONNX_MODEL_PATH.exists():
        pytest.skip("bundled model not present")
    assert model_info(ONNX_MODEL_PATH)["contract"] == []
