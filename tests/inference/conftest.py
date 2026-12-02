"""Fixtures for the inference tests: tiny ONNX models built with onnx.helper
(no 72 MB model needed), isolated settings, and no warm session left over."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from profannotate.utils import settings

TOOLS = Path(__file__).resolve().parents[2] / "tools"


def build_model(
    path: Path,
    *,
    k: int = 19,
    nc: int = 1,
    nm: int = 32,
    anchors: int = 16,
    proto_size: int = 16,
    metadata: dict | None = None,
    drop_metadata: tuple[str, ...] = (),
    combined_channels: int | None = None,
    proto_channels: int | None = None,
    output_names: tuple[str, str] = ("combined", "proto"),
    outputs: str = "both",  # "both" | "combined" | "proto"
    input_shape: tuple = ("batch", 3, "height", "width"),
    detection: bool = True,
) -> Path:
    """A model with the bundled model's interface that returns constant
    heads: one confident person in the middle of the input (if `detection`),
    every keypoint confidence 0.9, a mask bias plane. Every contract field
    can be broken on purpose."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    channels = combined_channels if combined_channels is not None else 4 + nc + nm + 3 * k
    combined = np.zeros((1, channels, anchors), dtype=np.float32)
    combined[0, 0:4, :] = [[320.0], [320.0], [20.0], [20.0]]
    if detection and channels >= 4 + nc + nm:
        combined[0, 0:4, 0] = (320.0, 320.0, 200.0, 400.0)
        combined[0, 4, 0] = 0.9
        combined[0, 4 + nc, 0] = 4.0  # mask coefficient of the bias plane
        off = 4 + nc + nm
        for i in range(k):
            if off + 3 * i + 2 < channels:
                combined[0, off + 3 * i, 0] = 260.0 + 4 * i
                combined[0, off + 3 * i + 1, 0] = 200.0 + 8 * i
                combined[0, off + 3 * i + 2, 0] = 0.9
    pc = proto_channels if proto_channels is not None else nm
    proto = np.zeros((1, pc, proto_size, proto_size), dtype=np.float32)
    proto[0, 0] = 1.0

    nodes, graph_outputs, inits = [], [], []
    if outputs in ("both", "combined"):
        inits.append(numpy_helper.from_array(combined, "combined_value"))
        nodes.append(helper.make_node("Identity", ["combined_value"], [output_names[0]]))
        graph_outputs.append(
            helper.make_tensor_value_info(
                output_names[0], TensorProto.FLOAT, ["batch", channels, "anchors"]
            )
        )
    if outputs in ("both", "proto"):
        inits.append(numpy_helper.from_array(proto, "proto_value"))
        nodes.append(helper.make_node("Identity", ["proto_value"], [output_names[1]]))
        graph_outputs.append(
            helper.make_tensor_value_info(
                output_names[1], TensorProto.FLOAT, ["batch", pc, "mh", "mw"]
            )
        )
    graph = helper.make_graph(
        nodes,
        "dummy_pose_seg",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, list(input_shape))],
        graph_outputs,
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    meta = {"nc": str(nc), "nm": str(nm), "kpt_shape": json.dumps([k, 3]), "imgsz": "640"}
    meta.update(metadata or {})
    for key in drop_metadata:
        meta.pop(key, None)
    for key, value in meta.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(model, str(path))
    return path


@pytest.fixture
def dummy_model(tmp_path):
    """Factory: dummy_model(name="m.onnx", **build_model kwargs) -> Path."""

    def _make(name: str = "dummy.onnx", **kwargs) -> Path:
        return build_model(tmp_path / name, **kwargs)

    return _make


@pytest.fixture
def isolated_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.delenv("PROFANNOTATE_THREADS", raising=False)
    settings._forget_store()
    yield tmp_path
    settings._forget_store()


@pytest.fixture(autouse=True)
def _no_warm_engine():
    """Every test starts and ends without a shared session, and loading a
    model (which selects its keypoint schema) leaves the schema as it was."""
    from profannotate.config import skeleton
    from profannotate.core.inference import engine

    schema = skeleton.get_active_schema().name
    engine.release_shared_engine()
    yield
    engine.release_shared_engine()
    skeleton.set_active_schema(schema)


@pytest.fixture(scope="session")
def bench_tool():
    spec = importlib.util.spec_from_file_location("bench_inference", TOOLS / "bench_inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
