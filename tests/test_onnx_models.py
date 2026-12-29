"""The committed .onnx models: right names and licences, sane outputs, same answers from both engines."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from roadwarden.onnx_models import OnnxClassifier, OnnxDetector

ENGINES = [e for e in ("onnxruntime", "openvino") if importlib.util.find_spec(e)]
W = Path("weights")
pytestmark = pytest.mark.skipif(not ENGINES, reason="no ONNX engine installed")


@pytest.fixture(scope="module")
def street():
    """A drawn scene: flat background with a car-like block. Enough to exercise boxes and scaling."""
    im = np.full((480, 854, 3), 120, np.uint8)
    im[250:400, 300:560] = (40, 40, 180)
    im[200:260, 350:510] = (60, 50, 50)
    for x in (350, 510):
        yy, xx = np.ogrid[:480, :854]
        im[(yy - 400) ** 2 + (xx - x) ** 2 < 900] = 15
    return im


@pytest.mark.parametrize("name,cls", [("dfine_s.onnx", "motorcycle"), ("plate_det.onnx", "plate")])
def test_detectors(name, cls, street):
    res = []
    for e in ENGINES:
        m = OnnxDetector(str(W / name), e)
        assert m.engine == e and cls in m.names.values() and m.meta["license"] == "Apache-2.0"
        d = m(street, 0.05)
        assert all(0 <= b[0] < b[2] <= 854 and 0 <= b[1] < b[3] <= 480 and 0.05 <= p <= 1 for _, b, p in d)
        assert [p for *_, p in d] == sorted((p for *_, p in d), reverse=True)
        assert {n for n, *_ in m(street, 0.01, {cls})} <= {cls}
        res.append(m(street, 0.3))
    if len(res) == 2:
        assert len(res[0]) == len(res[1])
        for a, b in zip(*res):
            assert a[0] == b[0] and np.allclose(a[1], b[1], atol=4)


def test_helmet_classifier_gives_probabilities():
    crops = [np.random.default_rng(i).integers(0, 255, (128, 128, 3), np.uint8) for i in range(3)]
    out = [OnnxClassifier(str(W / "helmet_cls.onnx"), e)(crops) for e in ENGINES]
    for p in out:
        assert p.shape == (3, 2) and np.allclose(p.sum(1), 1, atol=1e-3)
    assert np.allclose(out[0], out[-1], atol=0.05)


def test_wrong_backend_or_missing_file_is_explained():
    with pytest.raises(SystemExit, match="not found"):
        OnnxDetector("weights/nope.onnx")
    with pytest.raises(SystemExit, match="pytorch"):
        OnnxDetector(str(W / "dfine_s.onnx"), "pytorch")
