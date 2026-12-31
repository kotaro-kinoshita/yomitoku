from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf

import yomitoku.document_analyzer as document_analyzer_module
import yomitoku.ocr as ocr_module
import yomitoku.text_recognizer as text_recognizer_module
from yomitoku.base import BaseModule
from yomitoku.configs import TextRecognizerPARSeqTinyDynwV5Config
from yomitoku.models.parseq import PARSeq
from yomitoku.text_recognizer import TextRecognizer


def _make_tiny_parseq():
    torch.manual_seed(0)
    cfg = OmegaConf.create(
        {
            "max_label_length": 6,
            "decode_ar": True,
            "refine_iters": 1,
            "num_tokens": 12,
            "data": {"img_size": [16, 32]},
            "encoder": {
                "patch_size": [4, 8],
                "embed_dim": 16,
                "depth": 1,
                "num_heads": 2,
                "mlp_ratio": 2,
            },
            "decoder": {
                "embed_dim": 16,
                "num_heads": 2,
                "mlp_ratio": 2,
                "depth": 1,
            },
        }
    )
    model = PARSeq(cfg).eval()
    model.tokenizer = SimpleNamespace(bos_id=10, eos_id=0, pad_id=11)
    return model


def _stub_load_model(monkeypatch, model_factory):
    cfg = OmegaConf.structured(TextRecognizerPARSeqTinyDynwV5Config)
    monkeypatch.setattr(BaseModule, "__init__", lambda self, **kwargs: None)

    def load(self, *args, **kwargs):
        self._cfg = cfg
        self.model = model_factory()

    monkeypatch.setattr(TextRecognizer, "load_model", load)


@pytest.mark.parametrize(
    "device,mps_available,cuda_available,opt_in,expected_active,expected_device",
    [
        ("mps", True, False, False, False, "mps"),
        ("mps", True, False, True, True, "mps"),
        ("mps", False, False, True, False, "cpu"),
        ("cpu", True, False, False, False, "cpu"),
        ("cpu", True, False, True, False, "cpu"),
        ("cuda", True, True, True, False, "cuda"),
    ],
)
def test_mps_split_decode_placement_and_fallback(
    monkeypatch,
    caplog,
    device,
    mps_available,
    cuda_available,
    opt_in,
    expected_active,
    expected_device,
):
    model = Mock()
    _stub_load_model(monkeypatch, lambda: model)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: mps_available)
    monkeypatch.setattr("torch.cuda.is_available", lambda: cuda_available)

    rec = object.__new__(TextRecognizer)
    with caplog.at_level("WARNING", logger="yomitoku.text_recognizer"):
        TextRecognizer.__init__(rec, device=device, mps_split_decode=opt_in)

    assert rec.device == torch.device(expected_device)
    assert rec.mps_split_decode is expected_active
    assert model.mps_split_decode is expected_active
    if expected_active:
        model.to.assert_called_once_with("cpu")
        model.encoder.to.assert_called_once_with(torch.device("mps"))
        assert not caplog.records
    else:
        model.to.assert_called_once_with(torch.device(expected_device))
        model.encoder.to.assert_not_called()
        assert bool(caplog.records) is opt_in


@pytest.mark.parametrize("bad_value", [None, 1, "false"])
def test_mps_split_decode_rejects_non_bool(monkeypatch, bad_value):
    _stub_load_model(monkeypatch, Mock)
    rec = object.__new__(TextRecognizer)
    with pytest.raises(TypeError, match="mps_split_decode must be a bool"):
        TextRecognizer.__init__(rec, device="cpu", mps_split_decode=bad_value)


def test_mps_split_decode_disabled_for_onnx(monkeypatch):
    model = Mock(mps_split_decode=False)
    _stub_load_model(monkeypatch, lambda: model)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    monkeypatch.setattr(text_recognizer_module.os.path, "exists", lambda _p: False)

    seen_in_export = {}

    def fake_export(self, _path):
        seen_in_export["mps_split_decode"] = self.model.mps_split_decode

    fake_onnx = Mock()
    fake_onnx.SerializeToString.return_value = b"onnx"
    monkeypatch.setattr(TextRecognizer, "convert_onnx", fake_export)
    monkeypatch.setattr(text_recognizer_module.onnx, "load", lambda _p: fake_onnx)
    monkeypatch.setattr(
        text_recognizer_module.onnxruntime,
        "InferenceSession",
        Mock(return_value=Mock()),
    )

    rec = object.__new__(TextRecognizer)
    TextRecognizer.__init__(rec, device="mps", infer_onnx=True, mps_split_decode=True)

    assert rec.mps_split_decode is False
    assert rec.model is None
    assert seen_in_export == {"mps_split_decode": False}
    model.to.assert_not_called()
    model.encoder.to.assert_not_called()


def test_configs_forward_mps_split_decode(monkeypatch):
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    monkeypatch.setattr(ocr_module, "TextDetector", Mock(return_value=Mock()))
    monkeypatch.setattr(
        document_analyzer_module, "TextDetector", Mock(return_value=Mock())
    )
    monkeypatch.setattr(
        document_analyzer_module, "LayoutAnalyzer", Mock(return_value=Mock())
    )
    _stub_load_model(monkeypatch, Mock)

    ocr = ocr_module.OCR(
        configs={"text_recognizer": {"mps_split_decode": True}}, device="mps"
    )
    analyzer = document_analyzer_module.DocumentAnalyzer(
        configs={"ocr": {"text_recognizer": {"mps_split_decode": True}}}, device="mps"
    )
    assert ocr.recognizer.mps_split_decode is True
    assert analyzer.text_recognizer.mps_split_decode is True


def test_parseq_encode_bypasses_autocast_when_inactive(monkeypatch):
    model = _make_tiny_parseq()
    img = torch.randn(1, 3, 16, 32)
    monkeypatch.setattr(
        torch,
        "autocast",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected autocast")),
    )

    with torch.inference_mode():
        out_default = model.encode(img)
        model.mps_split_decode = True
        model.export_onnx = True
        torch.testing.assert_close(model.encode(img), out_default)
        model.export_onnx = False
        torch.testing.assert_close(model.encode(img), out_default)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS is not available"
)
@pytest.mark.parametrize("opt_in", [False, True])
def test_mps_split_decode_runtime_device_and_precision(monkeypatch, opt_in):
    model = _make_tiny_parseq()
    tiny_tokenizer = model.tokenizer
    _stub_load_model(monkeypatch, lambda: model)
    rec = object.__new__(TextRecognizer)
    TextRecognizer.__init__(rec, device="mps", mps_split_decode=opt_in)
    model.tokenizer = tiny_tokenizer

    expected_decode_device = "cpu" if opt_in else "mps"
    assert rec.mps_split_decode is opt_in
    assert all(p.device.type == "mps" for p in model.encoder.parameters())
    assert all(
        p.device.type == expected_decode_device for p in model.decoder.parameters()
    )
    assert all(p.device.type == expected_decode_device for p in model.head.parameters())

    observed = {}

    def hook(_module, _inputs, _output):
        observed["autocast"] = torch.is_autocast_enabled("mps")
        observed["dtype"] = torch.get_autocast_dtype("mps")

    handle = model.encoder.register_forward_hook(hook)
    try:
        mps_img = torch.randn(2, 3, 16, 32, device="mps")
        with torch.inference_mode():
            memory = model.encode(mps_img)
            if opt_in:
                torch.testing.assert_close(model.encode(mps_img.cpu()), memory)
            logits = model(mps_img)
    finally:
        handle.remove()

    assert observed["autocast"] is opt_in
    if opt_in:
        assert observed["dtype"] == torch.float16
    assert memory.device.type == expected_decode_device
    assert memory.dtype == torch.float32
    assert logits.device.type == expected_decode_device
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
