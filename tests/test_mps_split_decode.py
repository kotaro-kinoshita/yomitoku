from contextlib import nullcontext
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from omegaconf import OmegaConf

import yomitoku.document_analyzer as document_analyzer_module
import yomitoku.ocr as ocr_module
import yomitoku.text_recognizer as text_recognizer_module
from yomitoku import TextDetector
from yomitoku.base import BaseModule
from yomitoku.configs import TextRecognizerPARSeqTinyDynwV5Config
from yomitoku.data.functions import load_image
from yomitoku.models.parseq import PARSeq
from yomitoku.text_recognizer import TextRecognizer


def _make_tiny_parseq_cfg():
    return OmegaConf.create(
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


def _make_tiny_parseq():
    torch.manual_seed(0)
    model = PARSeq(_make_tiny_parseq_cfg()).eval()
    model.tokenizer = SimpleNamespace(bos_id=10, eos_id=0, pad_id=11)
    return model


def _stub_recognizer_load(monkeypatch, model):
    cfg = OmegaConf.structured(TextRecognizerPARSeqTinyDynwV5Config)
    monkeypatch.setattr(BaseModule, "__init__", lambda self, **kwargs: None)

    def load(self, *args, **kwargs):
        self._cfg = cfg
        self.model = model

    monkeypatch.setattr(TextRecognizer, "load_model", load)


@pytest.mark.parametrize(
    "device,mps_available,cuda_available,opt_in,expected_active,expected_device",
    [
        ("mps", True, False, False, False, "mps"),
        ("mps", True, False, True, True, "mps"),
        ("mps", False, False, True, False, "cpu"),
        ("cpu", True, False, False, False, "cpu"),
        ("cpu", True, False, True, False, "cpu"),
        ("cuda", True, True, False, False, "cuda"),
        ("cuda", True, True, True, False, "cuda"),
    ],
)
def test_mps_split_decode_default_and_opt_in_placement(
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
    _stub_recognizer_load(monkeypatch, model)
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
        if opt_in:
            assert any("mps_split_decode" in r.message for r in caplog.records)
        else:
            assert not caplog.records


@pytest.mark.parametrize("bad_value", [None, 1, 0, "true", "false"])
def test_mps_split_decode_rejects_non_bool(monkeypatch, bad_value):
    model = Mock()
    _stub_recognizer_load(monkeypatch, model)
    rec = object.__new__(TextRecognizer)
    with pytest.raises(TypeError, match="mps_split_decode must be a bool"):
        TextRecognizer.__init__(rec, device="cpu", mps_split_decode=bad_value)


def test_mps_split_decode_disabled_with_infer_onnx(monkeypatch, caplog):
    model = Mock()
    model.mps_split_decode = False
    _stub_recognizer_load(monkeypatch, model)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    monkeypatch.setattr(text_recognizer_module.os.path, "exists", lambda _p: False)

    seen_in_export = {}

    def fake_convert_onnx(self, path_onnx):
        seen_in_export["mps_split_decode"] = self.model.mps_split_decode

    fake_onnx_model = Mock()
    fake_onnx_model.SerializeToString.return_value = b"fake-onnx"
    monkeypatch.setattr(TextRecognizer, "convert_onnx", fake_convert_onnx)
    monkeypatch.setattr(text_recognizer_module.onnx, "load", lambda _p: fake_onnx_model)
    monkeypatch.setattr(
        text_recognizer_module.onnxruntime,
        "InferenceSession",
        Mock(return_value=Mock()),
    )

    rec = object.__new__(TextRecognizer)
    with caplog.at_level("WARNING", logger="yomitoku.text_recognizer"):
        TextRecognizer.__init__(
            rec, device="mps", infer_onnx=True, mps_split_decode=True
        )

    assert rec.mps_split_decode is False
    assert rec.model is None
    assert seen_in_export == {"mps_split_decode": False}
    model.to.assert_not_called()
    model.encoder.to.assert_not_called()
    assert any("mps_split_decode" in r.message for r in caplog.records)


def test_configs_forward_mps_split_decode_to_text_recognizer(monkeypatch):
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    monkeypatch.setattr(ocr_module, "TextDetector", Mock(return_value=Mock()))
    monkeypatch.setattr(
        document_analyzer_module, "TextDetector", Mock(return_value=Mock())
    )
    monkeypatch.setattr(
        document_analyzer_module, "LayoutAnalyzer", Mock(return_value=Mock())
    )

    models = []
    cfg = OmegaConf.structured(TextRecognizerPARSeqTinyDynwV5Config)
    monkeypatch.setattr(BaseModule, "__init__", lambda self, **kwargs: None)

    def load(self, *args, **kwargs):
        self._cfg = cfg
        m = Mock()
        models.append(m)
        self.model = m

    monkeypatch.setattr(TextRecognizer, "load_model", load)

    ocr_default = ocr_module.OCR(device="mps")
    assert ocr_default.recognizer.mps_split_decode is False
    assert models[-1].mps_split_decode is False

    ocr_opt_in = ocr_module.OCR(
        configs={"text_recognizer": {"mps_split_decode": True}},
        device="mps",
    )
    assert ocr_opt_in.recognizer.mps_split_decode is True
    assert models[-1].mps_split_decode is True
    models[-1].to.assert_called_once_with("cpu")
    models[-1].encoder.to.assert_called_once_with(torch.device("mps"))

    analyzer = document_analyzer_module.DocumentAnalyzer(
        configs={"ocr": {"text_recognizer": {"mps_split_decode": True}}},
        device="mps",
    )
    assert analyzer.text_recognizer.mps_split_decode is True
    assert models[-1].mps_split_decode is True
    models[-1].to.assert_called_once_with("cpu")
    models[-1].encoder.to.assert_called_once_with(torch.device("mps"))


def test_parseq_encode_default_and_onnx_bypass_autocast(monkeypatch):
    model = _make_tiny_parseq()
    img = torch.randn(1, 3, 16, 32)

    def fail_autocast(*args, **kwargs):
        raise AssertionError("torch.autocast should not be called")

    monkeypatch.setattr(torch, "autocast", fail_autocast)

    with torch.inference_mode():
        # Default (mps_split_decode=False): direct encoder call, no autocast.
        out_default = model.encode(img)
        assert out_default.device == torch.device("cpu")
        assert out_default.dtype == torch.float32

        # ONNX export always bypasses split decode and autocast.
        model.mps_split_decode = True
        model.export_onnx = True
        out_onnx = model.encode(img)
        torch.testing.assert_close(out_onnx, out_default)

        # Non-MPS encoder ignores mps_split_decode instead of running CPU autocast.
        model.export_onnx = False
        out_cpu = model.encode(img)
        torch.testing.assert_close(out_cpu, out_default)


def test_parseq_encode_split_uses_mps_fp16_autocast_and_returns_cpu_fp32(monkeypatch):
    autocast_calls = []

    def fake_autocast(device_type, dtype=None, enabled=True):
        autocast_calls.append((device_type, dtype, enabled))
        return nullcontext()

    monkeypatch.setattr(torch, "autocast", fake_autocast)

    fake_mps = SimpleNamespace(type="mps")
    cpu_dev = torch.device("cpu")

    class FakeTensor:
        def __init__(self, device, dtype):
            self.device = device
            self.dtype = dtype
            self.to_calls = []

        def to(self, device=None, dtype=None):
            self.to_calls.append((device, dtype))
            return FakeTensor(
                device if device is not None else self.device,
                dtype if dtype is not None else self.dtype,
            )

    encoder_inputs = []

    class FakeModel:
        mps_split_decode = True
        export_onnx = False
        _encoder_device = fake_mps
        _device = cpu_dev

        def encoder(self, x):
            encoder_inputs.append(x)
            return FakeTensor(fake_mps, torch.float16)

    fake_model = FakeModel()

    # Input starting on CPU is moved to MPS, encoded under fp16 autocast, and returned on CPU in fp32.
    cpu_img = FakeTensor(cpu_dev, torch.float32)
    memory = PARSeq.encode(fake_model, cpu_img)
    assert cpu_img.to_calls == [(fake_mps, None)]
    assert encoder_inputs[-1].device == fake_mps
    assert autocast_calls == [("mps", torch.float16, True)]
    assert memory.device == cpu_dev
    assert memory.dtype == torch.float32

    # Input already on MPS skips redundant input .to().
    mps_img = FakeTensor(fake_mps, torch.float32)
    memory2 = PARSeq.encode(fake_model, mps_img)
    assert mps_img.to_calls == []
    assert encoder_inputs[-1] is mps_img
    assert memory2.device == cpu_dev
    assert memory2.dtype == torch.float32


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS is not available"
)
def test_mps_split_decode_device_and_precision_on_mps(monkeypatch):
    # Opt-in MPS split: encoder on MPS with fp16 autocast, decoder/head on CPU in fp32.
    model = _make_tiny_parseq()
    tiny_tokenizer = model.tokenizer
    _stub_recognizer_load(monkeypatch, model)
    rec = object.__new__(TextRecognizer)
    TextRecognizer.__init__(rec, device="mps", mps_split_decode=True)
    model.tokenizer = tiny_tokenizer

    assert rec.mps_split_decode is True
    assert model.mps_split_decode is True
    assert all(p.device.type == "mps" for p in model.encoder.parameters())
    assert all(p.device.type == "cpu" for p in model.decoder.parameters())
    assert all(p.device.type == "cpu" for p in model.head.parameters())
    assert all(p.device.type == "cpu" for p in model.text_embed.parameters())
    assert model.pos_queries.device.type == "cpu"

    observed = {}

    def hook(_module, _inputs, _output):
        observed["autocast_enabled"] = torch.is_autocast_enabled("mps")
        observed["autocast_dtype"] = torch.get_autocast_dtype("mps")

    handle = model.encoder.register_forward_hook(hook)
    try:
        cpu_img = torch.randn(2, 3, 16, 32)
        mps_img = cpu_img.to("mps")
        with torch.inference_mode():
            mem_from_mps = model.encode(mps_img)
            mem_from_cpu = model.encode(cpu_img)
            logits = model(mps_img)
    finally:
        handle.remove()

    assert observed == {
        "autocast_enabled": True,
        "autocast_dtype": torch.float16,
    }
    assert mem_from_mps.device.type == "cpu"
    assert mem_from_mps.dtype == torch.float32
    assert mem_from_cpu.device.type == "cpu"
    assert mem_from_cpu.dtype == torch.float32
    torch.testing.assert_close(mem_from_cpu, mem_from_mps)
    assert logits.device.type == "cpu"
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    # Default (mps_split_decode=False): entire model on MPS without autocast.
    default_model = _make_tiny_parseq()
    default_tiny_tokenizer = default_model.tokenizer
    _stub_recognizer_load(monkeypatch, default_model)
    default_rec = object.__new__(TextRecognizer)
    TextRecognizer.__init__(default_rec, device="mps")
    default_model.tokenizer = default_tiny_tokenizer

    assert default_rec.mps_split_decode is False
    assert default_model.mps_split_decode is False
    assert all(p.device.type == "mps" for p in default_model.parameters())

    default_observed = {}

    def default_hook(_module, _inputs, _output):
        default_observed["autocast_enabled"] = torch.is_autocast_enabled("mps")

    handle = default_model.encoder.register_forward_hook(default_hook)
    try:
        with torch.inference_mode():
            default_logits = default_model(mps_img)
    finally:
        handle.remove()

    assert default_observed == {"autocast_enabled": False}
    assert default_logits.device.type == "mps"
    assert default_logits.dtype == torch.float32
    assert isinstance(default_model.head, nn.Linear)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS is not available"
)
def test_mps_split_decode_matches_default_on_mps(monkeypatch):
    if os.environ.get("HF_HUB_OFFLINE") in {"1", "true", "True"}:
        # huggingface_hub >= 2.x raises LocalEntryNotFoundError on optional
        # config.json in offline mode unless loaded from a local snapshot dir.
        orig_load_model = BaseModule.load_model

        def offline_load_model(self, name, path_cfg, from_pretrained=True):
            if not from_pretrained:
                return orig_load_model(self, name, path_cfg, from_pretrained=False)
            default_cfg, Net = self.model_catalog.get(name)
            self._cfg = OmegaConf.structured(default_cfg)
            try:
                local_dir = snapshot_download(
                    self._cfg.hf_hub_repo, local_files_only=True
                )
            except LocalEntryNotFoundError:
                pytest.skip(f"Weights not cached offline: {self._cfg.hf_hub_repo}")
            self.model = Net.from_pretrained(local_dir, cfg=self._cfg)

        monkeypatch.setattr(BaseModule, "load_model", offline_load_model)

    img = load_image("tests/data/test.jpg")[0]
    points = TextDetector(device="cpu")(img)[0].points

    expected_cpu = TextRecognizer(device="cpu")(img, points)[0].contents
    default_mps = TextRecognizer(device="mps")
    assert default_mps.mps_split_decode is False
    expected_mps = default_mps(img, points)[0].contents

    split_mps = TextRecognizer(device="mps", mps_split_decode=True)
    assert split_mps.mps_split_decode is True
    actual = split_mps(img, points)[0].contents

    assert actual == expected_cpu
    assert actual == expected_mps
