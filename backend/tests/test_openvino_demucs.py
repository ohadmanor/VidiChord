"""The OpenVINO htdemucs split, checked against demucs itself (no GPU needed).

A fake "compiled model" runs the exported part in torch, so these tests pin
the plumbing around it - padding, the STFT and masking kept in torch, the
order of the outputs - to demucs's own ``forward``.
"""

from __future__ import annotations

from fractions import Fraction

import pytest
import torch

demucs_htdemucs = pytest.importorskip("demucs.htdemucs")

from vidichord.stems import openvino_demucs as ovd  # noqa: E402


def _tiny_model():
    torch.manual_seed(0)
    model = demucs_htdemucs.HTDemucs(
        sources=["drums", "bass", "other", "vocals"],
        channels=8, t_layers=1, t_heads=2, segment=Fraction(1, 2), samplerate=44100,
    )
    return model.eval()


class _FakeCompiled:
    """Runs the exported part in torch, keyed the way OpenVINO keys outputs."""

    def __init__(self, model):
        self.core = ovd._core_module(model)

    def output(self, index):
        return ("out", index)

    def create_infer_request(self):
        core = self.core

        class Request:
            def infer(self, inputs):
                with torch.no_grad():
                    x, xt = core(torch.from_numpy(inputs[0]), torch.from_numpy(inputs[1]))
                return {("out", 0): x.numpy(), ("out", 1): xt.numpy()}

        return Request()


@pytest.mark.parametrize("seconds", [0.5, 0.3])  # a full segment, and a padded one
def test_split_forward_matches_demucs(seconds):
    model = _tiny_model()
    mix = torch.randn(1, 2, int(44100 * seconds)) * 0.1
    with torch.no_grad():
        expected = model(mix)
        patched = ovd._gpu_forward(model, _FakeCompiled(model))(mix)
    assert patched.shape == expected.shape
    assert torch.allclose(patched, expected, atol=1e-5)


def test_batches_run_one_at_a_time():
    model = _tiny_model()
    mix = torch.randn(2, 2, 22050) * 0.1
    with torch.no_grad():
        expected = model(mix)
        patched = ovd._gpu_forward(model, _FakeCompiled(model))(mix)
    assert torch.allclose(patched, expected, atol=1e-5)


def test_longer_than_a_segment_is_refused():
    model = _tiny_model()
    with pytest.raises(ValueError):
        ovd._gpu_forward(model, _FakeCompiled(model))(torch.zeros(1, 2, 44100))


def test_settings(monkeypatch):
    monkeypatch.delenv("VIDICHORD_DEMUCS_BACKEND", raising=False)
    monkeypatch.delenv("VIDICHORD_DEMUCS_PRECISION", raising=False)
    assert ovd.mode() == "auto" and ovd.precision() == "f16"
    monkeypatch.setenv("VIDICHORD_DEMUCS_BACKEND", "TORCH")
    assert ovd.mode() == "torch"
    monkeypatch.setenv("VIDICHORD_DEMUCS_BACKEND", "bogus")
    assert ovd.mode() == "auto"
    monkeypatch.setenv("VIDICHORD_DEMUCS_PRECISION", "f32")
    assert ovd.precision() == "f32"


@pytest.mark.parametrize("mode, device, available, expected", [
    ("auto", "cpu", True, True),
    ("auto", "cuda", True, False),     # CUDA is faster still
    ("auto", "cpu", False, False),
    ("torch", "cpu", True, False),
    ("openvino", "cuda", True, True),
    ("openvino", "cpu", False, False),
])
def test_when_the_gpu_is_used(monkeypatch, mode, device, available, expected):
    from vidichord.stems import demucs_engine

    monkeypatch.setenv("VIDICHORD_DEMUCS_BACKEND", mode)
    monkeypatch.setattr(ovd, "available", lambda: available)
    assert demucs_engine._openvino_wanted(device) is expected
