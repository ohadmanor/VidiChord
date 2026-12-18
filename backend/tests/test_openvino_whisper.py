"""The OpenVINO transcription path, against a fake pipeline (no GPU needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vidichord.lyrics import openvino_whisper as ov
from vidichord.lyrics import whisper_engine as we

SR = 16000


class FakePipeline:
    """Answers every piece with what ``script`` returns for its length."""

    def __init__(self, script):
        self.script = script
        self.calls: list[int] = []
        self.config = SimpleNamespace()

    def get_generation_config(self):
        return self.config

    def generate(self, samples, config):
        self.calls.append(len(samples))
        chunks, words = self.script(len(samples) / SR)
        return SimpleNamespace(
            chunks=[SimpleNamespace(start_ts=s, end_ts=e, text=t) for s, e, t in chunks],
            words=[SimpleNamespace(word=w, start_ts=s, end_ts=e) for w, s, e in words],
        )


@pytest.fixture
def fake(monkeypatch):
    def install(script):
        pipe = FakePipeline(script)
        monkeypatch.setattr(ov, "_pipeline", lambda source: pipe)
        return pipe
    return install


def test_pieces_without_vad_are_offset(fake):
    pipe = fake(lambda seconds: ([(0.5, 2.0, "one two")], [("one", 0.5, 1.0), ("two", 1.2, 2.0)]))
    done = []
    segments = ov.transcribe(np.zeros(40 * SR, np.float32), "large-v3-turbo", "he",
                             vad=None, on_piece=done.append)
    assert pipe.calls == [30 * SR, 10 * SR]
    assert [s.start for s in segments] == [0.5, 30.5]
    assert [w.start for w in segments[1].words] == [30.5, 31.2]
    assert done == [30.0, 40.0]
    assert pipe.config.language == "<|he|>" and pipe.config.num_beams == 1


def test_word_between_phrases_goes_to_the_nearest(fake):
    fake(lambda seconds: (
        [(0.0, 1.0, "a"), (3.0, 4.0, "b c")],
        [("a", 0.2, 0.8), ("b", 1.6, 2.0), ("c", 3.2, 3.8)],  # "b" sits in the gap
    ))
    segments = ov.transcribe(np.zeros(5 * SR, np.float32), "large-v3-turbo", "he", vad=None)
    assert [[w.word for w in s.words] for s in segments] == [["a", "b"], ["c"]]


def test_vad_times_map_back_to_the_recording(fake, monkeypatch):
    # Speech from 10 s to 12 s only: the piece starts at 0 on the speech
    # timeline, and its word must land back at 10.5 s.
    import faster_whisper.vad as vad

    monkeypatch.setattr(vad, "get_speech_timestamps",
                        lambda audio, options: [{"start": 10 * SR, "end": 12 * SR}])
    fake(lambda seconds: ([(0.5, 1.5, "hi")], [("hi", 0.5, 1.5)]))
    done = []
    segments = ov.transcribe(np.zeros(20 * SR, np.float32), "large-v3-turbo", "he",
                             vad=dict(we._VAD_PARAMETERS), on_piece=done.append)
    assert [(s.start, s.end) for s in segments] == [(10.5, 11.5)]
    assert done == [12.0]


def test_unmapped_model_raises():
    with pytest.raises(ValueError):
        ov.transcribe(np.zeros(SR, np.float32), "tiny", "he")


def test_engine_falls_back_to_cpu_when_the_gpu_fails(monkeypatch):
    monkeypatch.setenv("VIDICHORD_WHISPER_BACKEND", "openvino")
    monkeypatch.setattr(ov, "available", lambda: True)

    def broken(*args, **kwargs):
        raise RuntimeError("driver")

    monkeypatch.setattr(ov, "transcribe", broken)
    engine = we.WhisperEngine()
    assert engine._transcribe_openvino(np.zeros(SR, np.float32), "large-v3-turbo", "he",
                                       None, None, 1.0) is None


def test_engine_uses_the_gpu_when_asked(monkeypatch):
    monkeypatch.setenv("VIDICHORD_WHISPER_BACKEND", "openvino")
    monkeypatch.setattr(ov, "available", lambda: True)
    monkeypatch.setattr(ov, "transcribe", lambda *a, **k: [
        ov._Segment(1.0, 2.0, "hello", [ov._Word("hello", 1.0, 2.0)])])
    result = we.WhisperEngine()._transcribe_openvino(
        np.zeros(SR, np.float32), "large-v3-turbo", "en", None, None, 1.0)
    assert result.vocals_detected
    assert result.segments[0].words == [{"text": "hello", "start": 1.0, "end": 2.0}]


def test_not_requested_means_cpu(monkeypatch):
    monkeypatch.delenv("VIDICHORD_WHISPER_BACKEND", raising=False)
    assert we.WhisperEngine()._transcribe_openvino(
        np.zeros(SR, np.float32), "large-v3-turbo", "en", None, None, 1.0) is None


def test_prompt_conditions_the_first_piece_only(fake, monkeypatch):
    seen = []

    class Recording(FakePipeline):
        def get_generation_config(self):
            return SimpleNamespace()

        def generate(self, samples, config):
            seen.append(getattr(config, "initial_prompt", None))
            return super().generate(samples, config)

    pipe = Recording(lambda seconds: ([], []))
    monkeypatch.setattr(ov, "_pipeline", lambda source: pipe)
    ov.transcribe(np.zeros(70 * SR, np.float32), "large-v3-turbo", "he",
                  initial_prompt="first lines", vad=None)
    assert seen == ["first lines", None, None]
