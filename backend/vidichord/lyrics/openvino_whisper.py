"""Whisper on an Intel GPU, through OpenVINO GenAI.

CTranslate2, which faster-whisper runs on, has no Intel GPU backend, and
PyTorch's needs a discrete Arc card. OpenVINO GenAI's ``WhisperPipeline`` runs
the same models on the integrated graphics of a Core Ultra laptop, where the
encoder - most of the work - is several times faster than on the CPU cores.

Only transcription moves here. Language detection and forced alignment stay
on faster-whisper's small CPU model: they cost seconds, and alignment needs
faster-whisper's own cross-attention API.

The pipeline is fed what faster-whisper's VAD would have fed its own decoder:
Silero finds the singing, the speech is packed into pieces of at most one
30-second window, and every word time is mapped back onto the recording.
Each piece then starts where the singing does, instead of Whisper stretching
the first word of a window back over the instrumental before it, and the
pieces double as progress steps.

Opt-in: ``VIDICHORD_WHISPER_BACKEND=openvino``. Models are OpenVINO IR
folders, by Hugging Face repo id or local path; see :data:`MODELS`.

Measured 2026-12-17 on a Core Ultra 7 265U, three Hebrew songs, separated
vocals, ivrit-ai's model on both sides: 18.9 / 40.7 / 31.4 s on the GPU against
57.0 / 91.9 / 72.7 s on the CPU. It heard 115 / 160 / 186 of the lyric words
where the CPU heard 123 / 166 / 189 - stage 2 force-aligns the rest - and word
starts both heard agreed within 0.3 s for 85 / 84 / 93% of them (median 0.02
s). Not the default: the Hebrew model is a community export, and the CPU hears
a few more words.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from importlib.util import find_spec
from typing import Any, Callable

#: Whisper's fixed input rate.
_SAMPLE_RATE = 16000

#: Longest piece handed to the pipeline in one call: one encoder window.
_PIECE_SECONDS = 30.0


def device() -> str:
    """The OpenVINO device to run on: ``VIDICHORD_OPENVINO_DEVICE``, default GPU."""
    return os.environ.get("VIDICHORD_OPENVINO_DEVICE", "").strip() or "GPU"


def requested() -> bool:
    """Whether the user asked for this backend."""
    return os.environ.get("VIDICHORD_WHISPER_BACKEND", "").strip().lower() == "openvino"


#: OpenVINO IR builds of the models :mod:`.whisper_engine` would load, keyed
#: by that model's name. The general one is Intel's own export; the Hebrew one
#: is a community export of ivrit-ai's model (``optimum-cli export openvino
#: --weight-format int8``) - override it with a folder you exported yourself.
MODELS = {
    "large-v3-turbo": ("VIDICHORD_OPENVINO_MODEL", "OpenVINO/whisper-large-v3-turbo-int8-ov"),
    "ivrit-ai/whisper-large-v3-turbo-ct2": (
        "VIDICHORD_OPENVINO_HEBREW_MODEL",
        "shtarty/ivrit-whisper-large-v3-turbo-ov-int8",
    ),
}

_AVAILABLE: bool | None = None
_PIPELINES: dict[str, Any] = {}
_LOCK = threading.Lock()


def available() -> bool:
    """Whether OpenVINO GenAI is installed and sees :func:`device`. Checked once."""
    global _AVAILABLE
    if _AVAILABLE is None:
        _AVAILABLE = False
        if find_spec("openvino_genai") is not None:
            try:
                import openvino as ov

                wanted = device().split(".")[0]
                _AVAILABLE = any(d.split(".")[0] == wanted for d in ov.Core().available_devices)
            except Exception:  # a broken driver must not stop the CPU path
                _AVAILABLE = False
    return _AVAILABLE


def model_source(model_name: str) -> str | None:
    """The IR folder or repo for a faster-whisper model name, or None if unmapped."""
    entry = MODELS.get(model_name)
    if entry is None:
        return None
    env, default = entry
    return os.environ.get(env, "").strip() or default


def _cache_dir() -> str:
    """Where compiled GPU kernels are kept: the first load takes ~25 s, later ones ~7 s."""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache")
    path = os.path.join(base, "VidiChord", "openvino_cache")
    os.makedirs(path, exist_ok=True)
    return path


def _pipeline(source: str):
    """The pipeline for a model folder or repo id, built once per process."""
    with _LOCK:
        pipe = _PIPELINES.get(source)
        if pipe is not None:
            return pipe
        import openvino_genai

        path = source
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(source)
        pipe = openvino_genai.WhisperPipeline(
            path, device(), word_timestamps=True, CACHE_DIR=_cache_dir()
        )
        # One large model resident at a time, as whisper_engine keeps it.
        _PIPELINES.clear()
        _PIPELINES[source] = pipe
        return pipe


@dataclass
class _Word:
    word: str
    start: float
    end: float


@dataclass
class _Segment:
    """Shaped like a faster-whisper segment, for ``_collect_segments``."""

    start: float
    end: float
    text: str
    words: list[_Word] = field(default_factory=list)


def _pieces(audio, vad: dict | None):
    """Speech pieces of at most one window, and a map back to the recording.

    Returns ``(pieces, ts_map)``: ``pieces`` is a list of ``(offset, samples)``
    on the speech-only timeline, ``ts_map`` a faster-whisper
    ``SpeechTimestampsMap`` (None without VAD, when the timelines coincide).
    """
    import numpy as np

    if vad is None:
        span = int(_PIECE_SECONDS * _SAMPLE_RATE)
        return [(i / _SAMPLE_RATE, audio[i:i + span]) for i in range(0, len(audio), span)], None

    from faster_whisper.vad import (
        SpeechTimestampsMap,
        VadOptions,
        collect_chunks,
        get_speech_timestamps,
    )

    options = VadOptions(**{**vad, "max_speech_duration_s": _PIECE_SECONDS})
    speech = get_speech_timestamps(audio, options)
    if not speech:
        return [], None
    chunks, metadata = collect_chunks(audio, speech, max_duration=_PIECE_SECONDS)
    pieces = [(meta["offset"], np.asarray(chunk, dtype=np.float32))
              for chunk, meta in zip(chunks, metadata) if len(chunk)]
    return pieces, SpeechTimestampsMap(speech, _SAMPLE_RATE)


def transcribe(
    audio,
    model_name: str,
    language: str | None,
    initial_prompt: str | None = None,
    vad: dict | None = None,
    on_piece: Callable[[float], None] | None = None,
) -> list[_Segment]:
    """Transcribe a 16 kHz waveform; segments carry word times on its timeline.

    ``vad`` is faster-whisper's ``vad_parameters`` dict, or None to decode
    everything. ``on_piece`` is called after each piece with how far into the
    recording decoding has got, in seconds. Raises if ``model_name`` has no
    OpenVINO build.
    """
    source = model_source(model_name)
    if source is None:
        raise ValueError(f"no OpenVINO build of {model_name!r}")
    pipe = _pipeline(source)

    def configured(prompt: str | None):
        config = pipe.get_generation_config()
        config.task = "transcribe"
        config.return_timestamps = True
        config.word_timestamps = True
        # Greedy: beam search on fp16 GPUs without XMX engines (Core Ultra U)
        # is reported to loop, and the transcript is a timing reference anyway.
        config.num_beams = 1
        if language:
            config.language = f"<|{language}|>"
        if prompt:
            config.initial_prompt = prompt[:1000]
        return config

    # The prompt conditions the first piece only, as faster-whisper's does
    # with condition_on_previous_text off: given to every piece, the opening
    # lines of the lyrics would be pressed onto every passage of the song.
    first, rest = configured(initial_prompt), configured(None)

    pieces, ts_map = _pieces(audio, vad)
    segments: list[_Segment] = []
    for number, (offset, samples) in enumerate(pieces):
        result = pipe.generate(samples.tolist(), first if number == 0 else rest)
        words = [(w.word, offset + w.start_ts, offset + w.end_ts) for w in (result.words or [])
                 if w.word.strip()]
        chunks = [(offset + c.start_ts, offset + c.end_ts, c.text.strip())
                  for c in (result.chunks or [])]
        # Word and phrase times come from different heads and disagree at the
        # edges: a word can sit in the gap between two phrases. Each goes to
        # the nearest phrase, so none is lost.
        owned: list[list[_Word]] = [[] for _ in chunks]
        for text, s, e in words:
            middle = (s + e) / 2
            nearest = min(range(len(chunks)), default=None,
                          key=lambda i: max(chunks[i][0] - middle, middle - chunks[i][1], 0.0))
            if nearest is not None:
                owned[nearest].append(_Word(text, s, e))
        for (start, end, text), mine in zip(chunks, owned):
            segments.append(_Segment(start, end, text, mine))
        if not chunks and words:
            segments.append(_Segment(words[0][1], words[-1][2],
                                     " ".join(w[0].strip() for w in words),
                                     [_Word(text, s, e) for text, s, e in words]))
        if on_piece:
            done = offset + len(samples) / _SAMPLE_RATE
            on_piece(ts_map.get_original_time(done, is_end=True) if ts_map else done)

    if ts_map is not None:
        for segment in segments:
            for word in segment.words:
                index = ts_map.get_chunk_index((word.start + word.end) / 2)
                word.start = ts_map.get_original_time(word.start, index)
                word.end = ts_map.get_original_time(word.end, index)
            if segment.words:
                segment.start, segment.end = segment.words[0].start, segment.words[-1].end
            else:
                segment.start = ts_map.get_original_time(segment.start)
                segment.end = ts_map.get_original_time(segment.end, is_end=True)
    return [s for s in segments if s.text]
