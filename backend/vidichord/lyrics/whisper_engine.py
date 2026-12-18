"""faster-whisper wrapper with one-shot language detection.

The old implementation transcribed a Hebrew song twice: once end-to-end with
``large-v3``, then again with the Hebrew-tuned model once the first pass
revealed the language. Transcription is the slowest thing the pipeline does, so
here a small model identifies the language first and only the right large model
is ever run over the full audio.

Its progress messages are matched, to be reworded for the app, in
frontend/src/app/components/run-progress/run-progress.model.ts - keep the
two in step.
"""

from __future__ import annotations

import os
import sys
import threading
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

#: Small model used purely to identify the language.
#:
#: Not "tiny": on a 1970 Hebrew recording tiny never once ranked Hebrew first
#: across the whole song, scattering its votes over English, Spanish, Catalan
#: and Greek, and the song was transcribed as Spanish gibberish - which then
#: found no lyrics and stopped the run. "small" reads the same track as Hebrew
#: at 3.39 against 0.32 for its nearest rival. It costs about six seconds
#: against tiny's one, next to a transcription measured in minutes, and a
#: wrong answer here wastes all of that on the wrong model.
DETECTION_MODEL = "small"

#: Hebrew is served by a community model tuned on Hebrew speech; everything
#: else uses large-v3-turbo. Turbo keeps large-v3's encoder but has 4 decoder
#: layers instead of 32, which makes it several times faster on CPU for a
#: barely measurable accuracy cost - and the transcript is only a timing
#: reference here, so that trade is free.
HEBREW_MODEL = "ivrit-ai/whisper-large-v3-turbo-ct2"
DEFAULT_MODEL = "large-v3-turbo"

#: Seconds of audio to inspect when detecting the language.
DETECTION_WINDOW = 30.0

#: Where those windows start, in seconds. Songs open with an instrumental
#: intro often enough that reading only the first window is a coin flip: on a
#: Hebrew test track it scored Hebrew at 0.17, barely ahead of Greek at 0.16,
#: and the loser won often enough to send the whole song to the wrong model.
#: Sampling across the track finds the singing wherever it starts.
DETECTION_OFFSETS = (0.0, 30.0, 60.0, 90.0, 120.0)

#: Whisper's fixed input rate.
_SAMPLE_RATE = 16000

_DEVICE = os.environ.get("VIDICHORD_WHISPER_DEVICE", "cpu")
_COMPUTE_TYPE = os.environ.get("VIDICHORD_WHISPER_COMPUTE", "int8")

#: Overrides model selection entirely. Useful on modest hardware, and for
#: tests, where "tiny" avoids a multi-gigabyte download.
_MODEL_ENV = os.environ.get("VIDICHORD_WHISPER_MODEL") or None


from ..config import int_env

#: ctranslate2 runs on 4 CPU threads unless told otherwise, which leaves most
#: of a modern laptop idle during the slowest step of the whole pipeline.
_CPU_THREADS = int_env("VIDICHORD_WHISPER_THREADS", max(4, (os.cpu_count() or 8) - 2))

#: Greedy decoding. Whisper's default beam of 5 buys a slightly better
#: transcript for ~3x the decode time, but the words are replaced by official
#: lyrics anyway - only the timings survive, and those don't need a beam.
_BEAM_SIZE = int_env("VIDICHORD_WHISPER_BEAM", 1)

#: 30-second windows decoded per batch; 1 means sequential decoding.
#: Off by default: ctranslate2's batched encoder overflows its worker
#: threads' stack on Windows CPU builds (a hard crash, not an exception).
#: Seen on 4.8 and again on 4.9.2, where a 90 s clip survives batches of 8
#: but every full song does not, and KMP_STACKSIZE does not help.
#: Worth enabling on CUDA, where batching is a large win and the crash was
#: not observed.
_BATCH_SIZE = int_env("VIDICHORD_WHISPER_BATCH", 1)

#: Escape hatch: VIDICHORD_WHISPER_VAD=0 transcribes everything, for the
#: rare mix whose vocals Silero misses even at the gentle threshold below.
_USE_VAD = int_env("VIDICHORD_WHISPER_VAD", 1, minimum=0) > 0

#: Silero's defaults are tuned for speech; sung vocals sitting low in a mix
#: score under its 0.5 threshold and whole outros vanish from the transcript.
#: Detect gently, pad generously.
_VAD_PARAMETERS = {
    "threshold": 0.3,
    "min_silence_duration_ms": 1000,
    "speech_pad_ms": 600,
}

#: Seconds of silence around a suspected hallucination that make faster-whisper
#: skip it and look again (needs word timestamps, which are always on here).
_HALLUCINATION_SILENCE = 2.0

#: Longest window ``align`` accepts: one pass of Whisper's encoder.
ALIGN_WINDOW = 30.0
#: Windows ``align`` encodes in one call.
_ALIGN_BATCH = 4


def _align_model() -> str:
    """The model that times known words: ``VIDICHORD_ALIGN_MODEL``, else the detector.

    Alignment asks where words are, not what they are, and the small detector
    model answers that as well as the large ones: on a Hebrew song its word
    starts matched the large ivrit-ai model's to the centisecond, all within
    0.3 s, in under half the time. It is usually loaded already, for language
    detection.
    """
    return os.environ.get("VIDICHORD_ALIGN_MODEL", "").strip() or DETECTION_MODEL


#: ``(message, fraction=None)``: the fraction is how far through the recording
#: decoding has got, from 0 to 1, when that is known.
ProgressFn = Callable[..., None]


@dataclass
class Segment:
    """One transcribed phrase."""

    start: float
    end: float
    text: str
    words: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "words": self.words,
        }


def _window_votes(language: str, probability: float, rest: list) -> list[tuple[str, float]]:
    """The (language, weight) votes one detection window casts.

    faster-whisper returns the whole probability distribution alongside its
    pick, but has spelled it as both a mapping and a list of pairs across
    releases - and older ones do not return it at all. Whichever arrives, the
    full distribution is worth far more than the winner alone; the winner is
    the fallback for versions that offer nothing else.
    """
    distribution = rest[0] if rest else None
    if isinstance(distribution, dict):
        return list(distribution.items())
    if isinstance(distribution, (list, tuple)):
        pairs = [item for item in distribution if isinstance(item, (list, tuple)) and len(item) == 2]
        if pairs:
            return [(str(name), float(weight)) for name, weight in pairs]
    return [(language, probability)]


@dataclass
class Transcript:
    language: str
    segments: list[Segment]
    #: False when the VAD pass heard no vocals anywhere in the track - the
    #: strongest signal this engine has that a song is instrumental. The
    #: segments may still hold text in that case: the no-VAD fallback decodes
    #: the whole file, and Whisper pointed at pure music tends to hallucinate.
    vocals_detected: bool = True

    @property
    def text(self) -> str:
        return "\n".join(segment.text for segment in self.segments if segment.text)

    def as_dicts(self) -> list[dict[str, Any]]:
        return [segment.as_dict() for segment in self.segments]


def model_for_language(language: str | None) -> str:
    return HEBREW_MODEL if language == "he" else DEFAULT_MODEL


def _collect_segments(
    raw_segments, on_progress: ProgressFn | None, duration: float = 0.0
) -> list[Segment]:
    """Drain the decoder's lazy generator - this is where the minutes go.

    Progress is reported every few phrases with how far through the recording
    decoding has got, as a fraction of ``duration`` when that is known: the
    segments' end times are on the original timeline even with the voice
    filter on, so the fraction is a true one.
    """
    segments: list[Segment] = []
    for raw in raw_segments:
        words = [
            {"text": word.word.strip(), "start": word.start, "end": word.end}
            for word in (getattr(raw, "words", None) or [])
            if word.word.strip()
        ]
        segments.append(
            Segment(start=raw.start, end=raw.end, text=raw.text.strip(), words=words)
        )
        if on_progress and len(segments) % 3 == 0:
            minutes, seconds = divmod(int(raw.end), 60)
            fraction = min(1.0, raw.end / duration) if duration > 0 else None
            on_progress(f"Transcribing audio... ({minutes}:{seconds:02d} done)", fraction)
    return segments


def _decoded(audio):
    """The 16 kHz mono waveform Whisper reads, decoding ``audio`` if it is a path."""
    if isinstance(audio, (str, os.PathLike)):
        from faster_whisper.audio import decode_audio

        return decode_audio(str(audio), sampling_rate=_SAMPLE_RATE)
    return audio


_SHARED_MODELS: dict[str, Any] = {}
_SHARED_LOCK = threading.Lock()


class WhisperEngine:
    """Loads faster-whisper models on demand and keeps the last one warm."""

    def __init__(self, model_override: str | None = None) -> None:
        #: Forces a specific model regardless of detected language.
        self.model_override = model_override or _MODEL_ENV
        self._models = _SHARED_MODELS

    def _load(self, name: str):
        with _SHARED_LOCK:
            model = self._models.get(name)
            if model is not None:
                return model

            from faster_whisper import WhisperModel

            model = WhisperModel(
                name, device=_DEVICE, compute_type=_COMPUTE_TYPE, cpu_threads=_CPU_THREADS
            )
            # Keep the detector plus at most one large model resident.
            for cached in list(self._models):
                if cached != DETECTION_MODEL:
                    del self._models[cached]
            self._models[name] = model
            return model

    def detect_language(self, audio) -> str:
        """Identify the sung language by sampling across the track.

        ``audio`` is a file path, or the 16 kHz mono waveform already decoded
        from one.

        Runs on a small model over short windows, so it costs seconds rather
        than the minutes a full transcription takes.

        Each window votes with its own confidence and the votes are summed, so
        a language that scores moderately wherever there is singing beats one
        that scores highly on a single unrepresentative window. On the Hebrew
        test track that is the difference between Hebrew (0.17 + 0.68 + 0.50)
        and the Arabic its instrumental passage reads as (0.76).

        Every window contributes its whole distribution, not just the language
        that topped it. Music is noisy enough that the right answer often sits
        second or third in any one window while still being the only language
        present in all of them, and counting winners alone throws that away -
        it hands the song to whichever wrong language happened to spike.
        """
        model = self._load(DETECTION_MODEL)

        try:
            waveform = _decoded(audio)
            span = int(DETECTION_WINDOW * _SAMPLE_RATE)

            scores: dict[str, float] = {}
            for offset in DETECTION_OFFSETS:
                window = waveform[int(offset * _SAMPLE_RATE):][:span]
                # A part-window at the end of a short track still carries a
                # usable reading; a sliver does not.
                if len(window) < span // 2:
                    break
                language, probability, *rest = model.detect_language(window)
                for name, weight in _window_votes(language, probability, rest):
                    scores[name] = scores.get(name, 0.0) + weight

            if scores:
                return max(scores, key=lambda name: scores[name])
        except Exception:
            # Signatures differ across faster-whisper releases. Say so rather
            # than failing over in silence: the fallback reads the language off
            # a whole-file pass by the detection model, which is a weaker
            # signal, and a wrong answer here costs a full transcription by the
            # wrong model.
            traceback.print_exc()

        _segments, info = model.transcribe(audio, without_timestamps=True)
        return info.language

    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        initial_prompt: str | None = None,
        on_progress: ProgressFn | None = None,
    ) -> Transcript:
        """Transcribe the audio, detecting the language first if not given.

        Detection runs even when the model is forced: the language is recorded
        on the artifact and decides text direction downstream, not just which
        model to load.
        """
        # Decoded once and handed to every pass below - language detection,
        # the filtered transcription and the unfiltered fallback - each of
        # which would otherwise decode the file again from scratch.
        audio = _decoded(audio_path)

        if language is None:
            if on_progress:
                # The detector is fetched from Hugging Face the first time it
                # is asked for - about half a gigabyte, with nothing on screen
                # while it arrives unless the wait is named here.
                on_progress("Detecting language (downloads the detector on first run)...")
            language = self.detect_language(audio)
            if on_progress:
                on_progress(f"Detected language: {language}")

        model_name = self.model_override or model_for_language(language)
        duration = len(audio) / float(_SAMPLE_RATE)

        gpu = self._transcribe_openvino(audio, model_name, language, initial_prompt,
                                        on_progress, duration)
        if gpu is not None:
            return gpu

        if on_progress:
            on_progress(f"Loading model '{model_name}'...")
        model = self._load(model_name)

        options: dict[str, Any] = {
            "word_timestamps": True,
            "beam_size": _BEAM_SIZE,
            # Feeding each window the previous window's text is how Whisper
            # falls into repetition loops on music, and every looping window
            # decodes to the 448-token cap before giving up.
            "condition_on_previous_text": False,
        }
        options["hallucination_silence_threshold"] = _HALLUCINATION_SILENCE
        if _USE_VAD:
            # Skip instrumental passages instead of decoding them. There are
            # no words there to time, only hallucinations to clean up.
            options["vad_filter"] = True
            options["vad_parameters"] = dict(_VAD_PARAMETERS)
        if language:
            options["language"] = language
        if initial_prompt:
            # Whisper's prompt is a short conditioning hint, not a transcript.
            options["initial_prompt"] = initial_prompt[:1000]

        if on_progress:
            on_progress("Transcribing audio...")
        raw_segments, info = self._start_transcription(model, audio, options)
        segments = _collect_segments(raw_segments, on_progress, duration)

        # Judged before the fallback below runs: whatever that pass decodes
        # out of a track the VAD called silent is suspect by construction.
        vocals_detected = bool(segments)

        if not segments and _USE_VAD:
            # The voice filter heard no vocals at all - quiet singing it
            # cannot follow, or a genuine instrumental. Decode everything, as the pre-VAD
            # behaviour did, so downstream still gets whatever there is.
            if on_progress:
                on_progress("No vocals detected; transcribing without the filter...")
            options["vad_filter"] = False
            options.pop("vad_parameters", None)
            raw_segments, info = self._start_transcription(model, audio, options)
            segments = _collect_segments(raw_segments, on_progress, duration)

        return Transcript(
            language=language or info.language,
            segments=segments,
            vocals_detected=vocals_detected,
        )

    def _transcribe_openvino(self, audio, model_name, language, initial_prompt,
                             on_progress, duration) -> Transcript | None:
        """Transcribe on the Intel GPU when asked to and able; None means use the CPU.

        Any failure - no driver, no OpenVINO build of the model, a pipeline
        error - falls back to faster-whisper rather than failing the stage.
        """
        from . import openvino_whisper

        if not openvino_whisper.requested():
            return None
        if not openvino_whisper.available() or openvino_whisper.model_source(model_name) is None:
            print(f"OpenVINO Whisper unavailable for {model_name!r} on "
                  f"{openvino_whisper.device()}; using the CPU.", file=sys.stderr)
            return None

        def piece_done(seconds: float) -> None:
            if on_progress:
                minutes, rest = divmod(int(seconds), 60)
                fraction = min(1.0, seconds / duration) if duration > 0 else None
                on_progress(f"Transcribing audio... ({minutes}:{rest:02d} done)", fraction)

        try:
            if on_progress:
                on_progress(f"Loading model '{model_name}' on the GPU "
                            "(downloads it on first run)...")
            vad = dict(_VAD_PARAMETERS) if _USE_VAD else None
            if on_progress:
                on_progress("Transcribing audio...")
            raw = openvino_whisper.transcribe(audio, model_name, language, initial_prompt,
                                              vad, piece_done)
            segments = _collect_segments(raw, None, duration)
            vocals_detected = bool(segments)
            if not segments and vad is not None:
                if on_progress:
                    on_progress("No vocals detected; transcribing without the filter...")
                raw = openvino_whisper.transcribe(audio, model_name, language, initial_prompt,
                                                  None, piece_done)
                segments = _collect_segments(raw, None, duration)
        except Exception:
            traceback.print_exc()
            print("OpenVINO transcription failed; using the CPU.", file=sys.stderr)
            return None
        return Transcript(language=language or "", segments=segments,
                          vocals_detected=vocals_detected)

    def align(
        self,
        audio,
        language: str,
        windows: list[tuple[float, float, list[str]]],
    ) -> list[list[tuple[float, float]] | None]:
        """Time known words inside short windows of the audio.

        Each window is ``(start, end, words)``: seconds of the recording, at
        most ``ALIGN_WINDOW`` long, and the words sung in it, in order. Whisper
        is not asked what it hears; it is given the words and asked when each
        one is - the same cross-attention alignment that times the words of a
        normal transcript, run on text it did not have to guess. Returns, per
        window, one ``(start, end)`` per word on the recording's timeline, or
        None where that window could not be aligned.
        """
        import numpy as np
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer

        results: list[list[tuple[float, float]] | None] = [None] * len(windows)
        if not windows:
            return results
        waveform = _decoded(audio)
        model = self._load(_align_model())
        try:
            tokenizer = Tokenizer(
                model.hf_tokenizer,
                model.model.is_multilingual,
                task="transcribe",
                language=language if model.model.is_multilingual else None,
            )
        except ValueError:
            return results  # a language this model has no token for

        # Every window costs one full 30 s encoder pass whatever its length,
        # so they are encoded several at a time: one call, one batch.
        jobs = []
        for position, (start, end, words) in enumerate(windows):
            if not words or end - start <= 0.1 or end - start > ALIGN_WINDOW + 1e-6:
                continue
            per_word = [tokenizer.encode(" " + word.strip()) for word in words]
            if any(not tokens for tokens in per_word):
                continue
            chunk = waveform[int(start * _SAMPLE_RATE): int(end * _SAMPLE_RATE)]
            features = model.feature_extractor(chunk)
            frames = min(model.feature_extractor.nb_max_frames, features.shape[-1] - 1)
            if frames > 0:
                jobs.append((position, start, per_word, pad_or_trim(features[:, :frames]), frames))

        for first in range(0, len(jobs), _ALIGN_BATCH):
            batch = jobs[first:first + _ALIGN_BATCH]
            try:
                encoded = model.encode(np.stack([job[3] for job in batch]))
                aligned_batch = model.model.align(
                    encoded, tokenizer.sot_sequence,
                    [[token for tokens in job[2] for token in tokens] for job in batch],
                    [job[4] for job in batch], median_filter_width=7,
                )
            except Exception:
                traceback.print_exc()
                continue
            for (position, start, per_word, _features, _frames), aligned in zip(batch, aligned_batch):
                text_index = np.array([pair[0] for pair in aligned.alignments])
                time_index = np.array([pair[1] for pair in aligned.alignments])
                if text_index.size == 0:
                    continue
                jumps = np.pad(np.diff(text_index), (1, 0), constant_values=1).astype(bool)
                jump_times = time_index[jumps] / model.tokens_per_second
                bounds = np.pad(np.cumsum([len(tokens) for tokens in per_word]), (1, 0))
                if bounds[-1] >= len(jump_times):
                    continue
                results[position] = [
                    (round(start + float(jump_times[a]), 3), round(start + float(jump_times[b]), 3))
                    for a, b in zip(bounds[:-1], bounds[1:])
                ]
        return results

    @staticmethod
    def _start_transcription(model, audio, options: dict[str, Any]):
        """Kick off decoding, batched when the runtime supports it.

        Batched decoding feeds several 30-second windows through the model at
        once, which is what actually saturates a multi-core CPU; sequential
        decoding leaves it mostly idle. Falls back to the sequential path on
        older faster-whisper releases.
        """
        if _BATCH_SIZE > 1:
            try:
                from faster_whisper import BatchedInferencePipeline

                pipeline = BatchedInferencePipeline(model)
                return pipeline.transcribe(
                    audio, batch_size=_BATCH_SIZE, **options
                )
            except (ImportError, TypeError, ValueError) as exc:
                # Releases differ in what the batched pipeline accepts;
                # decode sequentially rather than fail the stage.
                print(f"Batched transcription unavailable: {exc}", file=sys.stderr)

        # Sequential path. Cap the temperature ladder: on repetitive lyrics
        # the compression-ratio check trips constantly, and the stock ladder
        # re-decodes such windows up to six times.
        return model.transcribe(audio, temperature=[0.0, 0.4], **options)
