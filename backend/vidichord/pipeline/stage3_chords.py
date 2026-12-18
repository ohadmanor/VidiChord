"""Stage 3 - chords on a beat and bar grid.

Three engines each predict a chord per beat; an HMM fuses them; a cleanup pass
removes the flicker that per-beat decoding leaves behind. The beat grid itself
comes from downbeat tracking, so bars line up with the music rather than being
counted off from the first chord.

Every engine is optional. If madmom is unavailable the grid falls back to
librosa's beat tracker and the fusion runs on two engines instead of three -
degraded, but still useful.

Two things keep this stage fast:

* The engines are independent of each other, so Essentia (a subprocess) and
  the librosa features (FFT work that releases the GIL) run concurrently with
  madmom, instead of one after another.
* Each beat's per-engine predictions are stored on the artifact, and the
  engines are deterministic over unchanged audio - so a re-run whose only
  point is different fusion or cleanup settings re-fuses the stored
  predictions in under a second instead of re-running every engine.

Its progress messages are matched, to be reworded for the app, in
frontend/src/app/components/run-progress/run-progress.model.ts - keep the
two in step.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..chords import beats as beats_mod
from ..chords import cleanup as cleanup_mod
from ..chords import btc_engine, chordia_engine, engines
from ..chords.fusion import FULL_VOCABULARY_ENGINES, FusionConfig, decode
from ..chords.vocabulary import key_from_chords, parse_harte_label
from ..config import ESSENTIA_BIN
from ..models import Bar, Beat, ChordsDoc, SourceDoc, StemsDoc
from ..project import audio_fingerprint
from . import StageContext

__all__ = ["ENGINE_VERSION", "audio_fingerprint", "run"]


def _load_audio(path: str) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Load the track at its native rate and at 44.1 kHz for madmom."""
    import librosa
    import soundfile as sf

    info = sf.info(path)
    y_native, sr_native = librosa.load(path, sr=None)
    if int(sr_native) == 44100:
        y_44k = y_native
    else:
        y_44k = librosa.resample(y_native, orig_sr=sr_native, target_sr=44100)
    return y_native, float(sr_native), y_44k, float(info.duration)


def _essentia_frames(
    audio_path: str, context: StageContext
) -> tuple[list[str] | None, str]:
    """Run the Essentia binary; returns smoothed frame labels and the key.

    Needs no beat grid, so it runs concurrently with beat tracking. Labels are
    None when the engine could not run, so the fusion step treats it as silent
    rather than as reporting silence.
    """
    try:
        summary, frames = engines.run_essentia(ESSENTIA_BIN, audio_path)
    except Exception as exc:
        context.report(f"Essentia unavailable: {exc}", None)
        return None, ""

    tonal = summary.get("tonal", {})
    key_info = tonal.get("key_edma") or tonal.get("key_krumhansl") or {}
    key = f"{key_info.get('key', '')} {key_info.get('scale', '')}".strip()

    labels = (frames.get("tonal", {}) or {}).get("chords_progression") or tonal.get(
        "chords_progression"
    ) or []
    if not labels:
        return None, key

    return engines.smooth_essentia_frames(list(labels)), key


def reads_stems() -> bool:
    """Whether this stage reads anything stage 5 writes.

    Only the opt-in bass stem does. Without it the stage depends on stage 1
    alone, which is what lets the job manager run it alongside separation and
    transcription instead of after them.
    """
    return os.environ.get("VIDICHORD_CHORDS_USE_BASS_STEM", "").strip() in ("1", "true", "yes")


def _load_bass_stem(
    context: StageContext, fingerprint: str
) -> tuple[np.ndarray | None, float | None]:
    """Optional Demucs bass stem for slash-chord detection when opted in."""
    if not reads_stems():
        return None, None
    stems = context.project.read_optional(StemsDoc)
    if stems is None or not stems.separated or stems.audio_fingerprint != fingerprint:
        return None, None
    relative = stems.path_for("bass")
    if not relative:
        return None, None
    candidate = context.project.root / relative
    if not candidate.is_file():
        return None, None
    try:
        import librosa

        y_bass, sr_bass = librosa.load(str(candidate), sr=22050)
        return y_bass, float(sr_bass)
    except Exception:
        return None, None


def _librosa_features(
    y_native: np.ndarray,
    sr_native: float,
    context: StageContext,
    bass_y: np.ndarray | None = None,
    bass_sr: float | None = None,
) -> engines.ChromaFeatures | None:
    try:
        return engines.librosa_chord_features(y_native, sr_native, bass_y=bass_y, bass_sr=bass_sr)
    except Exception as exc:
        context.report(f"librosa chord engine unavailable: {exc}", None)
        return None


def _madmom_raw_segments(
    y_44k: np.ndarray, context: StageContext
) -> list[tuple[float, float, str]] | None:
    try:
        return engines.madmom_segments_parallel(y_44k)
    except Exception as exc:
        context.report(f"madmom chord engine unavailable: {exc}", None)
        return None


#: The large-vocabulary engines, by the name their labels are stored under.
#: Each reports Harte-labelled segments that need no beat grid, so they run
#: alongside beat tracking like madmom's chord recogniser does.
_FULL_VOCABULARY = {"chordia": chordia_engine, "btc": btc_engine}


def _full_vocabulary_segments(
    name: str, y_native: np.ndarray, sr_native: float, context: StageContext
) -> list[tuple[float, float, str]] | None:
    engine = _FULL_VOCABULARY[name]
    if not engine.available():
        return None
    try:
        return engine.segments(y_native, sr_native)
    except Exception as exc:
        context.report(f"{name} chord engine unavailable: {exc}", None)
        return None


def _build_bars(grid: beats_mod.BeatGrid, labels: list[str]) -> list[Bar]:
    """Group beats into bars using the tracked bar positions."""
    intervals = grid.intervals()
    bars: list[Bar] = []

    for number, group in enumerate(grid.bar_groups(), start=1):
        beat_models = [
            Beat(
                index=index,
                beat_in_bar=grid.beat_in_bar[index],
                start=round(intervals[index][0], 4),
                end=round(intervals[index][1], 4),
                chord=labels[index],
            )
            for index in group
        ]
        bars.append(
            Bar(
                index=number,
                start=beat_models[0].start,
                end=beat_models[-1].end,
                beats=beat_models,
            )
        )
    return bars


def _fuse_and_clean(
    labels: dict[str, list[str] | None],
    bar_groups: list[list[int]],
    key: str,
    config,
    cleanup_config,
) -> tuple[list[str], cleanup_mod.NoiseMetrics]:
    """Fusion and cleanup, shared verbatim by the fresh and re-fuse paths.

    Both paths must produce identical chords from identical inputs - that is
    the premise that lets a re-run skip the engines - so the sequence lives in
    exactly one place.
    """
    fused = decode(
        labels.get("librosa"),
        labels.get("essentia"),
        labels.get("madmom"),
        config,
        key=key,
        extra={name: labels.get(name) for name in FULL_VOCABULARY_ENGINES},
    )
    before = cleanup_mod.measure(fused, bars=len(bar_groups))
    cleaned = cleanup_mod.clean(fused, bar_groups, cleanup_config)
    after = cleanup_mod.measure(cleaned, bars=len(bar_groups))
    print(f"Chord noise: {before.summary()} -> {after.summary()}", file=sys.stderr)
    return cleaned, after


#: Bump when any engine's output for the same audio can change (algorithm,
#: sample rate, model), so re-runs stop trusting predictions it stored.
#: 2: Beat This! grids, lv-chordia and BTC votes, Essentia off, key from chords.
ENGINE_VERSION = 2

#: Engines whose chords the key is read from, in order of trust.
_KEY_ENGINES = ("chordia", "btc", "madmom")


def _essentia_enabled() -> bool:
    """Whether to run Essentia: ``VIDICHORD_ESSENTIA=1``, and the binary is there.

    Off by default. On the 15 reference songs, with lv-chordia and BTC voting,
    leaving it out changed no score (79.6% major/minor either way), and it
    cost 27 s of CPU per song. Its key, the one thing nothing else supplied,
    now comes from the chords (:func:`_song_key`), which named the right key
    on every song where the two disagreed and the key is known.
    """
    return os.environ.get("VIDICHORD_ESSENTIA", "").strip() == "1" and ESSENTIA_BIN.is_file()


def _song_key(labels: dict[str, list[str]], essentia_key: str = "") -> str:
    """The key the trained engines' chords belong to; else Essentia's, else librosa's."""
    voters = [labels[name] for name in _KEY_ENGINES if name in labels]
    key = key_from_chords([label for votes in voters for label in votes])
    if not key:
        key = essentia_key or key_from_chords(labels.get("librosa", []))
    return key


def _stored_engine_labels(bars: list[Bar]) -> dict[str, list[str]] | None:
    """Per-engine beat labels recovered from a previous run's artifact.

    Returns None unless every beat carries the same set of engine predictions
    and the beats are numbered 0..N-1 in order - a partial or hand-edited
    record cannot reproduce the original fusion input.
    """
    beats = [beat for bar in bars for beat in bar.beats]
    if not beats:
        return None
    if [beat.index for beat in beats] != list(range(len(beats))):
        return None

    names = set(beats[0].sources or {})
    if not names or any(set(beat.sources or {}) != names for beat in beats):
        return None

    return {name: [beat.sources[name] for beat in beats] for name in names}


def _available_engines() -> set[str]:
    """The engines a fresh run would consult on this machine."""
    from ..chords._madmom_compat import madmom

    names = {"librosa"}
    if _essentia_enabled():
        names.add("essentia")
    if madmom is not None:
        names.add("madmom")
    # "ready", where an engine has it: weights that download on first use
    # count only once they are here (see btc_engine.ready).
    names.update(
        name for name, engine in _FULL_VOCABULARY.items()
        if getattr(engine, "ready", engine.available)()
    )
    return names


def _refuse_stored(context: StageContext, config, cleanup_config) -> bool:
    """Re-fuse a previous run's engine predictions, skipping the engines.

    The engines are deterministic over unchanged audio, so when their per-beat
    predictions are already on the artifact the only work a re-run can add is
    fusion and cleanup - milliseconds, not minutes. This is what makes trying
    out fusion settings interactive. ``force`` runs the engines regardless.

    The stored predictions must come from the same engine line-up a fresh run
    would use: a song first processed while madmom was broken must not be
    locked out of madmom - or of a properly tracked beat grid - forever.
    """
    existing = context.project.read_optional(ChordsDoc)
    if existing is None or not existing.bars:
        return False
    if existing.audio_fingerprint != audio_fingerprint(context.project.audio_path):
        # The audio on disk is not what these predictions were computed from
        # (or the document predates fingerprinting) - run the engines.
        return False
    if existing.engine_version != ENGINE_VERSION:
        # The engines have changed since these predictions were stored.
        return False

    labels = _stored_engine_labels(existing.bars)
    if labels is None or set(labels) != _available_engines():
        return False
    if not existing.downbeats_tracked and "madmom" not in labels and "madmom" in _available_engines():
        # The grid was estimated while madmom was missing - re-run once installed.
        return False

    context.report("Re-fusing stored engine predictions...", 40.0)
    bar_groups = [[beat.index for beat in bar.beats] for bar in existing.bars]
    cleaned, after = _fuse_and_clean(
        labels, bar_groups, existing.key, config, cleanup_config
    )

    for bar in existing.bars:
        for beat in bar.beats:
            beat.chord = cleaned[beat.index]
    context.project.write(existing)

    context.report(
        f"{len(existing.bars)} bars re-fused from stored predictions, "
        f"key {existing.key or 'unknown'}, {after.summary()}.",
        100.0,
    )
    return True


def run(context: StageContext) -> None:
    project = context.project
    audio_path = str(project.audio_path)
    if not project.audio_path.is_file():
        raise RuntimeError("Stage 1 must run before chords can be extracted")

    config = context.param("fusion") or FusionConfig()
    if isinstance(config, dict):
        config = FusionConfig.model_validate(config)

    cleanup_config = context.param("cleanup") or cleanup_mod.CleanupConfig()
    if isinstance(cleanup_config, dict):
        cleanup_config = cleanup_mod.CleanupConfig.model_validate(cleanup_config)

    if not context.param("force", False) and _refuse_stored(context, config, cleanup_config):
        return

    fingerprint = audio_fingerprint(project.audio_path)
    bass_y, bass_sr = _load_bass_stem(context, fingerprint)

    # Every engine except beat tracking runs off the main thread: Essentia is
    # a subprocess, madmom chord recognition fans out to worker processes, and
    # the librosa features are GIL-releasing FFT work. Beat tracking keeps the
    # main thread; the rest overlaps it. Essentia reads the file itself, so it
    # starts before the in-memory audio is even decoded.
    with ThreadPoolExecutor(max_workers=3 + len(_FULL_VOCABULARY), thread_name_prefix="chords") as pool:
        essentia_future = (
            pool.submit(_essentia_frames, audio_path, context) if _essentia_enabled() else None
        )

        context.report("Loading audio...", 5.0)
        y_native, sr_native, y_44k, duration = _load_audio(audio_path)
        source = project.read_optional(SourceDoc)
        if source is not None and source.duration <= 0:
            source.duration = duration
            project.write(source)

        madmom_future = pool.submit(_madmom_raw_segments, y_44k, context)
        librosa_future = pool.submit(
            _librosa_features, y_native, sr_native, context, bass_y, bass_sr
        )
        full_futures = {
            name: pool.submit(_full_vocabulary_segments, name, y_native, sr_native, context)
            for name in _FULL_VOCABULARY
        }

        context.report("Tracking beats and downbeats...", 15.0)
        grid = beats_mod.track(y_44k, y_native, sr_native, duration)
        intervals = grid.intervals()
        context.report(
            f"{len(grid)} beats at {grid.bpm:.1f} BPM, {grid.time_signature}/4"
            + ("" if grid.tracked else " (estimated bar lines)"),
            40.0,
        )

        context.report("Collecting chord engines...", 55.0)
        features = librosa_future.result()
        madmom_segments = madmom_future.result()
        full_segments = {name: future.result() for name, future in full_futures.items()}
        essentia_frames, essentia_key = (
            essentia_future.result() if essentia_future is not None else (None, "")
        )

    librosa_labels = (
        engines.librosa_beat_chords(features, intervals) if features is not None else None
    )
    essentia_labels = (
        engines.map_essentia_to_beats(
            essentia_frames, engines.ESSENTIA_FRAME_SECONDS, intervals
        )
        if essentia_frames
        else None
    )
    madmom_labels = (
        engines.map_madmom_to_beats(madmom_segments, intervals)
        if madmom_segments is not None
        else None
    )

    available = {
        name: labels
        for name, labels in (
            ("librosa", librosa_labels),
            ("essentia", essentia_labels),
            ("madmom", madmom_labels),
        )
        if labels is not None
    }
    for name, segments in full_segments.items():
        if segments is not None:
            available[name] = engines.map_segments_to_beats(segments, intervals, parse_harte_label)
    if not available:
        raise RuntimeError("Every chord engine failed; see the log for details")
    key = _song_key(available, essentia_key)
    context.report(f"Fusing {', '.join(available)}...", 82.0)

    cleaned, after = _fuse_and_clean(
        available, grid.bar_groups(), key, config, cleanup_config
    )
    bars = _build_bars(grid, cleaned)
    for bar, group in zip(bars, grid.bar_groups()):
        for beat, index in zip(bar.beats, group):
            beat.sources = {name: labels[index] for name, labels in available.items()}

    project.write(
        ChordsDoc(
            bpm=grid.bpm,
            time_signature=grid.time_signature,
            key=key,
            pickup_beats=grid.pickup_beats,
            downbeats_tracked=grid.tracked,
            audio_fingerprint=audio_fingerprint(project.audio_path),
            engine_version=ENGINE_VERSION,
            bars=bars,
        )
    )

    context.report(
        f"{len(bars)} bars, key {key or 'unknown'}, {after.summary()}.", 100.0
    )
