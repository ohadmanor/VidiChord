"""Beat and downbeat tracking - the metrical grid every chord hangs off.

Beat This! (see ``beat_this_engine``) predicts beats and downbeats; madmom's
DBN, when installed, turns them into a steady grid. madmom's own networks
remain as the fallback.

madmom's *downbeat* tracker is used rather than its plain beat tracker, because
it reports each beat's position within the bar. That single change supplies the
BPM, the time signature and the bar boundaries from one model, and it removes
the two hacks that used to stand in for it: an onset-energy guess at the
downbeat offset, and a frontend routine that rotated the entire chord array to
force the first chord onto a bar line.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from statistics import median

import numpy as np

#: Time signatures the tracker is allowed to consider.
SUPPORTED_METERS = (3, 4)

#: madmom operates on a 100 fps activation function.
_FPS = 100

#: The network that finds the beats; ``VIDICHORD_BEAT_TRACKER`` overrides.
#: Beat This! (its small checkpoint, see beat_this_engine.checkpoint_name)
#: matched madmom on the 15 reference songs - 76.8% major/minor against 76.6%,
#: 7 songs better and 6 worse - in 8 s per song instead of 22, and it is
#: MIT-licensed where madmom's networks are non-commercial.
DEFAULT_TRACKER = "beat_this"
#: How its output becomes a grid; ``VIDICHORD_BEAT_DECODER`` overrides. madmom's
#: DBN (its code, not its networks) beat simple peak picking, 76.0% to 74.5%
#: with the large model; peaks are the fallback when madmom is not installed.
DEFAULT_DECODER = "dbn"


def _madmom_threads() -> int:
    """Worker processes for madmom's 8-network downbeat ensemble.

    madmom fans its ensemble out over a multiprocessing pool when asked
    (threads cannot help - its nets hold the GIL), and the ensemble dominates
    beat-tracking time. Requires ``multiprocessing.freeze_support()`` in the
    frozen build's entry point, which ``main.py`` provides.
    """
    from ..config import int_env

    return int_env("VIDICHORD_BEAT_THREADS", min(4, max(1, (os.cpu_count() or 4) // 3)))


@dataclass
class BeatGrid:
    """Beat onsets with their position in the bar."""

    #: Beat onset times in seconds, ascending.
    times: list[float]
    #: 1-based position within the bar; 1 is the downbeat.
    beat_in_bar: list[int]
    bpm: float
    time_signature: int
    duration: float
    #: False when the grid came from a fallback rather than downbeat tracking.
    tracked: bool = True

    def __len__(self) -> int:
        return len(self.times)

    def intervals(self) -> list[tuple[float, float]]:
        """One ``(start, end)`` span per beat; the last runs to end of audio."""
        if not self.times:
            return []
        ends = self.times[1:] + [max(self.duration, self.times[-1])]
        return list(zip(self.times, ends))

    @property
    def pickup_beats(self) -> int:
        """Number of beats before the first downbeat."""
        for index, position in enumerate(self.beat_in_bar):
            if position == 1:
                return index
        return 0

    def bar_groups(self) -> list[list[int]]:
        """Beat indices grouped into bars, in order.

        A pickup - beats sounding before the first downbeat - forms its own
        leading group.
        """
        groups: list[list[int]] = []
        current: list[int] = []
        for index, position in enumerate(self.beat_in_bar):
            if position == 1 and current:
                groups.append(current)
                current = []
            current.append(index)
        if current:
            groups.append(current)
        return groups


def _median_period(times: list[float]) -> float:
    if len(times) < 2:
        return 0.5
    diffs = [b - a for a, b in zip(times, times[1:]) if b > a]
    return median(diffs) if diffs else 0.5


def _extend_to_start(times: list[float], positions: list[int], meter: int) -> None:
    """Prepend beats back towards zero so an intro is not dropped.

    The metrical grid is continued backwards rather than a single long beat
    being inserted, so bar numbering stays consistent through the intro.
    """
    if not times:
        return
    period = _median_period(times)
    if period <= 0:
        return

    while times[0] - period > 0.0:
        times.insert(0, times[0] - period)
        positions.insert(0, ((positions[0] - 2) % meter) + 1)

    if times[0] > 0.0:
        # The first beat is partial; start it at zero so bar 1 covers the audio.
        times[0] = 0.0


def _close_madmom_pools(*processors) -> None:
    """Close/join any multiprocessing.Pool left open by madmom processors."""
    for proc in processors:
        if proc is None:
            continue
        pool = getattr(getattr(proc, "map", None), "__self__", None)
        if pool is not None and hasattr(pool, "close"):
            try:
                pool.close()
                pool.join()
            except Exception:
                pass
        for sub in getattr(proc, "processors", ()) or ():
            _close_madmom_pools(sub)


def _track_downbeats(signal) -> tuple[list[float], list[int], int] | None:
    """Run madmom's downbeat tracker. Returns None if it is unavailable."""
    from ._madmom_compat import madmom

    if madmom is None:
        return None

    rnn = None
    processor = None
    try:
        from madmom.features.downbeats import (
            DBNDownBeatTrackingProcessor,
            RNNDownBeatProcessor,
        )

        threads = _madmom_threads()
        rnn = RNNDownBeatProcessor(num_threads=threads)
        activations = rnn(signal)
        processor = DBNDownBeatTrackingProcessor(
            beats_per_bar=list(SUPPORTED_METERS),
            fps=_FPS,
            # One decode per candidate meter; capped by madmom at that count.
            num_threads=min(threads, len(SUPPORTED_METERS)),
        )
        result = processor(activations)
    except Exception as exc:  # pragma: no cover - model/runtime dependent
        print(f"Downbeat tracking failed: {exc}", file=sys.stderr)
        return None
    finally:
        _close_madmom_pools(rnn, processor)

    if result is None or len(result) < 4:
        return None

    times = [float(row[0]) for row in result]
    positions = [int(row[1]) for row in result]
    meter = max(positions) if positions else 4
    if meter not in SUPPORTED_METERS:
        meter = 4
    return times, positions, meter


def _track_beats_only(signal) -> list[float] | None:
    """Plain beat tracking, used when downbeat tracking fails."""
    from ._madmom_compat import madmom

    if madmom is None:
        return None

    rnn = None
    try:
        from madmom.features.beats import DBNBeatTrackingProcessor, RNNBeatProcessor

        rnn = RNNBeatProcessor(num_threads=_madmom_threads())
        activations = rnn(signal)
        beats = DBNBeatTrackingProcessor(fps=_FPS)(activations)
    except Exception as exc:  # pragma: no cover - model/runtime dependent
        print(f"Beat tracking failed: {exc}", file=sys.stderr)
        return None
    finally:
        _close_madmom_pools(rnn)

    return [float(b) for b in beats] if beats is not None and len(beats) >= 4 else None


def _tracker() -> str:
    """Which network finds the beats: "beat_this" (default) or "madmom"."""
    value = os.environ.get("VIDICHORD_BEAT_TRACKER", "").strip().lower()
    return value if value in ("beat_this", "madmom") else DEFAULT_TRACKER


def _decoder() -> str:
    """How Beat This! activations become a grid: "dbn" or "peaks"."""
    value = os.environ.get("VIDICHORD_BEAT_DECODER", "").strip().lower()
    return value if value in ("dbn", "peaks") else DEFAULT_DECODER


def _peaks(probability: np.ndarray, fps: int) -> np.ndarray:
    """Beat This!'s own "minimal" decoding: local maxima above one half.

    Maxima within 70 ms of a larger one are dropped, adjacent frames are
    merged, as ``beat_this.model.postprocessor`` does.
    """
    from scipy.ndimage import maximum_filter1d

    is_peak = (probability == maximum_filter1d(probability, size=7, mode="constant")) & (probability > 0.5)
    frames = np.flatnonzero(is_peak)
    merged: list[float] = []
    count = 0
    for frame in frames:
        if merged and frame - merged[-1] <= 1:
            count += 1
            merged[-1] += (frame - merged[-1]) / count
        else:
            merged.append(float(frame))
            count = 1
    return np.asarray(merged) / fps


def _regular_positions(times: list[float], downbeats: np.ndarray) -> tuple[list[int], int]:
    """A steady bar numbering that best fits predicted downbeats.

    The network predicts each downbeat on its own, so a missed one would leave
    an eight-beat bar and a spurious one a one-beat bar. The meter is the
    commonest bar length among the predictions, folded onto
    :data:`SUPPORTED_METERS` (two-beat bars pair up into four, six split into
    threes), and the phase the one that lands on the most predicted downbeats.
    """
    beats = np.asarray(times)
    if len(beats) == 0:
        return [], 4
    marks = sorted({int(np.argmin(np.abs(beats - d))) for d in downbeats})
    lengths = [b - a for a, b in zip(marks, marks[1:]) if b > a]
    folded = [{2: 4, 6: 3, 8: 4, 12: 3}.get(n, n) for n in lengths]
    folded = [n for n in folded if n in SUPPORTED_METERS]
    meter = max(SUPPORTED_METERS, key=folded.count) if folded else 4
    marked = set(marks)
    phase = max(range(meter), key=lambda p: sum(1 for i in marked if i % meter == p))
    return [((i - phase) % meter) + 1 for i in range(len(beats))], meter


def _track_beat_this(y, sr: float) -> tuple[list[float], list[int], int] | None:
    """Beats, bar positions and meter from Beat This!, or None."""
    from . import beat_this_engine

    if not beat_this_engine.available():
        return None
    try:
        beat_p, down_p = beat_this_engine.activations(y, sr)
    except Exception as exc:  # pragma: no cover - model/download dependent
        print(f"Beat This! failed: {exc}", file=sys.stderr)
        return None

    from ._madmom_compat import madmom

    if _decoder() == "dbn" and madmom is not None:
        try:
            from madmom.features.downbeats import DBNDownBeatTrackingProcessor

            # As beat_this.model.postprocessor feeds madmom: a beat-but-not-
            # downbeat class and a downbeat class, kept off exact 0 and 1.
            eps = 1e-5
            beat_p = beat_p * (1 - eps) + eps / 2
            down_p = down_p * (1 - eps) + eps / 2
            combined = np.vstack((np.maximum(beat_p - down_p, eps / 2), down_p)).T
            processor = DBNDownBeatTrackingProcessor(
                beats_per_bar=list(SUPPORTED_METERS), min_bpm=55.0, max_bpm=215.0,
                fps=beat_this_engine.FPS, transition_lambda=100,
                num_threads=len(SUPPORTED_METERS),
            )
            try:
                result = processor(combined)
            finally:
                _close_madmom_pools(processor)
        except Exception as exc:  # pragma: no cover
            print(f"Beat This! DBN decoding failed: {exc}", file=sys.stderr)
            result = None
        if result is not None and len(result) >= 4:
            positions = [int(row[1]) for row in result]
            meter = max(positions)
            if meter in SUPPORTED_METERS:
                return [float(row[0]) for row in result], positions, meter

    beats = _peaks(beat_p, beat_this_engine.FPS)
    if len(beats) < 4:
        return None
    downbeats = _peaks(down_p, beat_this_engine.FPS)
    times = [float(t) for t in beats]
    positions, meter = _regular_positions(times, downbeats)
    return times, positions, meter


def _estimate_downbeat_offset(y, sr, times: list[float], meter: int) -> int:
    """Pick the bar phase whose downbeats carry the most onset energy."""
    import librosa

    if len(times) < meter:
        return 0

    onset_strength = librosa.onset.onset_strength(y=y, sr=sr)
    frames = librosa.time_to_frames(np.asarray(times), sr=sr)

    best_offset, best_score = 0, -1.0
    for offset in range(meter):
        candidates = [f for f in frames[offset::meter] if 0 <= f < len(onset_strength)]
        if not candidates:
            continue
        score = float(np.mean(onset_strength[candidates]))
        if score > best_score:
            best_offset, best_score = offset, score
    return best_offset


def track(y_44k, y_native, sr_native: float, duration: float) -> BeatGrid:
    """Build the beat grid for a track.

    Tries Beat This! (unless ``VIDICHORD_BEAT_TRACKER=madmom``), then madmom
    downbeat tracking, then madmom beat tracking with an onset-energy phase
    estimate, then librosa's beat tracker.
    """
    import librosa

    meter = 4
    positions: list[int] | None = None
    times: list[float] | None = None
    tracked = False

    if _tracker() == "beat_this":
        found = _track_beat_this(y_native, sr_native)
        if found is not None:
            times, positions, meter = found
            tracked = True

    signal = None
    from ._madmom_compat import madmom

    if times is None and madmom is not None:
        try:
            from madmom.audio.signal import Signal

            signal = Signal(np.asarray(y_44k, dtype=np.float32), sample_rate=44100)
        except Exception as exc:  # pragma: no cover
            print(f"Could not wrap audio for madmom: {exc}", file=sys.stderr)

    if signal is not None:
        downbeats = _track_downbeats(signal)
        if downbeats is not None:
            times, positions, meter = downbeats
            tracked = True
        else:
            beats_only = _track_beats_only(signal)
            if beats_only is not None:
                times = beats_only

    if times is None:
        tempo, frames = librosa.beat.beat_track(y=y_native, sr=sr_native)
        times = [float(t) for t in librosa.frames_to_time(frames, sr=sr_native)]

    if not times:
        # Nothing detected at all - lay down a plain 120 BPM grid.
        period = 0.5
        times = [i * period for i in range(max(1, int(duration / period)))]

    if positions is None:
        offset = _estimate_downbeat_offset(y_native, sr_native, times, meter)
        positions = [((index - offset) % meter) + 1 for index in range(len(times))]

    _extend_to_start(times, positions, meter)

    period = _median_period(times)
    bpm = 60.0 / period if period > 0 else 120.0

    return BeatGrid(
        times=times,
        beat_in_bar=positions,
        bpm=round(bpm, 2),
        time_signature=meter,
        duration=duration,
        tracked=tracked,
    )
