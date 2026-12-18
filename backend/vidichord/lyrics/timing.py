"""A time for every lyric word, from whatever evidence there is.

Stage 2 knows the words of a song; this module decides when each one is sung.
The evidence comes in four grades, and a word takes the best one it has:

``heard``
    Whisper wrote down a word the matcher paired with this lyric word. A time
    measured from the audio itself, and the most trusted.
``lrc``
    LRClib's synced lyrics timed this word, or the line it opens. Those times
    were made against *a* recording of the song - not necessarily the one in
    the video, which may add an intro - so they are shifted by one offset for
    the whole song, measured against the heard words, and dropped entirely
    when no single offset fits.
``aligned``
    Whisper was given the missing words and asked when they are sung in the
    gap between two timed words (forced alignment). Measured from the audio,
    but on a short window, and only where the words are known.
``estimated``
    Nothing better exists: the gap is shared out between its words by their
    length, a long word taking longer to sing than a short one.

Everything here is plain arithmetic on lists, so stage 2 can be tested
without audio: the alignment itself is passed in as a callable.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Callable, Sequence

HEARD, LRC, ALIGNED, ESTIMATED = "heard", "lrc", "aligned", "estimated"

#: Above this, the LRC times disagree with what was heard by more than any
#: one shift explains - another edit of the song - and are not used at all.
MAX_LRC_SPREAD = 1.5

#: Seconds per word allowed for words before the first timed word, or after
#: the last, where there is no second boundary to share out.
_OPEN_SECONDS_PER_WORD = 0.45

#: Forced alignment needs room to work with, and Whisper's window caps it.
_MIN_WINDOW = 0.3
_MAX_WINDOW = 30.0
#: Context either side of a gap, so the first and last missing word are not
#: cut off at the window's edge.
_WINDOW_MARGIN = 0.15

#: ``(start, end, words) -> per word (start, end)``, or None for a window that
#: could not be aligned. See ``WhisperEngine.align``.
Aligner = Callable[[list[tuple[float, float, list[str]]]], list[list[tuple[float, float]] | None]]


@dataclass
class Timing:
    """When one lyric word is sung, and how that was found out."""

    start: float | None = None
    end: float | None = None
    how: str = ""


@dataclass
class Report:
    """What became of the LRC times, for the stage's progress line."""

    lrc_offset: float | None = None
    lrc_rejected: bool = False


def lrc_offset(pairs: Sequence[tuple[float, float]]) -> tuple[float, float] | None:
    """``(offset, spread)`` between heard times and LRC times of the same words.

    The offset is the median of ``heard - lrc``; the spread is the median
    distance from it, so a few mismatched words do not decide it. None when
    there is nothing to compare.
    """
    if not pairs:
        return None
    differences = [heard - lrc for heard, lrc in pairs]
    offset = median(differences)
    spread = median(abs(difference - offset) for difference in differences)
    return offset, spread


def apply_lrc(
    timings: list[Timing], lrc_times: Sequence[float | None], report: Report
) -> None:
    """Time unheard words from LRC, shifted onto this recording.

    A shifted LRC time is only taken where it falls strictly between the heard
    words either side of it: a heard word is measured, an LRC time is borrowed,
    and the measurement wins any disagreement.
    """
    pairs = [
        (timing.start, lrc)
        for timing, lrc in zip(timings, lrc_times)
        if timing.how == HEARD and timing.start is not None and lrc is not None
    ]
    measured = lrc_offset(pairs)
    if measured is None:
        # Nothing was heard to compare with - the old behaviour, where the
        # LRC times are trusted as they are, is all there is.
        offset = 0.0
    else:
        offset, spread = measured
        if len(pairs) >= 3 and spread > MAX_LRC_SPREAD:
            report.lrc_rejected = True
            return
    report.lrc_offset = offset

    previous_heard = [None] * len(timings)
    last = None
    for index, timing in enumerate(timings):
        previous_heard[index] = last
        if timing.how == HEARD:
            last = timing.start
    upcoming = None
    for index in range(len(timings) - 1, -1, -1):
        timing = timings[index]
        if timing.how == HEARD:
            upcoming = timing.start
            continue
        lrc = lrc_times[index] if index < len(lrc_times) else None
        if lrc is None:
            continue
        shifted = max(0.0, lrc + offset)
        before = previous_heard[index]
        if before is not None and shifted <= before:
            continue
        if upcoming is not None and shifted >= upcoming:
            continue
        timing.start, timing.how = shifted, LRC


def _runs(timings: Sequence[Timing]) -> list[tuple[int, int]]:
    """``[i, j)`` spans of consecutive words without a start time."""
    runs: list[tuple[int, int]] = []
    index = 0
    while index < len(timings):
        if timings[index].start is not None:
            index += 1
            continue
        begin = index
        while index < len(timings) and timings[index].start is None:
            index += 1
        runs.append((begin, index))
    return runs


def _bounds(timings: Sequence[Timing], begin: int, end: int, horizon: float) -> tuple[float, float]:
    """The stretch of audio a run of untimed words ``[begin, end)`` must lie in."""
    count = end - begin
    left = timings[begin - 1] if begin > 0 else None
    right = timings[end] if end < len(timings) else None
    low = (left.end if left.end is not None else left.start) if left else None
    high = right.start if right else None
    if low is None and high is None:
        return 0.0, horizon
    if low is None:
        return max(0.0, high - count * _OPEN_SECONDS_PER_WORD), high
    if high is None:
        return low, min(horizon, low + count * _OPEN_SECONDS_PER_WORD) if horizon > low else low
    return low, max(low, high)


def align_gaps(
    timings: list[Timing], words: Sequence[str], aligner: Aligner | None, horizon: float
) -> None:
    """Forced-align every run of untimed words between timed ones.

    Each run is aligned inside the gap its neighbours leave, widened a little
    for context. A result is taken only if it keeps the words in order inside
    that gap; anything else is left for ``estimate`` to fill.
    """
    if aligner is None:
        return
    jobs: list[tuple[int, int, float, float]] = []
    windows: list[tuple[float, float, list[str]]] = []
    for begin, end in _runs(timings):
        low, high = _bounds(timings, begin, end, horizon)
        # Before the first timed word, or after the last, the search may
        # range wider than the estimate would: up to a second a word.
        if begin == 0 and end < len(timings):
            low = max(0.0, high - max(3.0, 1.0 * (end - begin)))
        if end == len(timings) and begin > 0:
            high = min(horizon, low + max(3.0, 1.0 * (end - begin))) if horizon > low else low
        start, stop = max(0.0, low - _WINDOW_MARGIN), high + _WINDOW_MARGIN
        if horizon > 0:
            stop = min(stop, horizon)
        if stop - start < _MIN_WINDOW or stop - start > _MAX_WINDOW:
            continue
        cleaned = [word for word in words[begin:end]]
        if not all(word.strip() for word in cleaned):
            continue
        jobs.append((begin, end, low, high))
        windows.append((start, stop, cleaned))
    if not windows:
        return

    for (begin, end, low, high), result in zip(jobs, aligner(windows)):
        if not result or len(result) != end - begin:
            continue
        slack = _WINDOW_MARGIN + 0.05
        starts = [start for start, _end in result]
        if any(b < a for a, b in zip(starts, starts[1:])):
            continue
        if starts[0] < low - slack or result[-1][1] > high + slack:
            continue
        # A run squeezed into a sliver of its gap is the aligner giving up,
        # not the singer rushing.
        if end - begin > 1 and result[-1][1] - starts[0] < 0.05 * (end - begin):
            continue
        for timing, (start, stop) in zip(timings[begin:end], result):
            start = min(max(start, low), high)
            timing.start, timing.end, timing.how = start, max(start, min(stop, high)), ALIGNED


def estimate(timings: list[Timing], weights: Sequence[float], horizon: float) -> None:
    """Share each remaining gap between its words by length.

    A word's share is its weight - its length plus a constant, so a one-letter
    word still gets a moment - over the whole run's.
    """
    for begin, end in _runs(timings):
        low, high = _bounds(timings, begin, end, horizon)
        shares = [max(0.1, float(weight)) for weight in weights[begin:end]]
        total = sum(shares)
        span = max(0.0, high - low)
        if span <= 0.0:
            # No room at all: keep the order, a hair apart.
            for offset, timing in enumerate(timings[begin:end]):
                timing.start, timing.how = low + 0.01 * offset, ESTIMATED
            continue
        cursor = low
        for timing, share in zip(timings[begin:end], shares):
            timing.start, timing.how = cursor, ESTIMATED
            cursor += span * share / total
            timing.end = cursor


def close_ends(timings: list[Timing], same_line: Sequence[bool]) -> None:
    """Give every word an end that is not before its start.

    A word without one runs to the next word when that is on the same line
    and not far off, else for a typical word's length. ``same_line[i]`` says
    whether word ``i + 1`` is on word ``i``'s line.
    """
    for index, timing in enumerate(timings):
        if timing.start is None:
            continue
        following = timings[index + 1] if index + 1 < len(timings) else None
        if timing.end is None or timing.end < timing.start:
            if (
                following is not None
                and following.start is not None
                and index < len(same_line)
                and same_line[index]
                and 0.0 <= following.start - timing.start <= 2.0
            ):
                timing.end = following.start
            else:
                timing.end = timing.start + 0.5
        if following is not None and following.start is not None and timing.end > following.start >= timing.start:
            # Never overlap the next word: the next start is the better fact.
            timing.end = following.start
