"""Chord-sheet scores in the MIREX/mir_eval style, without the dependency.

The tuner's own objective compares triads, which forgives a ``sus4`` read as a
major chord and is blind to sevenths, inversions and flicker. These are the
standard ways the field scores chord estimation, so a new engine or a re-tune
can be judged on what it was meant to improve:

* ``root``: the root alone.
* ``majmin``: root and major/minor triad. Reference chords that are neither
  (``sus4``, ``dim``, ``aug``) are left out rather than counted either way;
  sevenths count by their triad.
* ``majmin_inv``: ``majmin`` plus the bass note, over references whose bass is
  the root, third or fifth.
* ``sevenths``: root and exact quality, over references that are major, minor,
  ``7``, ``maj7`` or ``m7``.
* ``seg``: segmentation quality, the worse of over- and under-segmentation by
  directional Hamming distance. It is the one score that sees flicker.

Every score compares two equally sampled label sequences, the reference and the
estimate at the same instants; ``N`` is no chord and matches only itself.

The rules follow ``mir_eval.chord`` (Raffel et al., 2014): a quality is
compared by its interval set, ``majmin`` by the intervals below a minor sixth.
Labels this cannot parse are left out of every quality score, never guessed.
"""
from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache

from vidichord.chords.vocabulary import QUALITY_INTERVALS, root_index, split_chord
from vidichord.models import NO_CHORD

LEVELS = ("root", "majmin", "majmin_inv", "sevenths")

#: Qualities the reference sheets use beyond the decoder's own.
_EXTRA_INTERVALS = {
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "min": (0, 3, 7),
    "maj": (0, 4, 7),
    "min7": (0, 3, 7, 10),
    "9": (0, 4, 7, 10, 2),
    "add9": (0, 4, 7, 2),
    "dim7": (0, 3, 6, 9),
    "m7b5": (0, 3, 6, 10),
    "mmaj7": (0, 3, 7, 11),
}

_MAJ = frozenset((0, 4, 7))
_MIN = frozenset((0, 3, 7))
_SEVENTHS = {_MAJ, _MIN, frozenset((0, 4, 7, 11)), frozenset((0, 4, 7, 10)),
             frozenset((0, 3, 7, 10))}


@lru_cache(maxsize=None)
def encode(label: str) -> tuple[int, frozenset | None, int]:
    """``(root, intervals, bass)`` with the bass in semitones above the root.

    The root is -1 for no chord. The intervals are None for a quality this
    cannot parse, which keeps the label out of every quality score.
    """
    root, quality, bass = split_chord(label)
    if root == NO_CHORD:
        return -1, frozenset(), 0
    intervals = QUALITY_INTERVALS.get(quality) or _EXTRA_INTERVALS.get(quality)
    base = root_index(root)
    bass_index = root_index(bass) if bass else -1
    offset = (bass_index - base) % 12 if bass_index >= 0 else 0
    return base, (frozenset(intervals) if intervals is not None else None), offset


def _triad(intervals: frozenset) -> frozenset:
    return frozenset(i for i in intervals if i < 8)


def compare(reference: str, estimate: str, level: str) -> float | None:
    """1 for a match, 0 for a miss, None when the reference is out of scope."""
    ref_root, ref_iv, ref_bass = encode(reference)
    est_root, est_iv, est_bass = encode(estimate)
    if ref_root < 0:
        return float(est_root < 0)
    if level == "root":
        return float(ref_root == est_root)
    if ref_iv is None:
        return None
    if level in ("majmin", "majmin_inv"):
        triad = _triad(ref_iv)
        if triad not in (_MAJ, _MIN):
            return None
        if level == "majmin_inv" and ref_bass not in (0, *sorted(triad)):
            return None
        same = ref_root == est_root and est_iv is not None and _triad(est_iv) == triad
        if level == "majmin_inv":
            same = same and est_bass == ref_bass
        return float(same)
    if level == "sevenths":
        if ref_iv not in _SEVENTHS:
            return None
        return float(ref_root == est_root and est_iv == ref_iv)
    raise ValueError(f"unknown level {level!r}")


def score(reference: list[str], estimate: list[str], level: str) -> float:
    """Fraction of in-scope samples that match; nan when none are in scope."""
    hit = total = 0
    for (ref, est), count in Counter(zip(reference, estimate)).items():
        result = compare(ref, est, level)
        if result is None:
            continue
        hit += result * count
        total += count
    return hit / total if total else float("nan")


def _run_ids(labels: list[str]) -> list[int]:
    ids, current = [], -1
    for index, label in enumerate(labels):
        if index == 0 or label != labels[index - 1]:
            current += 1
        ids.append(current)
    return ids


def _directional_hamming(a: list[int], b: list[int]) -> float:
    """Share of samples outside their segment's best match in the other."""
    best: dict[int, int] = {}
    for (segment, _other), count in Counter(zip(a, b)).items():
        best[segment] = max(best.get(segment, 0), count)
    return 1.0 - sum(best.values()) / len(a)


def segmentation(reference: list[str], estimate: list[str]) -> float:
    """``min(1 - over, 1 - under)``; 1.0 means the boundaries agree exactly."""
    if not reference:
        return float("nan")
    ref_ids = _run_ids([_full(label) for label in reference])
    est_ids = _run_ids([_full(label) for label in estimate])
    over = _directional_hamming(ref_ids, est_ids)
    under = _directional_hamming(est_ids, ref_ids)
    return min(1.0 - over, 1.0 - under)


def _full(label: str) -> tuple:
    return encode(label)


def all_scores(reference: list[str], estimate: list[str]) -> dict[str, float]:
    scores = {level: score(reference, estimate, level) for level in LEVELS}
    scores["seg"] = segmentation(reference, estimate)
    return scores


def sign_test(a: list[float], b: list[float], tie: float = 0.001) -> tuple[int, int, float]:
    """Paired two-sided sign test: ``(wins for b, losses for b, p)``.

    Per-song differences within ``tie`` count as neither. With fifteen songs a
    mean gain can rest on two or three of them; this says whether most songs
    moved the same way.
    """
    wins = sum(1 for x, y in zip(a, b) if y - x > tie)
    losses = sum(1 for x, y in zip(a, b) if x - y > tie)
    n = wins + losses
    if n == 0:
        return 0, 0, 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(wins, losses) + 1)) / 2 ** n
    return wins, losses, min(1.0, 2 * tail)


def is_hebrew(name: str) -> bool:
    return any("֐" <= ch <= "׿" for ch in name)
