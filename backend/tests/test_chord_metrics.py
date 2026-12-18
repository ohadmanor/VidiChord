"""The tuner's mir_eval-style chord scores."""
import math

import pytest

from tools import chord_metrics as cm


@pytest.mark.parametrize("ref, est, level, expected", [
    ("C", "C", "root", 1.0),
    ("C", "Cm", "root", 1.0),
    ("C", "Db", "root", 0.0),
    ("N", "N", "majmin", 1.0),
    ("N", "C", "majmin", 0.0),
    ("C", "N", "majmin", 0.0),
    # Sevenths count by their triad at majmin, by exact quality at sevenths.
    ("C7", "C", "majmin", 1.0),
    ("Cmaj7", "C7", "majmin", 1.0),
    ("Cmaj7", "C7", "sevenths", 0.0),
    ("Am7", "Am7", "sevenths", 1.0),
    ("Am7", "Am", "sevenths", 0.0),
    # A sus4 estimate is not a major chord, unlike under triad_of.
    ("C", "Csus4", "majmin", 0.0),
    # Enharmonics are the same pitch class.
    ("A#", "Bb", "majmin", 1.0),
    ("E/Ab", "E/G#", "majmin_inv", 1.0),
    ("E/Ab", "E", "majmin_inv", 0.0),
    ("E/Ab", "E", "majmin", 1.0),
])
def test_compare(ref, est, level, expected):
    assert cm.compare(ref, est, level) == expected


@pytest.mark.parametrize("ref, level", [
    ("Csus4", "majmin"),     # neither major nor minor
    ("Cdim", "majmin"),
    ("F6", "sevenths"),      # not one of the five seventh-level qualities
    ("C/Bb", "majmin_inv"),  # bass outside the triad
    ("Cweird", "majmin"),    # unparseable quality
])
def test_out_of_scope_references_are_left_out(ref, level):
    assert cm.compare(ref, "C", level) is None


def test_unparseable_reference_still_scores_its_root():
    assert cm.compare("Cweird", "C", "root") == 1.0


def test_score_ignores_out_of_scope_samples():
    ref = ["C", "C", "Csus4", "Am"]
    est = ["C", "G", "C", "Am"]
    assert cm.score(ref, est, "majmin") == pytest.approx(2 / 3)
    assert math.isnan(cm.score(["Csus4"], ["C"], "majmin"))


def test_segmentation_sees_flicker_that_majmin_forgives():
    ref = ["C"] * 8 + ["G"] * 8
    steady = ["C"] * 8 + ["G"] * 8
    flicker = ["C", "Am"] * 4 + ["G"] * 8
    assert cm.segmentation(ref, steady) == 1.0
    assert cm.segmentation(ref, flicker) < 0.8


def test_segmentation_penalises_merged_chords():
    ref = ["C"] * 8 + ["G"] * 8
    merged = ["C"] * 16
    assert cm.segmentation(ref, merged) == pytest.approx(0.5)


def test_sign_test():
    wins, losses, p = cm.sign_test([0.5] * 10, [0.6] * 9 + [0.4])
    assert (wins, losses) == (9, 1)
    assert p == pytest.approx(22 / 1024)
    assert cm.sign_test([0.5, 0.5], [0.5, 0.5]) == (0, 0, 1.0)


def test_is_hebrew():
    assert cm.is_hebrew("שלמה ארצי - תתארו לכם")
    assert cm.is_hebrew("Shlomo Artzi - האיש ההוא")
    assert not cm.is_hebrew("Radiohead - Creep")


# --- lyric timing reference -------------------------------------------------

from tools import lyric_timing as lt  # noqa: E402


def test_labels_round_trip(tmp_path):
    words = [{"text": "שלום", "start": 1.25, "timing": "heard"},
             {"text": "world", "start": 2.5, "timing": "estimated"}]
    path = tmp_path / "labels.txt"
    lt.write_labels(words, path)
    assert lt.read_labels(path) == [(1.25, "שלום"), (2.5, "world")]


def test_pairing_skips_a_deleted_label_and_stops_at_edited_lyrics():
    words = [{"text": t, "start": float(i), "timing": "heard"}
             for i, t in enumerate(["a", "b", "c", "d"])]
    # "b" was deleted as not sung; "c" pairs after it.
    assert [w["text"] for _, w in lt.pair([(0.1, "a"), (2.1, "c")], words)] == ["a", "c"]
    # A label for a word that is not there ends the pairing.
    assert len(lt.pair([(0.1, "a"), (1.0, "zzz"), (2.0, "c")], words)) == 1


def test_summary_counts_words_within_tolerance():
    text = lt.summary([0.1, 0.2, 0.5, 1.0])
    assert "within 0.3s  50.0%" in text and "n=4" in text
