"""When each lyric word is sung: the grades of evidence and how they combine.

The rules held here: a word Whisper heard keeps its time; LRClib's times are
shifted onto this recording by one offset, or not used at all when no offset
fits; forced alignment fills a gap only with words in order inside it; and
what is left is shared out by length - never squeezed into a fixed window.
"""

import numpy as np
import pytest

from vidichord.lyrics import providers, timing
from vidichord.lyrics.align import TimedWord
from vidichord.lyrics.normalize import normalize_word
from vidichord.pipeline import stage2_lyrics


def heard(start, end=None):
    return timing.Timing(start, end if end is not None else start + 0.3, timing.HEARD)


def raw(text, start):
    return TimedWord(key=normalize_word(text), start=start, end=start + 0.3)


# -- LRC offset ---------------------------------------------------------------


def test_the_offset_is_the_median_shift_between_heard_and_lrc_times():
    offset, spread = timing.lrc_offset([(12.0, 10.0), (22.1, 20.0), (31.9, 30.0), (50.0, 30.0)])
    assert offset == pytest.approx(2.0, abs=0.1)
    assert spread < 0.2


def test_lrc_times_fill_unheard_words_shifted_onto_this_recording():
    timings = [heard(12.0), timing.Timing(), heard(22.0), timing.Timing(), heard(32.0)]
    report = timing.Report()
    timing.apply_lrc(timings, [10.0, 15.0, 20.0, 25.0, 30.0], report)
    assert report.lrc_offset == pytest.approx(2.0)
    assert timings[1].start == pytest.approx(17.0) and timings[1].how == timing.LRC
    assert timings[3].start == pytest.approx(27.0)
    # Heard words are measured; LRC never overrides them.
    assert timings[0].start == 12.0 and timings[0].how == timing.HEARD


def test_lrc_times_from_another_edit_are_not_used():
    timings = [heard(5.0), heard(40.0), timing.Timing(), heard(90.0), heard(100.0)]
    report = timing.Report()
    timing.apply_lrc(timings, [10.0, 20.0, 30.0, 40.0, 50.0], report)
    assert report.lrc_rejected
    assert timings[2].start is None


def test_an_lrc_time_that_contradicts_the_heard_words_around_it_is_skipped():
    timings = [heard(10.0), timing.Timing(), heard(12.0)]
    timing.apply_lrc(timings, [10.0, 20.0, 12.0], timing.Report())
    assert timings[1].start is None


# -- forced alignment ---------------------------------------------------------


def test_a_gap_is_aligned_inside_the_window_its_neighbours_leave():
    timings = [heard(10.0, 10.5), timing.Timing(), timing.Timing(), heard(14.0)]
    seen = []

    def aligner(windows):
        seen.extend(windows)
        return [[(11.0, 11.6), (12.0, 13.0)]]

    timing.align_gaps(timings, ["a", "word", "pair", "b"], aligner, horizon=60.0)
    (start, end, words), = seen
    assert start <= 10.5 and end >= 14.0 and end - start < 5.0
    assert words == ["word", "pair"]
    assert [t.how for t in timings] == [timing.HEARD, timing.ALIGNED, timing.ALIGNED, timing.HEARD]
    assert timings[1].start == 11.0 and timings[2].start == 12.0


@pytest.mark.parametrize("result", [
    [(12.0, 12.5), (11.0, 11.5)],   # out of order
    [(20.0, 20.5), (21.0, 21.5)],   # outside the gap
    [(11.0, 11.01), (11.0, 11.01)], # collapsed onto one instant
    None,                           # the aligner gave up
])
def test_an_alignment_that_does_not_fit_the_gap_is_not_used(result):
    timings = [heard(10.0, 10.5), timing.Timing(), timing.Timing(), heard(14.0)]
    timing.align_gaps(timings, ["a", "word", "pair", "b"], lambda windows: [result], horizon=60.0)
    assert timings[1].start is None and timings[2].start is None


def test_a_gap_longer_than_whispers_window_is_not_sent():
    timings = [heard(10.0), timing.Timing(), heard(80.0)]
    called = []
    timing.align_gaps(timings, ["a", "b", "c"], lambda w: called.append(w) or [], horizon=100.0)
    assert not called


# -- estimates ----------------------------------------------------------------


def test_a_gap_is_shared_out_by_word_length():
    timings = [heard(10.0, 10.0), timing.Timing(), timing.Timing(), heard(20.0)]
    timing.estimate(timings, [1, 18, 2, 1], horizon=60.0)
    long_word = timings[2].start - timings[1].start
    short_word = timings[3].start - timings[2].start
    assert long_word > 5 * short_word
    assert all(t.how in (timing.HEARD, timing.ESTIMATED) for t in timings)


def test_words_after_the_last_timed_one_do_not_spread_over_the_whole_outro():
    timings = [heard(10.0, 10.5), timing.Timing(), timing.Timing()]
    timing.estimate(timings, [3, 3, 3], horizon=300.0)
    assert timings[2].start < 12.0


def test_every_word_ends_where_the_next_begins_on_its_line():
    timings = [heard(1.0, None), timing.Timing(1.5, None, timing.ESTIMATED), timing.Timing(9.0, None, timing.ESTIMATED)]
    timings[0].end = None
    timing.close_ends(timings, [True, False])
    assert timings[0].end == 1.5
    assert timings[1].end == pytest.approx(2.0)  # next word is on another line


# -- stage 2 line building ----------------------------------------------------


def test_a_long_line_is_not_squeezed_into_four_seconds():
    """LRC used to rescale every line into at most 4 s, so the chords of a
    long line landed early."""
    lines = ["one two three four five six"]
    words = [raw(word, 10.0 + 1.5 * index) for index, word in enumerate(lines[0].split())]
    built, _report = stage2_lyrics._build_lines(lines, words, 60.0, [10.0])
    assert built[0].words[-1].start == pytest.approx(17.5)


def test_word_synced_lyrics_time_words_whisper_missed():
    lines = ["alpha beta gamma delta"]
    words = [raw("alpha", 12.0), raw("delta", 18.0)]
    lrc_words = [[("alpha", 10.0), ("beta", 12.0), ("gamma", 14.0), ("delta", 16.0)]]
    built, report = stage2_lyrics._build_lines(lines, words, 60.0, [10.0], lrc_words)
    timed = built[0].words
    assert report.lrc_offset == pytest.approx(2.0)
    assert [w.timing for w in timed] == ["heard", "lrc", "lrc", "heard"]
    assert timed[1].start == pytest.approx(14.0) and timed[2].start == pytest.approx(16.0)


def test_every_lyric_word_says_how_it_was_timed():
    lines = ["la la la", "end of song"]
    words = [raw("la", 1.0), raw("end", 5.0)]
    built, _ = stage2_lyrics._build_lines(lines, words, 30.0, None)
    hows = [w.timing for line in built for w in line.words]
    assert hows.count("heard") == 2 and "estimated" in hows
    assert built[1].words[0].timing == "heard"  # "end" can only be one word
    assert all(how in ("heard", "lrc", "aligned", "estimated") for how in hows)


# -- LRClib -------------------------------------------------------------------

LYRICSFILE = """version: '1.0'
lines:
- text: I found a love
  start_ms: 3120
  words:
  - text: 'I '
    start_ms: 3120
  - text: 'found '
    start_ms: 3220
  - text: 'a '
    start_ms: 3550
  - text: love
    start_ms: 3630
"""


def test_word_sync_is_read_from_the_lyricsfile():
    assert providers.parse_word_sync(LYRICSFILE) == [
        [("I", 3.12), ("found", 3.22), ("a", 3.55), ("love", 3.63)]
    ]


@pytest.mark.parametrize("document", [None, "", "lines: []", "not: [valid", "lines:\n- text: x\n"])
def test_a_lyricsfile_without_word_times_gives_none(document):
    assert providers.parse_word_sync(document) is None


def test_lrclib_prefers_the_same_edit_and_then_word_sync(monkeypatch):
    items = [
        {"trackName": "Far", "artistName": "A", "plainLyrics": "x", "syncedLyrics": "[00:01.00]x",
         "duration": 300.0, "hasWordSync": True, "lyricsfile": LYRICSFILE},
        {"trackName": "Close", "artistName": "A", "plainLyrics": "x", "syncedLyrics": "[00:01.00]x",
         "duration": 241.0, "hasWordSync": False},
        {"trackName": "Close, words", "artistName": "A", "plainLyrics": "x", "syncedLyrics": "[00:01.00]x",
         "duration": 239.5, "hasWordSync": True, "lyricsfile": LYRICSFILE},
    ]

    class Response:
        status_code = 200
        headers = {}

        def json(self):
            return items

    monkeypatch.setattr(providers._SESSION, "get", lambda *a, **k: Response())
    match = providers.fetch_lrclib("song", expected_duration=240.0)
    assert match.title == "Close, words"
    assert match.word_lines and match.word_lines[0][0] == ("I", 3.12)


def test_lrclib_waits_as_long_as_it_asks_then_retries(monkeypatch):
    calls, slept = [], []

    class Busy:
        status_code = 429
        headers = {"Retry-After": "2"}

    class Ok:
        status_code = 200
        headers = {}

        def json(self):
            return [{"trackName": "T", "artistName": "A", "plainLyrics": "words"}]

    monkeypatch.setattr(providers._SESSION, "get", lambda *a, **k: calls.append(1) or (Busy() if len(calls) == 1 else Ok()))
    monkeypatch.setattr(providers.time, "sleep", slept.append)
    assert providers.fetch_lrclib("song").title == "T"
    assert slept == [2.0]
