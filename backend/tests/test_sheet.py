"""Sheet assembly: chord placement, instrumental detection and export.

Three user requirements live here: chords must sit over the right words in
both text directions, a chord is written only where it changes, and stretches
with no singing must be written as bar charts rather than as chords floating
over nothing.
"""

import json

import pytest

from vidichord.models import (
    Bar,
    Beat,
    InstrumentalBlock,
    LyricBlock,
    LyricLine,
    LyricsDoc,
    NO_CHORD,
    Section,
    SectionKind,
    Word,
)
from vidichord.pipeline.stage4_sheet import build
from vidichord.sheet import bars as bars_mod
from vidichord.sheet import export, instrumental
from vidichord.sheet.layout import TimedChord, render_chord_row


def make_bar(index: int, start: float, chords: list[str], beat_length: float = 0.5) -> Bar:
    beats = [
        Beat(
            index=index * len(chords) + position,
            beat_in_bar=position + 1,
            start=start + position * beat_length,
            end=start + (position + 1) * beat_length,
            chord=chord,
        )
        for position, chord in enumerate(chords)
    ]
    return Bar(index=index, start=beats[0].start, end=beats[-1].end, beats=beats)


class TestBarNotation:
    def test_renders_one_group_per_bar(self):
        bars = [
            make_bar(1, 0.0, ["C", "C", "C", "C"]),
            make_bar(2, 2.0, ["G", "G", "Am", "Am"]),
        ]
        assert bars_mod.render(bars) == "// C / G Am //"

    def test_empty_bar_renders_as_a_dash(self):
        bars = [make_bar(1, 0.0, [NO_CHORD] * 4)]
        assert bars_mod.render(bars) == "// - //"

    def test_collapses_repeats_within_a_bar(self):
        bars = [make_bar(1, 0.0, ["C", "C", "G", "G"])]
        assert bars_mod.render(bars) == "// C G //"

    def test_wraps_long_passages(self):
        bars = [make_bar(i, i * 2.0, ["C"] * 4) for i in range(1, 11)]
        rendered = bars_mod.render(bars, max_bars_per_line=8)
        assert len(rendered.splitlines()) == 2

    def test_no_bars(self):
        assert bars_mod.render([]) == ""


class TestInstrumentalDetection:
    def build_lyrics(self, spans: list[tuple[float, float]]) -> LyricsDoc:
        lines = [
            LyricLine(
                index=i,
                time=start,
                end=end,
                text=f"line {i}",
                words=[Word(text=f"line{i}", start=start, end=end, offset=0)],
            )
            for i, (start, end) in enumerate(spans)
        ]
        return LyricsDoc(lines=lines)

    def test_finds_an_intro_before_the_first_vocal(self):
        bars = [make_bar(i, (i - 1) * 2.0, ["C"] * 4) for i in range(1, 9)]
        # Singing starts at 8 s, which is bar 5.
        lyrics = self.build_lyrics([(8.0, 10.0), (10.0, 12.0), (12.0, 14.0), (14.0, 16.0)])

        runs = instrumental.detect(bars, lyrics)
        assert runs, "expected an intro to be detected"
        assert runs[0].kind is SectionKind.INTRO
        assert runs[0].bar_positions[0] == 0

    def test_finds_an_outro_after_the_last_vocal(self):
        bars = [make_bar(i, (i - 1) * 2.0, ["C"] * 4) for i in range(1, 9)]
        lyrics = self.build_lyrics([(0.0, 2.0), (2.0, 4.0)])

        runs = instrumental.detect(bars, lyrics)
        assert any(run.kind is SectionKind.OUTRO for run in runs)

    def test_long_interior_gap_is_a_solo(self):
        bars = [make_bar(i, (i - 1) * 2.0, ["C"] * 4) for i in range(1, 21)]
        # Sing at the start and again at the end, leaving 16 bars in between.
        lyrics = self.build_lyrics([(0.0, 2.0), (36.0, 38.0)])

        runs = instrumental.detect(bars, lyrics)
        interior = [
            run for run in runs
            if run.kind in (SectionKind.SOLO, SectionKind.INTERLUDE)
        ]
        assert interior and interior[0].kind is SectionKind.SOLO

    def test_short_interior_gap_is_an_interlude(self):
        bars = [make_bar(i, (i - 1) * 2.0, ["C"] * 4) for i in range(1, 9)]
        lyrics = self.build_lyrics([(0.0, 2.0), (10.0, 12.0)])

        runs = instrumental.detect(bars, lyrics)
        interior = [run for run in runs if run.kind is SectionKind.INTERLUDE]
        assert interior

    def test_breathing_room_between_lines_is_not_instrumental(self):
        """A one-bar gap between phrases must not become a solo.

        The previous implementation marked any bar without a lyric line, which
        turned every breath into a spurious instrumental passage.
        """
        bars = [make_bar(i, (i - 1) * 2.0, ["C"] * 4) for i in range(1, 9)]
        lyrics = self.build_lyrics(
            [(0.0, 1.5), (4.0, 5.5), (8.0, 9.5), (12.0, 13.5)]
        )
        runs = instrumental.detect(bars, lyrics, min_bars=2)
        interior = [
            run for run in runs
            if run.kind in (SectionKind.SOLO, SectionKind.INTERLUDE)
        ]
        assert interior == []

    def test_no_bars_gives_no_runs(self):
        assert instrumental.detect([], LyricsDoc()) == []


class TestChordLayout:
    def line_words(self, text: str, timings: list[tuple[str, float, float]]) -> list[Word]:
        words = []
        cursor = 0
        for token, start, end in timings:
            offset = text.find(token, cursor)
            cursor = offset + len(token)
            words.append(Word(text=token, start=start, end=end, offset=offset))
        return words

    def test_places_chords_over_the_right_words(self):
        text = "Hello darkness my old friend"
        words = self.line_words(
            text,
            [("Hello", 0.0, 0.4), ("darkness", 0.5, 1.0),
             ("my", 1.2, 1.4), ("old", 1.6, 1.8), ("friend", 2.0, 2.5)],
        )
        row = render_chord_row(
            text, words,
            [TimedChord("C", 0.0), TimedChord("Am", 1.2), TimedChord("G", 2.0)],
            start=0.0, end=3.0, rtl=False,
        )
        assert row.startswith("C")
        assert row.index("Am") == text.index("my")
        assert row.index("G") == text.index("friend")

    def test_chords_never_run_together(self):
        text = "ab"
        words = [Word(text="ab", start=0.0, end=1.0, offset=0)]
        row = render_chord_row(
            text, words,
            [TimedChord("Cmaj7", 0.0), TimedChord("Am7", 0.05)],
            start=0.0, end=1.0, rtl=False,
        )
        assert "Cmaj7 Am7" in row or "Cmaj7  Am7" in row
        assert "Cmaj7Am7" not in row

    def test_rtl_mirrors_the_columns(self):
        """Hebrew rows are built so they read correctly once reversed.

        The lyric row is reversed by the browser at dir="rtl"; the chord row is
        not, so its columns are measured from the opposite edge.
        """
        text = "שלום לך ידידי הטוב"
        words = self.line_words(
            text,
            [("שלום", 0.0, 0.4), ("לך", 0.6, 1.0),
             ("ידידי", 1.0, 1.4), ("הטוב", 1.8, 2.2)],
        )
        row = render_chord_row(
            text, words,
            [TimedChord("Am", 0.0), TimedChord("Dm", 1.0), TimedChord("E7", 1.8)],
            start=0.0, end=2.5, rtl=True,
        )
        width = len(text)
        # Am belongs over the first word, which sits at the right-hand edge.
        assert row.index("Am") == width - len("Am")
        assert row.index("E7") == width - text.index("הטוב") - len("E7")
        assert row.index("Dm") == width - text.index("ידידי") - len("Dm")

    def test_a_change_just_before_a_word_goes_over_that_word(self):
        """Changes sit on the beat while sung words are timed a little late, so
        a change near the end of one word belongs to the word that follows."""
        text = "Hello darkness my old friend"
        words = self.line_words(
            text,
            [("Hello", 0.0, 0.4), ("darkness", 0.5, 1.2),
             ("my", 1.2, 1.4), ("old", 1.6, 1.8), ("friend", 2.0, 2.5)],
        )
        row = render_chord_row(
            text, words, [TimedChord("Am", 1.0)], start=0.0, end=3.0,
        )
        assert row.index("Am") == text.index("my")

    def test_a_change_during_a_word_goes_over_its_start(self):
        text = "Hello darkness my old friend"
        words = self.line_words(
            text,
            [("Hello", 0.0, 0.4), ("darkness", 0.5, 1.5),
             ("my", 2.0, 2.2), ("old", 2.4, 2.6), ("friend", 2.8, 3.2)],
        )
        row = render_chord_row(
            text, words, [TimedChord("Am", 1.1)], start=0.0, end=3.5,
        )
        assert row.index("Am") == text.index("darkness")

    def test_a_second_change_on_one_word_moves_to_the_next_word(self):
        text = "before the evening closes"
        timings = [("before", 0.0, 0.5), ("the", 0.5, 0.8),
                   ("evening", 0.8, 2.0), ("closes", 2.6, 3.0)]
        words = self.line_words(text, timings)
        row = render_chord_row(
            text, words, [TimedChord("Dm", 0.85), TimedChord("Bb", 1.6)],
            start=0.0, end=3.5,
        )
        assert row.index("Dm") == text.index("evening")
        assert row.index("Bb") == text.index("closes")

        # Unless the next word has a change of its own.
        row = render_chord_row(
            text, words,
            [TimedChord("Dm", 0.85), TimedChord("Bb", 1.6), TimedChord("C", 2.6)],
            start=0.0, end=3.5,
        )
        assert row.index("C") == text.index("closes")
        assert text.index("evening") < row.index("Bb") < text.index("closes")

    def test_a_held_chord_is_written_only_where_it_fits_before_the_first_change(self):
        text = "Hello darkness my old friend"
        words = self.line_words(
            text,
            [("Hello", 0.0, 0.4), ("darkness", 0.5, 1.0),
             ("my", 1.2, 1.4), ("old", 1.6, 1.8), ("friend", 2.0, 2.5)],
        )
        row = render_chord_row(
            text, words, [TimedChord("Am", 1.2)], start=0.0, end=3.0, held="G",
        )
        assert row.startswith("G ") and row.index("Am") == text.index("my")

        # A change on the first word replaces it.
        row = render_chord_row(
            text, words, [TimedChord("Am", 0.0)], start=0.0, end=3.0, held="G",
        )
        assert "G" not in row and row.startswith("Am")

        # With nothing changing, the held chord is the whole row.
        assert render_chord_row(text, words, [], start=0.0, end=3.0, held="G") == "G"

    def test_no_chords_gives_an_empty_row(self):
        assert render_chord_row("anything", [], [], start=0.0, end=1.0) == ""

    def test_a_line_with_no_word_timings_still_places_chords(self):
        row = render_chord_row(
            "some words here", [], [TimedChord("C", 0.0), TimedChord("G", 2.0)],
            start=0.0, end=4.0, rtl=False,
        )
        assert "C" in row and "G" in row


class TestSheetBuild:
    def test_interleaves_lyrics_and_instrumentals(self):
        bars = [make_bar(i, (i - 1) * 2.0, ["C"] * 4) for i in range(1, 13)]
        lyrics = LyricsDoc(
            title="Test", artist="Someone", language="en",
            sections=[Section(index=0, name="Verse 1", kind=SectionKind.VERSE,
                              line_start=0, line_end=1)],
            lines=[
                LyricLine(index=0, section_index=0, time=8.0, end=10.0, text="first line",
                          words=[Word(text="first", start=8.0, end=8.5, offset=0)]),
                LyricLine(index=1, section_index=0, time=10.0, end=12.0, text="second line",
                          words=[Word(text="second", start=10.0, end=10.5, offset=0)]),
            ],
        )
        from vidichord.models import ChordsDoc

        sheet = build(lyrics, ChordsDoc(bpm=120, key="C major", bars=bars))

        assert sheet.title == "Test"
        assert not sheet.is_rtl
        assert any(isinstance(b, InstrumentalBlock) for b in sheet.blocks)
        lyric_blocks = [b for b in sheet.blocks if isinstance(b, LyricBlock)]
        assert [b.text for b in lyric_blocks] == ["first line", "second line"]
        # The verse is never announced by name. Its first line carries the
        # break away from the intro instead, and the second follows straight on.
        assert [b.starts_section for b in lyric_blocks] == [True, False]
        assert "Verse 1" not in export.render_text(sheet)
        # C never changes after the intro's bar chart shows it, so no lyric
        # line writes it again.
        assert [b.chord_line for b in lyric_blocks] == ["", ""]

    @staticmethod
    def timed_line(index: int, section: int, start: float, end: float,
                   timings: list[tuple[str, float, float]]) -> LyricLine:
        text = " ".join(token for token, _, _ in timings)
        words, cursor = [], 0
        for token, word_start, word_end in timings:
            offset = text.index(token, cursor)
            cursor = offset + len(token)
            words.append(Word(text=token, start=word_start, end=word_end, offset=offset))
        return LyricLine(index=index, section_index=section, time=start, end=end,
                         text=text, words=words)

    def test_a_chord_is_written_only_where_it_changes(self):
        """The user's rule: a chord held across a line break - even into a new
        section - is not repeated at the start of the next line."""
        from vidichord.models import ChordsDoc

        bars = [
            make_bar(0, 0.0, ["C"] * 4),
            make_bar(1, 2.0, ["C"] * 4),
            make_bar(2, 4.0, ["C", "C", "G", "G"]),
        ]
        lyrics = LyricsDoc(lines=[
            self.timed_line(0, 0, 0.0, 2.0, [("one", 0.0, 0.8), ("two", 1.0, 1.8)]),
            self.timed_line(1, 1, 2.0, 4.0, [("three", 2.0, 2.8), ("four", 3.0, 3.8)]),
            self.timed_line(2, 1, 4.0, 6.0, [("five", 4.0, 4.8), ("six", 5.0, 5.8)]),
        ])

        sheet = build(lyrics, ChordsDoc(bars=bars))

        rows = [b.chord_line for b in sheet.blocks if isinstance(b, LyricBlock)]
        assert rows[0] == "C"
        assert rows[1] == ""
        assert rows[2].strip() == "G" and rows[2].index("G") == len("five ")

    def test_a_change_just_before_a_line_opens_that_line(self):
        """Not tacked onto the end of the line before, past its last word."""
        from vidichord.models import ChordsDoc

        bars = [make_bar(0, 0.0, ["C"] * 4), make_bar(1, 2.0, ["C", "C", "C", "G"])]
        lyrics = LyricsDoc(lines=[
            self.timed_line(0, 0, 0.0, 3.8, [("one", 0.0, 1.0), ("two", 2.0, 3.4)]),
            self.timed_line(1, 0, 3.8, 6.0, [("three", 3.8, 4.5), ("four", 4.6, 5.0)]),
        ])

        sheet = build(lyrics, ChordsDoc(bars=bars))

        rows = [b.chord_line for b in sheet.blocks if isinstance(b, LyricBlock)]
        assert rows == ["C", "G"]

    def pause_song(self, second_section: int):
        """Two lines with a pause between them that neither line's span covers,
        and F then G changing during it, nearer the first line than the second."""
        from vidichord.models import ChordsDoc

        bars = [
            make_bar(0, 0.0, ["C"] * 4),
            make_bar(1, 2.0, ["F", "G", "G", "G"]),
            make_bar(2, 4.0, ["G"] * 4),
        ]
        lyrics = LyricsDoc(lines=[
            self.timed_line(0, 0, 0.0, 2.0, [("one", 0.0, 0.8), ("two", 1.0, 2.0)]),
            self.timed_line(1, second_section, 4.0, 6.0,
                            [("three", 4.0, 4.8), ("four", 5.0, 5.8)]),
        ])
        sheet = build(lyrics, ChordsDoc(bars=bars))
        return [b.chord_line for b in sheet.blocks if isinstance(b, LyricBlock)]

    def test_changes_in_a_pause_between_lines_are_never_lost(self):
        rows = self.pause_song(second_section=0)
        # Written after the line they follow, in order; the next line opens
        # on G, which the reader has just seen, so it is not repeated.
        assert rows[0].split() == ["C", "F", "G"]
        assert rows[0].index("F") >= len("one two")
        assert rows[1] == ""

    def test_changes_in_the_pause_before_a_section_open_it(self):
        """Not left trailing the line before the blank line."""
        rows = self.pause_song(second_section=1)
        assert rows[0] == "C"
        assert rows[1].split() == ["F", "G"] and rows[1].startswith("F")

    def test_every_lyric_line_appears_even_without_chords(self):
        from vidichord.models import ChordsDoc

        lyrics = LyricsDoc(
            lines=[
                LyricLine(index=i, time=i * 2.0, end=i * 2.0 + 2.0, text=f"line {i}")
                for i in range(4)
            ]
        )
        sheet = build(lyrics, ChordsDoc())
        lyric_blocks = [b for b in sheet.blocks if isinstance(b, LyricBlock)]
        assert len(lyric_blocks) == 4

    def test_hebrew_lyrics_mark_the_sheet_rtl(self):
        from vidichord.models import ChordsDoc

        lyrics = LyricsDoc(language="he", lines=[
            LyricLine(index=0, time=0.0, end=2.0, text="שלום")
        ])
        assert build(lyrics, ChordsDoc()).is_rtl


class TestTextDirection:
    """Direction follows the text that will actually be rendered.

    The language code and the lyrics can disagree - Whisper sometimes
    transliterates Hebrew into Latin script and reports a European language,
    and web lyrics can be in Hebrew script when the audio was misidentified.
    """

    def test_hebrew_script_wins_over_a_wrong_language_code(self):
        doc = LyricsDoc(language="en", lines=[
            LyricLine(index=0, time=0.0, end=1.0, text="עוד לא תמו כל פלאיך")
        ])
        assert doc.is_rtl

    def test_latin_transliteration_is_not_treated_as_rtl(self):
        doc = LyricsDoc(language="he", lines=[
            LyricLine(index=0, time=0.0, end=1.0, text="od lo tamu kol pelaich")
        ])
        assert not doc.is_rtl

    def test_falls_back_to_the_language_code_with_no_text(self):
        assert LyricsDoc(language="he").is_rtl
        assert not LyricsDoc(language="en").is_rtl

    def test_mixed_content_with_any_hebrew_is_rtl(self):
        doc = LyricsDoc(language="en", lines=[
            LyricLine(index=0, time=0.0, end=1.0, text="intro"),
            LyricLine(index=1, time=1.0, end=2.0, text="שלום עולם"),
        ])
        assert doc.is_rtl


class TestExport:
    def test_renders_songbook_text(self):
        from vidichord.models import SheetDoc

        sheet = SheetDoc(
            title="Song", artist="Artist",
            blocks=[
                InstrumentalBlock(kind=SectionKind.INTRO, text="// C / G //",
                                  start=0.0, end=4.0, starts_section=True),
                LyricBlock(chord_line="C    G", text="hello there",
                           start=4.0, end=6.0, line_index=0, starts_section=True),
                LyricBlock(chord_line="Am   F", text="and again",
                           start=6.0, end=8.0, line_index=1),
            ],
        )
        text = export.render_text(sheet)
        assert "// C / G //" in text
        # Sections are unnamed, so a blank line is what separates them - and
        # lines within a section run on with none.
        assert text.splitlines() == [
            "// C / G //",
            "",
            "C    G",
            "hello there",
            "Am   F",
            "and again",
        ]

    def test_no_leading_blank_line_before_the_first_section(self):
        from vidichord.models import SheetDoc

        sheet = SheetDoc(blocks=[
            LyricBlock(chord_line="", text="first of all",
                       start=0.0, end=1.0, line_index=0, starts_section=True)
        ])
        assert export.render_text(sheet) == "first of all\n"

    def test_blank_chord_rows_are_dropped(self):
        from vidichord.models import SheetDoc

        sheet = SheetDoc(blocks=[
            LyricBlock(chord_line="   ", text="no chords here",
                       start=0.0, end=1.0, line_index=0)
        ])
        assert export.render_text(sheet).strip() == "no chords here"

    @pytest.mark.parametrize(
        "title,artist,expected",
        [
            ("Song", "Artist", "Song - Artist.json"),
            ("Song: A/B", "Art*ist", "Song AB - Artist.json"),
            ("Only Title", "", "Only Title.json"),
        ],
    )
    def test_filenames_are_safe(self, title, artist, expected):
        assert export.safe_filename(title, artist) == expected

    @pytest.mark.parametrize(
        "title,artist,expected",
        [
            # Windows refuses control characters; they become one space.
            ("Line one\nline two", "A", "Line one line two - A.json"),
            ("Tab\there\r", "A", "Tab here - A.json"),
            # Windows drops trailing dots and spaces, so they must not be there.
            ("Wait...", "", "Wait.json"),
            # Device names cannot be created at all.
            ("CON", "", "_CON.json"),
            ("nul.song", "", "_nul.song.json"),
            # Invisible marks would make two same-looking names differ.
            ("Zero​width", "A", "Zero width - A.json"),
            # No usable title: the artist, then the song's own id - never a
            # timestamp, which made a new file on every export.
            ("???", "Some Artist", "Untitled - Some Artist.json"),
            ("", "", "Untitled song.json"),
        ],
    )
    def test_filenames_survive_any_title(self, title, artist, expected):
        assert export.safe_filename(title, artist) == expected

    def test_a_song_with_no_names_is_named_after_its_id(self):
        assert export.safe_filename("", "", "Artist - Song [abc123]") == "Artist - Song [abc123].json"

    @pytest.mark.parametrize("title", ["t" * 400, "🎸" * 200, "ש" * 300])
    def test_long_names_fit_what_windows_allows(self, title):
        """255 UTF-16 units, an emoji being two - with room left for " (99)"."""
        name = export.safe_filename(title, "artist")
        units = sum(2 if ord(char) > 0xFFFF else 1 for char in name)
        assert units <= 255 - len(" (99)")
        assert name.endswith(".json")
        assert "\ud83c" not in name  # never half an emoji

    def test_the_songbook_id_is_the_same_every_time_and_different_per_song(self):
        assert export.songbook_id("A - B [1]") == export.songbook_id("A - B [1]")
        assert export.songbook_id("A - B [1]") != export.songbook_id("A - B [2]")

    def test_a_stray_surrogate_in_the_lyrics_does_not_break_the_file(self, tmp_path):
        from vidichord.models import SheetDoc

        sheet = SheetDoc(title="T", artist="A", blocks=[
            LyricBlock(chord_line="C", text="broken \ud83c emoji", start=0.0, end=1.0, line_index=0)
        ])
        written = export.write_export(tmp_path, sheet, "A - T [1]")

        payload = json.loads(written.read_text(encoding="utf-8"))
        assert "broken" in payload["rawText"]

    def test_payload_shape_matches_songbook(self):
        from vidichord.models import SheetDoc, SourceDoc

        sheet = SheetDoc(
            title="Green Day - Wake Me Up When September Ends (Official Audio)",
            artist="Green Day",
            key="G major",
            bpm=103.45,
            is_rtl=False,
        )
        source = SourceDoc(
            kind="youtube",
            url="https://www.youtube.com/watch?v=pGhwBFYtn1s&list=RDpGhwBFYtn1s",
            video_id="pGhwBFYtn1s",
        )
        payload = export.songbook_payload(sheet, source=source)
        assert payload["title"] == "Wake Me Up When September Ends"
        assert payload["artist"] == "Green Day"
        assert payload["key"] == "G"
        assert payload["bpm"] == 103
        assert payload["isRTL"] is False
        assert payload["youtubeUrl"] == "https://www.youtube.com/watch?v=pGhwBFYtn1s"
        assert payload["modifiedByUser"] is True
        assert "rawText" in payload

    def test_payload_omits_invalid_bpm_and_local_source_url(self):
        from vidichord.models import SheetDoc, SourceDoc

        sheet = SheetDoc(title="T", artist="A", key="G major", bpm=0.0, is_rtl=True)
        source = SourceDoc(kind="local", url=r"C:\music\song.mp3")
        payload = export.songbook_payload(sheet, source=source)
        assert "bpm" not in payload
        assert "youtubeUrl" not in payload
        assert payload["isRTL"] is True


class TestSongbookFile:
    """What songbook does with the file, not only whether it is written."""

    @pytest.mark.parametrize(
        "title,artist,expected",
        [
            (
                "Green Day - Wake Me Up When September Ends (Official Audio)",
                "Green Day",
                "Wake Me Up When September Ends",
            ),
            (
                "Nothing Compares 2 U (Official Music Video) [HD]",
                "Sinéad O'Connor",
                "Nothing Compares 2 U",
            ),
            (
                "מזל שאתה פה (Prod. by Shchori & Ariel)",
                "מיקה משה",
                "מזל שאתה פה",
            ),
            ("לחיות | הקליפ הרשמי", "רמי קלינשטיין וקרן פלס", "לחיות"),
            ("מסתובב - קליפ", "אביב גפן ומתי כספי", "מסתובב"),
            ("Don't You (Forget About Me)", "Simple Minds", "Don't You (Forget About Me)"),
            ("Hotel California (Acoustic)", "Eagles", "Hotel California (Acoustic)"),
            ("Audio", "Artist", "Audio"),
        ],
    )
    def test_the_title_is_cleaned_for_songbook(self, title, artist, expected):
        assert export.songbook_title(title, artist) == expected

    @pytest.mark.parametrize(
        "bpm,expected",
        [
            (103.45, 103),
            (83.6, 84),
            (40.0, 40),
            (250.0, 250),
            (0.0, None),
            (-10.0, None),
            (39.0, None),
            (251.0, None),
            (float("nan"), None),
            (None, None),
        ],
    )
    def test_the_bpm_is_rounded_and_bounded_for_songbook(self, bpm, expected):
        assert export.songbook_bpm(bpm) == expected

    def test_the_youtube_url_is_canonical_and_local_files_have_none(self):
        from vidichord.models import SourceDoc

        yt_with_id = SourceDoc(
            kind="youtube",
            url="https://www.youtube.com/watch?v=bXjJPe-XgVA&list=RDbXjJPe-XgVA&start_radio=1",
            video_id="bXjJPe-XgVA",
        )
        assert export.songbook_youtube_url(yt_with_id) == "https://www.youtube.com/watch?v=bXjJPe-XgVA"

        yt_url_only = SourceDoc(kind="youtube", url="https://youtu.be/bXjJPe-XgVA")
        assert export.songbook_youtube_url(yt_url_only) == "https://youtu.be/bXjJPe-XgVA"

        local = SourceDoc(kind="local", url=r"C:\songs\demo.wav")
        assert export.songbook_youtube_url(local) == ""
        assert export.songbook_youtube_url(None) == ""

    @pytest.mark.parametrize(
        "key,expected",
        [
            ("A major", "A"),
            ("E minor", "Em"),
            ("Ab major", "G#"),   # songbook's menu has sharps only
            ("Bb minor", "A#m"),
            ("C# minor", "C#m"),
            ("Eb", "D#"),
            ("F#m", "F#m"),
            ("unknown", ""),
            ("", ""),
            (None, ""),
        ],
    )
    def test_the_key_is_spelled_the_way_songbook_takes_it(self, key, expected):
        """songbook puts the key into a menu; "A major" matched no option and was lost."""
        assert export.songbook_key(key) == expected

    def test_the_first_chord_keeps_its_place_over_its_word(self):
        """A plain strip() of the whole text moved the first chord to the start of its line."""
        from vidichord.models import SheetDoc

        sheet = SheetDoc(blocks=[
            LyricBlock(chord_line="          G", text="Well I woke up this morning",
                       start=0.0, end=1.0, line_index=0),
        ])
        assert export.render_text(sheet).splitlines()[0] == "          G"

    def test_an_earlier_export_marked_hidden_is_updated(self, tmp_path):
        """Windows refuses to open a hidden file for writing; replacing it works."""
        import subprocess
        import sys as _sys

        from vidichord.models import SheetDoc

        sheet = SheetDoc(title="T", artist="A", blocks=[
            LyricBlock(chord_line="C", text="one", start=0.0, end=1.0, line_index=0)
        ])
        first = export.write_export(tmp_path, sheet, "A - T [1]")
        if _sys.platform == "win32":
            subprocess.run(["attrib", "+h", str(first)], check=True)

        again = export.write_export(tmp_path, sheet, "A - T [1]")

        assert again == first
        assert json.loads(again.read_text(encoding="utf-8"))["title"] == "T"


class TestRtlAndNiqqud:
    def test_rtl_chords_preserve_chronological_order_on_collision(self):
        row = render_chord_row(
            "מילה",
            [],
            [TimedChord(time=0.0, chord="Am"), TimedChord(time=0.5, chord="Dm")],
            start=0.0,
            end=2.0,
            rtl=True,
        )
        # Rendered chronologically then mirrored for RTL display so the earlier
        # chord ("Am") stays to the right of the later chord ("Dm").
        assert row.index("Dm") < row.index("Am")

    def test_hebrew_niqqud_does_not_inflate_chord_column_offset(self):
        from vidichord.sheet.layout import _visual_len

        plain = "שלום עולם"
        vocalized = "שָׁלוֹם עוֹלָם"
        assert _visual_len(vocalized) == _visual_len(plain)
        row_plain = render_chord_row(plain, [], [TimedChord(time=2.0, chord="C")], start=0.0, end=2.0)
        row_niqqud = render_chord_row(vocalized, [], [TimedChord(time=2.0, chord="C")], start=0.0, end=2.0)
        assert row_niqqud == row_plain
