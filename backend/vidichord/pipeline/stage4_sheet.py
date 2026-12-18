"""Stage 4 - assemble the song sheet.

Walks the song in playing order, emitting one block per thing the reader sees:
a bar chart for an instrumental passage, or a lyric line with its chord row.
Sections are not named on the sheet - the block that opens one is flagged
``starts_section``, and a blank line is all the reader gets.

This used to live in the Angular component, where it could not be tested
alongside the three stages it depends on. Chord placement now sits in
:mod:`vidichord.sheet.layout` with tests around it.

A chord is written where it changes and nowhere else: one held across a line
break, or into a new section, is not repeated at the start of the next line.
The only exception is a chord the reader has not been shown yet - one that
changed in a gap no line or bar chart wrote down.

Its progress messages are matched, to be reworded for the app, in
frontend/src/app/components/run-progress/run-progress.model.ts - keep the
two in step.
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Sequence

from ..models import (
    Bar,
    ChordsDoc,
    InstrumentalBlock,
    LyricBlock,
    LyricLine,
    LyricsDoc,
    NO_CHORD,
    SheetDoc,
)
from ..sheet import bars as bars_mod
from ..sheet import export, instrumental
from ..sheet.layout import TimedChord, pause_word, render_chord_row, word_for
from . import StageContext


def _chord_changes(bars: Sequence[Bar]) -> list[TimedChord]:
    """Every chord change in the song, in playing order.

    Silence (N.C.) is never written, and a chord that resumes after it has not
    changed, so it is not listed again.
    """
    found: list[TimedChord] = []
    previous = None
    for bar in bars:
        for beat in bar.beats:
            if beat.chord == NO_CHORD or beat.chord == previous:
                continue
            found.append(TimedChord(chord=beat.chord, time=beat.start))
            previous = beat.chord
    return found


def _assign_changes(
    lines: Sequence[LyricLine],
    changes: Sequence[TimedChord],
    runs: Sequence[instrumental.InstrumentalRun],
) -> dict[int, list[TimedChord]]:
    """Which lyric line writes each chord change, keyed by line index.

    A change goes on the line holding the word it is written over, which is the
    next line when the change comes just before that line's first word. A
    change in a pause between words goes after the word that ended before it,
    unless the next word is nearer in time and has no change of its own. Every
    change outside an instrumental passage is written somewhere; one inside a
    passage is left to its bar chart.
    """
    ordered = sorted(lines, key=lambda line: line.time)
    words = [word for line in ordered for word in line.words if word.text]
    word_lines = [line.index for line in ordered for word in line.words if word.text]
    # The first word of each line that opens a new section.
    section = {line.index: line.section_index for line in lines}
    opens_section = frozenset(
        position for position in range(1, len(word_lines))
        if section[word_lines[position]] != section[word_lines[position - 1]]
    )

    sung = [
        change for change in changes
        if not any(run.start <= change.time < run.end for run in runs)
    ]
    targets = [word_for(words, change.time) for change in sung]
    targeted = {index for index in targets if index is not None}

    owned: dict[int, list[TimedChord]] = {line.index: [] for line in lines}
    for change, index in zip(sung, targets):
        if index is None:
            index = pause_word(words, change.time, targeted, opens_section)
        if index is not None:
            owned[word_lines[index]].append(change)
        elif ordered:
            # No word timings at all: fall back to the line it plays during.
            before = [line for line in ordered if line.time <= change.time]
            owned[(before or ordered)[-1].index].append(change)
    for own in owned.values():
        own.sort(key=lambda change: change.time)
    return owned


def build(lyrics: LyricsDoc, chords: ChordsDoc) -> SheetDoc:
    """Interleave lyrics and chords into an ordered list of sheet blocks."""
    sheet = SheetDoc(
        title=lyrics.title,
        artist=lyrics.artist,
        key=chords.key,
        bpm=chords.bpm,
        is_rtl=lyrics.is_rtl,
    )

    runs = instrumental.detect(chords.bars, lyrics)
    # Index instrumental runs by the bar they start on, so they can be emitted
    # at the right point while walking the song.
    runs_by_start = {run.bar_positions[0]: run for run in runs}
    instrumental_bars = {position for run in runs for position in run.bar_positions}

    changes = _chord_changes(chords.bars)
    change_times = [change.time for change in changes]
    owned = _assign_changes(lyrics.lines, changes, runs)

    emitted_runs: set[int] = set()
    open_section: int | None = None
    # The chord the reader saw last, so a line can tell whether the one it
    # opens on has been written down yet.
    last_written: str | None = None

    def emit_instrumental(run: instrumental.InstrumentalRun) -> None:
        nonlocal last_written
        selected = [chords.bars[position] for position in run.bar_positions]
        sheet.blocks.append(
            InstrumentalBlock(
                kind=run.kind,
                text=bars_mod.render(selected),
                start=run.start,
                end=run.end,
                bar_indices=[bar.index for bar in selected],
                starts_section=True,
            )
        )
        written = [chord for bar in selected for chord in bar.chords]
        if written:
            last_written = written[-1]

    def emit_line(line: LyricLine) -> None:
        nonlocal open_section, last_written
        starts_section = (
            line.section_index is not None and line.section_index != open_section
        )
        if starts_section:
            open_section = line.section_index

        own = owned.get(line.index, [])
        # The chord sounding just before this line's own first change.
        cutoff = min(line.time, own[0].time) if own else line.time
        position = bisect_left(change_times, cutoff)
        held = changes[position - 1].chord if position else None
        if held == last_written:
            held = None
        # Changes in the pause after the line are spread out by their time, so
        # the row runs on far enough to hold them.
        row_end = max(
            [line.end] + [change.time + 1.0 for change in own if change.time >= line.end]
        )

        sheet.blocks.append(
            LyricBlock(
                chord_line=render_chord_row(
                    text=line.text,
                    words=line.words,
                    chords=own,
                    start=line.time,
                    end=row_end,
                    rtl=lyrics.is_rtl,
                    held=held,
                ),
                text=line.text,
                start=line.time,
                end=line.end,
                line_index=line.index,
                starts_section=starts_section,
            )
        )
        if own:
            last_written = own[-1].chord
        elif held is not None:
            last_written = held

    for bar_position, bar in enumerate(chords.bars):
        run = runs_by_start.get(bar_position)
        if run is not None:
            emit_instrumental(run)
            emitted_runs.add(bar_position)
            # A passage just broke the flow, so the vocal section that follows
            # is opened again and gets its own break.
            open_section = None
        if bar_position in instrumental_bars:
            continue

        # Emit every lyric line that starts inside this bar.
        for line in lyrics.lines:
            if bar.start <= line.time < bar.end:
                emit_line(line)

    # Lines that fell outside every bar (e.g. past the last bar or when chords
    # are missing) still keep any overlapping chords and section breaks.
    placed = {
        block.line_index for block in sheet.blocks if isinstance(block, LyricBlock)
    }
    for line in lyrics.lines:
        if line.index not in placed:
            emit_line(line)

    return sheet


def run(context: StageContext) -> None:
    project = context.project

    lyrics = project.read_optional(LyricsDoc)
    if lyrics is None:
        raise RuntimeError("Stage 2 must run before the sheet can be built")

    chords = project.read_optional(ChordsDoc)
    if chords is None:
        # A lyrics-only sheet is still worth producing.
        context.report("No chords yet - building a lyrics-only sheet.", 40.0)
        chords = ChordsDoc()

    context.report("Laying out the sheet...", 60.0)
    sheet = build(lyrics, chords)
    project.write(sheet)

    context.report("Rendering text...", 90.0)
    project.write_sheet_text(export.render_text(sheet))

    lyric_blocks = sum(1 for block in sheet.blocks if isinstance(block, LyricBlock))
    instrumental_blocks = sum(
        1 for block in sheet.blocks if isinstance(block, InstrumentalBlock)
    )
    context.report(
        f"{lyric_blocks} lyric lines, {instrumental_blocks} instrumental passages.",
        100.0,
    )
