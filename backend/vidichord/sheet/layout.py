"""Place chords above lyrics as a monospace text row.

A chord is written over the start of the word it belongs to - see
:func:`word_for` for which word that is. Only a change that falls in a gap with
no word near it is placed by time instead, by interpolating between the known
times of the words either side of it. Word timings come from stage 2, where the
transcript's timings have already been transferred onto the official lyric
words, so a word's character offset is known exactly rather than guessed by
searching the text.

Right-to-left text needs the columns mirrored. The lyric row is rendered by the
browser with ``dir="rtl"``, which reverses it visually, so the chord row - which
must stay ``dir="ltr"`` to preserve its spacing - is built with each chord's
column measured from the opposite edge.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Sequence

from ..models import Word

#: Columns of padding to allow per second of trailing instrumental time, so
#: chords played after the last word are not all crushed onto the line end.
_COLUMNS_PER_SECOND = 3.0

#: The most trailing time given room. A long pause after a line - before a
#: solo, say - would otherwise push its chords far off the side of the page.
_MAX_TRAILING_SECONDS = 4.0

#: How long a lyric line is assumed to last when nothing follows it.
_DEFAULT_LINE_SECONDS = 5.0

#: How far ahead of a word a chord change may land and still be written over
#: that word. Changes sit on the beat grid while sung words are timed a little
#: late: on a Hebrew ballad the change led the word it belongs to by 0.05-0.3 s
#: in nearly every bar, so it read as the tail end of the word before. Allow
#: much more and a change made during a held note jumps ahead to the next word.
SNAP_LEAD_SECONDS = 0.35


def _visual_len(text: str) -> int:
    """Display column width ignoring zero-width combining marks (e.g. niqqud)."""
    return sum(1 for ch in text if not unicodedata.combining(ch))


def _visual_offset(text: str, raw_offset: int) -> int:
    """Visual column of character index ``raw_offset`` in ``text``."""
    return _visual_len(text[: max(0, raw_offset)])


@dataclass(frozen=True)
class TimedChord:
    """A chord change at a point in time."""

    chord: str
    time: float


@dataclass(frozen=True)
class _Anchor:
    """A known correspondence between a time and a column."""

    time: float
    column: int


def _word_offset(text: str, word: Word, cursor: int) -> int:
    """Character offset of a word within a line."""
    if word.offset >= 0:
        return word.offset
    found = text.find(word.text, cursor)
    return found if found >= 0 else cursor


def _word_spans(text: str, words: Sequence[Word]) -> list[tuple[int, int] | None]:
    """Visual columns each word starts and ends at; ``None`` for an empty word."""
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for word in words:
        if not word.text:
            spans.append(None)
            continue
        offset = _word_offset(text, word, cursor)
        finish = offset + len(word.text)
        spans.append((_visual_offset(text, offset), _visual_offset(text, finish)))
        cursor = finish
    return spans


def word_for(words: Sequence[Word], time: float) -> int | None:
    """Index of the word a chord change at ``time`` is written over.

    That is the next word if it starts within :data:`SNAP_LEAD_SECONDS`, and
    otherwise the word being sung at that moment. ``None`` means the change
    falls in a gap with no word close enough to own it. ``words`` must be in
    singing order; they may span several lines.
    """
    current: int | None = None
    for index, word in enumerate(words):
        if not word.text:
            continue
        if word.start > time:
            return index if word.start - time <= SNAP_LEAD_SECONDS else current
        if time < word.end:
            current = index
    return current


def pause_word(
    words: Sequence[Word],
    time: float,
    targeted: set[int],
    opens_section: frozenset[int] = frozenset(),
) -> int | None:
    """The word a change made in a pause between words is written beside.

    Normally the word sung last before the pause, and the change goes after it.
    The next word instead, and the change goes over it, when that word is not
    in ``targeted`` - the words other changes are already written over - and
    is either nearer in time or in ``opens_section``: a chord is not left
    trailing the line before a section break. ``None`` only with no words.
    """
    previous = max(
        (i for i, word in enumerate(words) if word.text and word.end <= time),
        key=lambda i: words[i].end,
        default=None,
    )
    following = min(
        (i for i, word in enumerate(words) if word.text and word.start > time),
        key=lambda i: words[i].start,
        default=None,
    )
    if following is not None and following not in targeted and (
        previous is None
        or following in opens_section
        or words[following].start - time < time - words[previous].end
    ):
        return following
    return previous if previous is not None else following


def _next_word(spans: Sequence[tuple[int, int] | None], index: int | None) -> int | None:
    """Index of the first non-empty word after ``index``, if there is one."""
    if index is None:
        return None
    for following in range(index + 1, len(spans)):
        if spans[following] is not None:
            return following
    return None


def build_anchors(
    text: str, words: Sequence[Word], start: float, end: float
) -> list[_Anchor]:
    """Map times to columns using the line's word timings.

    Anchors are forced to be strictly increasing in time and non-decreasing in
    column, so the interpolation below is always well defined.
    """
    anchors: list[_Anchor] = [_Anchor(start, 0)]

    last_time = start
    for word, span in zip(words, _word_spans(text, words)):
        if span is None:
            continue
        anchors.append(_Anchor(word.start, span[0]))
        anchors.append(_Anchor(max(word.end, word.start), span[1]))
        last_time = max(word.end, word.start)

    # Reserve columns for any time left over after the final word.
    trailing = min(max(0.0, end - last_time), _MAX_TRAILING_SECONDS)
    anchors.append(_Anchor(end, _visual_len(text) + int(trailing * _COLUMNS_PER_SECOND)))

    cleaned: list[_Anchor] = [anchors[0]]
    for anchor in anchors[1:]:
        previous = cleaned[-1]
        if anchor.time > previous.time:
            cleaned.append(_Anchor(anchor.time, max(anchor.column, previous.column)))
        elif anchor.column > previous.column:
            # One word's end and the next word's start share a timestamp. Keep
            # the later column: at that instant the singer is on the new word,
            # so a chord landing there belongs over it.
            cleaned[-1] = _Anchor(previous.time, anchor.column)
    return cleaned


def column_for(anchors: Sequence[_Anchor], time: float) -> int:
    """Interpolate the column a given time falls on."""
    if not anchors:
        return 0
    if time <= anchors[0].time:
        return anchors[0].column
    if time >= anchors[-1].time:
        return anchors[-1].column

    for left, right in zip(anchors, anchors[1:]):
        if left.time <= time <= right.time:
            span = right.time - left.time
            if span <= 0:
                return left.column
            ratio = (time - left.time) / span
            return int(left.column + ratio * (right.column - left.column))
    return anchors[-1].column


def render_chord_row(
    text: str,
    words: Sequence[Word],
    chords: Sequence[TimedChord],
    start: float,
    end: float | None = None,
    rtl: bool = False,
    held: str | None = None,
) -> str:
    """Build the monospace chord row that sits above ``text``.

    ``chords`` are the changes this line writes. ``held`` is a chord already
    sounding as the line begins that should be written again over its start;
    it is left out if a change lands there, or so soon after that it would
    push that change off its word.

    Returns an empty string when there is nothing to write on this line.
    """
    if not chords and not held:
        return ""

    finish = end if end is not None and end > start else start + _DEFAULT_LINE_SECONDS
    anchors = build_anchors(text, words, start, finish)
    spans = _word_spans(text, words)

    # Resolve collisions in chronological (logical) order first so RTL
    # mirroring never reverses adjacent chords on short or dense lines.
    ordered = sorted(chords, key=lambda c: c.time)
    targets = [word_for(words, chord.time) for chord in ordered]
    # A change in a pause goes over the next word when that is the nearer one
    # and nothing else is written there; otherwise its time places it.
    targeted = {index for index in targets if index is not None}
    from_pause: set[int] = set()
    for position, chord in enumerate(ordered):
        if targets[position] is None:
            index = pause_word(words, chord.time, targeted)
            if index is not None and words[index].start > chord.time:
                targets[position] = index
                from_pause.add(position)
    # Each word is written with the first change that belongs to it.
    owner: dict[int, int] = {}
    for position, index in enumerate(targets):
        if index is not None:
            owner.setdefault(index, position)
    claimed = set(owner)

    raw_placements: list[tuple[int, str]] = []
    for position, (chord, index) in enumerate(zip(ordered, targets)):
        if index is not None and owner[index] == position:
            column = spans[index][0]
        elif position in from_pause:
            column = column_for(anchors, chord.time)
        else:
            # A second change on a word moves on to the next word, unless that
            # one has a change of its own. Failing that, or in a gap with no
            # word near, only the time says where it goes.
            following = _next_word(spans, index)
            if following is not None and following not in claimed:
                claimed.add(following)
                column = spans[following][0]
            else:
                column = column_for(anchors, chord.time)
        raw_placements.append((column, chord.chord))

    if held and (not raw_placements or raw_placements[0][0] > len(held)):
        raw_placements.insert(0, (0, held))

    resolved: list[tuple[int, str]] = []
    cursor = 0
    for column, chord in raw_placements:
        target = max(column, cursor)
        resolved.append((target, chord))
        cursor = target + len(chord) + 1

    # The row may need to run past the end of the lyric text.
    width = max([_visual_len(text)] + [col + len(chord) for col, chord in resolved])

    if rtl:
        placements = [
            (max(0, width - col - len(chord)), chord) for col, chord in resolved
        ]
        placements.sort(key=lambda placement: placement[0])
    else:
        placements = resolved

    row: list[str] = []
    length = 0
    for column, chord in placements:
        target = max(column, length)
        if target > length:
            row.append(" " * (target - length))
            length = target
        elif length > 0:
            # Never let two chords run together.
            row.append(" ")
            length += 1
        row.append(chord)
        length += len(chord)

    rendered = "".join(row)
    if rtl and len(rendered) < width:
        # Pad the right so the reversed row lines up with the lyric text.
        rendered += " " * (width - len(rendered))
    return rendered.rstrip() if not rtl else rendered
