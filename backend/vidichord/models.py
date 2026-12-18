"""Schemas for the pipeline artifacts.

Every stage reads the artifacts produced before it and writes exactly one file,
so these models are the contract between stages. They are also the wire format
for the HTTP API - the frontend renders ``SheetDoc`` directly.

    01_source.json  -> SourceDoc    stage 1, audio acquisition
    05_stems.json   -> StemsDoc     stage 5, source separation (runs 2nd)
    02_lyrics.json  -> LyricsDoc    stage 2, transcription + alignment
    03_chords.json  -> ChordsDoc    stage 3, beat/bar-aligned chords
    04_sheet.json   -> SheetDoc     stage 4, the rendered song sheet

Stage numbers are stable identifiers rather than the order stages run in;
see :data:`vidichord.pipeline.DEFAULT_ORDER`.

All times are floating-point seconds from the start of the audio.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class Artifact(BaseModel):
    """Base for every persisted document."""

    model_config = ConfigDict(extra="ignore")


# ---------------------------------------------------------------------------
# Stage 1 - source
# ---------------------------------------------------------------------------


class SourceDoc(Artifact):
    kind: Literal["youtube", "local"] = "youtube"
    url: str = ""
    video_id: str = ""
    title: str = ""
    artist: str = ""
    uploader: str = ""
    duration: float = 0.0
    audio_filename: str = "audio.wav"
    downloaded_at: str = Field(default_factory=utcnow)


# ---------------------------------------------------------------------------
# Stage 5 - stems (runs between stages 1 and 2)
# ---------------------------------------------------------------------------

#: The four parts htdemucs separates a mix into. "other" is everything that is
#: not a voice, a drum or a bass - guitars, keys, strings.
STEM_NAMES = ("vocals", "drums", "bass", "other")


class StemFile(Artifact):
    """One separated part, as written into the song folder."""

    name: str
    #: Path relative to the project root, e.g. ``stems/vocals.ogg``.
    filename: str
    bytes: int = 0


class StemsDoc(Artifact):
    """What source separation produced, or why it produced nothing.

    Written on every run of stage 5, including the runs that separate nothing:
    a document with ``unavailable`` set is how the app tells "never tried"
    apart from "cannot", and is what lets the rest of the pipeline carry on
    over the full mix without anything having failed.
    """

    model: str = ""
    device: str = "cpu"
    format: str = "opus"
    duration: float = 0.0
    #: Loudness of the isolated vocal. A separated vocal this quiet means
    #: there was nothing to separate - a far better instrumental hint than a
    #: voice-activity pass over the full mix. A hint only: whether a song has
    #: words is the user's call, never this file's.
    vocals_rms_db: float = 0.0
    #: The identity of the audio these stems were separated from, so a later
    #: stage can tell they still describe the ``audio.wav`` on disk. Same
    #: fingerprint stage 3 stores on :class:`ChordsDoc`.
    audio_fingerprint: str = ""
    separated_at: str = Field(default_factory=utcnow)
    stems: list[StemFile] = Field(default_factory=list)
    #: Empty when separation ran. Otherwise the reason it did not, in words
    #: worth showing the user - demucs not installed, separation switched off,
    #: or whatever the separator raised.
    unavailable: str = ""

    def path_for(self, name: str) -> str:
        """The relative path of one stem, or "" if this document has no such stem."""
        for stem in self.stems:
            if stem.name == name:
                return stem.filename
        return ""

    @property
    def separated(self) -> bool:
        return not self.unavailable and bool(self.stems)


# ---------------------------------------------------------------------------
# Stage 2 - lyrics
# ---------------------------------------------------------------------------


class SectionKind(StrEnum):
    """Structural role of a block of lyrics.

    ``intro``/``solo``/``outro`` only appear on instrumental blocks in the
    sheet; the lyrics document uses the vocal kinds.
    """

    INTRO = "intro"
    VERSE = "verse"
    PRE_CHORUS = "pre_chorus"
    CHORUS = "chorus"
    BRIDGE = "bridge"
    SOLO = "solo"
    INTERLUDE = "interlude"
    OUTRO = "outro"
    OTHER = "other"


class Word(Artifact):
    """A single word with its timing.

    ``offset`` is the character position of the word within its line, filled in
    for lyric words so the sheet can place chords without re-searching the
    text. It is -1 for raw transcript words, which belong to no final line.
    """

    text: str
    start: float
    end: float
    offset: int = -1
    #: How ``start`` was found, for lyric words: "heard" (Whisper transcribed
    #: it), "lrc" (LRClib's synced lyrics), "aligned" (forced alignment of
    #: the known word) or "estimated" (shared out by length). Empty on raw
    #: transcript words and on documents written before it existed.
    timing: str = ""


class LyricLine(Artifact):
    index: int
    #: Index into ``LyricsDoc.sections``; None if the line sits outside any.
    section_index: int | None = None
    time: float
    end: float
    text: str
    words: list[Word] = Field(default_factory=list)


class Section(Artifact):
    """A named run of lyric lines - the verse/chorus structure to preserve."""

    index: int
    name: str
    kind: SectionKind = SectionKind.OTHER
    #: Inclusive line range within ``LyricsDoc.lines``.
    line_start: int
    line_end: int

    def contains(self, line_index: int) -> bool:
        return self.line_start <= line_index <= self.line_end


class LyricsSource(StrEnum):
    LRCLIB = "lrclib"
    GENIUS = "genius"
    MANUAL = "manual"
    CACHE = "cache"
    #: No official lyrics found - the raw transcript is used as-is.
    RAW = "raw"
    #: The song has no lyrics at all; the sheet is chords-only bar charts.
    INSTRUMENTAL = "instrumental"


#: Hebrew block, including presentation forms.
_RTL_SCRIPT = re.compile(r"[֐-׿יִ-ﭏ]")

#: Languages written right to left that this app can produce.
RTL_LANGUAGES = frozenset({"he", "iw", "yi"})


class LyricsDoc(Artifact):
    language: str = "en"
    source: LyricsSource = LyricsSource.RAW
    title: str = ""
    artist: str = ""
    sections: list[Section] = Field(default_factory=list)
    lines: list[LyricLine] = Field(default_factory=list)

    @property
    def is_rtl(self) -> bool:
        """Whether the sheet should be laid out right to left.

        Decided from the lyrics themselves rather than the detected language
        code. The two can disagree: Whisper sometimes transliterates Hebrew
        into Latin script and reports a European language, and lyrics fetched
        from the web can be in Hebrew script even when the audio was
        misidentified. What is actually going to be rendered is what matters.
        """
        for line in self.lines:
            if _RTL_SCRIPT.search(line.text):
                return True
        if any(line.text.strip() for line in self.lines):
            # There is real text and none of it is Hebrew.
            return False
        return self.language in RTL_LANGUAGES

    def section_for(self, line_index: int) -> Section | None:
        for section in self.sections:
            if section.contains(line_index):
                return section
        return None


# ---------------------------------------------------------------------------
# Stage 3 - chords
# ---------------------------------------------------------------------------

#: Label used for "no chord sounding".
NO_CHORD = "N"


class Beat(Artifact):
    index: int
    #: Position within the bar, 1-based (1 is the downbeat).
    beat_in_bar: int
    start: float
    end: float
    chord: str = NO_CHORD
    #: Raw per-engine predictions, kept for debugging and weight tuning.
    sources: dict[str, str] = Field(default_factory=dict)


class Bar(Artifact):
    index: int
    start: float
    end: float
    beats: list[Beat] = Field(default_factory=list)

    @property
    def chords(self) -> list[str]:
        """Chords in this bar, in order, with consecutive repeats collapsed."""
        out: list[str] = []
        for beat in self.beats:
            if beat.chord != NO_CHORD and (not out or out[-1] != beat.chord):
                out.append(beat.chord)
        return out


class ChordsDoc(Artifact):
    bpm: float = 0.0
    time_signature: int = 4
    key: str = ""
    #: Beats before the first downbeat, i.e. the pickup measure length.
    pickup_beats: int = 0
    #: True when beat positions came from madmom's downbeat tracker rather
    #: than a fallback, so the bar grid can be trusted.
    downbeats_tracked: bool = False
    #: Fingerprint of the audio these predictions were computed from, so a
    #: re-run can tell whether the stored per-beat engine predictions still
    #: describe the file on disk. Empty on documents from older versions.
    audio_fingerprint: str = ""
    #: Version of the engine implementations that produced ``beat.sources``.
    #: Bumped when an engine's algorithm changes, so stored predictions from
    #: an older implementation are not re-fused as if they were current.
    engine_version: int = 0
    bars: list[Bar] = Field(default_factory=list)

    def iter_beats(self):
        for bar in self.bars:
            yield from bar.beats


# ---------------------------------------------------------------------------
# Stage 4 - sheet
# ---------------------------------------------------------------------------


class InstrumentalBlock(Artifact):
    """A run of bars with no singing, rendered as ``// C / G / Am F //``."""

    type: Literal["instrumental"] = "instrumental"
    kind: SectionKind = SectionKind.INTERLUDE
    text: str
    start: float
    end: float
    bar_indices: list[int] = Field(default_factory=list)
    #: First block of a new section. The sheet prints no section names, so this
    #: is what puts a paragraph break where a heading would otherwise go.
    starts_section: bool = False


class LyricBlock(Artifact):
    """One lyric line plus the monospace chord row that sits above it."""

    type: Literal["lyric"] = "lyric"
    #: Space-padded chord row aligned to ``text`` when rendered monospace.
    chord_line: str = ""
    text: str
    start: float
    end: float
    #: Index into ``LyricsDoc.lines``, so edits can be written back.
    line_index: int
    #: See :attr:`InstrumentalBlock.starts_section`.
    starts_section: bool = False


SheetBlock = Annotated[
    InstrumentalBlock | LyricBlock,
    Field(discriminator="type"),
]


class SheetDoc(Artifact):
    title: str = ""
    artist: str = ""
    key: str = ""
    bpm: float = 0.0
    is_rtl: bool = False
    blocks: list[SheetBlock] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


class StageState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    #: Stage 2 pauses here when no lyrics could be found automatically.
    NEEDS_INPUT = "needs_input"


class StageStatus(Artifact):
    state: StageState = StageState.PENDING
    updated_at: str = Field(default_factory=utcnow)
    message: str = ""
    error: str = ""

    def mark(self, state: StageState, message: str = "", error: str = "") -> None:
        self.state = state
        self.message = message
        self.error = error
        self.updated_at = utcnow()


class Manifest(Artifact):
    song_id: str
    title: str = ""
    artist: str = ""
    language: str = ""
    created_at: str = Field(default_factory=utcnow)
    updated_at: str = Field(default_factory=utcnow)
    stages: dict[str, StageStatus] = Field(
        default_factory=lambda: {name: StageStatus() for name in STAGE_NAMES}
    )

    def stage(self, number: int) -> StageStatus:
        return self.stages.setdefault(STAGE_NAMES[number - 1], StageStatus())


#: Stage keys in ``Manifest.stages``, indexed by stage number - 1. Stems is
#: last because it was added once 01-04 were already on disk in every song
#: folder; it runs second. Manifests written before it existed simply lack the
#: key, which ``Manifest.stage`` fills in on first use.
STAGE_NAMES = ("audio", "lyrics", "chords", "sheet", "stems")
