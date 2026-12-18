"""Stage 2 - lyrics with timestamps.

Whisper hears *when* words are sung accurately but *what* is sung poorly, and
published lyrics are the reverse. So the transcript is used purely as a timing
reference and the words come from LRClib or Genius, aligned onto it.

What gets transcribed is the separated vocal when stage 5 produced one, and
the full mix otherwise. Whisper was trained on speech rather than on a band,
so an isolated voice is where its word timings are at their best - and those
timings are the whole of what this stage keeps from it.

Three things this stage guarantees for later stages:

* the language is identified once, and only the matching model transcribes;
* verse/chorus structure survives as data, not as tags inside a text blob;
* every lyric word carries a timestamp and its column in its line, which is
  what lets stage 4 put chords over the right syllables.

The raw transcript is cached beside the artifact, so choosing to paste lyrics
after an automatic lookup fails does not re-run the slowest step.

Its progress messages are matched, to be reworded for the app, in
frontend/src/app/components/run-progress/run-progress.model.ts - keep the
two in step.
"""

from __future__ import annotations

import json
import os
import re

from ..lyrics import align as align_mod
from ..lyrics import providers, structure
from ..lyrics import timing as timing_mod
from ..lyrics.normalize import normalize_word
from ..lyrics import whisper_engine
from ..lyrics.whisper_engine import WhisperEngine
from ..models import LyricLine, LyricsDoc, LyricsSource, SourceDoc, StemsDoc, Word
from ..project import audio_fingerprint
from . import NeedsUserInput, StageContext

#: Cache of the Whisper transcript, so a re-run need not transcribe again.
TRANSCRIPT_FILENAME = "02_transcript.json"

#: Bracketed parts of a video title, which describe the upload and not the
#: song. See :func:`_title_variants`.
_TITLE_NOISE = re.compile(r"[(\[][^)\]]*[)\]]")

#: A trailing annotation after a vertical bar - "| Official Video",
#: "| הקליפ הרשמי". The song's name is whatever precedes it.
_TITLE_TAIL = re.compile(r"\s*\|.*$")

#: Vocabulary overlap required before a search hit is accepted.
_MIN_OVERLAP_FILENAME = 0.30
_MIN_OVERLAP_SNIPPET = 0.25

#: Filenames made only of these words carry no useful search signal.
_GENERIC_TERMS = {
    "test", "audio", "sample", "track", "song", "recording", "voice", "mic",
    "he", "en", "untitled", "unknown",
}

#: Assumed length of the final lyric line, which has nothing after it.
_TRAILING_LINE_SECONDS = 4.0

#: A gap this short between lines is treated as part of the earlier line;
#: anything longer is a genuine break in the singing.
_MAX_GAP_TO_ABSORB = 4.0

#: A separated vocal quieter than this holds nothing but bleed from the band -
#: the strongest evidence available that a song is instrumental. Still only a
#: hint: whether a song has words is the user's call, never this module's.
_SILENT_VOCAL_DB = -45.0


# ---------------------------------------------------------------------------
# What gets transcribed
# ---------------------------------------------------------------------------


def _stems(context: StageContext) -> StemsDoc | None:
    """The song's stems, if they exist and still describe the audio on disk.

    A stale fingerprint means the audio was replaced after separation - a
    re-added local file, say - so the stems are of another recording, and
    transcribing them would time a performance nobody is going to hear.
    """
    document = context.project.read_optional(StemsDoc)
    if document is None or not document.separated:
        return None
    if document.audio_fingerprint != audio_fingerprint(context.project.audio_path):
        return None
    return document


def _transcription_input(context: StageContext) -> tuple[str, str]:
    """``(path, kind)`` of the audio to transcribe: the vocal, or the mix."""
    document = _stems(context)
    if document is not None:
        relative = document.path_for("vocals")
        if relative:
            candidate = context.project.root / relative
            if candidate.is_file():
                return str(candidate), "vocals"
    return str(context.project.audio_path), "mix"


# ---------------------------------------------------------------------------
# Transcript caching
# ---------------------------------------------------------------------------


def _load_transcript(
    context: StageContext, expected_input: str | None = None
) -> tuple[str, list[dict], bool] | None:
    """A cached transcript, if one exists that this build still trusts.

    The detector that chose the language is recorded alongside it, because a
    transcript is only as good as that choice: the wrong language means the
    wrong model transcribed the song, and no amount of re-running the later
    steps recovers from it. When the detector changes, everything it decided
    has to be decided again - so a transcript written by a different one, or
    by a build too old to say which, is discarded rather than reused.

    What was fed to Whisper is recorded for the same reason. A transcript of
    the full mix is not the transcript this stage would produce now that a
    separated vocal exists, so ``expected_input`` discards it instead of
    letting the worse timings outlive the separation.
    """
    path = context.project.root / TRANSCRIPT_FILENAME
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None

    if data.get("detector") != whisper_engine.DETECTION_MODEL:
        return None
    # Transcripts written before separation existed were made from the mix.
    if expected_input is not None and data.get("input", "mix") != expected_input:
        return None
    # Transcripts from before the flag existed default to True: a cache must
    # never be what quietly declares a song instrumental.
    return (
        data.get("language", ""),
        data.get("segments", []),
        bool(data.get("vocals_detected", True)),
    )


def _save_transcript(
    context: StageContext,
    language: str,
    segments: list[dict],
    vocals_detected: bool,
    audio_input: str,
) -> None:
    path = context.project.root / TRANSCRIPT_FILENAME
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "detector": whisper_engine.DETECTION_MODEL,
                "input": audio_input,
                "language": language,
                "segments": segments,
                "vocals_detected": vocals_detected,
            },
            handle,
            ensure_ascii=False,
        )


def _transcribe(context: StageContext) -> tuple[str, list[dict], bool]:
    """Transcribe the audio, reusing a cached transcript when one exists."""
    requested = context.param("language")
    audio_path, audio_input = _transcription_input(context)

    if not context.param("retranscribe", False):
        cached = _load_transcript(context, expected_input=audio_input)
        # A cached transcript in the wrong language is worse than useless: it
        # was produced by the wrong model. Asking for a specific language has
        # to override the cache.
        if cached is not None and (requested is None or cached[0] == requested):
            context.report("Reusing cached transcript.", 30.0)
            return cached
        if cached is not None:
            context.report(
                f"Cached transcript is {cached[0]}, but {requested} was asked "
                "for - transcribing again.",
                None,
            )

    if audio_input == "vocals":
        context.report("Transcribing the separated vocal.", None)

    engine = WhisperEngine()
    prompt = context.param("lyrics") if context.param("choice") == "manual" else None

    transcript = engine.transcribe(
        audio_path,
        language=context.param("language"),
        initial_prompt=prompt,
        # Transcription fills 5-38% of the stage: run() reports 5 just before
        # it, and 40 once the lookup starts.
        on_progress=lambda message, fraction=None: context.report(
            message, None if fraction is None else 5.0 + 33.0 * fraction
        ),
    )
    segments = transcript.as_dicts()
    _save_transcript(
        context,
        transcript.language,
        segments,
        transcript.vocals_detected,
        audio_input,
    )
    return transcript.language, segments, transcript.vocals_detected


# ---------------------------------------------------------------------------
# Finding official lyrics
# ---------------------------------------------------------------------------


def _snippets(segments: list[dict]) -> list[str]:
    """Short phrases from across the transcript, for searching by."""
    words: list[str] = []
    for segment in segments:
        words.extend(str(segment.get("text", "")).split())

    total = len(words)
    if not total:
        return []

    candidates: list[str] = []
    seen: set[str] = set()
    for position in (0, total // 4, total // 2):
        snippet = " ".join(words[position: position + 6]).strip()
        if snippet and snippet not in seen:
            candidates.append(snippet)
            seen.add(snippet)

    longer = " ".join(words[:12]).strip()
    if longer and longer not in seen:
        candidates.append(longer)
    return candidates


def _title_variants(title: str) -> list[str]:
    """Search forms of a video title, most specific first.

    An uploader's additions - "(Official Video)", "[HD]", "| הקליפ הרשמי", the
    name of the project a recording came from - describe the upload rather
    than the song, and no lyrics database is indexed under them. Searching
    them away as well is often the difference between one hit and none.
    """
    variants: list[str] = []
    for candidate in (title, _TITLE_TAIL.sub("", title)):
        for form in (candidate, _TITLE_NOISE.sub(" ", candidate)):
            cleaned = " ".join(form.split())
            if cleaned and cleaned not in variants:
                variants.append(cleaned)
    return variants


_NON_LATIN_SCRIPT = re.compile(r"[^\x00-\x7f]")


def _lookup(
    context: StageContext, segments: list[dict], source: SourceDoc
) -> providers.LyricsMatch | None:
    """Search for official lyrics, most reliable signal first."""
    transcript_text = " ".join(str(s.get("text", "")) for s in segments)
    expected_duration = source.duration if source.duration > 0 else None

    # 1. The title and artist we already know from the video metadata.
    for title in _title_variants(source.title) if source.title else []:
        query = f"{title} {source.artist}".strip()
        context.report(f"Searching LRClib for '{query}'...", None)
        match = providers.fetch_lrclib(query, expected_duration=expected_duration)
        if match is None and source.artist and source.artist != "Unknown":
            match = providers.fetch_lrclib(
                title, expected_artist=source.artist, expected_duration=expected_duration
            )
        if match is None:
            # A database may hold only another artist's recording of the same
            # song, whose words are still the right ones - so the artist is
            # not required here. Overlap with the transcript is what decides
            # whether this is the same song at all.
            match = providers.fetch_lrclib(title, expected_duration=expected_duration)
        if match is not None:
            # Overlap with the transcript is required, never waived: a title
            # match with nothing sung behind it is how an instrumental cover
            # of a known song used to come back wearing the original's lyrics.
            overlap = providers.check_overlap(transcript_text, match.lyrics)
            if overlap >= _MIN_OVERLAP_FILENAME:
                context.report(f"Found '{match.title}' by {match.artist}.", None)
                return match
            context.report(f"Rejected weak match ({overlap:.0%} overlap).", None)

    candidates = _snippets(segments)

    # 2. Phrases lifted from the transcript.
    for snippet in candidates:
        context.report(f"Searching LRClib for '{snippet}'...", None)
        match = providers.fetch_lrclib(snippet, expected_duration=expected_duration)
        if match is None:
            continue
        overlap = providers.check_overlap(transcript_text, match.lyrics)
        if overlap >= _MIN_OVERLAP_SNIPPET:
            context.report(f"Found '{match.title}' by {match.artist}.", None)
            return match

    # 3. The open web. Only search when words were actually heard: an empty or
    #    pure-instrumental transcript must not blindly attach Genius lyrics.
    if not transcript_text.strip():
        return None
    queries = candidates or ([f"{source.artist} {source.title}"] if source.title else [])
    if queries:
        context.report("Searching the web for lyrics...", None)
        match = providers.search_web_lyrics(queries)
        if match is not None:
            both_latin = (
                not _NON_LATIN_SCRIPT.search(transcript_text)
                and not _NON_LATIN_SCRIPT.search(match.lyrics)
            )
            if both_latin:
                overlap = providers.check_overlap(transcript_text, match.lyrics)
                if overlap < _MIN_OVERLAP_SNIPPET:
                    context.report(f"Rejected weak web match ({overlap:.0%} overlap).", None)
                    return None
            context.report(f"Found '{match.title}' on Genius.", None)
            return match

    return None


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def _tokenise(lines: list[str]) -> tuple[list[str], list[tuple[int, int, str]]]:
    """Split lyric lines into words, keeping each word's line and column."""
    keys: list[str] = []
    positions: list[tuple[int, int, str]] = []

    for line_index, line in enumerate(lines):
        cursor = 0
        for token in line.split():
            offset = line.find(token, cursor)
            if offset < 0:
                offset = cursor
            cursor = offset + len(token)

            key = normalize_word(token)
            if key:
                keys.append(key)
                positions.append((line_index, offset, token))
    return keys, positions


def _lrc_word_times(
    lines: list[str],
    positions: list[tuple[int, int, str]],
    lrc_times: list[float] | None,
    lrc_words: list[list[tuple[str, float]]] | None,
) -> list[float | None]:
    """An LRC time per lyric word, where LRClib had one.

    Word-synced lyrics time every word of a line whose words line up one for
    one with the lyric's; otherwise a line's LRC time belongs to its first
    word only.
    """
    times: list[float | None] = [None] * len(positions)
    first_of_line: dict[int, int] = {}
    words_of_line: dict[int, list[int]] = {}
    for index, (line_index, _offset, _token) in enumerate(positions):
        first_of_line.setdefault(line_index, index)
        words_of_line.setdefault(line_index, []).append(index)

    usable_words = lrc_words is not None and len(lrc_words) == len(lines)
    for line_index in range(len(lines)):
        indices = words_of_line.get(line_index, [])
        if not indices:
            continue
        if usable_words:
            synced = [
                start for text, start in lrc_words[line_index] if normalize_word(text)
            ]
            if len(synced) == len(indices):
                for index, start in zip(indices, synced):
                    times[index] = start
                continue
        if lrc_times is not None and line_index < len(lrc_times):
            times[first_of_line[line_index]] = lrc_times[line_index]
    return times


def _build_lines(
    lines: list[str],
    raw_words: list[align_mod.TimedWord],
    duration: float,
    lrc_times: list[float] | None,
    lrc_words: list[list[tuple[str, float]]] | None = None,
    aligner: timing_mod.Aligner | None = None,
) -> tuple[list[LyricLine], timing_mod.Report]:
    """Attach timings to every lyric line and word.

    The words Whisper heard come first; LRClib's times, shifted onto this
    recording, fill what they can; forced alignment times what is left inside
    each gap; and only then is a gap shared out by word length. See
    vidichord.lyrics.timing for the grades of evidence and why that order.
    """
    keys, positions = _tokenise(lines)
    timings = [timing_mod.Timing() for _ in keys]
    report = timing_mod.Report()

    if keys and raw_words:
        matches = align_mod.align(raw_words, keys)
        for index, raw_index in enumerate(matches):
            if raw_index is not None:
                heard = raw_words[raw_index]
                timings[index] = timing_mod.Timing(heard.start, heard.end, timing_mod.HEARD)

    if lrc_times is not None or lrc_words is not None:
        timing_mod.apply_lrc(
            timings, _lrc_word_times(lines, positions, lrc_times, lrc_words), report
        )

    horizon = duration or (raw_words[-1].end if raw_words else float(len(keys)))
    tokens = [token for _line, _offset, token in positions]
    timing_mod.align_gaps(timings, [_alignable(token) for token in tokens], aligner, horizon)
    timing_mod.estimate(timings, [len(key) + 2 for key in keys], horizon)
    same_line = [a[0] == b[0] for a, b in zip(positions, positions[1:])]
    timing_mod.close_ends(timings, same_line)

    per_line: list[list[Word]] = [[] for _ in lines]
    for (line_index, offset, token), timed in zip(positions, timings):
        start = float(timed.start or 0.0)
        per_line[line_index].append(
            Word(text=token, start=start, end=max(float(timed.end or start), start),
                 offset=offset, timing=timed.how)
        )

    built: list[LyricLine] = []
    for index, text in enumerate(lines):
        words = per_line[index]
        if words:
            start, end = words[0].start, words[-1].end
        elif built:
            start = built[-1].end
            end = start + _TRAILING_LINE_SECONDS
        else:
            start, end = 0.0, _TRAILING_LINE_SECONDS
        built.append(
            LyricLine(index=index, time=start, end=max(end, start), text=text, words=words)
        )

    # Close a small gap to the next line so a chord landing just after the last
    # word still belongs to it. A large gap is left open: nobody is singing
    # there, and stage 4 will render it as an instrumental passage. Stretching
    # every line to meet the next one instead would crowd a whole interlude's
    # worth of chords onto one short lyric.
    for index in range(len(built) - 1):
        next_start = max(built[index].time, built[index + 1].time)
        if next_start - built[index].end <= _MAX_GAP_TO_ABSORB:
            built[index].end = max(built[index].end, next_start)
        built[index].end = max(built[index].time, min(built[index].end, next_start))

    if built:
        built[-1].end = max(built[-1].end, built[-1].time + _TRAILING_LINE_SECONDS)
        if duration:
            built[-1].end = max(built[-1].time, min(built[-1].end, duration))

    return built, report


_ALIGN_STRIP = re.compile(r"[^\w'\u05F3\u05F4\u05BE-]+")


def _alignable(token: str) -> str:
    """A lyric token as Whisper should be shown it: the word, not its commas."""
    return _ALIGN_STRIP.sub("", token).strip("-'")


def _timing_summary(lines: list[LyricLine]) -> str:
    """"Timed 121 words: 101 heard, 12 aligned, 8 estimated." for the log."""
    counts: dict[str, int] = {}
    for line in lines:
        for word in line.words:
            counts[word.timing] = counts.get(word.timing, 0) + 1
    total = sum(counts.values())
    order = (timing_mod.HEARD, timing_mod.LRC, timing_mod.ALIGNED, timing_mod.ESTIMATED)
    parts = [f"{counts[how]} {'from LRClib' if how == timing_mod.LRC else how}" for how in order if counts.get(how)]
    return f"Timed {total} words: {', '.join(parts)}." if total else ""


def _lrc_line_times(lrc: str, lines_or_count: list[str] | int) -> list[float] | None:
    """Map LRC timestamps onto lyric lines when the structure matches."""
    entries = providers.parse_lrc(lrc)
    if not entries:
        return None
    line_count = lines_or_count if isinstance(lines_or_count, int) else len(lines_or_count)
    if len(entries) != line_count:
        if len(entries) < line_count:
            return None
        # Only slice when first and last lines agree closely with official lines.
        if isinstance(lines_or_count, list) and line_count > 0:
            from ..lyrics.normalize import normalize_line

            if normalize_line(entries[0][1]) != normalize_line(lines_or_count[0]):
                return None
    return [seconds for seconds, _text in entries[:line_count]]


def _aligner(context: StageContext, language: str) -> timing_mod.Aligner | None:
    """Forced alignment of known words, against the audio Whisper heard.

    The same input as the transcription - the separated vocal when there is
    one - on the small model that detected the language (see
    ``whisper_engine._align_model``). None switches alignment off:
    VIDICHORD_ALIGN=0, or no language to load a model for.
    """
    if os.environ.get("VIDICHORD_ALIGN", "1").strip() == "0" or not language:
        return None
    audio_path, _kind = _transcription_input(context)

    def align(windows: list[tuple[float, float, list[str]]]):
        count = sum(len(words) for _start, _end, words in windows)
        context.report(f"Aligning {count} words the transcript missed...", 85.0)
        try:
            return WhisperEngine().align(audio_path, language, windows)
        except Exception:
            # Alignment refines; it must never be why lyrics fail.
            import traceback

            traceback.print_exc()
            return [None] * len(windows)

    return align


# ---------------------------------------------------------------------------
# Stage entry point
# ---------------------------------------------------------------------------


def _has_words(segments: list[dict]) -> bool:
    return any(str(segment.get("text", "")).strip() for segment in segments)


def _instrumental_hint(
    context: StageContext, segments: list[dict], vocals_detected: bool
) -> str:
    """How to describe a failed lookup, given what the audio suggests.

    A hint, never a verdict. Only the user knows whether a song has words at
    all, so this decides the wording of the question and nothing else.

    A separated vocal is the better evidence when there is one: a track with
    singing on it produces a loud vocals stem, and a track without produces
    near silence. Voice activity over the full mix is the weaker fallback -
    it is judging a voice through a band.
    """
    document = _stems(context)
    if document is not None and document.vocals_rms_db <= _SILENT_VOCAL_DB:
        return (
            "No lyrics were found online, and the separated vocal track is "
            "silent - this song looks instrumental. "
        )
    if not _has_words(segments) or not vocals_detected:
        return (
            "No lyrics were found online, and no clear vocals were detected - "
            "this song may be instrumental. "
        )
    return "No lyrics were found online. "


def _publish(project, document: LyricsDoc) -> None:
    """Write the lyrics document and echo its identity onto the manifest."""
    project.write(document)
    manifest = project.read_manifest()
    manifest.title = document.title or manifest.title
    manifest.artist = document.artist or manifest.artist
    manifest.language = document.language
    project.write_manifest(manifest)


def _known_language(context: StageContext) -> str:
    """The song's language without transcribing anything to learn it.

    Marking a song instrumental means its words will never be used, so paying
    minutes of transcription just to fill in the language field would be the
    wrong trade. An override, a cached transcript or an earlier run usually
    knows it already; failing all three, the field's own default stands.
    """
    requested = context.param("language")
    if requested:
        return str(requested)
    cached = _load_transcript(context)
    if cached is not None and cached[0]:
        return cached[0]
    previous = context.project.read_optional(LyricsDoc)
    if previous is not None and previous.language:
        return previous.language
    return "en"


def _finish_instrumental(
    context: StageContext, language: str, title: str, artist: str, reason: str
) -> None:
    """Complete the stage with no lyric lines at all.

    An empty lines list is a first-class result, not a failure: stage 4 reads
    a song with no sung bars as one long instrumental and renders bar charts
    for all of it. Nothing downstream needs a lyric to exist.
    """
    context.report(reason, 90.0)
    _publish(
        context.project,
        LyricsDoc(
            language=language or "en",
            source=LyricsSource.INSTRUMENTAL,
            title=title,
            artist=artist,
        ),
    )
    context.report("Instrumental - the sheet will be chords only.", 100.0)


def run(context: StageContext) -> None:
    project = context.project
    source = project.read_optional(SourceDoc) or SourceDoc()

    if not project.audio_path.is_file():
        raise RuntimeError("Stage 1 must run before lyrics can be extracted")

    choice = context.param("choice", "auto")
    title, artist = source.title, source.artist

    if choice == "instrumental":
        _finish_instrumental(
            context,
            _known_language(context),
            title,
            artist,
            "Marked instrumental - skipping the lyrics search.",
        )
        return

    context.report("Transcribing audio...", 5.0)
    language, segments, vocals_detected = _transcribe(context)
    raw_words = align_mod.flatten_words(segments)

    official: str | None = None
    lrc: str | None = None
    lrc_words: list[list[tuple[str, float]]] | None = None
    lyrics_source = LyricsSource.RAW

    if choice == "manual":
        official = context.param("lyrics") or ""
        lyrics_source = LyricsSource.MANUAL
        context.report("Aligning pasted lyrics...", 60.0)
    elif choice == "ai":
        context.report("Using the transcript as the lyrics.", 60.0)
    else:
        context.report("Looking up official lyrics...", 40.0)
        match = _lookup(context, segments, source)
        if match is not None:
            official = match.lyrics
            lrc = match.synced_lyrics
            lrc_words = match.word_lines
            lyrics_source = match.source
            # The provider's title is the song's, without whatever the
            # uploader added to name their own video - so it is the better of
            # the two. Its artist is not: the words may have come from another
            # artist's recording of the same song, while the performance being
            # transcribed is the one in the video.
            title = match.title or title
            artist = artist if artist and artist != "Unknown" else match.artist
        else:
            # Nothing found online. That is always the user's call to make,
            # never decided here: only they know whether the song has words
            # at all. When the audio itself suggests there are none, say so -
            # a track the VAD called silent has a transcript of hallucinated
            # filler, and "use the transcript" should be picked knowing that.
            raise NeedsUserInput(
                _instrumental_hint(context, segments, vocals_detected)
                + "Continue with the transcript as is, paste the lyrics, "
                "or mark the song instrumental.",
                options=["ai", "manual", "instrumental"],
            )

    if official and official.strip():
        lines, sections = structure.analyse(official)
    else:
        # No official lyrics: fall back to the transcript, one line per phrase.
        lines = [str(s.get("text", "")).strip() for s in segments]
        lines = [line for line in lines if line]
        sections = structure.infer_sections_from_lines(lines)
        lyrics_source = LyricsSource.RAW

    if not lines:
        if choice == "manual":
            # Only section tags or blank space survived parsing. The user has
            # just said the song HAS lyrics; quietly marking it instrumental
            # would overrule them, so ask again instead.
            raise NeedsUserInput(
                "The pasted text contained no lyric lines. Paste the words "
                "themselves, use the transcript, or mark the song instrumental.",
                options=["ai", "manual", "instrumental"],
            )
        # "Use the transcript" on a track Whisper heard nothing in, or found
        # lyrics that parsed to nothing. There is nothing to time, which is an
        # instrumental result, not an error to die on.
        _finish_instrumental(
            context, language, title, artist,
            "No lyric lines could be produced - finishing as instrumental.",
        )
        return

    context.report(f"Timing {len(lines)} lines...", 75.0)
    lrc_times = _lrc_line_times(lrc, lines) if lrc else None
    built, timing_report = _build_lines(
        lines, raw_words, source.duration, lrc_times, lrc_words,
        aligner=_aligner(context, language),
    )
    if timing_report.lrc_rejected:
        context.report(
            "The synced lyrics are timed for another edit of the song; "
            "timing from the audio instead.",
            None,
        )
    elif timing_report.lrc_offset:
        context.report(
            f"Shifted the synced lyrics by {timing_report.lrc_offset:+.1f} s "
            "to fit this recording.",
            None,
        )
    summary = _timing_summary(built)
    if summary:
        context.report(summary, 95.0)

    for line in built:
        section = next(
            (s for s in sections if s.line_start <= line.index <= s.line_end), None
        )
        line.section_index = section.index if section else None

    document = LyricsDoc(
        language=language or "en",
        source=lyrics_source,
        title=title,
        artist=artist,
        sections=sections,
        lines=built,
    )
    _publish(project, document)

    context.report(
        f"{len(built)} lines across {len(sections)} sections "
        f"({lyrics_source.value}).",
        100.0,
    )
