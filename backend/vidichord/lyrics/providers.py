"""Sources of official lyrics.

Whisper supplies timing, these supply the words. Two providers, tried in order:

``LRClib``
    A lyrics API. Best case it returns *synced* LRC with per-line timestamps,
    and some entries also time every word (``hasWordSync``). Either way the
    times were made against *a* recording of the song, so stage 2 shifts
    them onto this one rather than trusting them outright.

``Genius`` (via a DuckDuckGo search)
    HTML scrape. No timing, but the pages carry ``[Verse 1]`` / ``[Chorus]``
    headers, which is where the song structure comes from.

Ported from ``lyric_extractor/core.py`` with the network calls given explicit
timeouts. LRClib, an API that asks clients to identify themselves, gets a
truthful User-Agent; the DuckDuckGo and Genius pages are fetched with a
browser's headers, because neither serves an unidentified script.
"""

from __future__ import annotations

import difflib
import re
import time
import urllib.parse
from dataclasses import dataclass
from html import unescape
from typing import Sequence

import requests

from ..models import LyricsSource

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_BROWSER_HEADERS = {
    "User-Agent": _USER_AGENT,
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}
_API_HEADERS = {"User-Agent": "VidiChord/1.0 (+https://github.com/ohadmanor/VidiChord)"}

_LRCLIB_SEARCH = "https://lrclib.net/api/search"
_DDG_HTML = "https://html.duckduckgo.com/html/"

_TIMEOUT = 20
_ATTEMPTS = 3

#: LRClib asks clients to wait as long as its Retry-After says; past this
#: many seconds the lookup moves on instead of holding the run up.
_MAX_RETRY_AFTER = 10.0

#: A recording whose length is within this of the video's is taken to be the
#: same edit - LRClib's own /api/get matches on the same tolerance.
_SAME_EDIT_SECONDS = 2.0

#: Artist-name similarity required when a query is filtered by artist.
_ARTIST_SIMILARITY = 0.6

_SESSION = requests.Session()


@dataclass
class LyricsMatch:
    """Lyrics found for a song, with whatever timing the provider had."""

    title: str
    artist: str
    lyrics: str
    source: LyricsSource
    #: Raw LRC text when the provider had per-line timings.
    synced_lyrics: str | None = None
    #: Per synced line, ``(word, start seconds)`` for every word, when the
    #: provider timed words as well as lines.
    word_lines: list[list[tuple[str, float]]] | None = None


def check_overlap(transcript: str, lyrics: str) -> float:
    """Fraction of shared vocabulary between a transcript and candidate lyrics.

    Used to reject a plausible-looking but wrong search hit. The smaller word
    set is the denominator, which keeps the measure meaningful when Whisper has
    mangled a lot of words.
    """

    def vocabulary(text: str) -> set[str]:
        words = {"".join(c for c in word.lower() if c.isalnum()) for word in text.split()}
        words.discard("")
        return words

    transcript_words = vocabulary(transcript)
    lyric_words = vocabulary(lyrics)
    if not transcript_words or not lyric_words:
        return 0.0

    shared = transcript_words & lyric_words
    return len(shared) / min(len(transcript_words), len(lyric_words))


# ---------------------------------------------------------------------------
# LRClib
# ---------------------------------------------------------------------------


def fetch_lrclib(
    query: str,
    expected_artist: str | None = None,
    expected_duration: float | None = None,
) -> LyricsMatch | None:
    """Search LRClib, preferring synced lyrics and matching artist/duration."""
    if not query.strip():
        return None

    url = f"{_LRCLIB_SEARCH}?q={urllib.parse.quote(query)}"
    for attempt in range(_ATTEMPTS):
        try:
            response = _SESSION.get(url, headers=_API_HEADERS, timeout=_TIMEOUT)
        except requests.RequestException:
            if attempt == _ATTEMPTS - 1:
                return None
            continue

        if response.status_code in (429, 503) and attempt < _ATTEMPTS - 1:
            wait = _retry_after(response)
            if wait is not None:
                time.sleep(wait)
                continue
        if response.status_code != 200:
            return None

        try:
            results = response.json()
        except ValueError:
            return None

        candidates: list[dict] = []
        for item in results:
            plain = item.get("plainLyrics")
            if not plain:
                continue
            if expected_artist:
                similarity = difflib.SequenceMatcher(
                    None,
                    expected_artist.lower(),
                    (item.get("artistName") or "").lower(),
                ).ratio()
                if similarity <= _ARTIST_SIMILARITY:
                    continue
            candidates.append(item)

        if not candidates:
            return None

        def _score(item: dict) -> tuple[int, int, int, float]:
            has_synced = 1 if item.get("syncedLyrics") else 0
            dur_penalty = 0.0
            same_edit = 0
            if expected_duration and expected_duration > 0 and item.get("duration"):
                difference = abs(float(item["duration"]) - expected_duration)
                dur_penalty = -difference
                same_edit = 1 if difference <= _SAME_EDIT_SECONDS else 0
            # Timings are only worth having when they were made against this
            # edit of the song, so length decides before word sync does.
            has_words = 1 if item.get("hasWordSync") else 0
            return (has_synced, same_edit, has_words, dur_penalty)

        best = max(candidates, key=_score)
        return LyricsMatch(
            title=best.get("trackName") or "",
            artist=best.get("artistName") or "",
            lyrics=best.get("plainLyrics") or "",
            synced_lyrics=best.get("syncedLyrics"),
            word_lines=parse_word_sync(best.get("lyricsfile")) if best.get("hasWordSync") else None,
            source=LyricsSource.LRCLIB,
        )
    return None


def _retry_after(response) -> float | None:
    """Seconds LRClib asked us to wait, if it said and it is not too long."""
    raw = (response.headers.get("Retry-After") or "").strip()
    try:
        seconds = float(raw)
    except ValueError:
        return None
    return seconds if 0.0 <= seconds <= _MAX_RETRY_AFTER else None


def parse_word_sync(lyricsfile: str | None) -> list[list[tuple[str, float]]] | None:
    """Word timings from an LRClib ``lyricsfile`` document, line by line.

    The document is YAML: ``lines`` holds each synced line with its
    ``words``, every word a ``text`` and a ``start_ms``. None when there is
    no document, it does not parse, or it times no words.
    """
    if not lyricsfile:
        return None
    try:
        import yaml

        document = yaml.safe_load(lyricsfile)
    except Exception:
        return None
    if not isinstance(document, dict) or not isinstance(document.get("lines"), list):
        return None

    lines: list[list[tuple[str, float]]] = []
    for line in document["lines"]:
        if not isinstance(line, dict):
            return None
        words: list[tuple[str, float]] = []
        for word in line.get("words") or []:
            if not isinstance(word, dict) or "start_ms" not in word:
                return None
            try:
                start = float(word["start_ms"]) / 1000.0
            except (TypeError, ValueError):
                return None
            words.append((str(word.get("text", "")).strip(), start))
        if not words:
            return None
        lines.append(words)
    return lines or None


# ---------------------------------------------------------------------------
# Genius, reached through a DuckDuckGo search
# ---------------------------------------------------------------------------

_GENIUS_DIRECT = re.compile(r"https://genius\.com/[A-Za-z0-9][A-Za-z0-9\-]+-lyrics")
_GENIUS_REDIRECT = re.compile(r"uddg=(https?%3A%2F%2Fgenius\.com%2F[^&\"<]+)")
_TITLE_TAG = re.compile(r"<title>([^<]+)</title>")
_TITLE_PARTS = re.compile(r"^(.+?)\s+[–-]\s+(.+?)\s+Lyrics")
_CONTAINER_OPEN = re.compile(r'<div\b[^>]*data-lyrics-container="true"[^>]*>', re.IGNORECASE)
_DIV_TAG = re.compile(r"<(/?)div\b[^>]*>", re.IGNORECASE)
_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HEADER_LINK = re.compile(r"<a[^>]*>\s*<h3[^>]*>([^<]+)</h3>\s*</a>")
_HEADING = re.compile(r"<h[1-6][^>]*>([^<]+)</h[1-6]>")
_TAG = re.compile(r"<[^>]+>")


def _extract_lyrics_containers(html: str) -> list[str]:
    """Extract balanced ``<div data-lyrics-container="true">...</div>`` bodies."""
    containers: list[str] = []
    for match in _CONTAINER_OPEN.finditer(html):
        start = match.end()
        depth = 1
        end = len(html)
        for tag in _DIV_TAG.finditer(html, start):
            if tag.group(1) == "/":
                depth -= 1
                if depth == 0:
                    end = tag.start()
                    break
            else:
                depth += 1
        containers.append(html[start:end])
    return containers

#: Below this the scrape almost certainly grabbed the wrong element.
_MIN_LYRIC_CHARS = 50


def _find_genius_url(html: str) -> str | None:
    direct = _GENIUS_DIRECT.findall(html)
    if direct:
        return direct[0]
    for encoded in _GENIUS_REDIRECT.findall(html):
        decoded = urllib.parse.unquote(encoded)
        if "-lyrics" in decoded:
            return decoded
    return None


def search_web_lyrics(snippets: Sequence[str]) -> LyricsMatch | None:
    """Find a Genius page for any of these transcript snippets, then scrape it."""
    for snippet in snippets:
        if not snippet.strip():
            continue
        for query in (
            f"{snippet} lyrics genius",
            f"{snippet} song lyrics",
            f'"{snippet}" lyrics',
        ):
            try:
                response = _SESSION.get(
                    f"{_DDG_HTML}?q={urllib.parse.quote(query)}",
                    headers=_BROWSER_HEADERS,
                    timeout=15,
                )
            except requests.RequestException:
                continue
            if response.status_code != 200:
                continue

            url = _find_genius_url(response.text)
            if url:
                match = scrape_genius(url)
                if match:
                    return match
    return None


def scrape_genius(url: str) -> LyricsMatch | None:
    """Extract title, artist and structured lyrics from a Genius song page."""
    try:
        response = _SESSION.get(url, headers=_BROWSER_HEADERS, timeout=_TIMEOUT)
    except requests.RequestException:
        return None
    if response.status_code != 200:
        return None

    html = response.text

    title_tag = _TITLE_TAG.search(html)
    page_title = unescape(title_tag.group(1)) if title_tag else ""
    parts = _TITLE_PARTS.match(page_title)
    if parts:
        artist, track = parts.group(1).strip(), parts.group(2).strip()
    else:
        artist = "Unknown"
        track = url.rstrip("/").split("/")[-1].replace("-lyrics", "").replace("-", " ").title()

    containers = _extract_lyrics_containers(html)
    if not containers:
        return None

    parts_out: list[str] = []
    for container in containers:
        text = _BR.sub("\n", container)
        # Section headers live in <a><h3>...</h3></a>; keep them as [tags].
        text = _HEADER_LINK.sub(r"\n[\1]\n", text)
        text = _HEADING.sub(r"\n[\1]\n", text)
        text = _TAG.sub("", text)
        text = unescape(text).strip()
        if text:
            parts_out.append(text)

    lyrics = "\n\n".join(parts_out).strip()
    if len(lyrics) < _MIN_LYRIC_CHARS:
        return None

    return LyricsMatch(
        title=track,
        artist=artist,
        lyrics=lyrics,
        synced_lyrics=None,
        source=LyricsSource.GENIUS,
    )


# ---------------------------------------------------------------------------
# LRC parsing
# ---------------------------------------------------------------------------

_LRC_TAG = re.compile(r"\[(\d{1,2}):(\d{2}(?:\.\d+)?)\]")


def parse_lrc(lrc: str) -> list[tuple[float, str]]:
    """Parse LRC text into chronological ``(seconds, text)`` pairs."""
    out: list[tuple[float, str]] = []
    for raw in lrc.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = raw.strip()
        tags = list(_LRC_TAG.finditer(stripped))
        if not tags or tags[0].start() != 0:
            continue
        contiguous: list[re.Match[str]] = []
        cursor = 0
        for tag in tags:
            if tag.start() != cursor:
                break
            contiguous.append(tag)
            cursor = tag.end()
        text = stripped[cursor:].strip()
        if not text:
            continue
        for tag in contiguous:
            seconds = int(tag.group(1)) * 60 + float(tag.group(2))
            out.append((seconds, text))
    out.sort(key=lambda item: item[0])
    return out
