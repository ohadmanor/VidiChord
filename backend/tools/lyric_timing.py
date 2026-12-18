"""Hand-checked lyric timings, and how far the app's are from them.

Chord accuracy has 15 reference sheets; lyric timing has had none, so a change
to alignment could only be judged by ear, one song at a time. This makes a
reference cheap to build and then scores every later run against it.

Building one, per song (about ten minutes for a three-minute song):

1. ``export`` writes the song's current word timings as an Audacity label
   track: ``python -m tools.lyric_timing export <song folder> labels.txt``.
2. In Audacity, open the song's ``audio.wav`` (or ``stems/vocals.ogg``, where
   onsets are easier to see), then File > Import > Labels and pick the file.
   Each label sits at a word's start. Drag every wrong one onto the word's
   onset; leave the right ones alone. Delete a label only for a word that is
   not sung at all.
3. File > Export Other > Export Labels, saved over the same file, and copy it
   into the reference folder as ``<video id>.txt``. The video id is in the
   song's ``01_source.json``; it is what lets ``score`` find the song in any
   library.

Scoring: ``python -m tools.lyric_timing score <reference folder> --library <library>``
prints, per song and overall, the median onset error and the share of words
within 0.3 s (percentage of correct onsets, the usual lyric-alignment score),
broken down by how the app timed each word ("heard", "lrc", "aligned",
"estimated"), so a change that improves one source and harms another shows.

Words are paired in order. A label whose text no longer matches the lyric word
at its position (the lyrics were edited since export) stops that song's scoring
there rather than pairing the rest wrongly.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: Onset tolerance for "correct", in seconds; the MIREX lyrics-alignment value.
TOLERANCE = 0.3


def lyric_words(song: Path) -> list[dict]:
    """Every lyric word in order, with its start and how it was timed."""
    doc = json.loads((song / "02_lyrics.json").read_text(encoding="utf-8"))
    words = []
    for line in doc.get("lines", []):
        for word in line.get("words", []):
            words.append({"text": word["text"], "start": float(word["start"]),
                          "timing": word.get("timing") or "unknown"})
    return words


def write_labels(words: list[dict], path: Path) -> None:
    """Audacity point labels: start, start, text; tab separated."""
    lines = [f"{w['start']:.3f}\t{w['start']:.3f}\t{w['text']}" for w in words]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_labels(path: Path) -> list[tuple[float, str]]:
    labels = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split("\t")
        # Audacity writes frequency rows ("\\\t...") under spectral labels.
        if len(parts) < 3 or parts[0].startswith("\\"):
            continue
        labels.append((float(parts[0]), parts[2].strip()))
    return sorted(labels, key=lambda item: item[0])


def pair(reference: list[tuple[float, str]], words: list[dict]):
    """``(true onset, word)`` pairs in order, stopping at the first mismatch.

    A word deleted from the labels (not sung) is skipped by looking ahead a
    few words for the label's text.
    """
    pairs, position = [], 0
    for onset, text in reference:
        for look in range(position, min(position + 4, len(words))):
            if words[look]["text"] == text:
                pairs.append((onset, words[look]))
                position = look + 1
                break
        else:
            break
    return pairs


def _by_video(library: Path) -> dict[str, Path]:
    found = {}
    for folder in library.iterdir():
        source = folder / "01_source.json"
        if source.is_file():
            try:
                video = json.loads(source.read_text(encoding="utf-8")).get("video_id")
            except ValueError:
                continue
            if video:
                found[video] = folder
    return found


def summary(errors: list[float]) -> str:
    if not errors:
        return "no words"
    within = sum(e <= TOLERANCE for e in errors) / len(errors)
    return f"median {median(errors):5.2f}s  within {TOLERANCE}s {within:6.1%}  n={len(errors)}"


def score(reference_dir: Path, library: Path) -> None:
    songs = _by_video(library)
    overall: dict[str, list[float]] = defaultdict(list)
    for labels in sorted(reference_dir.glob("*.txt")):
        song = songs.get(labels.stem)
        if song is None or not (song / "02_lyrics.json").is_file():
            print(f"skipped (not in library or no lyrics): {labels.stem}")
            continue
        reference = read_labels(labels)
        pairs = pair(reference, lyric_words(song))
        errors: dict[str, list[float]] = defaultdict(list)
        for onset, word in pairs:
            error = abs(word["start"] - onset)
            errors[word["timing"]].append(error)
            errors["all"].append(error)
            overall[word["timing"]].append(error)
            overall["all"].append(error)
        stopped = "" if len(pairs) == len(reference) else (
            f"  (stopped after {len(pairs)} of {len(reference)}: lyrics changed since export)")
        print(f"\n{song.name[:60]}{stopped}")
        for how in sorted(errors, key=lambda h: (h != "all", h)):
            print(f"  {how:10} {summary(errors[how])}")
    if overall:
        print("\noverall")
        for how in sorted(overall, key=lambda h: (h != "all", h)):
            print(f"  {how:10} {summary(overall[how])}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="write a song's word timings as Audacity labels")
    export.add_argument("song", type=Path, help="the song's folder in the library")
    export.add_argument("labels", type=Path, help="label file to write")
    scoring = commands.add_parser("score", help="score a library against reference labels")
    scoring.add_argument("reference", type=Path, help="folder of <video id>.txt label files")
    scoring.add_argument("--library", type=Path, default=None)
    args = parser.parse_args()

    if args.command == "export":
        write_labels(lyric_words(args.song), args.labels)
        print(f"wrote {args.labels}")
    else:
        library = args.library
        if library is None:
            from vidichord.config import Settings
            library = Settings.load().library_dir
        score(args.reference, Path(library))


if __name__ == "__main__":
    main()
