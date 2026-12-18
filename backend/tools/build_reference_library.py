"""Import the reference songs into a library of their own, for the tuner.

``tune_chords.py`` re-fuses each reference song's stored per-engine
predictions, so every song in ``reference.json`` has to be in a library with
stage 3 already run against the same audio. This does that: it imports each
video by the id ``reference.json`` records, downloads its audio, and runs chord
analysis. Songs already in the library are not imported twice; their chords are
re-run only when they are missing or stale (an engine change bumps
``ENGINE_VERSION``), or with ``--force``.

Keep the reference songs out of your own library: fifteen songs you did not ask
for would sit among the ones you did, and re-tuning would mean re-running
analysis on them in the app. A folder of their own is also what ``--library``
on the tuner expects.

Usage::

    python -m tools.build_reference_library tools/reference.json --library ../reference_library
    python -m tools.tune_chords tools/reference.json --library ../reference_library --metrics
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vidichord.config import Settings                         # noqa: E402
from vidichord.pipeline import StageContext, run_stage        # noqa: E402
from vidichord.pipeline.stage1_audio import prepare_from_youtube  # noqa: E402
from vidichord.project import SongProject                     # noqa: E402

from tools.tune_chords import why_stale                       # noqa: E402


def _by_video(library: Path) -> dict[str, SongProject]:
    found = {}
    for project in SongProject.iter_all(library):
        source = project.root / "01_source.json"
        try:
            video = json.loads(source.read_text(encoding="utf-8")).get("video_id")
        except (OSError, ValueError):
            continue
        if video:
            found[video] = project
    return found


def _progress(name: str):
    last = [""]

    def report(message: str, percent: float | None = None) -> None:
        if message != last[0]:
            last[0] = message
            print(f"    {name[:40]:40} {message}", flush=True)
    return report


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path, help="reference.json")
    parser.add_argument("--library", type=Path, required=True,
                        help="folder for the reference songs; keep it apart from your own library")
    parser.add_argument("--force", action="store_true",
                        help="re-run chord analysis even where it is current")
    parser.add_argument("--audio-only", action="store_true",
                        help="download only; run chord analysis later")
    parser.add_argument("--only", default="",
                        help="comma-separated video ids to limit the run to")
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    mine = Settings.load()
    # Cookies and the stems model carry over so YouTube treats these requests
    # as it treats the app's; the library is the one thing that must not.
    settings = Settings(library_dir=args.library, cookies_file=mine.cookies_file,
                        cookies_browser=mine.cookies_browser, stems_enabled=False,
                        path=args.library / "unused-config.json")
    settings.library_dir.mkdir(parents=True, exist_ok=True)
    only = {v.strip() for v in args.only.split(",") if v.strip()}

    existing = _by_video(settings.library_dir)
    failures = []
    for name, entry in sorted(reference.items()):
        video = entry.get("video_id", "")
        if not video or (only and video not in only):
            continue
        report = _progress(name)
        started = time.perf_counter()
        try:
            project = existing.get(video)
            if project is None:
                url = f"https://www.youtube.com/watch?v={video}"
                project = prepare_from_youtube(url, settings, report)
            context = StageContext(project=project, settings=settings, _report=report)
            if not project.audio_path.is_file():
                run_stage(1, context)

            if args.audio_only:
                print(f"  audio {name[:60]}", flush=True)
                continue
            chords = project.root / "03_chords.json"
            stale = "missing"
            if chords.is_file():
                stale = why_stale(json.loads(chords.read_text(encoding="utf-8")), project.root)
            if args.force or stale:
                context = StageContext(project=project, settings=settings, _report=report,
                                       params={"force": True})
                run_stage(3, context)
                print(f"  done  {name[:60]} ({stale or 'forced'}) "
                      f"in {time.perf_counter() - started:.0f}s", flush=True)
            else:
                print(f"  ok    {name[:60]} (chords current)", flush=True)
        except Exception as error:  # keep going; one dead video is not fatal
            failures.append((name, str(error).splitlines()[0][:200]))
            print(f"  FAIL  {name[:60]}: {failures[-1][1]}", flush=True)

    if failures:
        print(f"\n{len(failures)} song(s) failed:")
        for name, reason in failures:
            print(f"  {name}: {reason}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
