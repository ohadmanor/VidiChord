"""Fit FusionConfig/CleanupConfig against hand-verified reference sheets.

This is what produced the current defaults in :mod:`vidichord.chords.fusion`.

Why it is fast: the engines are deterministic and every beat's per-engine
prediction is stored on ``03_chords.json``, so a trial re-fuses stored
predictions rather than re-running the engines - milliseconds per song instead
of minutes. Only fusion and cleanup are tunable this way; the beat grid, the
detected key and the engines' own constants are baked into the stored labels.

Two things keep the score honest:

* Per-song time offset and tempo scale are fitted ONCE against the stored
  chords and then frozen. Re-fitting per trial would let the optimiser raise
  its score by sliding the reference around instead of predicting better.
* Songs whose reference cannot be aligned at all are dropped rather than
  scored, so no config is rewarded for fitting an artefact.

The objective is duration-weighted agreement at majmin level, which is blind to
flicker - a config that changes chord every beat can score well and still be
unplayable. ``--report`` prints the app's own noise metrics alongside, so that
cost is visible before anything is adopted.

``reference.json`` is ground truth and cannot be regenerated: the Chordify PDF
exports it was parsed from were never committed and no longer exist, and the
script that parsed them was removed with them. Recover that script from
``git show 0769afd:backend/tools/chordify_reference.py`` if new exports are
ever made. Treat the file here as source, never as output.

Scoring re-fuses each reference song's stored predictions, so every song must
be in the library with stage 3 already run against the same audio. Songs that
are missing, or whose stored predictions the pipeline itself would refuse to
reuse, are skipped with the reason; too few left and this refuses to search
rather than fit a dozen parameters to one song.

Usage::

    pip install optuna
    python -m tools.tune_chords reference.json --trials 500 --report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vidichord.chords import cleanup as cleanup_mod            # noqa: E402
from vidichord.chords.fusion import FULL_VOCABULARY_ENGINES, FusionConfig, decode  # noqa: E402
from vidichord.chords.vocabulary import split_chord, triad_of  # noqa: E402
from vidichord.config import Settings                          # noqa: E402
from vidichord.project import AUDIO_FILENAME                   # noqa: E402

from tools import chord_metrics                                # noqa: E402

# The pipeline's own staleness rules, borrowed rather than restated so the two
# cannot drift apart. Importing this pulls in the engines, which are optional -
# if they will not load, tuning is still possible, only unchecked.
try:  # noqa: E402
    from vidichord.pipeline.stage3_chords import (  # noqa: E402
        ENGINE_VERSION,
        audio_fingerprint,
    )
except Exception:  # pragma: no cover - reported at the point of use
    ENGINE_VERSION, audio_fingerprint = None, None

#: Reference/estimate tempo ratios: a fine sweep around 1.0 for ordinary drift,
#: plus the metrical-level confusions (half/double/triple time) two independent
#: beat trackers fall into on a song in 6/8.
SCALES = np.array(sorted(set(
    [round(x, 3) for x in np.arange(0.88, 1.121, 0.01)]
    + [0.5, 2 / 3, 0.75, 4 / 3, 1.5, 2.0])))
OFFSETS = np.arange(-12.0, 12.001, 0.10)
#: Seconds per comparison sample.
GRID = 0.05
#: Below this alignment agreement a song is considered unalignable.
MIN_FIT = 0.35

#: Fewest songs worth searching against.
#:
#: Below this the search is not tuning, it is memorising: a dozen parameters
#: fitted to one or two songs reports a large, confident gain that generalises
#: to nothing. An empty train set is worse - every trial scores ``nan``, the
#: sampler happily runs all of them, and the failure arrives hundreds of trials
#: later as an error about there being no best trial, which names none of this.
MIN_TRAIN = 5

_CODES: dict[str, int] = {}


def code(label: str, level: str) -> int:
    """Integer code for a label reduced to the given vocabulary."""
    reduced = triad_of(label) if level == "majmin" else split_chord(label)[0]
    key = f"{level}:{reduced}"
    if key not in _CODES:
        _CODES[key] = len(_CODES)
    return _CODES[key]


class Song:
    """A song's stored engine predictions plus its time-aligned reference."""

    def __init__(self, name: str, doc: dict, reference: list[str], duration: float):
        self.name = name
        self.key = doc.get("key", "")
        beats = [b for bar in doc["bars"] for b in bar["beats"]]
        self.starts = np.array([b["start"] for b in beats])
        self.bar_groups = [[b["index"] for b in bar["beats"]] for bar in doc["bars"]]
        engines = sorted({k for b in beats for k in (b.get("sources") or {})})
        self.sources = {e: [b["sources"][e] for b in beats] for e in engines}
        self.stored = [b["chord"] for b in beats]

        self.duration = duration
        self.ref_beats = reference
        self.times = np.arange(0, duration, GRID)
        self.beat_at = np.clip(
            np.searchsorted(self.starts, self.times, side="right") - 1,
            0, len(self.stored) - 1)

        self.offset, self.scale, self.fit = self._fit_alignment()
        self.ref_idx, self.valid = self._index(self.offset, self.scale)
        self._cache: dict[str, np.ndarray] = {}

    def _index(self, offset: float, scale: float):
        n = len(self.ref_beats)
        idx = ((self.times - offset) / (self.duration * scale) * n).astype(int)
        return idx, (idx >= 0) & (idx < n)

    def _fit_alignment(self):
        estimate = np.array([code(c, "majmin") for c in self.stored])[self.beat_at]
        reference = np.array([code(c, "majmin") for c in self.ref_beats])
        n = len(reference)

        best = (0.0, 1.0, -1.0)
        for scale in SCALES:
            span = self.duration * scale
            for offset in OFFSETS:
                idx = ((self.times - offset) / span * n).astype(int)
                valid = (idx >= 0) & (idx < n)
                if valid.sum() < len(self.times) * 0.5:
                    continue
                hit = float(np.mean(reference[idx[valid]] == estimate[valid]))
                if hit > best[2]:
                    best = (round(float(offset), 2), round(float(scale), 3), hit)
        return best

    def reference(self, level: str) -> np.ndarray:
        if level not in self._cache:
            codes = np.array([code(c, level) for c in self.ref_beats])
            self._cache[level] = codes[self.ref_idx[self.valid]]
        return self._cache[level]

    def score(self, chords: list[str], level: str = "majmin") -> float:
        estimate = np.array([code(c, level) for c in chords])[self.beat_at][self.valid]
        return float(np.mean(estimate == self.reference(level)))

    def chords_for(self, fusion, cleanup_config) -> list[str]:
        fused = decode(self.sources.get("librosa"), self.sources.get("essentia"),
                       self.sources.get("madmom"), fusion, key=self.key,
                       extra={name: self.sources.get(name) for name in FULL_VOCABULARY_ENGINES})
        return cleanup_mod.clean(fused, self.bar_groups, cleanup_config)

    def evaluate(self, fusion, cleanup_config, level: str = "majmin") -> float:
        return self.score(self.chords_for(fusion, cleanup_config), level)

    def reference_labels(self) -> list[str]:
        """The aligned reference, one label per comparison sample."""
        return [self.ref_beats[i] for i in self.ref_idx[self.valid]]

    def labels_at_samples(self, chords: list[str]) -> list[str]:
        """Per-beat chords spread onto the same samples as the reference."""
        return [chords[j] for j in self.beat_at[self.valid]]

    def metrics(self, chords: list[str]) -> dict[str, float]:
        """root, majmin, majmin_inv, sevenths and seg; see chord_metrics."""
        return chord_metrics.all_scores(self.reference_labels(),
                                        self.labels_at_samples(chords))


def why_stale(doc: dict, folder: Path) -> str:
    """Why this song's stored predictions must not be tuned against, or "".

    ``stage3_chords._refuse_stored`` will not reuse stored per-engine labels
    once the engines or the audio have moved on. The tuner re-fuses those very
    same numbers, and is the one place a stale set does the most harm: rather
    than producing a wrong sheet for one song, it steers the weights every song
    will be decoded with, and reports a confident gain for them.
    """
    if ENGINE_VERSION is None:
        return ""

    stored_version = doc.get("engine_version")
    if stored_version != ENGINE_VERSION:
        return f"engine_version {stored_version}, current is {ENGINE_VERSION}"

    audio = folder / AUDIO_FILENAME
    if not audio.is_file():
        return "audio is gone, cannot confirm the predictions match it"

    stored_print = doc.get("audio_fingerprint") or ""
    if not stored_print:
        return "predates fingerprinting, cannot confirm the audio matches"
    if stored_print != audio_fingerprint(audio):
        return "audio has changed since these predictions were stored"
    return ""


def load_songs(reference_path: Path, library: Path | None = None) -> list[Song]:
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    library = library or Settings.load().library_dir

    by_video = {}
    for folder in Path(library).iterdir():
        source = folder / "01_source.json"
        if source.is_file():
            try:
                data = json.loads(source.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if data.get("video_id"):
                by_video[data["video_id"]] = (folder, float(data.get("duration") or 0))

    songs = []
    for name, entry in sorted(reference.items()):
        folder, duration = by_video.get(entry.get("video_id"), (None, 0))
        chords = folder / "03_chords.json" if folder else None
        if not chords or not chords.is_file() or duration <= 0:
            print(f"  skipped (not in library): {name[:60]}")
            continue
        try:
            doc = json.loads(chords.read_text(encoding="utf-8"))
        except ValueError:
            print(f"  skipped (unreadable 03_chords.json): {name[:60]}")
            continue
        stale = why_stale(doc, folder)
        if stale:
            print(f"  skipped ({stale}): {name[:60]}")
            continue
        if doc.get("bars"):
            songs.append(Song(name, doc, entry["beats"], duration))

    if ENGINE_VERSION is None:
        print("\nNote: the engines would not import, so stored predictions "
              "could not be checked for staleness.")
    return songs


def suggest(trial, fusion_only: bool = False):
    """A trial's configuration; ``fusion_only`` searches the weights alone.

    The objective is blind to flicker, so a free search always switches the
    cleanup off - a point or two of agreement for sheets that change chord on
    every other beat. ``fusion_only`` holds cleanup and the key prior at their
    shipped values and fits the engine and transition weights to them, which
    are the values that get adopted anyway.
    """
    fusion = FusionConfig()
    e = fusion.emission_weights
    t = fusion.transition_probabilities
    k = fusion.key_prior
    e.librosa_match = trial.suggest_float("librosa_match", 0.05, 0.99)
    e.essentia_match = trial.suggest_float("essentia_match", 0.05, 0.99)
    e.madmom_match = trial.suggest_float("madmom_match", 0.05, 0.99)
    e.chordia_match = trial.suggest_float("chordia_match", 0.05, 0.99)
    e.btc_match = trial.suggest_float("btc_match", 0.05, 0.99)
    e.none_state_bias = trial.suggest_float("none_state_bias", 0.05, 0.99)
    t.self_transition = trial.suggest_float("self_transition", 0.30, 0.999)
    t.same_root_diff_quality = trial.suggest_float("same_root_diff_quality",
                                                   1e-3, 0.5, log=True)
    t.circle_of_fifths_dist_1 = trial.suggest_float("cof1", 1e-3, 0.95, log=True)
    t.circle_of_fifths_dist_2 = trial.suggest_float("cof2", 1e-3, 0.95, log=True)
    t.unrelated_chord = trial.suggest_float("unrelated", 1e-5, 0.2, log=True)
    if fusion_only:
        return fusion, cleanup_mod.CleanupConfig()
    k.enabled = trial.suggest_categorical("key_prior_enabled", [True, False])
    k.diatonic = trial.suggest_float("diatonic", 0.5, 1.0)
    k.same_root = trial.suggest_float("same_root", 0.05, 1.0)
    k.foreign = trial.suggest_float("foreign", 0.01, 1.0)

    cleanup_config = cleanup_mod.CleanupConfig(
        min_chord_beats=trial.suggest_int("min_chord_beats", 0, 8),
        bar_snap_threshold=trial.suggest_float("bar_snap_threshold", 0.3, 1.0),
        fill_isolated_silence=trial.suggest_categorical("fill_silence", [True, False]),
    )
    return fusion, cleanup_config


def report(songs, fusion, cleanup_config, label: str) -> None:
    """Agreement plus the readability cost the objective cannot see."""
    agreement, changes, short = [], [], []
    for song in songs:
        chords = song.chords_for(fusion, cleanup_config)
        agreement.append(song.score(chords))
        metrics = cleanup_mod.measure(chords, bars=len(song.bar_groups))
        changes.append(metrics.changes_per_bar)
        short.append(metrics.short_run_fraction)
    print(f"{label:28} {np.mean(agreement):8.1%} "
          f"{np.mean(changes):11.2f} {np.mean(short):11.1%}")


def metrics_report(songs: list[Song], estimates: dict[str, object]) -> None:
    """Print every chord_metrics score for each way of getting chords.

    ``estimates`` maps a label to a function from a song to its per-beat
    chords, or None where that song has none (an engine it was not run with).
    The first entry is the baseline the sign tests compare against.
    """
    names = list(estimates)
    table = {name: {} for name in names}
    for song in songs:
        for name in names:
            chords = estimates[name](song)
            if chords is not None:
                table[name][song.name] = song.metrics(chords)

    print(f"\n{'song':40} " + " ".join(f"{n[:10]:>10}" for n in names))
    print("majmin per song")
    print("-" * (41 + 11 * len(names)))
    for song in songs:
        cells = []
        for name in names:
            value = table[name].get(song.name, {}).get("majmin")
            cells.append(f"{value:10.1%}" if value is not None else f"{'-':>10}")
        print(f"{song.name[:40]:40} " + " ".join(cells))

    levels = (*chord_metrics.LEVELS, "seg")
    print(f"\n{'mean over songs':24} " + " ".join(f"{lv:>10}" for lv in levels)
          + f" {'majmin he':>10} {'n':>3}")
    print("-" * (25 + 11 * (len(levels) + 1) + 4))
    for name in names:
        rows = table[name]
        means = [np.nanmean([m[lv] for m in rows.values()]) if rows else float("nan")
                 for lv in levels]
        hebrew = [m["majmin"] for song_name, m in rows.items()
                  if chord_metrics.is_hebrew(song_name)]
        he = np.nanmean(hebrew) if hebrew else float("nan")
        print(f"{name[:24]:24} " + " ".join(f"{v:10.1%}" for v in means)
              + f" {he:10.1%} {len(rows):3d}")

    baseline = names[0]
    print(f"\npaired sign test against {baseline!r} (songs better / worse, p):")
    for name in names[1:]:
        shared = [s for s in table[name] if s in table[baseline]]
        if not shared:
            continue
        parts = []
        for level in ("majmin", "sevenths", "seg"):
            a = [table[baseline][s][level] for s in shared]
            b = [table[name][s][level] for s in shared]
            wins, losses, p = chord_metrics.sign_test(a, b)
            parts.append(f"{level} {wins}/{losses} p={p:.2f}")
        print(f"  {name[:24]:24} " + "   ".join(parts))


def default_estimates(songs: list[Song], base_fusion, base_cleanup) -> dict[str, object]:
    """Stored sheet, a re-fuse with the given config, and each engine alone."""
    estimates: dict[str, object] = {
        "stored": lambda song: song.stored,
        "re-fused": lambda song: song.chords_for(base_fusion, base_cleanup),
    }
    for engine in sorted({e for song in songs for e in song.sources}):
        estimates[engine] = (lambda e: lambda song: song.sources.get(e))(engine)
    return estimates


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="reference.json")
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--library", type=Path, default=None)
    parser.add_argument("--fusion-only", action="store_true",
                        help="search engine and transition weights only, with cleanup and "
                             "the key prior held at their defaults")
    parser.add_argument("--report", action="store_true",
                        help="also print noise metrics for default vs tuned")
    parser.add_argument("--metrics", action="store_true",
                        help="print root/majmin/majmin_inv/sevenths/seg for the stored "
                             "sheets, a re-fuse and each engine alone; with --trials 0 "
                             "this is all it does")
    args = parser.parse_args()

    songs = load_songs(args.reference, args.library)
    base_fusion, base_cleanup = FusionConfig(), cleanup_mod.CleanupConfig()

    print(f"\n{'song':44} {'off':>6} {'scale':>6} {'majmin':>8}")
    print("-" * 68)
    for song in songs:
        print(f"{song.name[:44]:44} {song.offset:+6.2f} {song.scale:6.2f} "
              f"{song.evaluate(base_fusion, base_cleanup):8.1%}")

    usable = [s for s in songs if s.fit >= MIN_FIT]
    for song in songs:
        if song.fit < MIN_FIT:
            print(f"\nexcluded, reference would not align: {song.name}")

    if args.metrics:
        metrics_report(usable, default_estimates(usable, base_fusion, base_cleanup))
    if args.trials <= 0:
        return

    import optuna

    holdout = usable[::3]
    train = [s for s in usable if s not in holdout]
    print(f"\ntrain {len(train)} / holdout {len(holdout)}, {args.trials} trials")

    if len(train) < MIN_TRAIN:
        raise SystemExit(
            f"\nOnly {len(train)} song(s) to train on; {MIN_TRAIN} is the "
            "minimum.\n\n"
            "The tuner scores by re-fusing each reference song's stored "
            "per-engine predictions, so a song counts only when it is in the "
            "library with stage 3 already run against the same audio. Import "
            f'the videos named by "video_id" in {args.reference.name}, run '
            "stages 1 and 3 on them, and try again. The lines above say which "
            "songs were skipped and why."
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=7))
    study.optimize(
        lambda t: float(np.mean([s.evaluate(*suggest(t, args.fusion_only)) for s in train])),
        n_trials=args.trials)

    fusion, cleanup_config = suggest(study.best_trial, args.fusion_only)
    print()
    for label, group in (("train", train), ("holdout", holdout), ("all", usable)):
        if not group:
            continue
        before = np.mean([s.evaluate(base_fusion, base_cleanup) for s in group])
        after = np.mean([s.evaluate(fusion, cleanup_config) for s in group])
        print(f"{label:>8}: {before:.1%} -> {after:.1%} "
              f"({(after - before) * 100:+.1f} pts, n={len(group)})")

    if args.metrics:
        metrics_report(usable, {
            "default": lambda song: song.chords_for(base_fusion, base_cleanup),
            "tuned": lambda song: song.chords_for(fusion, cleanup_config),
            "tuned, default cleanup": lambda song: song.chords_for(fusion, base_cleanup),
        })

    if args.report:
        print(f"\n{'config':28} {'majmin':>8} {'changes/bar':>11} {'short runs':>11}")
        print("-" * 62)
        report(usable, base_fusion, base_cleanup, "default")
        report(usable, fusion, cleanup_config, "tuned (as found)")
        report(usable, fusion, base_cleanup, "tuned + default cleanup")

    print("\nbest params:")
    for name, value in sorted(study.best_params.items()):
        print(f"  {name:24} {value}")


if __name__ == "__main__":
    main()
