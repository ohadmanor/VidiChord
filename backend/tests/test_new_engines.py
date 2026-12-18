"""Beat This! decoding, the large-vocabulary chord engine's plumbing."""
import numpy as np
import pytest

from vidichord.chords import beats, engines, fusion
from vidichord.chords.vocabulary import parse_harte_label
from vidichord.models import NO_CHORD


def _bumps(times, fps=50, length=None):
    length = length or int((max(times) + 1) * fps)
    p = np.zeros(length)
    for t in times:
        p[int(round(t * fps))] = 0.9
        p[int(round(t * fps)) + 1] = 0.6  # a shoulder, not a second peak
    return p


def test_peaks_find_one_beat_per_bump():
    times = [0.5, 1.0, 1.5, 2.0]
    found = beats._peaks(_bumps(times), 50)
    assert found == pytest.approx(times, abs=0.03)


def test_peaks_ignore_weak_activations():
    p = _bumps([0.5, 1.0])
    p[75] = 0.4  # below one half: not a beat
    assert len(beats._peaks(p, 50)) == 2


@pytest.mark.parametrize("meter", [3, 4])
def test_regular_positions_recover_meter_and_phase(meter):
    times = [i * 0.5 for i in range(24)]
    downbeats = np.array(times[1::meter])  # a one-beat pickup
    positions, found = beats._regular_positions(times, downbeats)
    assert found == meter
    assert positions[1] == 1 and positions[0] == meter
    assert positions[1 + meter] == 1


def test_a_missed_downbeat_does_not_make_an_eight_beat_bar():
    times = [i * 0.5 for i in range(32)]
    downbeats = np.array([times[i] for i in range(0, 32, 4) if i != 12])
    positions, meter = beats._regular_positions(times, downbeats)
    assert meter == 4
    assert positions[12] == 1  # still a bar line where the prediction was missed


def test_two_beat_bars_fold_into_four():
    times = [i * 0.5 for i in range(16)]
    _, meter = beats._regular_positions(times, np.array(times[::2]))
    assert meter == 4


def test_segments_map_to_the_beat_they_overlap_most():
    segments = [(0.0, 1.2, "C:maj"), (1.2, 2.0, "A:min/b3"), (2.0, 4.0, "N")]
    intervals = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
    labels = engines.map_segments_to_beats(segments, intervals, parse_harte_label)
    assert labels == ["C", "Am/C", NO_CHORD]
    # Unsorted input gives the same answer.
    assert engines.map_segments_to_beats(segments[::-1], intervals, parse_harte_label) == labels


def test_a_full_vocabulary_engine_votes_and_supplies_the_bass():
    weak = ["G"] * 8
    strong = ["Am/C"] * 8
    config = fusion.FusionConfig()
    config.emission_weights.librosa_match = 0.05
    config.emission_weights.chordia_match = 0.9
    out = fusion.decode(weak, None, None, config, key="C major", extra={"chordia": strong})
    assert out == ["Am/C"] * 8


def test_a_missing_full_vocabulary_engine_abstains():
    observed = ["C"] * 8
    with_none = fusion.decode(observed, observed, None, key="C major", extra={"chordia": None})
    without = fusion.decode(observed, observed, None, key="C major")
    assert with_none == without


def test_the_mel_spectrogram_matches_librosa():
    librosa = pytest.importorskip("librosa")
    torch = pytest.importorskip("torch")  # noqa: F841
    from vidichord.chords import beat_this_engine as bt

    sr = 22050
    t = np.arange(sr * 2) / sr
    y = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    ours = bt.log_mel(y).numpy()
    ref = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=1024, hop_length=441, win_length=1024, window="hann", center=True,
        pad_mode="reflect", power=1.0, n_mels=128, fmin=30, fmax=11000, htk=False, norm=None)
    ref = np.log1p(1000 * ref / np.sqrt(1024)).T
    assert np.max(np.abs(ours - ref)) < 1e-3


@pytest.mark.parametrize("labels, key", [
    (["G"] * 8 + ["C"] * 4 + ["D"] * 4 + ["Em"] * 4, "G major"),
    (["Am"] * 8 + ["F"] * 4 + ["G"] * 4 + ["C"] * 2 + ["E7"] * 2, "A minor"),
    (["A", "A", "Bm", "Bm", "D/F#", "D", "A", "A"], "A major"),  # What's Up
    (["N", "N"], ""),
])
def test_key_from_chords(labels, key):
    from vidichord.chords.vocabulary import key_from_chords

    assert key_from_chords(labels) == key


def test_song_key_prefers_trained_engines(monkeypatch):
    from vidichord.pipeline import stage3_chords as s3

    labels = {"librosa": ["F"] * 10, "btc": ["G"] * 6 + ["D"] * 2, "chordia": ["G"] * 8}
    assert s3._song_key(labels, "C major") == "G major"
    assert s3._song_key({"librosa": ["F"] * 4}, "C major") == "C major"
    assert s3._song_key({"librosa": ["F"] * 4}) == "F major"


def test_essentia_is_opt_in(monkeypatch):
    from vidichord.pipeline import stage3_chords as s3

    monkeypatch.delenv("VIDICHORD_ESSENTIA", raising=False)
    assert not s3._essentia_enabled()
    assert "essentia" not in s3._available_engines()
