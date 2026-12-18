"""Large-vocabulary chords from BTC, as retrained by ChordMini (Phan et al., 2026).

BTC (Park et al., ISMIR 2019) is a bidirectional transformer over a
constant-Q spectrogram that names one of 170 chords - twelve roots times
fourteen qualities, plus "no chord" - every 93 ms. ChordMini retrained it on
pseudo-labelled audio and reports major/minor accuracy 78.1 -> 80.2 and
dominant sevenths 36.7 -> 51.6 on a held-out split. Code and weights are MIT.

The network is vendored in ``vidichord/vendor/btc``; the checkpoint (36 MB)
downloads on first use into PyTorch's hub cache. It is loaded with
``weights_only=True``: unlike the original BTC release, ChordMini's checkpoint
needs no pickled code to load.
"""

from __future__ import annotations

import os
import threading

import numpy as np

CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/ptnghia-j/ChordMini/main/checkpoints/btc_model_best.pth"
)
CHECKPOINT_FILE = "chordmini-btc_model_best.pth"

#: The network's input: 22.05 kHz audio, 144 CQT bins (24 per octave), hop 2048.
SAMPLE_RATE = 22050
HOP = 2048
#: BTC computes its CQT in 10-second pieces and joins them; so does this, so
#: the features match the ones it was trained on at the seams too.
_PIECE_SECONDS = 10.0

_MODEL = None
_LOCK = threading.Lock()


def available() -> bool:
    """Whether to try the engine: torch is here; the checkpoint fetches itself."""
    import importlib.util

    if os.environ.get("VIDICHORD_BTC", "1").strip() in ("0", "false", "no"):
        return False
    return importlib.util.find_spec("torch") is not None


def ready() -> bool:
    """Whether a run would have it: available, and the checkpoint on disk.

    What decides whether stored predictions are complete. A song analysed
    offline before the first download has no BTC labels, and must not be
    re-analysed on every re-run for want of a checkpoint nobody could fetch.
    """
    if not available():
        return False
    override = os.environ.get("VIDICHORD_BTC_CHECKPOINT", "").strip()
    return os.path.isfile(override) if override else os.path.isfile(_cached_path())


def _cached_path() -> str:
    """Where ``torch.hub`` keeps the checkpoint, worked out without importing torch."""
    home = os.environ.get("TORCH_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "torch",
    )
    return os.path.join(home, "hub", "checkpoints", CHECKPOINT_FILE)


def _load():
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            import torch

            from ..vendor.btc.model import BTC_model

            path = os.environ.get("VIDICHORD_BTC_CHECKPOINT", "").strip()
            if path:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            else:
                checkpoint = torch.hub.load_state_dict_from_url(
                    CHECKPOINT_URL, file_name=CHECKPOINT_FILE, map_location="cpu",
                    weights_only=True,
                )
            model = BTC_model({"num_chords": 170})
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            norm = checkpoint["normalization"]
            labels = checkpoint["idx_to_chord"]
            _MODEL = (model, float(norm["mean"]), float(norm["std"]),
                      [labels[i] for i in range(len(labels))])
        return _MODEL


def spectrogram(y_22k: np.ndarray) -> np.ndarray:
    """``(frames, 144)`` log-CQT, as BTC's ``audio_file_to_features``."""
    import librosa

    y = np.asarray(y_22k, dtype=np.float32)
    piece = int(SAMPLE_RATE * _PIECE_SECONDS)
    parts = []
    start = 0
    while len(y) > start + piece:
        parts.append(librosa.cqt(y[start:start + piece], sr=SAMPLE_RATE, n_bins=144,
                                 bins_per_octave=24, hop_length=HOP))
        start += piece
    parts.append(librosa.cqt(y[start:], sr=SAMPLE_RATE, n_bins=144, bins_per_octave=24,
                             hop_length=HOP))
    return np.log(np.abs(np.concatenate(parts, axis=1)) + 1e-6).T.astype(np.float32)


def probabilities(y: np.ndarray, sr: float) -> tuple[np.ndarray, list[str], float]:
    """Per-frame chord probabilities: ``(probs[frames, 170], labels, frame_seconds)``."""
    import soxr
    import torch

    signal = np.asarray(y, dtype=np.float32)
    if int(sr) != SAMPLE_RATE:
        signal = soxr.resample(signal, in_rate=sr, out_rate=SAMPLE_RATE)
    model, mean, std, labels = _load()
    features = (spectrogram(signal) - mean) / std
    with torch.inference_mode():
        logits = model(torch.from_numpy(features).unsqueeze(0))[0]
    # Each 10 s piece yields 108 frames (ceil(220500 / 2048)), BTC's own
    # time unit; the frame step is 10 / 108 s, not hop / rate.
    return torch.softmax(logits, dim=-1).numpy(), labels, _PIECE_SECONDS / 108


def segments(y: np.ndarray, sr: float) -> list[tuple[float, float, str]]:
    """``(start, end, harte_label)`` chord segments for mono audio at any rate."""
    probs, labels, step = probabilities(y, sr)
    frames = probs.argmax(axis=-1)
    out: list[tuple[float, float, str]] = []
    start = 0
    for index in range(len(frames)):
        if index + 1 == len(frames) or frames[index + 1] != frames[index]:
            out.append((start * step, (index + 1) * step, labels[frames[index]]))
            start = index + 1
    return out

