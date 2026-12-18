"""Large-vocabulary chords from lv-chordia (Jiang et al., ISMIR 2019).

A five-network CNN + BiLSTM ensemble that predicts, per 23 ms frame, a chord's
root and triad, its bass and its 7th/9th/11th/13th separately, decoded by its
own HMM into Harte labels such as ``A:min/b3`` or ``G:7``. Unlike madmom's
chord CRF (major/minor only, non-commercial models) it names sevenths,
suspensions and inversions, and code and weights are MIT.

The package's own entry point reads a file through a pipeline built for
training; only its network, weights and decoder are used here, fed the same
constant-Q spectrogram its ``CQTV2`` extractor computes.
"""

from __future__ import annotations

import os
import sys
import threading

import numpy as np

#: The ensemble's input: 22.05 kHz audio, hop 512, 288 CQT bins from F#0.
SAMPLE_RATE = 22050
HOP = 512

_NETS: list | None = None
_DECODER = None
_LOCK = threading.Lock()

#: The five networks lv-chordia ships (``chord_recognition.MODEL_NAMES``).
_MODEL_NAMES = [
    "joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s%d.best" % i for i in range(5)
]


def available() -> bool:
    """Whether the package and its weights are here, without importing either.

    Asked on every re-fuse to decide whether stored predictions are complete;
    importing the package would import PyTorch, seconds the re-fuse exists to
    avoid.
    """
    import importlib.util

    if os.environ.get("VIDICHORD_CHORDIA", "1").strip() in ("0", "false", "no"):
        return False
    return importlib.util.find_spec("lv_chordia") is not None and _weights_dir() is not None


def _weights_dir() -> str | None:
    """Where the weights are: bundled in the exe, or where pip put them.

    pip installs them under ``<prefix>/share/lv-chordia/cache_data``, which is
    where the package itself looks (``lv_chordia.mir.common``).
    """
    candidates = []
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        candidates.append(os.path.join(bundle, "lv_chordia_weights"))
    candidates.append(os.path.join(sys.prefix, "share", "lv-chordia", "cache_data"))
    for folder in candidates:
        if folder and os.path.isfile(os.path.join(folder, _MODEL_NAMES[0] + ".sdict")):
            return folder
    return None


def _load():
    global _NETS, _DECODER
    with _LOCK:
        if _NETS is None:
            import importlib.resources
            import warnings

            import torch

            with warnings.catch_warnings():
                # pydub, imported by the package's training-era file layer,
                # warns at import that it cannot find ffmpeg; nothing here
                # reads a file through it.
                warnings.simplefilter("ignore", RuntimeWarning)
                from lv_chordia.chordnet_ismir_naive import ChordNet
                from lv_chordia.extractors.xhmm_ismir import XHMMDecoder

            folder = _weights_dir()
            nets = []
            for name in _MODEL_NAMES:
                net = ChordNet(None)
                state = torch.load(os.path.join(folder, name + ".sdict"), map_location="cpu")
                net.load_state_dict(state["net"])
                net.init_settings(False)
                nets.append(net)
            with importlib.resources.path("lv_chordia.data", "submission_chord_list.txt") as path:
                _DECODER = XHMMDecoder(template_file=str(path))
            _NETS = nets
        return _NETS, _DECODER


def spectrogram(y_22k: np.ndarray) -> np.ndarray:
    """lv-chordia's ``CQTV2`` features: ``(frames, 288)`` CQT magnitude."""
    import librosa

    cqt = librosa.hybrid_cqt(
        np.asarray(y_22k, dtype=np.float32), sr=SAMPLE_RATE, bins_per_octave=36,
        fmin=librosa.note_to_hz("F#0"), n_bins=288, tuning=None, hop_length=HOP,
    )
    return np.abs(cqt).T.astype(np.float32)


def probabilities(y_22k: np.ndarray) -> list[np.ndarray]:
    """The ensemble's averaged per-frame softmax outputs, one per component."""
    import torch

    nets, _ = _load()
    features = torch.tensor(spectrogram(y_22k), dtype=torch.float32)
    outputs = []
    with torch.no_grad():
        for net in nets:
            outputs.append(net.inference(features))
    return [np.mean([out[i] for out in outputs], axis=0) for i in range(len(outputs[0]))]


def segments(y: np.ndarray, sr: float) -> list[tuple[float, float, str]]:
    """``(start, end, harte_label)`` chord segments for mono audio at any rate."""
    import soxr

    signal = np.asarray(y, dtype=np.float32)
    if int(sr) != SAMPLE_RATE:
        signal = soxr.resample(signal, in_rate=sr, out_rate=SAMPLE_RATE)
    probs = probabilities(signal)
    _, decoder = _load()
    frames = probs[0].shape[0]
    tags = decoder.decode(probs, np.ones(frames, dtype=np.int8))
    step = HOP / SAMPLE_RATE
    out: list[tuple[float, float, str]] = []
    start = 0
    for index in range(frames):
        if index + 1 == frames or tags[index + 1] != tags[index]:
            out.append((start * step, (index + 1) * step, tags[index]))
            start = index + 1
    return out
