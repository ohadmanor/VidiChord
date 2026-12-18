"""Beat and downbeat activations from Beat This! (Foscarin et al., ISMIR 2024).

Beat This! is a transformer trained on 18 datasets that predicts, every 20 ms,
how likely a beat and a downbeat are. It is MIT-licensed, code and weights
alike, unlike madmom's downbeat networks (CC BY-NC-SA), and runs on the
PyTorch the app already ships for Demucs.

Only the network is taken from Beat This!, vendored in
``vidichord/vendor/beat_this``. Its own inference module imports torchaudio,
for a mel spectrogram and a file loader, and torchaudio has no build for the
PyTorch release Demucs needs here (PyPI stops at 2.11). The spectrogram is a
few lines of torch, reproduced below to match torchaudio's ``MelSpectrogram``
(checked against librosa to 2e-5); the excerpt-and-stitch loop is reproduced
from ``beat_this.inference``.

Turning activations into a beat grid - meter, phase, tempo - is left to
:mod:`.beats`, which already owns that for madmom.

The checkpoint downloads on first use into PyTorch's hub cache, as Demucs'
does: ``small0``, the default, is about 8 MB; ``final0`` about 78 MB.
"""

from __future__ import annotations

import inspect
import math
import os
import threading

import numpy as np

#: Where the published checkpoints live (from ``beat_this.inference``).
CHECKPOINT_URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp"

#: Frames per second of the network's output.
FPS = 50

#: The network's input: 22.05 kHz audio, 128 mel bands, 1500-frame excerpts.
_SAMPLE_RATE = 22050
_N_FFT = 1024
_HOP = 441
_N_MELS = 128
_F_MIN, _F_MAX = 30.0, 11000.0
_CHUNK = 1500
_BORDER = 6

_MODELS: dict[str, object] = {}
_LOCK = threading.Lock()


def checkpoint_name() -> str:
    """Which published checkpoint to use: ``VIDICHORD_BEAT_MODEL``, default small0.

    On the 15 reference songs the small model's grids scored as well as
    madmom's (76.8% major/minor against 76.6%) and the large one's slightly
    worse (76.0%): it halved the tempo of a Hebrew song the others did not.
    Small is also the faster, and a tenth of the download.
    """
    return os.environ.get("VIDICHORD_BEAT_MODEL", "").strip() or "small0"


def available() -> bool:
    """Whether the network can be built here (torch and beat_this import)."""
    try:
        import torch  # noqa: F401
        from ..vendor.beat_this.beat_tracker import BeatThis  # noqa: F401
    except Exception:
        return False
    return True


def _hz_to_mel(freq: float) -> float:
    """Slaney mel scale, as torchaudio's ``_hz_to_mel(mel_scale="slaney")``."""
    f_sp = 200.0 / 3
    if freq < 1000.0:
        return freq / f_sp
    return 1000.0 / f_sp + math.log(freq / 1000.0) / (math.log(6.4) / 27.0)


def mel_filterbank():
    """``(n_freqs, n_mels)`` triangles, as torchaudio's ``melscale_fbanks``.

    Slaney scale, no area normalisation - the arguments Beat This! was trained
    with. Built in float32 like torchaudio's, so the numbers match bit for bit
    rather than merely closely.
    """
    import torch

    n_freqs = _N_FFT // 2 + 1
    all_freqs = torch.linspace(0, _SAMPLE_RATE // 2, n_freqs)
    m_pts = torch.linspace(_hz_to_mel(_F_MIN), _hz_to_mel(_F_MAX), _N_MELS + 2)
    f_sp = 200.0 / 3
    min_log_mel = 1000.0 / f_sp
    logstep = math.log(6.4) / 27.0
    f_pts = f_sp * m_pts
    log_t = m_pts >= min_log_mel
    f_pts[log_t] = 1000.0 * torch.exp(logstep * (m_pts[log_t] - min_log_mel))

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.max(torch.zeros(1), torch.min(down, up))


def log_mel(signal_22k: np.ndarray):
    """``(frames, 128)`` log-mel spectrogram, as ``beat_this.preprocessing.LogMelSpect``.

    torchaudio's ``MelSpectrogram(normalized="frame_length", power=1)``: a
    centred, reflect-padded STFT under a periodic Hann window, normalised by
    the frame length, magnitude, then the mel triangles; ``log1p(1000 x)``.
    """
    import torch

    waveform = torch.as_tensor(np.asarray(signal_22k, dtype=np.float32))
    spec = torch.stft(
        waveform, n_fft=_N_FFT, hop_length=_HOP, win_length=_N_FFT,
        window=torch.hann_window(_N_FFT), center=True, pad_mode="reflect",
        normalized=True, onesided=True, return_complex=True,
    ).abs()
    mel = torch.matmul(spec.transpose(-1, -2), mel_filterbank()).transpose(-1, -2)
    return torch.log1p(1000.0 * mel.T)


def _load(name: str):
    """The network for a checkpoint name or file path, built once per process."""
    with _LOCK:
        model = _MODELS.get(name)
        if model is not None:
            return model

        import torch

        from ..vendor.beat_this.beat_tracker import BeatThis, replace_state_dict_key

        if os.path.isfile(name):
            checkpoint = torch.load(name, map_location="cpu", weights_only=True)
        else:
            checkpoint = torch.hub.load_state_dict_from_url(
                f"{CHECKPOINT_URL}/{name}.ckpt",
                file_name=f"beat_this-{name}.ckpt",
                map_location="cpu",
                # Tensors and plain values only: a downloaded file must not
                # be able to run code when it is unpickled.
                weights_only=True,
            )
        accepted = set(inspect.signature(BeatThis).parameters)
        hparams = {k: v for k, v in checkpoint["hyper_parameters"].items() if k in accepted}
        model = BeatThis(**hparams)
        model.load_state_dict(replace_state_dict_key(checkpoint["state_dict"], "model.", ""))
        model.eval()
        _MODELS[name] = model
        return model


def _excerpts(spect, size: int = _CHUNK, border: int = _BORDER):
    """``beat_this.inference.split_piece``: overlapping excerpts and their starts."""
    import torch.nn.functional as F

    starts = np.arange(-border, len(spect) - border, size - 2 * border)
    if len(spect) > size - 2 * border:
        starts[-1] = len(spect) - (size - border)
    chunks = []
    for start in starts:
        piece = spect[max(start, 0):min(start + size, len(spect))]
        left = max(0, -start)
        right = max(0, min(border, start + size - len(spect)))
        if left or right:
            piece = F.pad(piece, (0, 0, left, right), "constant", 0)
        chunks.append(piece)
    return chunks, starts


def activations(y: np.ndarray, sr: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame beat and downbeat probabilities at :data:`FPS`.

    ``y`` is mono audio at any rate. Probabilities, not logits: what the
    decoders in :mod:`.beats` and madmom's DBN expect.
    """
    import soxr
    import torch

    signal = np.asarray(y, dtype=np.float32)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if int(sr) != _SAMPLE_RATE:
        signal = soxr.resample(signal, in_rate=sr, out_rate=_SAMPLE_RATE)
    model = _load(checkpoint_name())

    with torch.inference_mode():
        spect = log_mel(signal)
        chunks, starts = _excerpts(spect)
        beat = torch.full((len(spect),), -1000.0)
        downbeat = torch.full((len(spect),), -1000.0)
        # Earlier excerpts win where they overlap ("keep_first"): written last.
        for start, chunk in reversed(list(zip(starts, chunks))):
            out = model(chunk.unsqueeze(0))
            keep = slice(_BORDER, -_BORDER)
            beat[start + _BORDER:start + _CHUNK - _BORDER] = out["beat"][0][keep]
            downbeat[start + _BORDER:start + _CHUNK - _BORDER] = out["downbeat"][0][keep]
    return torch.sigmoid(beat).numpy(), torch.sigmoid(downbeat).numpy()
