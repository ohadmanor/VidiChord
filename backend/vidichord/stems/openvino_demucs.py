"""htdemucs's network on an Intel GPU, through OpenVINO.

torch has no backend for the integrated graphics of a Core Ultra U laptop,
but OpenVINO does, and separation is the slowest stage after transcription.
OpenVINO cannot take htdemucs's complex STFT tensors, so only the network
between the spectrogram and the masking moves: the STFT, the masking and the
inverse STFT stay in torch, exactly as ``demucs.htdemucs.HTDemucs.forward``
does them, and demucs's own ``apply_model`` still splits the song, overlaps
the windows and reports progress.

The network is exported from the model the app has just loaded - no extra
download - on first use, and kept as an OpenVINO IR under the app's cache
folder, with OpenVINO's compiled-kernel cache beside it. The first separation
pays for the export (about a minute) and the GPU compile; later ones load in
seconds.

On by default where it can run: ``VIDICHORD_DEMUCS_BACKEND`` is ``auto``
(OpenVINO when it is installed and sees an Intel GPU, and Demucs would
otherwise run on the CPU), ``openvino`` or ``torch``. Measured on a Core Ultra
7 265U, 226 s song: torch on 13 CPU threads 160-181 s, OpenVINO f16 34-72 s.
With Demucs's random shift off, f32 stems match torch's to 56-84 dB SDR and
f16 ones to 36-45 dB - far inside the ~20 dB by which two torch runs with the
shift on differ from each other.
"""

from __future__ import annotations

import hashlib
import os
import threading
from importlib.util import find_spec

#: Bump when the exported graph changes, so stale IRs are not reused.
_EXPORT_VERSION = 1


def mode() -> str:
    """``VIDICHORD_DEMUCS_BACKEND``: auto (default), openvino or torch."""
    value = os.environ.get("VIDICHORD_DEMUCS_BACKEND", "").strip().lower()
    return value if value in ("auto", "openvino", "torch") else "auto"


def device() -> str:
    """The OpenVINO device: ``VIDICHORD_OPENVINO_DEVICE``, default GPU."""
    return os.environ.get("VIDICHORD_OPENVINO_DEVICE", "").strip() or "GPU"


def precision() -> str:
    """``VIDICHORD_DEMUCS_PRECISION``: f16 (default, about twice f32's speed) or f32."""
    value = os.environ.get("VIDICHORD_DEMUCS_PRECISION", "").strip().lower()
    return value if value in ("f16", "f32") else "f16"


_AVAILABLE: bool | None = None


def available() -> bool:
    """Whether OpenVINO is installed and sees :func:`device`. Checked once."""
    global _AVAILABLE
    if _AVAILABLE is None:
        _AVAILABLE = False
        if find_spec("openvino") is not None:
            try:
                import openvino as ov

                wanted = device().split(".")[0]
                _AVAILABLE = any(d.split(".")[0] == wanted for d in ov.Core().available_devices)
            except Exception:  # a broken driver must not stop the CPU path
                _AVAILABLE = False
    return _AVAILABLE


def _cache_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache")
    path = os.path.join(base, "VidiChord", "openvino_cache")
    os.makedirs(path, exist_ok=True)
    return path


def _core_module(model):
    """``HTDemucs.forward`` from the magnitude spectrogram to both branch outputs.

    Copied from demucs 4 (MIT, Meta Platforms) with the complex-valued steps
    either side cut out: inputs are the padded mix and its magnitude
    spectrogram, outputs the de-normalised spectral mask estimate and the
    time-branch waveforms. Inference only.
    """
    import torch
    from einops import rearrange

    class Core(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.m = inner

        def forward(self, mix, mag):
            m = self.m
            x = mag
            B, C, Fq, T = x.shape
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) / (1e-5 + std)

            xt = mix
            length = mix.shape[-1]
            meant = xt.mean(dim=(1, 2), keepdim=True)
            stdt = xt.std(dim=(1, 2), keepdim=True)
            xt = (xt - meant) / (1e-5 + stdt)

            saved, saved_t, lengths, lengths_t = [], [], [], []
            for idx, encode in enumerate(m.encoder):
                lengths.append(x.shape[-1])
                inject = None
                if idx < len(m.tencoder):
                    lengths_t.append(xt.shape[-1])
                    tenc = m.tencoder[idx]
                    xt = tenc(xt)
                    if not tenc.empty:
                        saved_t.append(xt)
                    else:
                        inject = xt
                x = encode(x, inject)
                if idx == 0 and m.freq_emb is not None:
                    frs = torch.arange(x.shape[-2], device=x.device)
                    emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                    x = x + m.freq_emb_scale * emb
                saved.append(x)

            if m.crosstransformer:
                if m.bottom_channels:
                    b, c, f, t = x.shape
                    x = rearrange(x, "b c f t-> b c (f t)")
                    x = m.channel_upsampler(x)
                    x = rearrange(x, "b c (f t)-> b c f t", f=f)
                    xt = m.channel_upsampler_t(xt)
                x, xt = m.crosstransformer(x, xt)
                if m.bottom_channels:
                    x = rearrange(x, "b c f t-> b c (f t)")
                    x = m.channel_downsampler(x)
                    x = rearrange(x, "b c (f t)-> b c f t", f=f)
                    xt = m.channel_downsampler_t(xt)

            for idx, decode in enumerate(m.decoder):
                skip = saved.pop(-1)
                x, pre = decode(x, skip, lengths.pop(-1))
                offset = m.depth - len(m.tdecoder)
                if idx >= offset:
                    tdec = m.tdecoder[idx - offset]
                    length_t = lengths_t.pop(-1)
                    if tdec.empty:
                        pre = pre[:, :, 0]
                        xt, _ = tdec(pre, None, length_t)
                    else:
                        skip = saved_t.pop(-1)
                        xt, _ = tdec(xt, skip, length_t)

            S = len(m.sources)
            x = x.view(B, S, -1, Fq, T)
            x = x * std[:, None] + mean[:, None]
            xt = xt.view(B, S, -1, length)
            xt = xt * stdt[:, None] + meant[:, None]
            return x, xt

    return Core(model).eval()


def _signature(model) -> str:
    """A short hash of the weights, so each model gets its own IR."""
    digest = hashlib.sha1(f"v{_EXPORT_VERSION}".encode())
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes()[:4096])
        digest.update(str(tuple(tensor.shape)).encode())
    return digest.hexdigest()[:12]


def _exported(model) -> str:
    """Path of the IR for ``model``, exporting it on first use."""
    import torch

    length = int(model.segment * model.samplerate)
    # The IR's shapes are static: one per weights and segment length.
    path = os.path.join(_cache_dir(), f"htdemucs-core-{_signature(model)}-{length}.xml")
    if os.path.isfile(path):
        return path
    import openvino as ov

    mix = torch.zeros(1, model.audio_channels, length)
    with torch.no_grad():
        mag = model._magnitude(model._spec(mix))
        converted = ov.convert_model(_core_module(model), example_input=(mix, mag))
    partial = path + ".partial.xml"
    ov.save_model(converted, partial, compress_to_fp16=False)
    os.replace(partial[:-4] + ".bin", path[:-4] + ".bin")
    os.replace(partial, path)
    return path


def _gpu_forward(model, compiled):
    """A replacement for ``model.forward`` that runs the network on OpenVINO."""
    import torch
    import torch.nn.functional as F

    training_length = int(model.segment * model.samplerate)
    lock = threading.Lock()
    request = compiled.create_infer_request()

    def forward(mix):
        length = mix.shape[-1]
        if length > training_length:
            raise ValueError("OpenVINO htdemucs takes one training segment per call")
        if length < training_length:
            mix = F.pad(mix, (0, training_length - length))
        outputs = []
        for one in mix.split(1):
            z = model._spec(one)
            mag = model._magnitude(z)
            with lock:
                result = request.infer({0: one.cpu().numpy(), 1: mag.cpu().numpy()})
                spectral = torch.from_numpy(result[compiled.output(0)].copy())
                temporal = torch.from_numpy(result[compiled.output(1)].copy())
            wave = model._ispec(model._mask(z, spectral), training_length)
            outputs.append(temporal + wave)
        out = torch.cat(outputs)
        return out[..., :length] if length < training_length else out

    return forward


def install(separator) -> int:
    """Move every htdemucs network inside ``separator`` onto OpenVINO.

    Returns how many models were moved. Raises if any cannot be, leaving the
    caller to rebuild the separator on torch.
    """
    import openvino as ov
    from demucs.htdemucs import HTDemucs

    bag = separator._model
    models = list(getattr(bag, "models", [bag]))
    if not models or not all(isinstance(m, HTDemucs) for m in models):
        raise ValueError("only htdemucs models run on OpenVINO")
    core = ov.Core()
    core.set_property({"CACHE_DIR": _cache_dir()})
    config = {"INFERENCE_PRECISION_HINT": precision()}
    for model in models:
        compiled = core.compile_model(_exported(model), device(), config)
        model.forward = _gpu_forward(model, compiled)
    return len(models)
