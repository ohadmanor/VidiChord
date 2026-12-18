"""The Beat This! network (Foscarin, Schlueter, Widmer; ISMIR 2024), MIT.

``beat_tracker.py`` and ``roformer.py`` are copied unchanged from the
``beat-this`` 1.1.0 wheel (github.com/CPJKU/beat_this) apart from their
imports; see LICENSE. They are vendored rather than installed because the
package declares a dependency on torchaudio, which has no release for the
PyTorch version Demucs needs here, so ``pip install beat-this`` cannot be
resolved. The network needs only torch, einops and rotary-embedding-torch.
Inference lives in ``vidichord.chords.beat_this_engine``.
"""
