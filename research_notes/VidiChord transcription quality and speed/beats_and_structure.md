# Beat, downbeat, tempo/meter tracking and song-structure segmentation for VidiChord

Scope: tools that could replace or improve madmom as the source of VidiChord's beat/bar grid, BPM and meter, plus audio-based structure segmentation and how it could be fused with the lyrics-based structure recovery. Today's date: 2026-12-16. "Older" marks pre-2023 work.

Repo facts used for grounding (read, not modified):
- `beats.py` runs madmom `RNNDownBeatProcessor` + `DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=100)`, takes the meter as the global `max(positions)` (one meter per song, no meter changes), falls back to madmom beats-only plus an onset-energy phase guess, then to `librosa.beat.beat_track`, and extends the grid back to 0 s with the median period — [beats.py](C:/Develop/github/VidiChord/backend/vidichord/chords/beats.py)
- `SUPPORTED_METERS = (3, 4)`: a 2-beat (dotted-quarter 6/8) or 6-beat bar cannot be represented — [beats.py](C:/Develop/github/VidiChord/backend/vidichord/chords/beats.py)
- Stage 3 assigns every chord engine's output per beat interval, then fuses with an HMM and cleans per bar group, so the beat grid defines the whole sheet — [stage3_chords.py](C:/Develop/github/VidiChord/backend/vidichord/pipeline/stage3_chords.py)
- The fast re-fuse path stores per-beat engine labels, so the beat grid is baked in: changing the tracker or its parameters forces a full engine re-run — [README.md](C:/Develop/github/VidiChord/README.md), [stage3_chords.py](C:/Develop/github/VidiChord/backend/vidichord/pipeline/stage3_chords.py)
- Stems (Demucs htdemucs) run before lyrics and chords in the pipeline diagram, so a drums stem can exist when stage 3 runs — [README.md](C:/Develop/github/VidiChord/README.md)
- `backend/tools/reference.json` stores chord labels per beat slot with **no beat timestamps**; the tuner fits one offset and one tempo scale per song and spreads reference beats evenly over the song — [tune_chords.py](C:/Develop/github/VidiChord/backend/tools/tune_chords.py). Three of the 15 songs use 12-slot rows (3-beat bars): Ed Sheeran "Perfect", Lady Gaga/Bruno Mars "Die With A Smile", Shlomo Artzi "האיש ההוא". The other 12 use 16-slot rows (4-beat bars) — [reference.json](C:/Develop/github/VidiChord/backend/tools/reference.json)
- requirements.txt pins `numpy>=2.0`, and Demucs already brings PyTorch (~650 MB CPU build) into the exe — [requirements.txt](C:/Develop/github/VidiChord/backend/requirements.txt)
- Measured on this laptop (Core Ultra 7 265U): madmom beat tracking 111 s on a 290 s song. After optimisation stage 3 takes 52 s from source but 183 s inside the onefile exe, where process pools are off (`PROCESS_POOLS_OK`) — project memory / [config.py](C:/Develop/github/VidiChord/backend/vidichord/config.py)

## 1. What is the current state of the art (2023–2026) in beat and downbeat tracking, how accurate is it on standard benchmarks, and how does it fail?

### Takeaway
"Beat This!" (Foscarin, Schlüter, Widmer; ISMIR 2024) is the reference open offline beat and downbeat tracker in 2025–2026 papers. Its pop/rock numbers are at the ceiling: Harmonix beat F1 95.8 / downbeat 90.7, RWC-Pop 96.1 / 93.7, Beatles 94.5 / 88.8 under cross-validation, and GTZAN 89.1 / 78.3 on held-out data. It also drops madmom's DBN and its meter and tempo assumptions. All-In-One (allin1, 2023) reaches about the same beat and downbeat level on Harmonix (95.8 / 91.5), adds functional segments, and runs on Demucs stems. Newer 2025–2026 papers (HingeNet, BeatFM, KD-MHL) claim small gains on top of Beat This!, but have no packaged release. The failure modes that remain are tempo-octave errors, non-periodic or rubato material, and meters outside 4/4.

### Cited Findings
**Beat This! (2024)**
- Architecture: ~20M-parameter model (frequency- and time-directed partial transformers plus a 6-block, 512-dim transformer). Input is a 128-bin mel spectrogram of 22.05 kHz mono audio at 50 fps, processed in 30 s (1500-frame) excerpts. A "small" variant has ~2M parameters. The comparison model, Hung et al., has ~4M — [Beat This! paper](https://arxiv.org/html/2407.21658)
- 8-fold cross-validation, beat F1 / downbeat F1 (Beat This vs Hung et al.): Ballroom 97.5/95.3 vs 96.2/93.7; Beatles 94.5/88.8 vs 94.3/87.0; Hainsworth 91.9/80.0 vs 87.7/74.8; Harmonix 95.8/90.7 vs 95.3/90.8; RWC-Pop 96.1/93.7 vs 95.0/94.5; GuitarSet 92.0/88.1; RWC Classical 77.1/66.3; ASAP 76.3/61.2; SMC beat 62.7 vs 60.5 — [Beat This! paper](https://arxiv.org/html/2407.21658)
- GTZAN (test-only, never trained on), Beat F1 / CMLt / AMLt, then Downbeat F1 / CMLt / AMLt:
  - Beat This 89.1 / 79.8 / 89.8, then 78.3 / 67.3 / 79.1
  - Small model 88.8 / 79.4 / 89.0, then 77.2 / 65.3 / 78.0
  - Beat This + madmom DBN 88.1 / 80.5 / 91.1, then 77.4 / 73.3 / 87.8
  - Hung et al. 88.7 / 81.2 / 92.0, then 75.6 / 71.5 / 88.1
  — [Beat This! paper](https://arxiv.org/html/2407.21658)
- The DBN trades about 1 point of beat F1 for much better downbeat continuity (CMLt 67.3 → 73.3, AMLt 79.1 → 87.8). The authors say the overconfident network makes it hard for the DBN to switch metrical level — [Beat This! paper](https://arxiv.org/html/2407.21658)
- Minimal postprocessing:
  - Peak-pick frames above probability 0.5 within ±3 frames (±70 ms).
  - Snap each downbeat to the nearest beat.
  - Concatenate predictions from non-overlapping 30 s excerpts.
  - No tempo-range, meter or tempo-change constraint is imposed.
  — [Beat This! paper](https://arxiv.org/html/2407.21658)
- Training data: 18 datasets, 4,556 tracks (Ballroom, Beatles, Harmonix, Hainsworth, RWC, SMC, GuitarSet, JAAH, ASAP, Groove MIDI, Candombe and others). Augmentation: pitch shift −5 to +6 semitones and 4–20% tempo change. Removing pitch augmentation drops validation beat F1 from 92.6 to 88.3 and downbeat F1 from 85.4 to 80.8 — [Beat This! paper](https://arxiv.org/html/2407.21658)
- Stated limitations:
  - Non-periodic predictions on complex or under-represented pieces hurt the continuity metrics.
  - Classical music is hardest (ASAP, RWC Classical).
  - A 2/4 bar inside a 4/4 piece breaks downbeat periodicity.
  - The loss does not penalise non-periodic output.
  - Rubato and compound meter are not specifically addressed.
  — [Beat This! paper](https://arxiv.org/html/2407.21658)

**All-In-One / allin1 (Kim & Nam, 2023)**
- Takes Demucs-demixed stems as input. Uses 11 transformer blocks mixing 1D dilated neighborhood attention (time) and 2D neighborhood attention (across stems), implemented with NATTEN. Embedding dimension is 24, ~300K parameters (a 46K "Small" variant exists). Beats and downbeats are decoded with madmom's DBN; segment boundaries by peak-picking — [allin1 paper](https://arxiv.org/html/2307.16425)
- Harmonix, 8-fold CV:
  - All-In-One: beat F1 .958, downbeat F1 .915, HR.5F .660, PWF .738, Sf .769
  - SpecTNT-TCN: beat .953, downbeat .908 (used extra data and augmentation)
  - Beat Transformer: beat .954, downbeat .898
  - Their own TCN without demixing: beat .954, downbeat .886
  — [allin1 paper](https://arxiv.org/html/2307.16425)
- Outputs BPM, beats, downbeats, beat positions, and segments labelled start/end/intro/outro/break/bridge/inst/solo/verse/chorus. The default `harmonix-all` model averages 8 fold models — [allin1 GitHub](https://github.com/mir-aidj/all-in-one)

**2025–2026 work**
- Beat This! is described by 2025–2026 papers as the best-performing open audio beat tracker. KD-MHL (arXiv 2510.25560) builds on it and reports SOTA "on almost all reference benchmark datasets". HingeNet (2508.09788) reports outperforming Beat This on beats and downbeats. BeatFM (2508.09790) uses a pre-trained music foundation model. These claims come from search summaries; the numbers were not verified — [KD-MHL](https://arxiv.org/pdf/2510.25560), [HingeNet](https://arxiv.org/html/2508.09788), [BeatFM](https://arxiv.org/pdf/2508.09790v1)
- Beat This! Live (Juhász, Widmer, Schlüter; ISMIR 2026, arXiv Nov 2026): a causal online variant. GTZAN beat F1 86.7 vs 80.6 and downbeat F1 74.1 vs 56.5 against BeatNet+ (the prior online SOTA). It is still below offline Beat This (89.1 / 78.3) — [Beat This! Live](https://arxiv.org/abs/2611.34277), [Beat This! paper](https://arxiv.org/html/2407.21658)
- BEAST (2023) is a streaming-transformer online joint beat and downbeat tracker — [BEAST](https://arxiv.org/pdf/2312.17156)
- BeatNet (ISMIR 2021, older): CRNN plus particle filtering for online joint beat, downbeat, tempo and meter tracking. Offline mode uses madmom's DBN — [BeatNet GitHub](https://github.com/mjhydri/BeatNet)

**Failure modes (2026 failure-mode study, "The SMC Blind Spot", arXiv 2605.12287)**
- Cross-dataset F, Beat This with peak-picking: Ballroom .986, Beatles .979, GTZAN .891, Hainsworth .907, SMC .627. (Ballroom, Beatles and Hainsworth are in Beat This's training data, and the README warns that scores on training-set files may be unfairly good) — [SMC Blind Spot](https://arxiv.org/html/2605.12287v1), [beat_this README](https://raw.githubusercontent.com/CPJKU/beat_this/main/README.md)
- On SMC with Beat This: 29% of tracks are good (F ≥ 0.8), 8% are octave errors, 18% continuity errors, 5% total failures — [SMC Blind Spot](https://arxiv.org/html/2605.12287v1)
- 21% of SMC tracks have a true tempo below madmom DBN's default 55 BPM minimum, which forces double-tempo output — [SMC Blind Spot](https://arxiv.org/html/2605.12287v1)
- Giving the DBN the ground-truth tempo ±20% raises CMLt from .558 to .735. Ground-truth activations plus DBN reach F = .924. The bottleneck is confident but wrong activations, not the decoder — [SMC Blind Spot](https://arxiv.org/html/2605.12287v1)
- The Beat Transformer tempo head is 85% accurate at 70–90 BPM, 31% below 55 BPM and 11% above 120 BPM. Its errors split roughly evenly between double (9.7%) and half (10.1%) tempo — [SMC Blind Spot](https://arxiv.org/html/2605.12287v1)
- The study's recommendations: feed a predicted tempo into the DBN, make the DBN's tempo-continuity λ adaptive per track, and add source-separation augmentation to training — [SMC Blind Spot](https://arxiv.org/html/2605.12287v1)

### Inferences
- VidiChord's repertoire (Western and Israeli pop/rock, mostly steady tempo, drums from the first verse) is the easy case: the Harmonix, RWC-Pop and Beatles numbers (95–96 beat F1, ~89–94 downbeat F1) are the relevant ones, not SMC or classical. The remaining risks are tempo octave on slow ballads, compound meter, and drumless intros or outros.
- Swapping madmom's RNN for Beat This should help mainly through better activations. That is where the 2026 study locates the remaining errors, and Beat This beats the Hung et al. 2022 model on Hainsworth by 4–5 points (older madmom RNNs are generally weaker than Hung et al.; no direct madmom number was found).
- The ground-truth-tempo experiment suggests a strong practical lever: a tempo prior. For example, derive the BPM from the activation autocorrelation, restrict to a pop range, and let a user correction re-decode the grid. It raised CMLt by about 18 points even on hard material.

### Gaps
- I found no published GTZAN or Harmonix numbers for madmom's own `RNNDownBeatProcessor` + DBN (Böck et al. 2016, older) in the same table as Beat This. The comparison is indirect, via Hung et al.
- HingeNet, BeatFM and KD-MHL: only abstract and search-summary claims were seen, with no numbers, code licence or model size. Treat them as unverified.
- No benchmark covers Hebrew or Israeli (Mizrahi) pop. Beat This's training sets are Western-centric, so performance on Mediterranean rhythms is unknown.

## 2. Which tools are pip-installable on Windows with Python 3.11/3.12 and no compiler, which still need madmom, and what are their model sizes and CPU runtimes?

### Takeaway
Only Beat This! is a clean fit. Its pure-Python wheel (`beat-this` 1.1.0, April 2026) needs only torch/torchaudio (already in the exe via Demucs), einops, rotary-embedding-torch and soxr. Checkpoints are 78 MB (full) or 8.1 MB (small), and madmom is optional (DBN only). allin1 is impractical on Windows: it needs madmom from git and NATTEN, which ships no wheels and must be built from source with CUDA kernels. BeatNet also requires madmom. madmom itself is still sdist-only (0.16.1, 2018). No vendor publishes CPU timings for any of these.

### Cited Findings
**Beat This!**
- PyPI `beat-this` 1.1.0 (2026-04-14) and 1.0 (2026-04-13). Pure wheel `beat_this-1.1.0-py3-none-any.whl` (40 KB). requires_dist: numpy>=1.20, torch>=2, torchaudio, einops, rotary-embedding-torch, soxr. MIT — [PyPI beat-this](https://pypi.org/project/beat-this/)
- Checkpoints: `final0–2`, `single_final0–2` and `fold0–7` are ~78 MB each; `small0–2` are ~8.1 MB each. Default is `final0`. Inference downloads models automatically; a manual download is offered from the JKU cloud — [beat_this GitHub](https://github.com/CPJKU/beat_this), [README](https://raw.githubusercontent.com/CPJKU/beat_this/main/README.md)
- API: `File2Beats(checkpoint_path="final0", device=..., dbn=False)` returns `(beats, downbeats)`. `Audio2Beats` accepts an in-memory signal plus its sample rate. `Audio2Frames` returns frame-wise logits; `Spect2Frames` takes spectrograms. On CPU the tool falls back automatically when CUDA is absent (`--gpu=-1` forces CPU) — [README](https://raw.githubusercontent.com/CPJKU/beat_this/main/README.md)
- `dbn=True` uses madmom's DBN with default parameters. The README recommends installing madmom from GitHub because the PyPI version "only supports Python<3.10 and numpy<1.20" — [beat_this GitHub](https://github.com/CPJKU/beat_this)
- A community ONNX export of `final0` exists: 190.6 MB fp32, opset 17. Input is a log-mel `[windows, 1500, 128]` and outputs are beat and downbeat logits. The mel front end (22.05 kHz, n_fft 1024, hop 441, log1p(1000·x)) runs outside the graph. It documents both postprocessors, and its DBN variant runs madmom's `DBNDownBeatTrackingProcessor` assuming 3 or 4 beats per bar, 55–215 BPM, λ=100. MIT — [beat-this-onnx](https://huggingface.co/musetric/beat-this-onnx)
- Other ports exist: an Apple MLX port reports ~22 ms per 30 s chunk on an M5 Max, and a Rust crate (`beat-this` 0.3.0) says it is on par with ONNX Runtime and scales linearly with duration (from search snippets) — [beat-this-mlx](https://huggingface.co/schism-audio/beat-this-mlx), [docs.rs beat-this](https://docs.rs/crate/beat-this/0.3.0)
- The paper gives no inference-speed figures, only training times — [Beat This! paper](https://arxiv.org/html/2407.21658)

**allin1**
- PyPI `allin1` 1.1.0 (2023-10-10) is a pure wheel, but requires_dist lists demucs, huggingface-hub, hydra-core, librosa, matplotlib, numpy and omegaconf. `natten` is listed only for macOS, and madmom and torch are not listed. The PyPI licence field is empty — [PyPI allin1](https://pypi.org/project/allin1/)
- The README says to install madmom from GitHub and PyTorch separately. NATTEN is required on Linux and Windows, and on Windows it must be built from source (`git clone` + `make`). The repo has 16 open issues — [allin1 GitHub](https://github.com/mir-aidj/all-in-one)
- NATTEN 0.21.7 (2026-07-26) is published as an sdist only, with no wheels. It targets PyTorch >= 2.7 with NVIDIA kernels and says nothing about Windows or CPU — [PyPI natten](https://pypi.org/project/natten/)
- Runtime:
  - GPU: 10 songs (33 min) in 73 s on an RTX 4090 — [allin1 GitHub](https://github.com/mir-aidj/all-in-one)
  - CPU (M2 Max), 3:43 song: about 2:04 in total, of which ~1:45 is Demucs separation, 4.8 s spectrogram and 15 s analysis. The author says source separation dominates and "it's difficult to make it fast on CPUs" — [HF discussion](https://huggingface.co/spaces/taejunkim/all-in-one/discussions/1)
- The README says audio is read and demixed with Demucs internally (`-k` keeps the stems). It does not document a way to pass precomputed stems — [allin1 GitHub](https://github.com/mir-aidj/all-in-one)

**BeatNet**
- Librosa and madmom must be installed first, plus PyAudio for streaming (on Windows via a Gohlke wheel). The README suggests Python 3.9 or patching madmom for Python ≥ 3.10 / NumPy ≥ 1.24 — [BeatNet GitHub](https://github.com/mjhydri/BeatNet)

**madmom**
- PyPI latest is 0.16.1 (uploaded 2018-11-14), sdist only (~20 MB), with no wheels and classifiers up to Python 3.7 — [PyPI madmom](https://pypi.org/project/madmom/)
- GitHub main has 1,753 commits, 61 open issues, 26 open PRs and a pyproject.toml. It needs Cython — [madmom GitHub](https://github.com/CPJKU/madmom)

**Essentia**
- Latest PyPI build is 2.1b6.dev1438 (2026-05-19). The metadata lists macOS and POSIX operating systems only, and a Windows wheel could not be confirmed — [PyPI essentia](https://pypi.org/project/essentia/)

### Inferences
- Beat This adds almost nothing to the onefile exe beyond what Demucs already brings: torch and torchaudio are present, the code is 40 KB, and the checkpoint is 8–78 MB. einops/soxr/rotary-embedding-torch are small pure or binary-wheel packages (I believe Demucs already depends on einops; not verified this session).
- The exe must be offline, so the checkpoint has to be bundled and loaded from a local path rather than relying on the automatic download. The README does not say whether `checkpoint_path` accepts a file path; check the source or download the `.ckpt` into the torch cache at build time.
- CPU speed estimate (my inference, unbenchmarked): a 4-minute song is 8 excerpts of 1500 frames through a ~20M-parameter transformer. That should take seconds to low tens of seconds on a Core Ultra 7 CPU with torch intra-op threads (the small model faster still), versus 111 s for madmom's RNN ensemble.
- Torch threads also work inside the onefile exe, where madmom's process pool is disabled. The exe would therefore see the biggest relative gain (stage 3 is 183 s there today).
- Intel iGPU/NPU (my inference): the ONNX graph has a fixed shape `[windows, 1500, 128]`, which suits ONNX Runtime with the OpenVINO execution provider. Treat it as optional; the CPU path is probably fast enough.
- allin1's beat/downbeat quality is no better than Beat This for this use, and it drags in NATTEN (no Windows wheel, CUDA-oriented), madmom and its own Demucs pass. Not recommended for VidiChord's Windows onefile build.

### Gaps
- No published CPU wall-clock for Beat This (`final0` or `small0`) on x86. It must be benchmarked locally on the 265U; this is the single most important measurement before adopting it.
- Whether `beat_this.inference` loads a local checkpoint path out of the box, and whether it uses torchaudio for I/O when given an in-memory array, was not verified. torchaudio I/O deprecations in recent versions could matter if only `File2Beats` is used.
- The ONNX file (190.6 MB) is much larger than the 78 MB PyTorch checkpoint; the reason was not established.

## 3. How can meter (3/4, 6/8, 4/4) be detected robustly, half/double tempo errors avoided, and does the drums stem help?

### Takeaway
No 2023–2026 tool specifically solves 6/8-versus-4/4. Models are trained mostly on 4/4, and meter-augmentation work covers 2/4 and 3/4 only. Robustness has to come from the postprocessing VidiChord controls:
- infer beats-per-bar from the tracker's downbeat spacing rather than forcing {3, 4};
- add 2 and 6 as meter candidates;
- apply a tempo prior suited to pop;
- check the tempo octave against downbeat periodicity;
- keep the user's halve/double control, but re-decode from stored activations.

Separated drums help downbeats in published systems (the drum-aware ensemble; allin1's demixed input) but slightly hurt plain beat F1. Use the drums stem as a second opinion, not the sole input.

### Cited Findings
- Beat and downbeat models are predominantly developed on 4/4 datasets, which hurts generalisation to other meters. "Skip That Beat" (Morais, McFee, Fuentes; LAMIR 2025) removes beats from 4/4 tracks to create 2/4 and 3/4 training data. This improves downbeat tracking for under-represented meters while preserving beat tracking, and leaves compound meters for future work — [Skip That Beat](https://arxiv.org/abs/2502.12972) (the compound-meter remark comes from a search summary)
- Beat This imposes no meter in its minimal postprocessing: downbeats are predicted directly and snapped to beats. The AMLt metric assumes a constant meter whose bars divide into 2 or 3 — [Beat This! paper](https://arxiv.org/html/2407.21658)
- madmom's DBN as used with Beat This (and by VidiChord) assumes 3 or 4 beats per bar and 55–215 BPM — [beat-this-onnx](https://huggingface.co/musetric/beat-this-onnx)
- A minimum of 55 BPM forces double-tempo predictions on slow tracks. Lowering Beat Transformer's min_bpm to 30 raised its slow-track F from .381 to .458. A ±20% tempo hint raises Beat This + DBN CMLt from .558 to .735 — [SMC Blind Spot](https://arxiv.org/html/2605.12287v1)
- On GTZAN, adding the DBN to Beat This raises downbeat AMLt from 79.1 to 87.8. The DBN's meter and tempo constraints help downbeat continuity even though beat F1 drops slightly — [Beat This! paper](https://arxiv.org/html/2407.21658)
- BeatNet jointly tracks beats, downbeats and meter online without being primed with a time signature (older, 2021) — [BeatNet GitHub](https://github.com/mjhydri/BeatNet)
- Drum-aware ensemble (2021, older): separates drum and non-drum parts with Open-Unmix, tracks each with madmom's RNN downbeat processor and fuses them. It consistently beats the non-separated baseline on four test sets with varying drum content — [Drum-Aware Ensemble](https://arxiv.org/pdf/2106.08685)
- Source-separation augmentation (Chiu et al. 2021, older): training on Spleeter drum and non-drum stems with the original beat labels improves generalisation. Near-silent drum stems must be filtered out because they hurt training — [SS augmentation](https://arxiv.org/pdf/2106.08703)
- allin1: demixed input helps downbeats (TCN .894 vs .886 without demix) but slightly lowers beat F1 (.946 vs .954). The full model, which models relations between stems, gets .958 / .915 — [allin1 paper](https://arxiv.org/html/2307.16425)

### Inferences
**Meter inference.** With Beat This minimal output, count the beats between consecutive downbeats and take the mode over the song (or per section, to allow changes). Map 2→2/4 or a compound 6/8 candidate, 3→3/4, 4→4/4, 6→6/8. Only then pick the meter-dependent display.

VidiChord's `SUPPORTED_METERS = (3, 4)` silently forces a dotted-quarter 6/8 (2 beats per bar) into 4 (two bars merged) or 3. If madmom's DBN is kept, pass `beats_per_bar=[2, 3, 4, 6]` (its argument takes any list), but expect more 2-vs-4 confusion.

**6/8 vs 3/4 vs slow 4/4.** Decide using the subdivision: measure onset or drum-stem periodicity at one-third versus one-half of the beat period, for example by autocorrelating the drums-stem onset envelope. Ternary subdivision at a slow beat suggests 6/8 or 12/8.

**Match the display to the ground truth.** reference.json lays out Perfect, Die With A Smile and האיש ההוא as 3-beat bars (12-slot rows). The tracker's metrical level must be mapped to that convention, or every beat index is off. The tuner's single tempo-scale fit hides octave errors rather than exposing them.

**Cheap octave check.** reference.json gives the beat count per song (rows × slots), so reference beats ÷ audio duration is a reference BPM. Comparing the tracker's beat count with the reference count flags half/double errors on all 15 songs without any beat timestamps.

**Tempo-octave policy.**
- Compute BPM candidates from the beat-activation autocorrelation.
- Use a pop prior, for example a log-Gaussian centred near 100–120 BPM, broad, with 60–180 BPM covering nearly all the reference songs.
- Lower the DBN min_bpm from 55 to about 40 for ballads.
- Prefer the octave whose downbeat pattern is most periodic.
- Persist the 50 fps beat and downbeat activations (240 s × 50 × 2 floats ≈ 100 KB) in `03_chords.json`, so a user's halve/double/meter choice in the chord grid (which exists today) triggers a re-decode rather than naive beat splitting.

**Drums stem.**
- Run Beat This on the full mix (its training distribution).
- Optionally run a second pass on the drums stem, or on drums + bass, and use agreement to (a) pick the downbeat phase, (b) detect drumless intros and outros (low drums-stem RMS), where the mix-only grid should come from back-extrapolation of the confident tempo (`_extend_to_start` already does this), and (c) flag low-confidence songs.
- Filter near-silent drum stems, as Chiu et al. found necessary.

### Gaps
- No 2023–2026 paper evaluates 6/8 or 12/8 detection, or 6/8-versus-4/4 confusion, for any open tracker. No Demucs-drums-stem beat-tracking evaluation was found either (the published separation evidence uses Spleeter, Open-Unmix or allin1's internal Demucs).
- The exact quantitative gains of "Skip That Beat" were not retrieved; only the abstract was available.
- Which metrical level Chordify used for the 6/8 reference songs (eighth, quarter or dotted quarter) could not be determined from reference.json alone. It needs the audio duration to compute reference BPM.

## 4. Song-structure segmentation (intro/verse/chorus/bridge/outro): which tools, and can audio structure be fused with VidiChord's lyrics-based structure?

### Takeaway
The best open audio models are SongFormer (Oct 2025; ACC .807 / HR.5F .696 on SongFormBench-Harmonix vs allin1 .740 / .596) and allin1 (Harmonix HR.5F .660). SongFormer is GPU-oriented, Ubuntu-tested and built on large self-supervised backbones; allin1 has the Windows/NATTEN/madmom problems above. Neither suits a CPU Windows onefile today. The newest research (SCALE, Oct 2026) fuses timestamped lyrics and lyric recurrence with audio, which supports VidiChord's direction. The practical path is a lightweight audio layer (beat- or bar-synchronous self-similarity over chords and chroma) that refines the lyric sections rather than replacing them: snap boundaries to downbeats and phrase multiples, and label the instrumental spans that lyrics cannot see.

### Cited Findings
**allin1**
- Harmonix 8-fold CV: HR.5F .660, PWF .738, Sf .769, versus SpecTNT .558 / .712 / .724 and DSF+Scluster .497 / .684 / .743 — [allin1 paper](https://arxiv.org/html/2307.16425)
- Segment boundary probabilities are normalised with a 24 s sliding window and peak-picked. Joint learning did not help labelling — [allin1 paper](https://arxiv.org/html/2307.16425)
- Label set: start, end, intro, outro, break, bridge, inst, solo, verse, chorus — [allin1 GitHub](https://github.com/mir-aidj/all-in-one)

**SongFormer (Oct 2025)**
- Labels: intro, verse, chorus, bridge, inst, outro, silence, pre-chorus (pre-chorus maps to verse in evaluation) — [SongFormer GitHub](https://github.com/aslp-lab/songformer)
- Built on MuQ and MusicFM self-supervised features at 30 s and 420 s windows. Tested on Ubuntu 22.04, Python 3.10. Speeds are reported on an NVIDIA L40 (2–4 s per song vs 9–12 s for All-In-One), with no CPU support mentioned. Code is CC-BY-4.0; the weights licence is not stated — [SongFormer GitHub](https://github.com/aslp-lab/songformer)
- ACC / HR.5F / HR3F:
  - SongFormBench-HarmonixSet: All-In-One .740 / .596 / .730 vs SongFormer .807 / .696 / .780
  - SongFormBench-CN: .834 / .563 / .771 vs .891 / .688 / .851
  — [SongFormer GitHub](https://github.com/aslp-lab/songformer), [SongFormer paper](https://arxiv.org/html/2510.02797v2)
- Gemini 2.5 Pro has the highest HR3F on HarmonixSet (.813) in SongFormer's table — [SongFormer GitHub](https://github.com/aslp-lab/songformer)
- EDMFormer (Mar 2026) argues that SongFormer-style pop-trained models do poorly on EDM. Genre mismatch matters (from a search summary) — [EDMFormer](https://arxiv.org/html/2603.08759v1)

**Audio + lyrics fusion (SCALE, Oct 2026)**
- SCALE (Li & Ju, arXiv 2610.26253) combines separate audio pathways for local transitions and long-range context, plus timestamped lyrics and lyric recurrence, to refine chorus predictions. On HarmonixSet it beats SongFormer by +3.5 HR.5F, +4.2 HR3F and +0.9 ACC. Its new SheetSage-MSA dataset has 13,880 excerpt annotations from 9,010 songs. The abstract does not isolate how much the lyrics contribute; code is on a demo page, licence unstated — [SCALE](https://arxiv.org/abs/2610.26253)

### Inferences
**VidiChord already has the hard part.** It has lyric sections (Genius headers, or clustering by stanza and line repetition), word timings and a bar grid. Two gaps remain:
- Lyric sections have no audio-accurate boundaries. They come from word timings, so a chorus "starts" at its first word, not at the downbeat where the chorus harmony begins.
- Instrumental spans are classified only by position and length (intro, outro, solo if ≥ 8 bars, otherwise interlude) — [instrumental.py](C:/Develop/github/VidiChord/backend/vidichord/sheet/instrumental.py)

**A cheap, CPU-only fusion design (my proposal; all of it is VidiChord-internal).**
- (a) Snap each lyric section start to the nearest downbeat at or before its first word, preferring 2-, 4- or 8-bar phrase multiples from the previous boundary.
- (b) Build a bar-level self-similarity matrix from per-bar chord sequences (already computed) plus bar-averaged chroma, and find repeated bar blocks (as `infer_sections_by_repetition` does for lyric lines).
- (c) Label an instrumental run "Intro (chorus chords)" or "Solo over verse" when its chord block matches a lyric-labelled section.
- (d) Use audio repetition to confirm or override the lyric chorus choice when the lyrics are a raw Whisper transcript (`infer_sections_from_lines` chunks by fours, which is crude).

This mirrors SCALE's use of lyric recurrence, but in the opposite direction: audio recurrence refining lyric structure.

**Not recommended now.** Adopting allin1 or SongFormer for structure: the gain over lyric structure is mainly on instrumental parts and boundary precision, which the cheap fusion above covers, and both carry heavy packaging or GPU costs.

### Gaps
- MSAF and classical SSM methods (Foote novelty, spectral clustering, older) were not researched this session; their maintenance status and Windows wheels are unknown.
- No source evaluates structure analysis on Hebrew or Israeli pop.
- SongFormer's weights licence and the licences of its MuQ and MusicFM backbones were not verified; check them before any use.
- SCALE's lyric-only ablation numbers are not in the abstract.

## 5. How do beat-synchronous chord pipelines use the beat grid, and does joint beat+chord modelling improve chord accuracy?

### Takeaway
Decoding chords on a beat grid is long-established (beat-synchronous chroma plus HMM, 2010 and earlier) and is what VidiChord does. Evidence that *joint* beat+chord modelling raises chord accuracy is thin. Imperfect beats are known to hurt, and a 2025 thesis found that beat-level prediction even with perfect beats slightly lowered frame-accuracy metrics while raising the MIREX score. The beat grid matters mainly for readability and bar layout. For accuracy, the safest design keeps frame-level chord evidence and only decides chord changes on beat or half-beat boundaries.

### Cited Findings
- Ellis & Weller's 2010 LabROSA system used beat-synchronous, instantaneous-frequency chroma with an HMM; the best variant scored 74.9 (older; from a search summary) — [Ellis & Weller](https://academiccommons.columbia.edu/doi/10.7916/D8NZ8HZC/download)
- Papadopoulos and Peeters jointly decoded chords and downbeats from beat-synchronous chroma with an HMM, as cited by Böck, Krebs & Widmer (older; from a search summary) — [Böck et al. ISMIR 2016](https://archives.ismir.net/ismir2016/paper/000186.pdf)
- Lardet's deep-learning chord recognition thesis (arXiv Dec 2025) predicts chords over beats rather than frames using a beat detector. It notes that beat-synchronous recognition was proposed by Donahue and Liang, and that Cho et al. argued imperfect beat detection can hurt performance — [Lardet thesis](https://arxiv.org/html/2512.22621v1)
- From the same thesis (search summary; the section was not read in full): predicting chords at beat level has a 97.1% upper bound, and the model given "perfect" beat intervals scores slightly worse on accuracy metrics but higher on the MIREX score, for unclear reasons — [Lardet thesis](https://arxiv.org/pdf/2512.22621)
- allin1's joint training found that downbeat and structure tasks do not always help each other (labelling did not improve, and a downbeat drop was attributed to overfitting). Multi-task gains are not automatic — [allin1 paper](https://arxiv.org/html/2307.16425)

### Inferences
**Every chord inherits beat errors.** VidiChord maps each engine to beat intervals and fuses per beat, so a phase error of half a beat smears every chord change across two beats, and the cleanup pass ("runs under two beats") then absorbs them. Better downbeat phase and correct metrical level are likely to raise the reference.json agreement directly, more than a joint model would.

**Concrete options.**
- (a) Keep the engines' frame-level outputs (madmom segments, Essentia frames, librosa chroma frames) in the artifact. A new beat grid could then be re-mapped without re-running the engines; today only per-beat labels are stored, so the grid is frozen.
- (b) Allow optional half-beat chord changes in fast songs.
- (c) Use downbeats as a prior in the HMM fusion: a higher chord-change probability on beat 1 (and beat 3 in 4/4), which is the musically motivated part of the joint models.

### Gaps
- No 2023–2026 paper was found that quantifies chord-accuracy gains from joint beat+chord training on pop. The Lardet numbers were seen only in a search snippet.
- No measurement exists of how much VidiChord's own reference.json agreement depends on beat-grid quality. It could be measured by re-running stage 3 with two trackers once the 15 songs are re-imported.

## 6. Licensing (code and weights) and maintenance status

### Takeaway
**madmom's pretrained models (beat and downbeat RNNs, and the chord CNN/CRF that VidiChord ships) are CC BY-NC-SA 4.0: non-commercial.** madmom's code is BSD. Beat This! is MIT for both code and weights, and actively maintained (first PyPI release April 2026). allin1 is MIT on GitHub (no PyPI licence metadata) but unmaintained since October 2023. BeatNet is CC-BY-4.0. SongFormer's code is CC-BY-4.0 with an unstated weights licence. **Essentia (VidiChord's chord engine binary) is AGPL-3.0.**

### Cited Findings
- madmom: source code BSD. Model and data files are CC BY-NC-SA 4.0 unless stated otherwise; commercial use of those files "or technology using them" requires contacting Gerhard Widmer. 61 open issues, 26 open PRs. Last PyPI release 0.16.1 (2018) — [madmom GitHub](https://github.com/CPJKU/madmom), [PyPI madmom](https://pypi.org/project/madmom/)
- Beat This!: code and published weights MIT. Some training datasets are copyrighted or under limited CC licences, and users must assess whether that affects their use. PyPI 1.0 / 1.1.0 released April 2026 — [beat_this GitHub](https://github.com/CPJKU/beat_this), [PyPI beat-this](https://pypi.org/project/beat-this/)
- The beat-this ONNX export is MIT, inherited from the upstream weights — [beat-this-onnx](https://huggingface.co/musetric/beat-this-onnx)
- allin1: MIT per the README. The PyPI licence field is empty. Last release 1.1.0 on 2023-10-10, 16 open issues — [allin1 GitHub](https://github.com/mir-aidj/all-in-one), [PyPI allin1](https://pypi.org/project/allin1/)
- BeatNet: repo licensed CC-BY-4.0; no separate weights licence stated — [BeatNet GitHub](https://github.com/mjhydri/BeatNet)
- SongFormer: code CC-BY-4.0, weights licence not stated. Last news item October 2025 — [SongFormer GitHub](https://github.com/aslp-lab/songformer)
- Essentia: PyPI licence expression AGPL-3.0-only — [PyPI essentia](https://pypi.org/project/essentia/)
- NATTEN (allin1 dependency): sdist only, latest 0.21.7 on 2026-07-26 — [PyPI natten](https://pypi.org/project/natten/)

### Inferences
- If VidiChord is ever sold or bundled commercially, the madmom models are a blocker. That applies to beat tracking and to the madmom chord engine, which the README calls the most valuable engine. Replacing madmom beat tracking with Beat This removes one non-commercial dependency, but not the chord one.
- Using madmom's DBN *code* (BSD) on Beat This activations does not use any non-commercial model file, so a "Beat This + madmom DBN" combination stays licence-clean. The cost is packaging only.
- AGPL Essentia means distributing the exe obliges releasing the corresponding source (at least of the Essentia part, arguably more, depending on how it is linked or invoked). A subprocess binary is the usual mitigation, but this needs a proper legal read.

### Gaps
- Licences of the datasets Beat This was trained on, and whether they affect commercial use of the weights, are left to the user by the authors themselves.
- The licence of VidiChord's specific Essentia binary build (streaming extractor) and of the htdemucs weights was not checked here; Demucs is outside this note's scope.

## 7. Concrete integration advice for VidiChord

### Takeaway
Replace madmom beat/downbeat tracking with Beat This! (`small0` first for speed, `final0` if accuracy matters more) running on the torch that Demucs already ships. Infer the meter from the predicted downbeats instead of forcing {3, 4}, add a tempo-octave prior and drums-stem checks, and persist activations so grid choices become re-decodable. Keep madmom's DBN only as an optional regulariser while madmom is still installed, and plan a small numpy Viterbi to drop it entirely. Evaluate with an octave check and chord agreement on reference.json.

### Cited Findings
- Beat This minimal postprocessing imposes no meter or tempo constraints, while madmom's DBN improves downbeat continuity (GTZAN downbeat CMLt 67.3 → 73.3) — [Beat This! paper](https://arxiv.org/html/2407.21658)
- madmom's DBN as configured for Beat This: 3 or 4 beats per bar, 55–215 BPM, transition λ 100. Holds one tempo through uncertain passages — [beat-this-onnx](https://huggingface.co/musetric/beat-this-onnx)
- A tempo hint (±20%) and an adaptive λ are the top recommended DBN improvements — [SMC Blind Spot](https://arxiv.org/html/2605.12287v1)
- `Audio2Beats` takes an in-memory signal and sample rate; `Audio2Frames` exposes frame logits — [README](https://raw.githubusercontent.com/CPJKU/beat_this/main/README.md)
- Current pipeline: `beats.track(y_44k, y_native, sr_native, duration)` returns a `BeatGrid(times, beat_in_bar, bpm, time_signature, duration, tracked)`, and the rest of stage 3 only consumes that object — [beats.py](C:/Develop/github/VidiChord/backend/vidichord/chords/beats.py), [stage3_chords.py](C:/Develop/github/VidiChord/backend/vidichord/pipeline/stage3_chords.py)

### Inferences
Step-by-step plan (my proposal):
1. **Drop-in tracker.** Add `_track_beat_this(y_native, sr)` in `beats.py` ahead of `_track_downbeats`:
   - Resample to 22.05 kHz mono and call `Audio2Frames` (logits) on CPU with `torch.set_num_threads(os.cpu_count() - 1)`.
   - Apply the minimal peak-picking to get beats and downbeats, then derive `beat_in_bar` by counting beats since the last downbeat.
   - Keep the `BeatGrid` contract unchanged so the bar, sheet and frontend code is untouched.
   - Bundle the checkpoint in the PyInstaller spec and load it from a local path (offline).
   - Bump `ENGINE_VERSION` so stored labels re-run.
2. **Meter.** Take the mode of beats-per-downbeat-interval, allowing {2, 3, 4, 6}. Decide compound versus simple using ternary versus binary subdivision energy, ideally from the drums stem. Map to the display convention reference.json uses (3-beat bars for the 6/8 songs). Replace `SUPPORTED_METERS = (3, 4)` and the global `max(positions)` rule.
3. **Regularise the grid.** Minimal postprocessing can drop or insert beats, and the bar layout wants a regular grid.
   - Short term: when madmom is importable, run `DBNDownBeatTrackingProcessor` on Beat This's sigmoid activations (licence-clean: BSD code only) with `min_bpm` about 40, a tempo hint from the activation autocorrelation, and `beats_per_bar` from step 2.
   - Long term: port the bar-pointer Viterbi (tempo × phase state space) to numpy or numba, about a couple of hundred lines. That removes the compiler, the Python ≤ 3.12 constraint and the `_madmom_compat` shim for beat tracking entirely.
   - Cheapest fallback: interpolate a missing beat when the inter-beat interval is about 2× the median, and drop one when it is about 0.5×.
4. **Tempo octave.** Apply a broad log-normal pop prior over 60–180 BPM, prefer the octave whose downbeats are most periodic, and lower min_bpm for ballads. Store the activations (~100 KB) in `03_chords.json` so the chord-grid's halve/double and meter controls re-decode instead of splitting beats.
5. **Drums stem.** Track on the mix. When a drums stem exists and is not near-silent, also track drums + bass and use agreement for downbeat phase and a confidence flag. Use low drums-stem energy to mark drumless intros and outros where the grid should be extrapolated from the confident tempo.
6. **Make the grid tunable.** Persist frame-level engine outputs (not only per-beat labels), so a new grid or meter re-maps chords in milliseconds. This extends the existing re-fuse fast path to beat-tracker experiments.
7. **Evaluate without beat timestamps.**
   - Compare the predicted beat count with the reference beat count (rows × slots) per song as a half/double check.
   - Check the predicted bar length (3 vs 4) against the reference row width (12 vs 16).
   - Compare majmin chord agreement through the existing tuner, madmom grid versus Beat This grid, on the 15 songs once re-imported.
8. **Structure (later).** Snap lyric sections to downbeats and phrase multiples, and add bar-level chord self-similarity to name instrumental runs and confirm choruses. Skip allin1 and SongFormer on this platform.

Expected effect (inference, to be verified):
- Stage-3 beat tracking drops from about 111 s (source build) to seconds, with the biggest win inside the onefile exe, where madmom has no process pool.
- Equal or better beat accuracy on pop, plus a path to correct 6/8 handling.
- madmom stays needed only for the madmom chord engine.

### Gaps
- All speed claims for Beat This on this CPU are estimates until benchmarked. Accuracy on the three 3-beat reference songs and on Hebrew pop is untested.
- Whether a minimal-postprocessing grid is regular enough for bar layout without a DBN or Viterbi is unmeasured. The GTZAN CMLt gap (79.8 vs 80.5 beats; 67.3 vs 73.3 downbeats) suggests downbeat regularity is where a decoder still pays off.
