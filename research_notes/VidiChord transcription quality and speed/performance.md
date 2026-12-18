# VidiChord pipeline performance on a CPU-only Intel Core Ultra 7 265U (speed without losing quality)

Scope: how to make download → Demucs → language detection + Whisper → chords → sheet substantially faster on the user's Core Ultra 7 265U laptop (P+E cores, Intel iGPU, NPU, no CUDA), keeping word-level timestamps, Hebrew + English, offline, PyInstaller onefile, Python 3.11/3.12. Research date 2026-12-16. Repo facts cite file paths in `C:\Develop\github\VidiChord` (read, not modified). Timings marked "measured" come from the coordinator brief / project memory, not from this session.

Hardware note: sources agree the 265U has 12 cores / 14 threads, 2.4–5.3 GHz — [Notebookcheck](https://www.notebookcheck.net/Intel-Core-Ultra-7-265U-Processor-Benchmarks-and-Specs.943063.0.html); [CPU-Monkey](https://www.cpu-monkey.com/en/cpu-intel_core_ultra_7_265u). Notebookcheck calls it Arrow Lake-U, while CPU-Monkey calls it "Meteor Lake U Refresh" (the sources disagree). Base TDP is 12–15 W, boosting to 57 W — [Nanoreview](https://nanoreview.net/en/cpu/intel-core-ultra-7-265u). Its iGPU is branded "Intel Graphics", not "Intel Arc Graphics". That matters for PyTorch XPU support (see Q2). I found no official NPU TOPS or Xe-core count for the 265U.

---

## Q0. Overall: which speedups matter most, in what order? (synthesis of Q1–Q6)

### Takeaway
On this laptop the two biggest wins are not new models. They are (1) letting stage 3's worker processes run inside the onefile exe, because PyInstaller's docs say workers spawned via `sys.executable` reuse the parent's extraction directory, so the project's reason for disabling them is very likely wrong; and (2) running chords at the same time as Demucs → Whisper. The biggest wins from new code are moving Whisper, and possibly Demucs, onto the iGPU through OpenVINO. On the same CPU model, large-v3-turbo ran about 8.5x faster on the iGPU than with faster-whisper on the CPU. The NPU, torch-XPU and IPEX routes are dead ends for this machine.

### Cited Findings
- Code: process pools are switched off in any onefile build because "every spawned worker re-runs the executable, and the bootloader re-extracts the whole bundle to a fresh temp directory per process" (`PROCESS_POOLS_OK = not (FROZEN and _BUNDLE_ROOT.name.startswith("_MEI"))`) — [code: backend/vidichord/config.py L88-93]. Project memory records this as an assumption ("would re-extract") that was never measured. Measured: stage 3 takes 52 s from source and 183 s in the exe.
- PyInstaller docs say the opposite: the bootloader's private variables (`_PYI_APPLICATION_HOME_DIR`, `_PYI_PARENT_PROCESS_LEVEL`, `_PYI_ARCHIVE_FILE`) pass state to "potential worker processes spawned via sys.executable". A child with the same archive path inherits the top-level application directory. Only `PYINSTALLER_RESET_ENVIRONMENT=1`, or a different executable, forces a new unpack — [PyInstaller Advanced Topics (latest)](https://pyinstaller.org/en/latest/advanced-topics.html). A search summary also said PyInstaller's own functional tests check that a onefile child spawned via `sys.executable` does not unpack again ([Debian copy of test_multiprocessing.py](https://sources.debian.org/src/pyinstaller/6.18.0%2Bds-3/tests/functional/test_multiprocessing.py)), but that page returned 404 when fetched, so I could not verify it directly.
- Code: stages run strictly one after another, (1, 5, 2, 3, 4), in a single loop — [code: backend/vidichord/pipeline/__init__.py L84-86; backend/vidichord/jobs.py L262-294]. Stage 3 reads the Demucs bass stem only when `VIDICHORD_CHORDS_USE_BASS_STEM` is set — [code: backend/vidichord/pipeline/stage3_chords.py L89-110]. By default, then, stage 3 depends only on stage 1.
- Same CPU (Core Ultra 7 265U, Windows 11), 7 min 26 s recording: faster-whisper CPU int8 with large-v3-turbo took 7.7 min (1.04x real time). OpenVINO GenAI on the iGPU with int8 large-v3-turbo took 54 s (0.12x). On the NPU, int8 `small` took 35 s, and large-v3-turbo hung the NPU (`ZE_RESULT_ERROR_DEVICE_LOST`, 2 of 2 runs). The first GPU compile took about 40 s, and about 4 s from OpenVINO's model cache after that. A 60 s excerpt transcribed on the iGPU matched faster-whisper's text — [TalkTrack issue #131 (Oct–Dec 2026)](https://github.com/ObscureAintSecure/TalkTrack/issues/131).
- An OpenVINO IR of htdemucs on an Intel iGPU separated a 3 min 36 s song in 47 s plugged in (58 s on battery). The output matches torch to ≤5e-5 relative error. The test machine was a "Wildcat Lake" laptop on OpenVINO 2026.5. The model is MIT-licensed — [arankays/htdemucs-ov](https://huggingface.co/arankays/htdemucs-ov). For comparison, the measured CPU figure on the 265U is 158 s for 3 min 39 s.

### Inferences
Prioritized list, with my magnitude estimates from the cited numbers. All of these must be measured on the 265U before anyone relies on them.

| # | Change | Expected gain | Quality impact | Effort | Packaging impact |
|---|---|---|---|---|---|
| 1 | Re-enable process pools in onefile: drop the `_MEI` test in `PROCESS_POOLS_OK`. `freeze_support()` is already in `main.py`. Check that no extra `_MEI*` dirs appear in %TEMP% | Stage 3 in the exe: 183 s → about 55–70 s (52 s source figure plus a few seconds of worker start-up) | None: same code path as running from source | Very low | None |
| 2 | Run stage 3 alongside 5→2 (1 → {5→2 ‖ 3} → 4), cutting Demucs/Whisper threads by about 2 while it runs | Hides most of stage 3 (about 50–180 s) behind about 260 s of Demucs + Whisper. The power-limited 15 W chip makes the win smaller than the raw sum | None, as long as the bass-stem opt-in stays off | Medium (jobs.py scheduler, progress UI) | None |
| 3 | Whisper on the iGPU through OpenVINO GenAI, with int8 exports of large-v3-turbo and ivrit-ai turbo; keep faster-whisper as the fallback and for CUDA | About 4–8x on transcription (measured 76–164 s → about 15–40 s), assuming the 8.5x gap at TalkTrack holds | Word timings come from DTW without faster-whisper's post-DTW heuristics. One downstream comparison found similar error (Q1). Needs an external VAD | High | Adds openvino + openvino-genai + tokenizers wheels (size unknown); compile cache must live outside `_MEIPASS` |
| 4 | Demucs on the iGPU through an OpenVINO IR, with STFT/iSTFT kept in numpy/torch | About 2–3x (158 s → maybe 50–80 s). The 47 s figure was on a newer iGPU, and the 265U's iGPU is likely slower | Numerically the same at f32 (≤5e-5) | High | Shares the OpenVINO runtime with #3 |
| 5 | Replace madmom downbeat tracking with beat_this `small` (torch, about 2M params, MIT) | Beat tracking measured at 111 s single-process → likely seconds on CPU (no published CPU runtime) | GTZAN downbeat F1 77.2–78.3 vs 75.6 for Hung et al. + DBN. Must be checked against `backend/tools/reference.json` | Medium | Small pure-Python deps; torch is already bundled. Also removes the non-commercial madmom models |
| 6 | Port the madmom chord CNN to torch with the same weights, or move to a different chord model | Chord CNN measured at 147 s single-process → likely seconds | None if the port is exact | Medium | None (license stays CC BY-NC-SA) |
| 7 | Demucs `overlap` 0.25 → 0.1, and tune torch threads (13 → try 8–10) | About 15–17% fewer windows from the overlap change; thread gain unknown | Slight loss from the overlap change, per the Demucs README | Trivial | None |
| 8 | Opt the process out of Windows power throttling (HighQoS through `SetProcessInformation`) | Large on battery when the console is minimized or covered; little on AC | None | Trivial | None |
| 9 | Fix batched faster-whisper on CPU (experiment with `OMP_STACKSIZE`/`KMP_STACKSIZE`, `editbin /STACK`, smaller batches, other ctranslate2 versions) | About 2x on the CPU Whisper path (README: int8 1m42s → 51 s at batch 8) | Small | Low to medium (experiments) | None |
| 10 | Warm starts: cache the Demucs `Separator`, keep a persistent madmom/beat pool, preload models in the background at server start | A few seconds per song | None | Low | None |
| 11 | Packaging: Nuitka onefile with a cached extraction dir, or onedir + installer | Removes the per-launch unpack (launch time only, not pipeline time) | None | High | Major change |

Dead ends for this laptop: the NPU for large Whisper or htdemucs, torch XPU (the 265U's non-Arc iGPU is not on the Windows support list), IPEX (end of life), htdemucs_ft (4x slower), `--two-stems` (no speedup).

### Gaps
- None of these gains have been measured on this 265U except the TalkTrack Whisper numbers, and those were on a different audio type (a meeting, not singing).
- I found no measurement of the actual cost of a onefile worker spawn (bootloader + Python start-up + imports + madmom model unpickling) on Windows.

---

## Q1. Whisper on Intel: faster-whisper settings, OpenVINO / whisper.cpp / ONNX, IPEX, ivrit-ai conversion, word timestamps, the batched-pipeline crash

### Takeaway
VidiChord already uses most of the cheap faster-whisper CPU knobs: int8, greedy decoding (beam 1 is the code default, not beam 5), Silero VAD, no previous-text conditioning, and a capped temperature ladder. The remaining large CPU lever is batched decoding, which roughly halves time but crashes in ctranslate2 on Windows. The real step change is OpenVINO GenAI on the iGPU (about 8x on this exact CPU model). It supports word timestamps and can run a converted ivrit-ai model, but it has fresh bugs and no built-in VAD. The NPU cannot run large-v3-turbo reliably here.

### Cited Findings
**Current code settings**
- Whisper runs on CPU int8 by default (`VIDICHORD_WHISPER_DEVICE` defaults to "cpu", so a CUDA GPU is not picked up automatically). `cpu_threads = max(4, cpu_count-2)`, which is 12 on 14 logical CPUs. Beam defaults to 1 (greedy): the comment says beam 5 costs about 3x decode time and only the timings survive, because official lyrics replace the words. Batch size defaults to 1 (sequential). VAD is on with threshold 0.3, min_silence 1000 ms and speech_pad 600 ms. `condition_on_previous_text=False`, `temperature=[0.0, 0.4]`, and `word_timestamps=True` — [code: backend/vidichord/lyrics/whisper_engine.py L55-83, L284-303, L363].
- Models: large-v3-turbo, plus `ivrit-ai/whisper-large-v3-turbo-ct2` for Hebrew. Language detection uses `small` over five 30 s windows — [code: whisper_engine.py L32-50]. The detector decodes the whole file to 16 kHz, and `transcribe` decodes it again — [code: whisper_engine.py L227-229, L312].
- Project memory: the 268 s baseline was ivrit turbo at beam 5. After optimization the measured range is 76–164 s, depending on thermals.

**faster-whisper / CTranslate2 on CPU**
- faster-whisper README CPU benchmark (`small` model, i7-12700K, 8 threads, beam 5): int8 1m42s vs int8 at `batch_size=8` 51 s; fp32 2m37s vs fp32 batched 1m06s. whisper.cpp fp32 took 2m05s, and whisper.cpp with OpenVINO took 1m45s. `BatchedInferencePipeline.transcribe` is described as a "drop-in replacement", and VAD "is enabled by default for batched transcription" — [faster-whisper README](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/README.md). On CPU, then, batching gives about 2x, while OpenVINO-on-CPU via whisper.cpp is roughly level with faster-whisper int8.
- I found no public report of the `BatchedInferencePipeline` stack overflow on Windows CPU. The searches turned up only unrelated Windows CUDA DLL issues ([CTranslate2 #1630](https://github.com/OpenNMT/CTranslate2/issues/1630)) and a "Fix forward batch" entry in the CTranslate2 v4.3.0 changelog ([CHANGELOG](https://www.github.com/OpenNMT/CTranslate2/blob/master/CHANGELOG.md)). Project memory: faster-whisper 1.2.1 / ctranslate2 4.8.1 crash with "Windows fatal exception: stack overflow" inside `model.encode`, and a 64 MB Python thread stack does not help.

**OpenVINO GenAI (iGPU/NPU)**
- Word timestamps are supported: pass `word_timestamps=True` to the pipeline constructor and again to `generate()`. Results come in `result.words` with `start_ts`, `end_ts` and `text`. Long audio is split into sequential 30 s windows. Conversion is `optimum-cli export openvino --model <hf-id> <dir>`, with an INT8 static-quantization option. The examples use CPU or GPU — [OpenVINO GenAI speech-recognition docs](https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/speech-recognition/). `WhisperGenerationConfig.word_timestamps` is in the 2026 API reference — [OpenVINO 2026 API](https://docs.openvino.ai/2026/api/genai_api/_autosummary/openvino_genai.WhisperGenerationConfig.html). I could not find which release introduced it.
- Word timings are computed with cross-attention alignment heads plus DTW — [DeepWiki: openvino.genai speech recognition](https://deepwiki.com/openvinotoolkit/openvino.genai/2.4-speech-recognition-pipeline-(asr)).
- Bugs open about a week ago: `generate()` crashes with SIGSEGV when the audio ends a few samples past a whole 30 s window (the workaround is padding to a 30 s multiple) — [openvino.genai #5262](https://github.com/openvinotoolkit/openvino.genai/issues/5262). Memory used with word timestamps grows to the longest token run decoded in one window and is never released — [openvino.genai #5263](https://github.com/openvinotoolkit/openvino.genai/issues/5263).
- A downstream project added OpenVINO word timestamps. On a 90 s clip against Parakeet references, mean absolute word-start error was 0.26 s for OpenVINO vs 0.24 s for faster-whisper on CPU; the worst word was −0.75 s vs −1.47 s. OpenVINO GenAI "leaves out faster-whisper's post-DTW adjustments", and the project re-implemented two of them: capping the first word after a pause at 2x the median word length, and letting segment boundaries win over overshooting words. A constant 0.17 s lead correction improved error further. Word timestamps cost about 8–12% extra time on an Arc A380. The project also hit the #5262 crash and padded windows to avoid it. Its default `OpenVINO/whisper-large-v3-fp16-ov` export includes `alignment_heads` — [Whisper-Pro-ASR PR #39 (merged 2026-12-14)](https://github.com/ventura8/Whisper-Pro-ASR/pull/39).
- `WhisperPipeline` has no VAD, and 20 s of silence produced invented text, so TalkTrack kept faster-whisper's Silero VAD in front of it — [TalkTrack #131](https://github.com/ObscureAintSecure/TalkTrack/issues/131).
- NPU-specific limits in the docs: `return_avg_logprob` with beam search, and no-speech probability, raise errors on the NPU — [OpenVINO GenAI docs](https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/speech-recognition/). On the 265U, large-v3-turbo on the NPU crashed with DEVICE_LOST — [TalkTrack #131](https://github.com/ObscureAintSecure/TalkTrack/issues/131). A community INT4 NPU export of large-v3-turbo exists ([FluidInference/whisper-large-v3-turbo-int4-ov-npu](https://huggingface.co/FluidInference/whisper-large-v3-turbo-int4-ov-npu)), but I found no test of it on a 265U.
- Other self-reported numbers (an RFC, Core Ultra 7 258V, whisper-base.en INT8): NPU 210 ms, GPU 267 ms, CPU 349 ms — [elizaOS RFC #7633](https://github.com/elizaOS/eliza/issues/7633). These cover a tiny model only.

**ivrit-ai model conversion**
- `ivrit-ai/whisper-large-v3-turbo` is a fine-tune of openai/whisper-large-v3-turbo, licensed **Apache-2.0**, with F32 safetensors (that is, a standard Transformers checkpoint). The card says to set the language token to Hebrew explicitly, because its language detection is degraded — [HF model card](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo). The ivrit-ai org page also lists `whisper-large-v3-turbo-ggml` and `-onnx` repos (contents not verified), and there is a third-party q8_0 GGML mirror — [ivrit-ai org](https://huggingface.co/ivrit-ai); [Polyvox mirror](https://huggingface.co/linkstar612/polyvox-whisper-ggml). I found no ready-made OpenVINO build of the ivrit-ai model.

**whisper.cpp**
- whisper.cpp exposes OpenVINO encoder device selection (CPU/GPU/NPU) — [whisper.cpp README](https://raw.githubusercontent.com/ggml-org/whisper.cpp/0c7be696371069e0baa2515ed7aa08d5a5473aa6/README.md); [whisper-cpp-node](https://www.npmjs.com/package/whisper-cpp-node). Release 1.8.3 was reported as a "12x performance boost" on AMD/Intel iGPUs through Vulkan — [Phoronix headline](https://phoronix.com/news/whisper-cpp-1.8.3-12x-perf) (403 when fetched); [secondary summary](https://news.lavx.hu/article/whisper-cpp-1-8-3-unlocks-12x-speedup-for-speech-recognition-on-integrated-amd-and-intel-gpus). I found no large-v3-turbo Vulkan numbers on Meteor Lake, Lunar Lake or Arrow Lake iGPUs.

**IPEX**
- Intel Extension for PyTorch reached end of life by the end of March 2026. Intel says to use native PyTorch, where Intel CPU/GPU support has been upstreamed — [IPEX install guide (EOL)](https://pytorch-extension.intel.com/installation); [IPEX docs](https://intel.github.io/intel-extension-for-pytorch).

### Inferences
- **Cheapest CPU-side wins left:**
  - Measure `cpu_threads` at 8, 10 and 12. On 2P + 8E + 2 LP-E with HT on the P-cores, 12 threads probably includes the slow LP-E cores or HT siblings, and static GEMM partitioning then waits for the slowest core.
  - Decode audio once and pass numpy arrays to both `detect_language` and `transcribe` (saves about 1–3 s).
  - Use beam 5 only when the Whisper text itself becomes the lyrics (the "ai" fallback), and keep greedy otherwise. This matches the code's own reasoning.
- **Batched-pipeline crash: experiments, all untested.**
  - (a) Set `OMP_STACKSIZE` or `KMP_STACKSIZE` (for example 64M) before ctranslate2 is imported. The crash is in native worker threads, which Python's `threading.stack_size` cannot reach.
  - (b) Raise the exe's default thread stack reserve with `editbin /STACK:<bytes>` on the built VidiChord.exe or on python.exe. Native threads created with the default size inherit the PE header value.
  - (c) Try `batch_size` 2–4.
  - (d) Try a newer or older ctranslate2.
  - (e) Run the batched encode with fewer intra-op threads.
  If any of these works, the README suggests about 2x.
- **OpenVINO path design:**
  - Convert both models with `optimum-cli export openvino --weight-format int8` (or the INT8 static mode) at build time and ship them or download them on first run.
  - Check that `generation_config.json` carries `alignment_heads`. If the ivrit-ai fine-tune lacks them, copying the base turbo heads is plausible but unverified, and heads from the base model may align a fine-tune less well.
  - Run Silero VAD (faster-whisper's own utilities) first and send only the speech regions, padded to a 30 s multiple to dodge #5262.
  - Re-implement faster-whisper's post-DTW word heuristics.
  - Keep faster-whisper for CUDA machines and as a fallback when `GPU` is not in `openvino.Core().available_devices`.
  - Set `CACHE_DIR` to a folder beside the exe, so the roughly 40 s GPU compile happens once per model and not once per launch, since `_MEIPASS` is deleted on exit.
- **Engine choice:** whisper.cpp + Vulkan is a credible second route. ivrit-ai ggml exists, and a native CLI could be shipped like the Essentia exe. But I found no 265U numbers, and whisper.cpp's word timestamps (token-level / DTW) were not verified in this session. OpenVINO GenAI has the stronger evidence on this exact CPU.
- **CUDA:** auto-detecting CUDA for Whisper (for example with `ctranslate2.get_cuda_device_count()`), as is already done for Demucs, would meet the "use a CUDA GPU when present" requirement. Batched decoding could then be enabled on CUDA only.

### Gaps
- No Whisper benchmark on singing, or on Hebrew, through OpenVINO. Also no data on whether the word-timing error on sung vocals matches the speech results.
- Whether `ivrit-ai/whisper-large-v3-turbo` ships `alignment_heads` in its generation config is unconfirmed (the model card does not say).
- The on-disk size of openvino + openvino-genai + openvino-tokenizers wheels, PyInstaller hook support for them, and wheel availability for Python 3.11/3.12 were not checked.
- ONNX Runtime + DirectML / OpenVINO EP for Whisper: no 2025–2026 benchmarks on Intel iGPUs found. My recollection that Microsoft moved DirectML to maintenance in favor of Windows ML was not verified this session.
- distil-whisper: my understanding is that distil-large-v3 is English-only, which would make it useless for Hebrew. Not verified this session. Turbo is already the 4-decoder-layer model, so distil offers little extra.
- No Python-level fix for the ctranslate2 stack overflow was found in any issue tracker.

---

## Q2. Demucs speed: model choice, shifts/overlap/segment, threads, ONNX/OpenVINO exports, torch XPU, two-stem mode

### Takeaway
Keep htdemucs: htdemucs_ft is 4x slower, and two-stem mode is not faster. Cheap knobs give tens of percent: overlap 0.25 → 0.1 and a thread-count sweep. The only multi-x lever on this laptop is an OpenVINO export on the iGPU, with STFT handled outside the graph. torch XPU is not officially supported on the 265U's non-Arc iGPU, and the NPU cannot compile htdemucs's transformer.

### Cited Findings
- Code: `demucs.api.Separator(model="htdemucs", device=cuda-or-cpu)` with `torch.set_num_threads(cpu_count-1)`, which is 13 on 14 logical CPUs. Segment and jobs are only set through environment variables, and overlap and shifts are left at their defaults. A new `Separator` (model load) is built on every call. Stems go to ffmpeg as Opus through a pipe — [code: backend/vidichord/stems/demucs_engine.py L265-289, L175-230].
- Demucs README:
  - `--two-stems` "will mix the files after separating the mix fully, so this won't be faster or use less memory."
  - `--shifts` makes prediction proportionally slower, so GPU-only use is advised.
  - The default `--overlap` is 0.25, and 0.1 "may slightly speed things up."
  - Hybrid Transformer models cap the segment at 7.8 s.
  - `-j` multiplies RAM.
  - CPU time is "roughly equal to 1.5 times the duration of the track."
  - htdemucs is 9.00 dB SDR. htdemucs_ft takes about 4x longer and "might be a bit better" (9.0 SDR in the table).
  - The `mdx_q`/`mdx_extra_q` quantized models are smaller but "can be slightly worse". Hybrid Demucs v3 scores 7.7 SDR.
  - License MIT. "This repository is not maintained anymore"; bug fixes go to github.com/adefossez/demucs.
  — [Demucs README](https://raw.githubusercontent.com/facebookresearch/demucs/main/README.md). The measured VidiChord figure (158 s for 219 s = 0.72x real time) is already about 2x better than the README's rule of thumb.
- OpenVINO IR of htdemucs ([arankays/htdemucs-ov](https://huggingface.co/arankays/htdemucs-ov), MIT, OpenVINO 2026.5):
  - The graph is the network between spectrogram and masking only. The complex STFT, magnitude, masking and iSTFT run outside, following demucs `htdemucs.py`.
  - Static shape: one 7.8 s segment (343,980 samples @ 44.1 kHz). Longer audio goes through `demucs.apply.apply_model` with overlap 0.25.
  - Matches torch to ≤5e-5 on CPU and GPU. GPU needs `INFERENCE_PRECISION_HINT=f32`.
  - All-GPU on a Wildcat Lake iGPU: 3:36 song in 47 s plugged in, 58 s on battery; about 1.1 s per segment.
  - Full graph on the NPU did not compile in 45+ min. Split encoder/decoder on the NPU with the transformer on the GPU was 754 ms/segment vs 1,096 ms all-GPU, but the whole song was even (60 s vs 58 s). A search snippet claimed "about 14 s per song on iGPU", which the fetched page does not support.
- Intel's OpenVINO AI plugins for Audacity include HTDemucs v4 music separation on OpenVINO. DeepWiki's feature table lists only CPU and GPU for that effect, while the README lists NPU in general — [intel/openvino-plugins-ai-audacity](https://github.com/intel/openvino-plugins-ai-audacity); [DeepWiki: music separation](https://deepwiki.com/intel/openvino-plugins-ai-audacity/3.4-music-separation).
- ONNX Runtime: the `demucs-onnx` vendor reports ORT CPU about 1.31x faster than PyTorch CPU (1.59 s vs 2.09 s per 7.8 s segment). Single-file htdemucs.onnx takes about 1.6 s/segment on an Apple M4 Pro, and the fine-tuned 4-model bag about 6.4 s/segment. These are vendor numbers, not reproduced on x86 — [demucs-onnx comparison](https://stemsplit.github.io/demucs-onnx/comparison/); [PyPI demucs-onnx](https://pypi.org/project/demucs-onnx/); [StemSplitio/htdemucs-onnx](https://huggingface.co/StemSplitio/htdemucs-onnx). sevagh/demucs.cpp (C++17, Eigen/ggml, Demucs v3/v4) had its last release on 2024-05-06 (older). The same forum page advises ORT intra-op threads = core count with inter-op = 1 — [HF forum dataset page](https://huggingface.co/datasets/John6666/forum2/commit/4850d9e7741ffcf87e598454ac6d639b9ab971ac).
- PyTorch XPU on Windows 11 supports Arc A/B and Core Ultra "with Intel Arc Graphics": Meteor Lake-H, Arrow Lake-H, Lunar Lake, Panther Lake. **U-series / "Intel Graphics" iGPUs are not listed.** Install is from `https://download.pytorch.org/whl/xpu`, and `torch.compile` on Windows XPU is supported from PyTorch 2.7 — [PyTorch 2.15 XPU getting-started](https://docs.pytorch.org/docs/2.15/notes/get_start_xpu.html).

### Inferences
- **Overlap:** windows scale with 1/(1−overlap), so 0.25 → 0.1 runs about 17% fewer segments: roughly 158 s → about 135 s, with a slight quality cost. Validate by checking whether lyric-alignment coverage on the vocals stem drops (for example the 101/121 words timed on the Etnix test song).
- **Threads:** 13 torch threads on 12 physical heterogeneous cores probably oversubscribes and drags in the LP-E cores. Sweep 6/8/10/12 and keep the fastest.
- **Two-stem:** `--two-stems` offers nothing. The only way to cut compute is a cheaper model, and VidiChord needs all 4 stems for the mixer.
- **OpenVINO path:** reuse the arankays IR (MIT) or export one the same way, and run the per-segment network on the iGPU with f32. Expect roughly 2–3x on the 265U. Its iGPU (likely Xe-LPG class) is probably slower than Wildcat Lake's, so 47 s/3.6 min is a best case. CPU-side STFT and overlap-add stay in torch/numpy (torch is already bundled). This also frees the CPU for chords at the same time (Q4).
- **ONNX Runtime CPU:** maybe 1.2–1.3x, if the vendor figure carries over to x86. It adds an ORT dependency, which may already be bundled for Silero VAD (the spec collects onnxruntime DLLs). Lower priority than OpenVINO GPU.
- **torch XPU:** not a supported route for this iGPU, and the XPU wheels would bloat the onefile. Skip.

### Gaps
- No Demucs benchmark on a Meteor Lake-U / Arrow Lake-U iGPU found. No SDR measured for an OpenVINO iGPU f16 run (only f32 parity was reported).
- License of Intel's Audacity plugin model files not checked.
- No x86 benchmark of demucs-onnx vs PyTorch.

---

## Q3. Chord/beat stage: faster madmom alternatives, HPSS sample rate, sharing decoded audio, reusing Demucs stems

### Takeaway
Stage 3's cost is dominated by madmom's pure-NumPy networks: 147 s for the chord CNN and 111 s for the downbeat ensemble, single-process. Process pools fix this in source mode. In onefile the gate in Q5 is the immediate fix. Longer term, beat_this (torch, MIT, beats + downbeats without DBN) and a torch port of the chord CNN would make these seconds-scale and remove the non-commercial madmom models. HPSS already runs at 22.05 kHz, and decoding is already shared.

### Cited Findings
- Code:
  - Audio is loaded once at its native rate, which stage 1 writes as 44.1 kHz PCM16 WAV, so y_44k aliases y_native — [code: stage3_chords.py L47-58; stage1_audio.py L595-596].
  - The librosa engine resamples to 22,050 Hz before HPSS + chroma_cqt + a bass CQT — [code: chords/engines.py L147, L159-214]. HPSS is therefore no longer at 44.1 kHz as in the 62 s baseline.
  - Essentia runs as a subprocess at the same time, and madmom chords and librosa features run in a ThreadPoolExecutor while beat tracking holds the main thread — [code: stage3_chords.py L297-329].
  - madmom chords: `CNNChordFeatureProcessor` + `CRFChordRecognitionProcessor`, chunked over up to 4 processes with 10 s overlap, only if `PROCESS_POOLS_OK` — [code: engines.py L401-484].
  - madmom downbeats: `RNNDownBeatProcessor(num_threads=…)` + DBN, where `num_threads` means multiprocessing, also gated — [code: chords/beats.py L27-38, L135-160].
  - The code says "madmom's nets are pure NumPy driven by Python loops that never release the GIL, so threads cannot speed them up — only processes can" — [code: engines.py L451-456].
- beat_this (ISMIR 2024):
  - Code **and published weights MIT**.
  - Needs PyTorch ≥ 2.0, einops, soxr, rotary-embedding-torch. madmom is needed only for the optional `--dbn`.
  - Predicts beats and downbeats. DBN is off by default.
  - Models: `final0–2` (about 78 MB) and `small0–2` (about 8.1 MB).
  - API: `File2Beats` / `Audio2Beats` (tensor + sample rate).
  — [beat_this README](https://raw.githubusercontent.com/CPJKU/beat_this/main/README.md).
- beat_this paper:
  - About 20M params (final) and about 2M (small).
  - 22.05 kHz mono, 128-bin mel at 50 fps, 30 s excerpts.
  - Postprocessing is a max filter within ±70 ms, a 0.5 threshold, and snapping downbeats to beats.
  - GTZAN F1, beat/downbeat: final 89.1/78.3, small 88.8/77.2, Hung et al. + DBN 88.7/75.6. Continuity metrics (CMLt/AMLt) are lower than Hung's without DBN.
  - No inference runtime is reported, and there is no direct comparison against Böck's madmom system.
  — [arXiv 2407.21658](https://arxiv.org/html/2407.21658v1).
- **License flags:**
  - madmom source is BSD, but its model and data files are **CC BY-NC-SA 4.0 (non-commercial)** — [madmom repo](https://github.com/CPJKU/madmom); [madmom paper](https://arxiv.org/pdf/1605.07008).
  - A third-party page claims madmom's DBN is patented and licensed for non-commercial use only. Unverified — [cstr/beat-this-GGUF](https://huggingface.co/cstr/beat-this-GGUF).
  - Essentia is **AGPLv3 for non-commercial use**, with a commercial license from MTG. Its models are CC BY-NC-ND 4.0 (another Essentia page says CC BY-NC-SA) — [Essentia licensing](https://essentia.upf.edu/licensing_information.html); [Essentia models LICENSE](https://essentia.upf.edu/models/LICENSE).
- Community ONNX/GGUF ports of beat_this exist (ONNX/WebGPU export says outputs match to the frame) — [musetric/beat-this-onnx](https://huggingface.co/musetric/beat-this-onnx).

### Inferences
- **beat_this:** at about 2M params on 30 s mel excerpts at 50 fps, a whole 5-minute song is about 10 forward passes of a small transformer. That should take a few seconds on CPU with torch, against 111 s for madmom's 8-BLSTM NumPy ensemble (estimate; no published CPU runtime). Swapping it in as the downbeat source needs:
  - (a) A check against `backend/tools/reference.json` and `tests/fixtures/chords_baseline/`, since the beat grid drives every chord label.
  - (b) Handling the 3/4 vs 4/4 meter decision that VidiChord's DBN currently makes over `SUPPORTED_METERS`. beat_this outputs downbeats, from which meter can be inferred.
  - (c) Bumping `ENGINE_VERSION`.
- **Chord CNN in torch:** madmom's `CNNChordFeatureProcessor` is a fixed conv net with stored weights. Re-implementing those layers in torch (already bundled) and loading madmom's weights should reproduce its features exactly in seconds. The CRF decoder is cheap. This keeps fusion behavior the same but does not fix the CC BY-NC-SA license.
- **HPSS:** it already runs at 22.05 kHz. Further options:
  - (i) Run HPSS at 11,025 Hz. Chord chroma rarely needs content above about 5 kHz, but chroma_cqt's top octave and tuning estimation would change, so validate.
  - (ii) Feed chroma from Demucs stems instead of HPSS: bass + other, with drums and vocals removed, which may also clean vocal-melody pollution from the chroma. This removes HPSS cost and is plausibly a quality gain, but it makes stage 3 depend on stage 5, which conflicts with overlapping stage 3 with Demucs (Q4). Choose one design.
- **Shared audio:** already shared inside stage 3. Across stages, Demucs output could be handed to Whisper in memory (vocals resampled to 16 kHz) instead of encode-to-Opus → decode. This saves a second or two, not minutes.
- **Essentia:** 32 s, already run at the same time as the rest. It is the only engine whose license blocks commercial distribution outright (AGPL + NC models). If commercial use ever matters, dropping it or licensing it is the decision, not speed.

### Gaps
- No published CPU runtimes for beat_this. No madmom-vs-beat_this comparison on pop/rock with meter changes.
- No faster, permissively licensed chord recognizer was evaluated in this session (BTC / ChordFormer and similar were not researched).

---

## Q4. Pipeline concurrency, thread oversubscription, and P-core/E-core scheduling on Windows

### Takeaway
Stage 3 is independent of stages 5 and 2 by default and is mostly single-core in the onefile build, so running it alongside Demucs → Whisper hides most of its time for little CPU cost. The gain grows once Whisper or Demucs moves to the iGPU. Cap the combined thread counts so they do not exceed the 12 physical cores, and stop Windows from demoting the process to E-cores when its console window is not in focus.

### Cited Findings
- Code: Demucs uses `cpu_count-1` torch threads (13); Whisper uses `cpu_count-2` ctranslate2 threads (12); madmom pools use cpu_count//4 or //3 processes. Each is sized as if it ran alone — [code: demucs_engine.py L267; whisper_engine.py L67; engines.py L430-434; beats.py L27-38]. Stages run strictly in sequence — [code: jobs.py L262-294].
- Project memory: torch 2.14 CPU, ctranslate2 4.8.2, madmom and numpy 1.26 share one process with no OpenMP clash, and `KMP_DUPLICATE_LIB_OK=TRUE` is set defensively — [code: demucs_engine.py L251-257].
- Windows QoS:
  - A window in focus gets **High**, a visible window **Medium**, and a minimized or fully occluded window **Low**.
  - Low/Utility: "on battery, selects most efficient CPU frequency and schedules to efficient core".
  - Eco always does that. Since Windows 2025.05, a foreground app can drop to Medium after user inactivity on battery (the registry `DisableUserPresenceQos` turns this off).
  - Apps can tag a process HighQoS or EcoQoS through `SetProcessInformation(ProcessPowerThrottling, PROCESS_POWER_THROTTLING_EXECUTION_SPEED)`.
  — [Microsoft Learn: Quality of Service](https://learn.microsoft.com/en-us/windows/win32/procthread/quality-of-service); [SetProcessInformation](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocessinformation). To opt out, set the ControlMask bit and clear the StateMask bit — [PROCESS_POWER_THROTTLING_STATE](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/ns-processthreadsapi-process_power_throttling_state).
- Code: the release exe is a console app (`console=True`) whose UI runs in a browser — [code: backend/VidiChord_onefile.spec L306-308]. While the user works in the browser, the console window is usually occluded or minimized.
- OpenVINO CPU plugin on hybrid CPUs:
  - With the LATENCY hint on Core Ultra under Windows, it uses both P- and E-cores (except for LLMs), with hyper-threading off by default and one stream.
  - With THROUGHPUT, it does not mix core types inside one stream.
  - `scheduling_core_type` (for example ECORE_ONLY) restricts core types. CPU pinning is off by default on Windows.
  — [OpenVINO 2026 CPU thread scheduling](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device/performance-hint-and-thread-scheduling.html).

### Inferences
- **Scheduler:** change `JobManager._run` to a small DAG: 1 → (5 → 2) ‖ 3 → 4. Stage 4 waits for both, and if `VIDICHORD_CHORDS_USE_BASS_STEM` is on, 3 must wait for 5.
- **Expected gain in the onefile build today:**
  - Sequential: about 158 (Demucs) + about 100 (Whisper) + 183 (chords) ≈ 440 s plus download.
  - Overlapped: about max(260 + contention, 183) ≈ 280–320 s, because stage 3's madmom path is mostly one core plus the Essentia process.
  - Once process pools work (Q5), stage 3 is about 55 s of multi-core work, and overlapping still hides it, at some cost to Demucs/Whisper speed.
- **Thread budget while overlapping:** for example Demucs or Whisper at 8 threads, plus madmom at 2–3 processes, plus Essentia at 1. The 265U is a 15 W-class part, so total throughput is power-limited and overlap mainly fills idle gaps. It does not double throughput.
- **GIL contention:** madmom holds the GIL, while torch/ctranslate2 release it in compute. If stage 3 runs in a thread of the same process, Whisper's Python-side word-timestamp work and segment loop slow slightly. Running stage 3's madmom parts in pool processes (Q5) avoids that.
- **iGPU makes overlap close to free:** if Whisper (OpenVINO GPU) and/or Demucs (OpenVINO GPU) move off the CPU, chords on the CPU overlap almost fully, and the pipeline becomes roughly max(GPU chain, CPU chain).
- **QoS:** call `SetProcessInformation` with `ControlMask=PROCESS_POWER_THROTTLING_EXECUTION_SPEED, StateMask=0` at server start, through ctypes, to opt out of throttling. That keeps work on P-cores at full frequency on battery while the console is hidden. Some of the measured "76–164 s, thermal-dependent" spread may actually be QoS or battery state. Record AC/battery state and window focus with each timing.
- **Avoid oversubscription:** never run Demucs (13 threads) and Whisper (12 threads) at the same time unchanged. Since 5 feeds 2, they are sequential anyway.

### Gaps
- No measurements of how Windows Thread Director places ctranslate2/torch/OpenMP threads on the 265U's LP-E cores. No data on whether excluding LP-E cores helps.
- No measured power/thermal behavior of the 265U under sustained all-core load in this laptop chassis.

---

## Q5. PyInstaller onefile: workers without re-extraction, start-up costs, alternatives

### Takeaway
According to PyInstaller's current docs, a onefile app's own multiprocessing workers (spawned via `sys.executable`) inherit the parent's `_MEIPASS` and do not unpack again. The `PROCESS_POOLS_OK` gate that makes stage 3 take 183 s in the exe instead of 52 s is therefore probably unnecessary: test it first. What onefile cannot avoid is the full unpack on every launch. `runtime_tmpdir` only moves that unpack. Nuitka onefile has a real cached-extraction mode, and onedir + installer avoids extraction entirely.

### Cited Findings
- PyInstaller (latest docs):
  - Onefile uses two processes. The parent extracts to `_MEIxxxxxx`, launches the child that runs Python, and deletes the directory after the child exits.
  - `_PYI_APPLICATION_HOME_DIR` passes the extraction dir, which sets `sys._MEIPASS`. `_PYI_PARENT_PROCESS_LEVEL` distinguishes the onefile parent, the main app process, and "potential worker processes spawned via sys.executable".
  - If `_PYI_ARCHIVE_FILE` differs (a different exe), the process is treated as a fresh top-level instance.
  - `PYINSTALLER_RESET_ENVIRONMENT=1` forces a new top-level instance (re-unpack), mainly for restarts or processes that must outlive the app.
  - Private variables "should not be modified outside of the bootloader code" (risk of endless spawn loops).
  - v6.22.1 added security validation for onefile child processes, and v6.22.3 limited parent-process validation to elevated processes.
  — [PyInstaller Advanced Topics](https://pyinstaller.org/en/latest/advanced-topics.html). The forum thread about a background child failing after the exe was deleted is consistent with children depending on the parent's extraction dir — [PyInstaller Google Group](https://groups.google.com/g/pyinstaller/c/JpJALIrfqgw).
- Code: `main.py` already calls `multiprocessing.freeze_support()` before `main()`, which is required for spawned workers in frozen Windows apps — [code: backend/main.py L102-108]. The spec uses `runtime_tmpdir=None`, `upx=False`, `console=True` — [code: VidiChord_onefile.spec L290-316].
- `--runtime-tmpdir` sets where onefile extracts. The docs quoted in a forum thread do not describe any persistent or reused extraction, and onefile extracts every launch — [PyInstaller Google Group](https://groups.google.com/g/pyinstaller/c/NmPtQGNQcrA/m/kGr_F8QuCAAJ); [StackOverflow mirror](https://kiwix.lema.org/stackoverflow.com_en_all_2023-11/questions/72227966/how-to-prevent-pyinstaller-from-extracting-files-in-temp).
- Nuitka:
  - `--onefile-tempdir-spec` with a non-changing path, for example `{CACHE_DIR}/{COMPANY}/{PRODUCT}/{VERSION}`, switches onefile to cached mode: the unpack dir persists and is reused.
  - `--onefile-cache-mode` can be auto, cached or temporary.
  - "cached mode is not necessarily faster but does not change files already there" (2022 note).
  - A Windows forward-slash cache-path bug was fixed in 2.8.1 (2026).
  — [Nuitka use cases](https://nuitka.net/user-documentation/use-cases.html); [Nuitka 1.0 release notes](https://nuitka.net/posts/nuitka-release-10.html); [Nuitka changelog](https://nuitka.net/doc/Changelog.html).

### Inferences
- **Concrete test** (about 1 hour):
  1. Build an exe with `PROCESS_POOLS_OK = True` (or an env override).
  2. Run stage 3 with `VIDICHORD_CHORD_WORKERS=4` and `VIDICHORD_BEAT_THREADS=4`.
  3. Watch `%TEMP%` for new `_MEI*` folders while it runs. There should be exactly one.
  4. Time it.
  If confirmed, delete the gate. Expected: stage 3 drops from 183 s to near the 52 s source figure, plus per-worker start-up. Each worker still pays for the bootloader, Python init, imports from the embedded PYZ, and unpickling madmom models: likely 1–5 s each, run in parallel. Defender scanning of a freshly spawned large exe may add a one-off delay.
- **If spawn cost turns out high:** create one persistent `ProcessPoolExecutor` at server start (warm workers with madmom imported) and reuse it for every song.
- **Do not** set `_PYI_*`/`_MEIPASS2` by hand. Old recipes did this, and the docs now warn against it.
- **Launch time:** the per-launch unpack of the big bundle (torch + ctranslate2 + Essentia + ffmpeg) is a launch cost only, not a per-song one, since models stay resident in the server. If launch time matters, the options in order of fit with "one file to hand over" are:
  - (a) Nuitka onefile with a version-keyed cached tempdir: extract once per version.
  - (b) A tiny self-extracting launcher that unpacks a onedir build to `%LOCALAPPDATA%\VidiChord\<version>` on first run only (my suggestion, not a documented PyInstaller feature).
  - (c) onedir + installer.
  PyInstaller's `runtime_tmpdir` does not help, because the directory is still created fresh and removed each run.
- **OpenVINO/HF caches** must go outside `_MEIPASS` (for example beside the exe, like `DATA_DIR`), or the roughly 40 s GPU compile and the model downloads repeat on every launch.

### Gaps
- I could not open the PyInstaller functional test that asserts onefile children do not re-extract (404). The finding rests on the advanced-topics docs, and on a search summary of that test.
- No measured onefile launch/extraction time for this bundle, and no PyInstaller-vs-Nuitka comparison for torch-heavy apps found.

---

## Q6. Model load and warm start: keeping models resident, caching, lazy imports

### Takeaway
Whisper models are already cached in-process (the detector plus one large model). Demucs is reloaded on every song, and madmom processors are rebuilt on every call. Keeping these resident and preloading them in the background at server start saves seconds per song, not minutes. The larger warm-start issue is any OpenVINO adoption, whose compiled-model cache must persist between launches.

### Cited Findings
- Code: `_SHARED_MODELS` keeps the `small` detector plus at most one large Whisper model resident across jobs — [code: whisper_engine.py L176-204]. Demucs builds a new `demucs.api.Separator(**arguments)` (model load) on every `separate()` call and deletes it in `finally` — [code: demucs_engine.py L285, L340-343]. Demucs, torch and Whisper are imported lazily — [code: demucs_engine.py L14-17, L259-260; whisper_engine.py L194].
- OpenVINO GPU: about 40 s for the first compile, about 4 s with OpenVINO's compiled-model cache — [TalkTrack #131](https://github.com/ObscureAintSecure/TalkTrack/issues/131). On the NPU, a 38 s first compile was reported for a Parakeet model on a Core Ultra 5 228V — [search summary of community benchmark](https://github.com/elizaOS/eliza/issues/7633) (self-reported).

### Inferences
- Cache the Demucs `Separator` per (model, device) in a module-level dict, as Whisper does. On CPU, keeping about 80 MB of weights resident is cheap. Free it only on CUDA under memory pressure.
- After the server starts, preload the Whisper detector, the most likely large model, and the Demucs model on a background thread while the user is pasting a link. This hides first-song load time, though not the very first download.
- Build madmom/beat processors once and reuse them. With process pools, use a persistent pool with initializer-loaded models.
- If OpenVINO is adopted, set `ov::cache_dir` to a persistent folder beside the exe, and warm-compile in the background at start-up.

### Gaps
- Model load times for htdemucs, madmom processors and ctranslate2 models on this laptop were not measured in this session.
