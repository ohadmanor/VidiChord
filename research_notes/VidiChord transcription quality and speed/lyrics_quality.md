# Lyrics quality and word timing in VidiChord: options and evidence (research notes, 2026-12-16)

Scope: (a) time more lyric words, more accurately; (b) get the right words more often, especially Hebrew and when web lyrics are missing; (c) separate vocals better. Constraints: local, offline, Windows 11, CPU-only laptop (Core Ultra 7 265U), PyInstaller onefile, Python 3.11/3.12. Speed and acceleration belong to another researcher; CPU cost is noted here only where a source gives it.

How these notes were grounded: the repo code was read but not changed. Installed versions, checked in `backend/.venv`: faster-whisper 1.2.1, ctranslate2 4.9.2, torch 2.15.0, demucs 4.1.0, onnxruntime 1.32.0. **torchaudio is not installed**: demucs 4.1.0 no longer pulls it in, so any torchaudio-based aligner is a new dependency. Local code links are relative to this folder.

---

## Q1. Forced alignment of known lyrics: the current method vs CTC and Whisper-based aligners, and what the singing benchmarks show

### Takeaway
The current method takes Whisper word timestamps and matches the lyrics to them as text (Needleman-Wunsch). It can only time words that Whisper actually wrote down. Forced alignment instead times every word of known text against the audio. The best-documented open option that covers Hebrew is MMS-based CTC alignment (ctc-forced-aligner, or torchaudio `MMS_FA`). On a hard 2026 singing benchmark it clearly beat WhisperX (PCO@0.3 s 55% vs 23%). Two problems for VidiChord:
- Its weights are **CC-BY-NC**, and it needs Hebrew romanised (uroman), which is lossy on text without niqqud.
- stable-ts `align()` reuses the app's own faster-whisper models, so Hebrew runs through ivrit-ai. It is MIT-licensed but **archived since May 2026**, and has no published singing benchmark.

The most practical path is a hybrid: keep the current text matcher for the anchors it finds, then force-align only the unmatched spans between anchors.

### Cited Findings
**What VidiChord does today (from the code)**
- Words come from LRClib, Genius or pasted text. They are matched to Whisper's words with Needleman-Wunsch: gap cost 1.0, mismatch 1.9, fuzzy-match cost 0.3 when `difflib` ratio ≥ 0.75 on normalised words. A word gets a time only if it pairs with a similar transcript word — [align.py](../../backend/vidichord/lyrics/align.py)
- Unmatched words are spaced evenly **by word index** between neighbouring matched words. This ignores word length and ignores where the singing actually is (VAD regions) — [stage2_lyrics.py `_interpolate_missing`](../../backend/vidichord/pipeline/stage2_lyrics.py)
- When LRClib synced lyrics exist and the line counts agree, each line's words are rescaled into `[lrc_start, min(next_lrc, lrc_start + 4.0 s)]`. Any line sung for longer than 4 s is squeezed into its first 4 s, so chords late in long lines land too early — [stage2_lyrics.py `_build_lines`, `_TRAILING_LINE_SECONDS = 4.0`](../../backend/vidichord/pipeline/stage2_lyrics.py)
- The README's measurement on the Hebrew test song: transcribing the mix timed 6/121 lyric words; transcribing the vocals stem timed 101/121 — [README.md](../../README.md)

**Benchmarks on singing (metrics: MAE/AAE in seconds; PCOτ = % of word onsets within τ seconds)**
- **LREC 2026, Italian opera arias** (24 arias, word-level annotations, 2026). Speech forced aligners vs lyrics aligners. WhisperX was given the full lyrics as a single segment, bypassing its own transcription step:

  | Model | MAE (s) | MedAE (s) | PCO@0.3 s |
  |---|---|---|---|
  | MMS-FA (ctc-forced-aligner) | 7.45 | 3.99 | 55.4% |
  | MMS-FA on Spleeter-separated vocals | 7.30 | — | 56.0% |
  | LA-JPD (multilingual lyrics aligner) | 6.14 | 3.46 | 53.0% |
  | WhisperX | 34.61 | — | 23.3% |
  | WhisperX on separated vocals | — | — | 28.6% |
  | PLLA | — | — | 30.5% |
  | ALT (Gupta) | — | — | 20.7% |

  Further points from the same paper:
  - The authors say pretrained speech models "may offer better cross-domain generalization" for music alignment.
  - Separation helped WhisperX but made no significant difference for MMS-FA.
  - The best system's 94% PCO on Jamendo (Cheng et al. 2025) falls to about 53% on arias.

  — [Jajoria et al., LREC 2026](https://www.lsv.uni-saarland.de/wp-content/uploads/2026/04/LREC_2026_Audio_Lyrics_Alignment-11.pdf)
- **Cheng et al., DAFx 2025.** Frame-wise phoneme labels with a masked cross-entropy loss. On the Jamendo test set: MAE 0.216 s, MedAE 0.041 s. The LREC 2026 paper quotes this system at about 94% PCO@0.3 s on Jamendo — [Cheng et al., DAFx25](https://staff.aist.go.jp/m.goto/PAPER/DAFX2025cheng.pdf); [LREC 2026](https://www.lsv.uni-saarland.de/wp-content/uploads/2026/04/LREC_2026_Audio_Lyrics_Alignment-11.pdf)
- **Spotify, 2023 preprint.** A contrastive multilingual lyrics aligner, described as the first system with average absolute error below 0.2 s on Jamendo. Word-level alignments for JamendoLyrics MultiLang were released — [Durand et al., arXiv 2306.07744](https://arxiv.org/pdf/2306.07744)
- **Older (2021).** A low-resource lyrics aligner reported best mean absolute error of 0.22 s on Jamendo, plus a correct-segments metric at 0.3 s tolerance — [arXiv 2102.09202](https://arxiv.org/pdf/2102.09202)
- **Mandarin, 2023.** Whisper adapted for singing, with Viterbi forced alignment over a posteriorgram, reached 0.071 s MAE at character level — [arXiv 2311.12488](https://arxiv.org/pdf/2311.12488v1.pdf)
- **Huang & Benetos, ISMIR 2025.** They extended a lyrics aligner to multiple languages and added word timestamps for the MUSDB18 test set. Alignment accuracy "generally improves as vocal quality increases", with "substantial variation depending on the separation method". The abstract gives no numbers — [ISMIR 2025 program](https://ismir2025program.ismir.net/lbd_412.html)
- **Melisma.** SongTrans (2024) uses Montreal Forced Aligner for refinement and notes that MFA can mistake melisma for silence — [SongTrans, arXiv 2409.14619](https://arxiv.org/html/2409.14619v2)
- **Whisper's own timing.** WhisperX's paper argues that Whisper's native timestamps are unreliable, and adds VAD plus external phoneme-model forced alignment — [WhisperX, arXiv 2303.00747](https://arxiv.org/html/2303.00747v2). An ASRU 2025 paper reports that Whisper's attention heads hold an internal word aligner, that **character-level** tokens align more finely than wordpieces, and that past evaluations used loose tolerances (over 200 ms) — [arXiv 2509.09987](https://arxiv.org/html/2509.09987v1)

**Tool-by-tool**
- **ctc-forced-aligner** (MahmoudAshraf97)
  - Uses Hugging Face CTC models. Its default model is `MahmoudAshraf/mms-300m-1130-forced-aligner`, a 300M-parameter MMS model covering about 1,130 languages; the model card lists Hebrew.
  - Non-Latin text is romanised with uroman (`--romanize`).
  - The default model is **CC-BY-NC 4.0**, which rules out commercial use.

  — [GitHub](https://www.github.com/MahmoudAshraf97/ctc-forced-aligner); [model card](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner/raw/main/README.md); [PyPI](https://pypi.org/project/ctc-forced-aligner/)
- **Romanising Hebrew without niqqud.** The HebDB authors report that uroman's accuracy drops on text written without vowel marks. They added diacritics with a Hebrew tool before romanising — [HebDB, arXiv 2407.07566](https://arxiv.org/pdf/2407.07566)
- **torchaudio `MMS_FA`**
  - Trained on 23,000 h across 1,100+ languages.
  - Its tokenizer covers only a–z, apostrophe, hyphen and `*`, so text must be romanised (uroman), lowercased and stripped of other characters. All examples on the tutorial page are Latin or romanised.
  - The tutorial page carries a banner saying "The APIs described in this tutorial are deprecated in 2.8 and will be removed in 2.9".

  — [torchaudio tutorial](https://docs.pytorch.org/audio/main/tutorials/forced_alignment_for_multilingual_data_tutorial.html)
- **torchaudio maintenance status.** The project is in maintenance mode. A January 2026 update (torchaudio 2.10) says the C++/CUDA extensions, **including `forced_align`, are staying**, ported to the stable ABI. The `MMS_FA` bundle is not named — [pytorch/audio #3902](https://github.com/pytorch/audio/issues/3902). This conflicts with the 2.8 docs, which say `forced_align` "will be removed from 2.9" — [torchaudio 2.8 docs](https://docs.pytorch.org/audio/2.8.0/generated/torchaudio.functional.forced_align.html)
- **WhisperX alignment**
  - Default Hebrew align model: `imvladikon/wav2vec2-xls-r-300m-hebrew`.
  - Characters missing from the model's vocabulary become wildcards. A word with no alignable characters gets NaN times, which are then filled by `interpolate_nans` (default `"nearest"`).
  - A segment with no alignable characters keeps its segment time and gets no word times.

  — [whisperx/alignment.py](https://raw.githubusercontent.com/m-bain/whisperX/main/whisperx/alignment.py)
- **The Hebrew wav2vec2 model.**
  - Its card states **no licence**.
  - It was trained on private data (about 69 h in stage 2), with self-reported test WER 23.18.
  - It is about 0.3B parameters.

  — [model card](https://huggingface.co/imvladikon/wav2vec2-xls-r-300m-hebrew). A user reported a WhisperX trellis index-out-of-bounds crash with a related imvladikon Hebrew checkpoint (`wav2vec2-large-xlsr-53-hebrew`) — [HF discussion](https://huggingface.co/imvladikon/wav2vec2-large-xlsr-53-hebrew/discussions/2)
- **stable-ts**
  - `align()` aligns plain text to audio at word level and is "much faster" than transcribing.
  - It works with faster-whisper models through `load_faster_whisper()`. With them, `presplit` and `gap_padding` are ignored and `refine()` is slower.
  - Options include `vad`, `suppress_silence`, `nonspeech_skip` (default 5 s), `fast_mode` (best when the text is accurate and there are no long silent gaps), `failure_threshold` and `token_step`.
  - `refine()` mutes parts of the audio and watches token probabilities to tighten word boundaries.
  - It accepts a `denoiser` argument.
  - MIT-licensed, but **the repository was archived on 30 May 2026 ("Development … indefinitely paused")**.

  — [jianfch/stable-ts](https://github.com/jianfch/stable-ts)
- **Qwen3-ASR (January 2026 technical report).**
  - Open weights for 0.6B and 1.7B ASR models plus a **forced-aligner** model.
  - Advertises singing voice and "songs with BGM".
  - Language count is 30 or 52 depending on the document. **I could not confirm Hebrew.**

  — [Qwen3-ASR report](https://arxiv.org/html/2601.21337); [GitHub](https://github.com/QwenLM/Qwen3-ASR); [HF card](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)

### Inferences
- **Why words go untimed.** The aligner only times words Whisper transcribed. Each word Whisper drops or garbles becomes an interpolated word. The 20 lyric words still untimed on the Hebrew test song are that gap. Forced alignment of the known text removes it by construction: every word gets an acoustic time. What remains is how accurate those times are.
- **A hybrid fits the code best, and confines model errors.**
  1. Keep the Needleman-Wunsch anchors, which are high precision when the match is exact.
  2. For each run of unmatched words between two anchors, cut that audio span from the vocals stem.
  3. Force-align just those words inside the span, using CTC (MMS / Hebrew wav2vec2) or stable-ts `align()` on that clip.

  Short spans keep CTC and DTW alignment local. That is where they do well, and it avoids the catastrophic whole-song failures seen for WhisperX on arias.
- **Licensing ranking for Hebrew:**
  - stable-ts `align()` with the ivrit-ai model: MIT code plus Apache-2.0 weights, so commercial use is fine. Risk: archived code that would need vendoring.
  - WhisperX-style CTC with `imvladikon/wav2vec2-xls-r-300m-hebrew`: no stated licence, so legally unclear.
  - MMS (ctc-forced-aligner or torchaudio): CC-BY-NC, so **non-commercial only**. Acceptable only while VidiChord stays a free personal tool. It also needs uroman, ideally after diacritising (Q6), and torchaudio added back.
- **Benchmarks in context.**
  - LREC 2026 (55% PCO@0.3 for MMS-FA) is opera with very long melismas, a worst case.
  - Pop on Jamendo reaches about 94% PCO for a dedicated lyrics aligner.
  - For VidiChord's pop/Israeli repertoire, expect MMS/CTC somewhere between the two.
  - No Hebrew singing alignment benchmark exists (see Gaps). The app needs its own small annotated set.
- **Long notes and melisma.** CTC aligners place a word's onset where its first character's emissions peak. That suits VidiChord, since chord placement needs onsets more than offsets. Whisper DTW and MFA-style aligners can treat a long melisma as silence (SongTrans). That would shorten word ends and push the next word's onset early. Using onsets only (end = next onset) for chord placement is the safer choice.
- **Cheapest change to the LRC path.** Keep LRClib line times as anchors, drop the 4-second cap, and time the words inside each line by alignment, not by rescaling Whisper's in-line spacing.

### Gaps
- No published Hebrew (or any Semitic-language) singing alignment benchmark was found. Every Hebrew claim above is extrapolated from speech or other languages.
- No published accuracy for stable-ts `align()` on singing.
- NeMo Forced Aligner was not researched in depth. No NeMo Hebrew CTC model was found in this session. NeMo is also a heavy, Linux-first stack, so it is unlikely to suit a PyInstaller Windows exe (not verified).
- No source gives measured CPU time for MMS-300m or Hebrew wav2vec2 alignment of a 4-minute song. Each is one encoder forward pass of about 300M parameters; whether that beats Whisper decoding on this laptop is unmeasured.
- Unconfirmed: whether torchaudio 2.10+ still ships `pipelines.MMS_FA`, and whether its weights are CC-BY-NC like the HF MMS checkpoint (not stated on the tutorial page).

---

## Q2. Lyrics transcription (ALT) state of the art 2023–2026, Hebrew ASR, and large-v3-turbo vs large-v3 vs distil

### Takeaway
- **Open Whisper on lyrics.** The best open result on Jam-ALT is about 20% WER: Whisper large-v2 with separation-derived VAD (2025). The proprietary AudioShake v3 reaches 16%. Whisper large-v3 is **not** better than v2 on lyrics (32.6 vs 27.9 WER with the language given).
- **Hebrew.** ivrit-ai's fine-tunes are the best open models. On Hebrew speech, turbo is a mixed trade against v3: better on conversational podcasts, worse on read speech. There are no Hebrew singing numbers at all.
- **Missing lyrics.** When web lyrics are missing, expect 20–35% WER on English song transcripts and probably worse on Hebrew. The transcript is a draft for the user to correct, not lyrics.

### Cited Findings
**Jam-ALT results** (79 songs, EN/FR/DE/ES; WER %, case-insensitive; five-seed average) — [Cífka et al. 2024, arXiv 2408.06370](https://arxiv.org/html/2408.06370v1)

| System | WER, all | English |
|---|---|---|
| Whisper v2 | 37.8 | 43.8 |
| Whisper v2 + language given | 27.9 | — |
| Whisper v2 + HTDemucs | 44.5 | 33.3 |
| Whisper v3 | 35.5 | — |
| Whisper v3 + language given | 32.6 | — |
| Whisper v3 + HTDemucs + language given | 46.6 | — |
| OWSM v3.1 + language given | 69.3 | — |
| LyricWhiz (proprietary) | — | 24.6 |
| AudioShake v3 (proprietary) | 16.1 | — |

The paper also states:
- v3 "does not necessarily perform better on lyrics than v2".
- Isolated vocals "tend to substantially degrade the results"; English with v2 is the one exception.
- Whisper tends to leave out parts of the lyrics and output "generic or irrelevant text", more often on separated vocals and in v3.

**Syed, Meresman Higgs, Cífka, Sandler (QMUL/AudioShake, arXiv June 2025)** — [arXiv 2506.15514](https://arxiv.org/html/2506.15514v1)
- Whisper large-v2 only; no turbo or v3 runs.
- Long-form Jam-ALT WER fell from 23.02 to **20.35** with "RMS-VAD": segment boundaries taken from the separated vocals' RMS energy. The authors call this a new open-source state of the art, with no training.
- MUSDB-ALT (39 songs, English, introduced in this paper): mix 25.82 → 22.72 with RMS-VAD; separated vocals 21.90 → 20.07; true vocal stems 17.51 → 14.98.
- Non-lexical vocables and backing vocals were deleted at high rates whatever the separation quality. The authors call this a Whisper limitation that better separation will not fix.
- Their mdx_extra separator was trained on MUSDB test songs, so its MUSDB-ALT gains are optimistic.

**Hebrew ASR (ivrit.ai)**
- **Interspeech 2025 paper.** ivrit.ai's model was fine-tuned from **large-v2**, which "showed a better starting point for Hebrew STT" than v3. Training used 314 h of transcribed speech. Hebrew speech WER — [Marmor et al., Interspeech 2025](https://www.isca-archive.org/interspeech_2025/marmor25_interspeech.pdf):

  | Model | eval-d1 | SASpeech | FLEURS | Common Voice | KAN |
  |---|---|---|---|---|---|
  | ivrit.ai Whisper | 6.2 | 8 | 24.1 | 20.7 | 11.3 |
  | Whisper large-v2 | 8 | 9.8 | 26.6 | 23.3 | 16.4 |
  | Whisper large-v3 | 9.6 | 9.4 | 26.2 | 23.1 | 13.4 |
  | Whisper large-v3-turbo | 8.5 | 10.4 | 28.9 | 28 | 15.6 |

  The paper also notes that ktiv male/haser spelling differences count as WER errors.
- **The turbo model VidiChord uses** (`ivrit-ai/whisper-large-v3-turbo-ct2`):
  - Faster-whisper build of `ivrit-ai/whisper-large-v3-turbo`.
  - Trained on about 295 h of crowd-transcribe-v5 plus about 93 h of professionally transcribed speech.
  - **Apache-2.0**.
  - The card gives no WER, no word-timestamp quality and no notes on singing.

  — [model card](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2)
- **Other ivrit.ai models.** A non-turbo `ivrit-ai/whisper-large-v3` exists, updated April 2025 — [HF](https://huggingface.co/ivrit-ai/whisper-large-v3). ivrit.ai runs a Hebrew transcription leaderboard (eval-d1, eval-whatsapp, SASpeech, FLEURS-he); a discussion reports the board was crashing — [HF Space](https://huggingface.co/spaces/ivrit-ai/hebrew-transcription-leaderboard)
- **Alignment heads (checked locally).** The cached `ivrit-ai/whisper-large-v3-turbo-ct2` config carries the same 6 alignment heads as stock turbo (`[[2,4],[2,11],[3,3],[3,6],[3,11],[3,14]]`). Its word timestamps therefore rely on heads chosen for the *base* model; nobody re-selected them after fine-tuning. Stock `small` uses 10 heads (local file inspection, `~/.cache/huggingface/hub`). A Hugging Face user reported more accurate timestamps after restoring alignment heads lost during conversion (untested claim) — [HF discussion](https://huggingface.co/bababababooey/faster-whisper-large-v3/discussions/1)
- **Qwen3-ASR (2026)** advertises singing and song recognition with open weights; Hebrew is unconfirmed — [arXiv 2601.21337](https://arxiv.org/html/2601.21337)

### Inferences
- **Turbo vs large-v3 for timing.** Turbo keeps v3's encoder but has a 4-layer decoder with 6 alignment heads. VidiChord keeps only Whisper's timings, and those come from DTW over the decoder's cross-attention. No source measures whether turbo's timings are worse, and "barely measurable" (the code comment) is unverified for singing.
  - Worth A/B-ing on the Hebrew test song: `ivrit-ai/whisper-large-v3-ct2` (if a CT2 build exists; otherwise convert it), counting words timed out of 121 and onset error.
  - Turbo's accuracy loss on Hebrew speech is dataset-dependent: −1.1 WER on eval-d1, +2.7 on FLEURS, +4.9 on Common Voice against large-v3.
- **distil-whisper.** Not researched here; the distil releases target English, so they are not an option for Hebrew (assumption, not verified).
- **No-lyrics fallback for English.** The best open recipe is Whisper (v2 tends to beat v3 on lyrics) with the language forced, beam 5, temperature fallback and separation-derived segmentation. Even that is about 20% WER. The app's current `beam_size=1` with `temperature=[0.0, 0.4]` is tuned for timing only. When the transcript *is* the lyrics (choice `"ai"`, or no lyrics found), a second higher-quality decode (beam 5, full temperature ladder) over the VAD regions is worth its cost.
- **No-lyrics fallback for Hebrew.** Expect the speech-to-singing gap to be at least as large as English's. That means a ~6–24% speech WER becoming roughly 25–40%+ on songs (extrapolation; no data). Normalised matching, with niqqud, final letters and ktiv male/haser collapsed as `normalize.py` already does, should be the metric when evaluating this.

### Gaps
- No public Hebrew singing or lyrics ASR dataset or benchmark was found. ivrit.ai's data is speech: podcasts, crowd transcriptions, news.
- No peer-reviewed lyrics WER for large-v3-turbo. An anonymous web "research brief" (lyrics-bench.onrender.com) was found but gave no turbo lyrics number and is not peer reviewed, so it is not used.
- The 2025 ivrit-ai turbo model's own Hebrew WER was not found on its card; the leaderboard was not retrieved.
- LyricWhiz (2023) was seen only as a table entry. It relies on Whisper plus a proprietary LLM (GPT-4), so it is not offline-capable.

---

## Q3. Whisper hallucination, repetition and VAD settings for vocal stems

### Takeaway
The strongest documented lever is **segmentation**. Feeding Whisper segments whose boundaries come from the vocal stem's energy (RMS-VAD) cut the hallucination rate about 3–9× and WER by 2.5–3 points in a 2025 study. Faster-whisper 1.2.1, already installed, can take such segments directly (`clip_timestamps`) and has a built-in `hallucination_silence_threshold` that VidiChord doesn't use. VidiChord's existing settings are already sensible: `condition_on_previous_text=False`, a capped temperature ladder and Silero at 0.3.

### Cited Findings
- **RMS-VAD recipe (Syed et al. 2025).**
  1. Separate vocals.
  2. Compute normalised RMS amplitude.
  3. "Cut & Merge" with onset/offset thresholds of 0.1, minimum silence 1 s and maximum segment length 30 s.

  Long-form hallucination rate (IR10) on Jam-ALT fell from 1.31 to **0.35**. On MUSDB-ALT it fell from 1.09 to **0.12**. The authors suspect that segment boundaries cutting through singing cause hallucinations, and that separation artefacts can trigger them — [arXiv 2506.15514](https://arxiv.org/html/2506.15514v1)
- **faster-whisper 1.2.1 sequential `WhisperModel.transcribe` (checked in the installed source):**
  - `clip_timestamps: Union[str, List[float]]` takes "start,end,start,end,…" in seconds. `vad_filter` is ignored when clips are given.
  - `hallucination_silence_threshold` works "when word_timestamps is True": it skips silent periods longer than the threshold when a possible hallucination is detected (default `None`).
  - Also available: `hotwords`, `no_repeat_ngram_size`, `repetition_penalty`, `compression_ratio_threshold=2.4`, `log_prob_threshold=-1.0`, `no_speech_threshold=0.6`.
  - Silero `VadOptions` defaults: threshold 0.5, `neg_threshold` None, `min_silence_duration_ms` 2000, `speech_pad_ms` 400, `max_speech_duration_s` inf.

  — [SYSTRAN/faster-whisper transcribe.py](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py) (verified locally in v1.2.1)
- **How prompts work with `condition_on_previous_text=False` (installed source).** The prompt is reset (`prompt_reset_since = len(all_tokens)`) after **every** window. An `initial_prompt` therefore conditions only the first 30-second window. `hotwords`, in contrast, is re-inserted into every window's prompt, capped at 223 tokens — [faster-whisper transcribe.py](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py)
- **VidiChord's current settings** — [whisper_engine.py](../../backend/vidichord/lyrics/whisper_engine.py):
  - `beam_size=1`, `condition_on_previous_text=False`, `temperature=[0.0, 0.4]`.
  - VAD threshold 0.3, `min_silence_duration_ms=1000`, `speech_pad_ms=600`.
  - Pasted lyrics are passed as `initial_prompt[:1000]` characters.
  - No `hallucination_silence_threshold`.
- **General (secondary) guidance:** enable VAD first; lower `no_speech_threshold` with care; disable `condition_on_previous_text` against loops. One guide notes that `hallucination_silence_threshold` exists in some implementations with values around 2 s — [popularai.org](https://www.popularai.org/p/whisper-hallucinations-during-silence); [localaimaster.com](https://localaimaster.com/blog/whisper-hallucination-fix). Neither addresses music.
- **Language matters.** Giving Whisper the language improves lyrics WER substantially (v2: 37.8 → 27.9 on Jam-ALT) — [arXiv 2408.06370](https://arxiv.org/html/2408.06370v1). VidiChord already forces the detected language.

### Inferences
- **Concrete low-risk change.** On the vocals stem, compute RMS (or reuse Silero probabilities) and build segments with the Syed thresholds: 0.1 normalised, merge across gaps under 1 s, split at 30 s maximum. Pass them as `clip_timestamps`. This aligns window boundaries with phrases, so words are not cut at 30-second seams, and it skips bleed-only regions. Add `hallucination_silence_threshold≈2.0` on top. Measure by words timed out of 121 and by spurious-word count.
- **Pasted lyrics as a prompt.** Today they influence only the first window. Better options:
  - pass a short, distinctive slice via `hotwords`, which is re-sent every window, or
  - better, skip transcription for manual lyrics and force-align (Q1). The user has already supplied the exact words.
- **Silero vs RMS.** Silero is trained on speech. On a clean vocal stem a plain energy gate is a better match to "is someone singing". On the full mix (no stems) Silero stays the fallback. The README's 6/121 on the mix comes largely from Silero finding a single region in the whole track.

### Gaps
- No source evaluates Silero thresholds specifically on sung vocal stems.
- No source quantifies `hallucination_silence_threshold` on music.

---

## Q4. Vocal separation quality, whether it improves ASR and alignment, licences and CPU cost

### Takeaway
- **Separation quality.** Community-trained RoFormer vocal models beat htdemucs by about 2.5–3 dB vocal SDR. The audio-separator listing gives htdemucs 10.0, htdemucs_ft 10.8, Mel-RoFormer 12.4–12.6 and BS-RoFormer 12.9; these scores come from UVR/community evaluations, not MUSDB18-HQ papers.
- **Effect on transcription and alignment is mixed.** Raw separated vocals can *hurt* Whisper WER (Jam-ALT). Separation helps clearly when used for segmentation/VAD, and alignment accuracy tracks vocal quality.
- **For VidiChord:** separation is already the big win (6 → 101 of 121 words). A better separator is a second-order gain at much higher CPU cost, with murky weight licences.

### Cited Findings
- **Vocal SDR from `audio-separator -l`** (dataset not stated on the page) — [nomadkaraoke/python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator):

  | Model file | Vocals SDR (dB) |
  |---|---|
  | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` | 12.9 (instrumental 17.0) |
  | `model_bs_roformer_ep_368_sdr_12.9628.ckpt` | 12.9 |
  | `vocals_mel_band_roformer.ckpt` | 12.6 |
  | `melband_roformer_big_beta4.ckpt` | 12.5 |
  | `mel_band_roformer_kim_ft_unwa.ckpt` | 12.4 |
  | `htdemucs_ft.yaml` | 10.8 |
  | `htdemucs.yaml` | 10.0 |
- **python-audio-separator platform and licence** — [GitHub](https://github.com/nomadkaraoke/python-audio-separator):
  - MIT-licensed, with a request to credit UVR.
  - CPU install via `audio-separator[cpu]`; Python ≥ 3.10.
  - DirectML (Windows Intel/AMD) support is "experimental"; MDXC/RoFormer falls back to CPU there, and Demucs is unsupported.
  - Says nothing about model-weight licences.
- **Demucs (adefossez)** — [adefossez/demucs](https://github.com/adefossez/demucs):
  - htdemucs reaches 9.00 dB overall SDR on MUSDB HQ; htdemucs_ft takes "4 times more time" and "might be a bit better".
  - On CPU, processing takes about 1.5× the track duration.
  - `--shifts` makes prediction SHIFTS× slower and is not recommended without a GPU.
  - Code is MIT. "The license of the weights is not clear": MUSDB contains research-only data.
  - The author is "not actively working on Demucs anymore".
- **Papers.** Mel-RoFormer's mel-band split improves vocals over BS-RoFormer by 0.43/0.58 dB (L=6/L=9) and is worse on bass — [arXiv 2409.04702](https://arxiv.org/html/2409.04702v1); original papers [BS-RoFormer 2309.02612](https://arxiv.org/pdf/2309.02612) and [Mel-Band RoFormer 2310.01809](https://arxiv.org/pdf/2310.01809). Model-card SDRs (BS viperx 12.97, Mel viperx 11.43, Mel Kim 10.98) use differing evaluation setups — [HF roformer-models README](https://huggingface.co/AEmotionStudio/roformer-models/blob/main/README.md)
- **Kim's Mel-Band RoFormer.** The repo states **no licence** for code or weights. The training dataset was community-contributed. The default chunk is 8 s; more overlap means slower inference — [KimberleyJensen/Mel-Band-Roformer-Vocal-Model](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model)
- **Compute proxy.** Mini-BS-RoFormer variants are listed at roughly 3,000–10,000 GFLOPs per 30 s clip. That is a proxy, not a runtime — [HF Mini-BS-RoFormer](https://huggingface.co/pejrich/Mini-BS-RoFormer-V2-46.8M)
- **Effect on ASR and alignment.**
  - Jam-ALT: HTDemucs vocals degraded Whisper WER (v3 35.5 → 48.0) — [arXiv 2408.06370](https://arxiv.org/html/2408.06370v1).
  - MUSDB-ALT: mdx_extra vocals improved short-form WER from 23.59 to 20.00, and true stems reached 14.19. The improvement is mostly from better segment boundaries — [arXiv 2506.15514](https://arxiv.org/html/2506.15514v1).
  - Alignment accuracy rises with vocal quality, varying by separator — [Huang & Benetos, ISMIR 2025](https://ismir2025program.ismir.net/lbd_412.html).
  - Spleeter separation helped WhisperX (PCO 23.3 → 28.6) but not MMS-FA (55.4 → 56.0) — [LREC 2026](https://www.lsv.uni-saarland.de/wp-content/uploads/2026/04/LREC_2026_Audio_Lyrics_Alignment-11.pdf).
- **VidiChord today.** htdemucs, one pass, four stems; `htdemucs_ft` is selectable through settings or `VIDICHORD_DEMUCS_MODEL` — [demucs_engine.py](../../backend/vidichord/stems/demucs_engine.py)

### Inferences
- **Option ladder for vocal quality:**
  1. `htdemucs_ft`: zero new dependencies and already supported by `stems_model`. About +0.8 dB vocals for about 4× Demucs time, which is very expensive on a U-series CPU.
  2. **Vocals-only RoFormer** through python-audio-separator (torch, CPU). About +2.5–2.9 dB over htdemucs. It produces only vocals/instrumental, so the player would still need Demucs for drums and bass, or the two could be chained (RoFormer vocals, then Demucs on the instrumental).
  3. Keep htdemucs, and invest in segmentation (Q3) and forced alignment (Q1) instead. The evidence suggests these give more per CPU-second.
- **Licensing.** All separator weights in play are research or community-trained with unclear or unstated licences. That covers htdemucs ("not clear"), viperx BS-RoFormer and Kim Mel-RoFormer (none stated). This is a distribution risk for a packaged exe regardless of choice. Download-on-first-run, which is what the app does now, keeps the weights out of the binary.
- **Measuring.** Judge any separator change by VidiChord's own downstream metrics (words timed, onset error against a hand-checked reference), not by SDR. The literature shows SDR gains do not translate one-to-one into ASR gains.

### Gaps
- No measured CPU runtime for BS-RoFormer or Mel-RoFormer per song on a laptop CPU was found.
- The evaluation set behind audio-separator's SDR column is not stated on the page; it is likely MVSEP/UVR community evaluations (unverified).
- No study measures separation's effect on *Hebrew* singing ASR or alignment.

---

## Q5. Lyrics sources: LRClib, Genius, Musixmatch, NetEase, Shironet, Tab4U — APIs, terms, and using LRC timestamps as a prior

### Takeaway
LRClib is the only source with a documented, free, open API. It now also serves **word-level timings** (`lyricsfile` YAML, `hasWordSync`), which VidiChord ignores. Its LRC line timestamps are a strong prior for alignment, as long as a global offset is estimated: LRClib matches recordings to ±2 s duration, and YouTube videos often have intros. Genius has no lyrics API; scraping its pages is widely described as a ToS violation, and VidiChord's scraper sends a spoofed Chrome User-Agent. Musixmatch's terms look restrictive. No public terms or API were found for Shironet or Tab4U. **Do not add scrapers for them.**

### Cited Findings
- **LRClib API** — [lrclib.net/docs](https://lrclib.net/docs):
  - Endpoints:
    - `GET /api/get`: `track_name` and `artist_name` required, `album_name` and `duration` optional. Lyrics are returned "only when the duration matches the record", within ±2 s.
    - `GET /api/get/{id}`.
    - `GET /api/search`: at most 20 results, no pagination.
    - Beta `GET /api/v2/search`: metadata plus `hasWordSync`/`hasSyncedLyrics` flags, no lyrics text.
  - Rate limits: about 45 requests/min for generic clients, about 90/min with a descriptive User-Agent, about 180/min for registered apps. Clients **must** honour `Retry-After`; the docs suggest 200–500 ms between sequential requests.
  - Clients must identify themselves (app name, version, homepage or email).
  - `syncedLyrics` is line-level LRC. Every record includes a `lyricsfile` YAML document, and `hasWordSync=true` when it holds `lines[].words` word-level timings. Records published as plain or synced text only are never word-synced.
  - The docs page states no licence or terms for the lyrics data.
- **What VidiChord does with LRClib.** It uses only `/api/search?q=` and reads `plainLyrics` and `syncedLyrics`. It never reads `lyricsfile`, `hasWordSync` or `/api/get` — [providers.py](../../backend/vidichord/lyrics/providers.py)
- **What VidiChord does with Genius and DuckDuckGo.** Both are fetched with a browser-imitating User-Agent ("Mozilla/5.0 … Chrome/124"), while LRClib gets an honest `VidiChord/1.0` agent. The module docstring claims "a truthful User-Agent" — [providers.py](../../backend/vidichord/lyrics/providers.py)
- **Genius.** The official API "does not provide lyrics due to legal restrictions", and scraping lyrics "may violate Genius' terms of service" (lyricsgenius author) — [johnwmillr: scraping Genius lyrics](https://johnwmillr.github.io/scraping-genius-lyrics/). Genius's own ToS claims against Google were dismissed in 2020 as preempted by copyright, and the US Supreme Court declined the case in 2023 — [The Register, 2023](https://www.theregister.com/2023/06/26/supreme_court_google_genius/). Copyright in the lyrics belongs to the publishers, not Genius.
- **Musixmatch.** Third-party directories (not official terms) say the free tier returns only about 30% of each song's lyrics and that full lyrics need a commercial licence — [freeapihub](https://freeapihub.com/apis/musixmatch). A `track.richsync.get` word-synced endpoint exists, but its plan tier is unclear — [minim docs](https://minim.readthedocs.io/en/dev/api-ref/minim.api.musixmatch.TracksAPI.html)
- **Shironet.**
  - Owned by Keshet Broadcasting.
  - Rights holders have had lyrics removed before: Naomi Shemer (later restored by her heirs) and Assaf Amdursky in 2006.

  — [Wikipedia: Shiron.net](https://en.wikipedia.org/wiki/Shiron.net)

### Inferences
- **Low-effort, ToS-clean wins on LRClib:**
  1. Call `/api/get` with title, artist and the video duration. A ±2 s match is stronger evidence of the same recording than `/api/search` scoring.
  2. When `hasWordSync`, parse `lyricsfile` word timings and use them directly as anchors, after an offset check.
  3. Honour `Retry-After` (the current code retries blindly 3×).
- **LRC timestamps as an alignment prior.** Line times come from a specific release and are usually within a few hundred ms per line, but the YouTube cut may be offset (intro, skit) or edited. Recommended:
  - Estimate one global offset, robustly (median of differences), between LRC line starts and the matched Whisper anchors.
  - Reject the LRC if the residual spread is large (a different edit).
  - Constrain word alignment to each line's window ± tolerance.

  This also fixes the 4-second line cap (Q1).
- **Genius.** Keep it opt-in, or tell users plainly that it scrapes a page in a way Genius's ToS forbids. At minimum, stop spoofing a browser User-Agent. Calling the scraper "truthful" in code is inaccurate. The safest Hebrew path for missing lyrics is user-pasted text, which the app already supports, plus forced alignment so pasted lyrics are timed as well as fetched ones.
- **Shironet and Tab4U.** They are the main Hebrew lyrics and chords sites, but without published API terms, integrating them means scraping. Do not recommend it. A "search Shironet in the browser" button that opens the page for the user to copy from is ToS-neutral.

### Gaps
- Shironet's and Tab4U's own terms of use pages were not retrieved, and no public API was found for either.
- NetEase Cloud Music: no official public lyrics API documentation was found. Community clients use undocumented endpoints, which is a ToS risk (not verified in this session).
- Not found: LRClib's licence for lyrics data, whether LRClib offers offline database dumps (not in the API docs), and Hebrew coverage on LRClib.
- Official Musixmatch terms were not retrieved; the 30% figure comes from third parties.

---

## Q6. Placing chords over syllables: Hebrew syllabification and RTL

### Takeaway
VidiChord places a chord by interpolating linearly in **character columns** between a word's start and end times, with niqqud excluded from the width. Unvowelled Hebrew letters are not syllables: matres lectionis, unwritten vowels and clitic prefixes break the letter-to-syllable mapping. So chords inside long Hebrew words are only approximately placed. Better timing (Q1) matters more than syllabification. Where sub-word placement matters, diacritising with Dicta Nakdan or phonikud's ONNX model gives vowels, syllables and stress.

### Cited Findings
- **How layout works today.**
  - Anchors are (word.start → start column) and (word.end → end column), with linear interpolation between them.
  - Width is measured without combining marks, so niqqud does not count.
  - For RTL, the chord row stays `dir="ltr"` and columns are mirrored from the right edge.
  - Trailing time adds 3 columns per second.

  — [layout.py](../../backend/vidichord/sheet/layout.py)
- **Dicta Nakdan.** Combines neural models with curated dictionaries, and covers Modern, Rabbinic and poetic Hebrew. Dicta describes its tools as free to use — [Nakdan, arXiv 2005.03312](https://arxiv.org/pdf/2005.03312); [Dicta (Wikipedia)](https://en.wikipedia.org/wiki/Dicta_(organization)). Nakdimon is an open-source diacritiser — [arXiv 2105.05209](https://ar5iv.labs.arxiv.org/html/2105.05209)
- **phonikud (2025).** Hebrew G2P with "enhanced" diacritics: stress marks and vocal shva, then rule-based IPA. The diacritiser ships as `phonikud-onnx`; the package is CC BY 4.0 — [arXiv 2506.12311](https://arxiv.org/abs/2506.12311); [PyPI](https://pypi.org/project/phonikud/0.4.0/). ReNikud is an audio-supervised successor with a stress head — [renikud.github.io](https://renikud.github.io/)
- **Why diacritics matter for alignment too.** Romanising unvowelled Hebrew with uroman loses accuracy, and adding diacritics first helps — [HebDB, arXiv 2407.07566](https://arxiv.org/pdf/2407.07566)

### Inferences
- **Placement within a word.** A CTC aligner on Hebrew letters (WhisperX-style wav2vec2) yields **per-letter** times. Chords could then snap to the letter column nearest the chord time, with no syllabifier and no interpolation guesswork.
  - Without per-letter times, interpolate by **syllable count from a diacritised copy** instead of raw characters. The diacritised copy is for computation only; display the user's text unchanged.
  - phonikud's stress marks could bias chord snapping to the stressed syllable, since musical downbeats tend to fall on stressed syllables. This is a heuristic with no source.
- **RTL rendering.** A monospace chord row above proportional Hebrew text drifts, because Hebrew glyph widths differ and many "monospace" fonts lack Hebrew. Anchoring each chord to a per-word or per-syllable `<span>` (ruby-like positioning) is more robust than a columns row. This is a frontend change outside this research's scope.
- **Clitic prefixes.** ו/ה/ב/ל/מ/ש/כ glue onto words, and Whisper or ivrit.ai may spell or split them differently from the official lyrics. `normalize.py` already removes ו and י anywhere in words longer than two letters. A char-level (not word-level) alignment fallback for Hebrew would recover cases where one side writes two tokens and the other one.

### Gaps
- No published method for chord-over-syllable placement in Hebrew lead sheets was found.
- No measurement of how far chords drift with character-based vs syllable-based interpolation.
- Licence and offline use of Dicta's Nakdan models (vs its web service) were not verified. Nakdimon's and phonikud-onnx's model sizes and CPU cost were not checked.
