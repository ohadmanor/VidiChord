import {
  ChangeDetectionStrategy,
  Component,
  HostListener,
  OnDestroy,
  OnInit,
  computed,
  effect,
  inject,
  signal,
} from '@angular/core';
import { FormsModule } from '@angular/forms';
import {
  LucideAlertCircle,
  LucideCopy,
  LucideDownload,
  LucideFileText,
  LucideHelpCircle,
  LucideLayers,
  LucideMaximize2,
  LucideMinimize2,
  LucideMoon,
  LucideMusic,
  LucidePause,
  LucidePlay,
  LucidePlus,
  LucidePrinter,
  LucideRepeat,
  LucideSettings,
  LucideSliders,
  LucideSun,
  LucideTrash2,
  LucideUpload,
  LucideVolume2,
  LucideX,
} from '@lucide/angular';
import { ChordDiagramsComponent } from './components/chord-diagrams/chord-diagrams.component';
import { ChordGridComponent } from './components/chord-grid/chord-grid.component';
import { RunProgressComponent } from './components/run-progress/run-progress.component';
import {
  ADD_SONG_STAGES,
  LyricsMode,
  ProgressStep,
  RunOutcome,
  blankStep,
  formatClock,
  settleStep,
  sheetSummary,
  startStep,
  stepsFromJob,
  syncSteps,
} from './components/run-progress/run-progress.model';
import { SheetViewComponent } from './components/sheet-view/sheet-view.component';
import { StemMixerComponent } from './components/stem-mixer/stem-mixer.component';
import { WaveformComponent } from './components/waveform/waveform.component';
import {
  AppConfig,
  Bar,
  ChordsDoc,
  CleanupConfig,
  DEFAULT_CLEANUP,
  DEFAULT_FUSION,
  FusionConfig,
  Job,
  LyricsDoc,
  NO_CHORD,
  STEM_NAMES,
  SheetBlock,
  SheetDoc,
  SongDetail,
  SongSummary,
  SourceDoc,
  STAGE_INITIALS,
  STAGE_ORDER,
  StageName,
  StemName,
  StemsDoc,
} from './models/artifacts';
import { ApiService } from './services/api.service';
import { AudioService } from './services/audio.service';
import {
  cleanSongbookTitle,
  displayChord,
  prefersFlatsForKey,
  renderChordPro,
  renderSheetText,
  renderSongbookRawText,
  songbookBpm,
  songbookYoutubeUrl,
  transposeKey,
} from './utils/chords';

const MIXER_STORAGE_PREFIX = 'vidiChordMixer:';
const FUSION_STORAGE_KEY = 'vidiChordFusionConfig';
const CLEANUP_STORAGE_KEY = 'vidiChordCleanupConfig';
const TUNING_VERSION_KEY = 'vidiChordTuningVersion';
const THEME_STORAGE_KEY = 'vidiChordTheme';
const TUNING_VERSION = '1.0.4';

type ThemeName = 'light' | 'dark' | 'sepia' | 'oled';

function mergeTuning<T extends object>(defaults: T, stored: any): T {
  if (!stored || typeof stored !== 'object') return defaults;
  const merged: any = { ...defaults };
  for (const [key, value] of Object.entries(stored)) {
    const base = (defaults as any)[key];
    merged[key] =
      base && typeof base === 'object' && value && typeof value === 'object'
        ? { ...base, ...value }
        : value;
  }
  return merged;
}

const DEFAULT_CHOICE_REASON =
  'No lyrics were found for this song. Use the transcript, paste the lyrics, ' +
  'or mark the song instrumental.';

const RUN_DONE_BEAT_MS = 900;
const SYNC_MIN_MS = 1000;
const SYNC_DONE_BEAT_MS = 600;
const delay = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

const NEXT_TEXT =
  'Next, the lyrics and chords open side by side for you to check. Sync then builds the song sheet.';

type LyricsChoice = 'ai' | 'manual' | 'instrumental';
type RunKind = 'add' | 'upload' | 'rerun' | 'stems' | 'choice' | 'resume';

const RERUN_HEADINGS: Record<number, string> = {
  1: 'Adding your song',
  5: 'Separating the voice from the band',
  2: 'Redoing the lyrics',
  3: 'Redoing the chords',
};
const CHOICE_HEADINGS: Record<LyricsChoice, string> = {
  manual: 'Lining up your lyrics',
  ai: 'Using the transcript',
  instrumental: 'Making a chords-only sheet',
};

interface RunView {
  kind: RunKind;
  heading: string;
  songTitle: string;
  songArtist: string;
  lookup: ProgressStep | null;
  steps: ProgressStep[];
  outcome: RunOutcome;
  lyricsMode: LyricsMode;
  choice: LyricsChoice | null;
}

@Component({
  selector: 'app-root',
  standalone: true,
  // Angular 22 defaults to OnPush; async fetch/SSE mutations in the shell require Eager checking.
  changeDetection: ChangeDetectionStrategy.Eager,
  imports: [
    FormsModule,
    ChordGridComponent,
    SheetViewComponent,
    ChordDiagramsComponent,
    WaveformComponent,
    StemMixerComponent,
    RunProgressComponent,
    LucideAlertCircle,
    LucideCopy,
    LucideDownload,
    LucideFileText,
    LucideHelpCircle,
    LucideLayers,
    LucideMaximize2,
    LucideMinimize2,
    LucideMoon,
    LucideMusic,
    LucidePause,
    LucidePlay,
    LucidePlus,
    LucidePrinter,
    LucideRepeat,
    LucideSettings,
    LucideSliders,
    LucideSun,
    LucideTrash2,
    LucideUpload,
    LucideVolume2,
    LucideX,
  ],
  templateUrl: './app.component.html',
  styleUrls: ['./app.component.css'],
})
export class AppComponent implements OnInit, OnDestroy {
  readonly audioService = inject(AudioService);
  private readonly api = inject(ApiService);

  // --- current song --------------------------------------------------------
  songId = '';
  private readonly _lyrics = signal<LyricsDoc | null>(null);
  get lyrics(): LyricsDoc | null { return this._lyrics(); }
  set lyrics(value: LyricsDoc | null) { this._lyrics.set(value); }

  private readonly _chords = signal<ChordsDoc | null>(null);
  get chords(): ChordsDoc | null { return this._chords(); }
  set chords(value: ChordsDoc | null) { this._chords.set(value); }

  private readonly _sheet = signal<SheetDoc | null>(null);
  get sheet(): SheetDoc | null { return this._sheet(); }
  set sheet(value: SheetDoc | null) { this._sheet.set(value); }

  source: SourceDoc | null = null;
  stems: StemsDoc | null = null;
  peaks: number[] = [];
  showMixer = false;

  readonly stageOrder = STAGE_ORDER;
  readonly stageInitials = STAGE_INITIALS;

  // --- add song & source state ---------------------------------------------
  showAddModal = false;
  youtubeUrl = '';
  selectedFile: File | null = null;
  isDraggingFile = false;
  private lastUploadFile: File | null = null;

  // --- run state -----------------------------------------------------------
  job: Job | null = null;
  error = '';
  success = '';
  busy = false;
  starting = false;
  run: RunView | null = null;
  syncRun: { steps: ProgressStep[]; outcome: RunOutcome } | null = null;
  private runToken = 0;
  private songLoadToken = 0;
  private peaksAbort: AbortController | null = null;
  private knownTitle = '';
  private knownArtist = '';
  private audioLoadedFor = '';

  // --- library -------------------------------------------------------------
  private readonly _library = signal<SongSummary[]>([]);
  get library(): SongSummary[] { return this._library(); }
  set library(value: SongSummary[]) { this._library.set(value); }

  private readonly _libraryQuery = signal('');
  get libraryQuery(): string { return this._libraryQuery(); }
  set libraryQuery(value: string) { this._libraryQuery.set(value); }

  showLibrary = false;

  // --- lyrics choice modal -------------------------------------------------
  showChoiceModal = false;
  manualLyrics = '';
  selectedLanguage = 'auto';
  choiceReason = '';
  lyricsNeedsInput = false;
  choiceSubmitting = false;

  get choiceIsVoluntary(): boolean {
    return !this.lyricsNeedsInput;
  }

  // --- editors, transpose, practice & theme --------------------------------
  view: 'review' | 'sheet' = 'review';
  sheetMode: 'view' | 'edit' = 'view';
  lyricsText = '';
  dirty = false;
  syncing = false;
  isExporting = false;
  private sheetSaves: Promise<void> = Promise.resolve();
  private sheetUnsaved = false;
  configLoaded = false;

  private readonly _transpose = signal(0);
  get transpose(): number { return this._transpose(); }
  set transpose(value: number) { this._transpose.set(value); }

  private readonly _capo = signal(0);
  get capo(): number { return this._capo(); }
  set capo(value: number) { this._capo.set(value); }

  private readonly _preferFlats = signal<boolean | null>(null);
  get preferFlats(): boolean | null { return this._preferFlats(); }
  set preferFlats(value: boolean | null) { this._preferFlats.set(value); }

  followScroll = true;
  sheetFontScale = 1.0;
  showDiagrams = false;
  stageFullscreen = false;
  showShortcuts = false;
  loopPointA: number | null = null;

  theme: ThemeName = 'light';
  readonly themes: { id: ThemeName; label: string }[] = [
    { id: 'light', label: 'Light' },
    { id: 'dark', label: 'Dark' },
    { id: 'sepia', label: 'Sepia' },
    { id: 'oled', label: 'OLED' },
  ];
  readonly speedOptions = [0.5, 0.75, 0.85, 1.0, 1.25];
  readonly capoOptions = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

  // --- settings ------------------------------------------------------------
  showSettingsModal = false;
  showAdvanced = false;
  config: AppConfig = {
    library_dir: '',
    sheets_dir: '',
    cookies_file: '',
    cookies_browser: '',
    stems_enabled: true,
    stems_model: '',
  };
  fusion: FusionConfig = structuredClone(DEFAULT_FUSION);
  cleanup: CleanupConfig = structuredClone(DEFAULT_CLEANUP);
  settingsMessage = '';

  // --- playbar hover -------------------------------------------------------
  showHoverTooltip = false;
  hoverLeft = 0;
  hoverTimeText = '';

  private stopWatching: (() => void) | null = null;
  private flashTimer: ReturnType<typeof setTimeout> | undefined;
  private settingsCloseTimer: ReturnType<typeof setTimeout> | undefined;

  constructor() {
    effect(() => {
      const state = {
        levels: this.audioService.levels(),
        muted: this.audioService.muted(),
        soloed: this.audioService.soloed(),
      };
      if (!this.songId || !this.audioService.mixing()) return;
      try {
        localStorage.setItem(MIXER_STORAGE_PREFIX + this.songId, JSON.stringify(state));
      } catch {
        // Ignore quota / storage errors.
      }
    });
  }

  async ngOnInit(): Promise<void> {
    this.restoreTheme();
    this.restoreTuning();
    try {
      this.config = await this.api.getConfig();
      this.configLoaded = true;
      await this.refreshLibrary();
    } catch (err) {
      this.error = this.describe(err);
    }
  }

  ngOnDestroy(): void {
    clearTimeout(this.flashTimer);
    clearTimeout(this.settingsCloseTimer);
    this.stopWatching?.();
    this.peaksAbort?.abort();
  }

  @HostListener('window:beforeunload', ['$event'])
  onBeforeUnload(event: BeforeUnloadEvent): void {
    if ((this.dirty && this.view === 'review') || this.sheetUnsaved) {
      event.preventDefault();
    }
  }

  @HostListener('document:pointerdown', ['$event'])
  onDocumentPointerDown(event: PointerEvent): void {
    if (!this.showMixer) return;
    const target = event.target as HTMLElement | null;
    if (target && !target.closest('.mixer-anchor')) {
      this.showMixer = false;
    }
  }

  @HostListener('document:keydown', ['$event'])
  onDocumentKeydown(event: KeyboardEvent): void {
    if (event.key === 'Escape') {
      if (this.showShortcuts) { this.showShortcuts = false; return; }
      if (this.showAddModal) { this.showAddModal = false; return; }
      if (this.showSettingsModal) { this.showSettingsModal = false; return; }
      if (this.showMixer) { this.showMixer = false; return; }
      if (this.showChoiceModal && this.choiceIsVoluntary) { this.dismissChoice(); return; }
      if (this.stageFullscreen) { this.stageFullscreen = false; return; }
      return;
    }

    const target = event.target as HTMLElement | null;
    const isEditing = !!target && (
      target.tagName === 'INPUT' ||
      target.tagName === 'TEXTAREA' ||
      target.tagName === 'SELECT' ||
      target.isContentEditable
    );
    if (isEditing) return;

    if (event.key === '?') {
      event.preventDefault();
      this.showShortcuts = !this.showShortcuts;
      return;
    }

    if (!this.songId) return;

    if (event.code === 'Space') {
      event.preventDefault();
      this.togglePlayPause();
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault();
      this.audioService.seekRelative(event.shiftKey ? -0.5 : -5);
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      this.audioService.seekRelative(event.shiftKey ? 0.5 : 5);
    } else if (event.key === '[') {
      event.preventDefault();
      this.markLoopA();
    } else if (event.key === ']') {
      event.preventDefault();
      this.markLoopB();
    } else if (event.key.toLowerCase() === 'l') {
      event.preventDefault();
      this.toggleLoopActiveBar();
    }
  }

  // --- theme ---------------------------------------------------------------

  private restoreTheme(): void {
    try {
      const saved = localStorage.getItem(THEME_STORAGE_KEY) as ThemeName | null;
      if (saved && this.themes.some((t) => t.id === saved)) {
        this.applyTheme(saved, false);
        return;
      }
    } catch {
      // Ignore unavailable storage.
    }
    this.applyTheme('light', false);
  }

  applyTheme(theme: ThemeName, persist = true): void {
    this.theme = theme;
    if (typeof document !== 'undefined') {
      document.documentElement.setAttribute('data-theme', theme);
    }
    if (persist) {
      try {
        localStorage.setItem(THEME_STORAGE_KEY, theme);
      } catch {
        // Ignore storage error.
      }
    }
  }

  cycleTheme(): void {
    const idx = this.themes.findIndex((t) => t.id === this.theme);
    this.applyTheme(this.themes[(idx + 1) % this.themes.length].id);
  }

  // --- helpers -------------------------------------------------------------

  private describe(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
  }

  private flash(message: string, ms = 3500): void {
    clearTimeout(this.flashTimer);
    this.success = message;
    this.flashTimer = setTimeout(() => (this.success = ''), ms);
  }

  dismissSuccess(): void {
    clearTimeout(this.flashTimer);
    this.success = '';
  }

  private confirmDiscardChanges(): boolean {
    if ((this.dirty && this.view === 'review') || this.sheetUnsaved) {
      return window.confirm('You have unsaved edits on this song. Discard them and continue?');
    }
    return true;
  }

  private restoreTuning(): void {
    try {
      if (localStorage.getItem(TUNING_VERSION_KEY) !== TUNING_VERSION) {
        localStorage.removeItem(FUSION_STORAGE_KEY);
        localStorage.removeItem(CLEANUP_STORAGE_KEY);
        localStorage.setItem(TUNING_VERSION_KEY, TUNING_VERSION);
        return;
      }
      for (const [key, target] of [
        [FUSION_STORAGE_KEY, 'fusion'],
        [CLEANUP_STORAGE_KEY, 'cleanup'],
      ] as const) {
        const stored = localStorage.getItem(key);
        if (!stored) continue;
        try {
          (this as any)[target] = mergeTuning((this as any)[target], JSON.parse(stored));
        } catch {
          localStorage.removeItem(key);
        }
      }
    } catch {
      // Ignore inaccessible localStorage.
    }
  }

  private persistTuning(): void {
    try {
      localStorage.setItem(FUSION_STORAGE_KEY, JSON.stringify(this.fusion));
      localStorage.setItem(CLEANUP_STORAGE_KEY, JSON.stringify(this.cleanup));
      localStorage.setItem(TUNING_VERSION_KEY, TUNING_VERSION);
    } catch {
      // Ignore quota / security errors.
    }
  }

  get isRunning(): boolean {
    return this.job?.state === 'queued' || this.job?.state === 'running';
  }

  get displayTitle(): string {
    return this.sheet?.title || this.lyrics?.title || this.songId;
  }

  get displayArtist(): string {
    return this.sheet?.artist || this.lyrics?.artist || '';
  }

  get lyricsDir(): 'rtl' | 'ltr' {
    return this.lyrics?.language === 'he' ? 'rtl' : 'ltr';
  }

  private readonly _filteredLibrary = computed<SongSummary[]>(() => {
    const list = this._library();
    const q = this._libraryQuery().trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (s) =>
        s.title.toLowerCase().includes(q) ||
        s.artist.toLowerCase().includes(q) ||
        s.song_id.toLowerCase().includes(q)
    );
  });

  get filteredLibrary(): SongSummary[] {
    return this._filteredLibrary();
  }

  get effectiveShift(): number {
    return this._transpose() - this._capo();
  }

  private readonly _effectiveFlats = computed<boolean>(() => {
    const explicit = this._preferFlats();
    if (explicit !== null) return explicit;
    const rawKey = this._sheet()?.key || this._chords()?.key || '';
    return prefersFlatsForKey(transposeKey(rawKey, this._transpose() - this._capo()));
  });

  get effectiveFlats(): boolean {
    return this._effectiveFlats();
  }

  private readonly _displayedKey = computed<string>(() => {
    const rawKey = this._sheet()?.key || this._chords()?.key || '';
    if (!rawKey) return '';
    return transposeKey(rawKey, this._transpose(), this._effectiveFlats());
  });

  get displayedKey(): string {
    return this._displayedKey();
  }

  private readonly _songChordsList = computed<string[]>(() => {
    const t = this._transpose();
    const c = this._capo();
    const flats = this._effectiveFlats();
    const chordsDoc = this._chords();
    if (chordsDoc?.bars.length) {
      const seen = new Set<string>();
      const out: string[] = [];
      for (const bar of chordsDoc.bars) {
        for (const beat of bar.beats) {
          if (!beat.chord || beat.chord === NO_CHORD) continue;
          const label = displayChord(beat.chord, t, c, flats);
          if (!seen.has(label)) {
            seen.add(label);
            out.push(label);
          }
        }
      }
      return out;
    }
    const sheetDoc = this._sheet();
    if (!sheetDoc) return [];
    const seen = new Set<string>();
    const out: string[] = [];
    for (const block of sheetDoc.blocks) {
      const row = block.type === 'lyric' ? block.chord_line : block.text;
      const tokens = row.match(/\b[A-G](?:#|b)?[^\s/]*(?:\/[A-G](?:#|b)?)?/g) ?? [];
      for (const tok of tokens) {
        const label = displayChord(tok, t, c, flats);
        if (label && !seen.has(label)) {
          seen.add(label);
          out.push(label);
        }
      }
    }
    return out;
  });

  get songChordsList(): string[] {
    return this._songChordsList();
  }

  private readonly _flatBeats = computed(() =>
    (this._chords()?.bars ?? []).flatMap((b) => b.beats)
  );

  private readonly _nowAndNextChords = computed<{ now: string; next: string }>(() => {
    const flat = this._flatBeats();
    if (!flat.length) return { now: '', next: '' };
    const t = this.audioService.currentTime();
    const transpose = this._transpose();
    const capo = this._capo();
    const flats = this._effectiveFlats();
    let idx = -1;
    for (let i = flat.length - 1; i >= 0; i--) {
      if (flat[i].start <= t) {
        idx = i;
        break;
      }
    }
    if (idx < 0) {
      const firstReal = flat.find((b) => b.chord && b.chord !== NO_CHORD);
      return {
        now: '',
        next: firstReal ? displayChord(firstReal.chord, transpose, capo, flats) : '',
      };
    }
    const curRaw = flat[idx].chord;
    const now = curRaw && curRaw !== NO_CHORD
      ? displayChord(curRaw, transpose, capo, flats)
      : '';
    let next = '';
    for (let j = idx + 1; j < flat.length; j++) {
      const cand = flat[j].chord;
      if (cand && cand !== NO_CHORD && cand !== curRaw) {
        next = displayChord(cand, transpose, capo, flats);
        break;
      }
    }
    return { now, next };
  });

  get nowAndNextChords(): { now: string; next: string } {
    return this._nowAndNextChords();
  }

  // --- transpose & practice tools ------------------------------------------

  shiftTranspose(delta: number): void {
    const raw = (this.transpose + delta) % 12;
    this.transpose = raw;
  }

  resetTransposeAndCapo(): void {
    this.transpose = 0;
    this.capo = 0;
    this.preferFlats = null;
  }

  toggleEnharmonic(): void {
    this.preferFlats = !this.effectiveFlats;
  }

  changeFontScale(delta: number): void {
    this.sheetFontScale = Math.round(Math.max(0.75, Math.min(1.6, this.sheetFontScale + delta)) * 100) / 100;
  }

  markLoopA(): void {
    if (!this.songId) return;
    const t = this.audioService.currentTime();
    this.loopPointA = t;
    const current = this.audioService.loopRange();
    if (current && current.end > t + 0.1) {
      this.audioService.setLoop(t, current.end, 'A–B Loop');
    } else {
      this.flash(`Loop point A set at ${this.formatTime(t)} — press ] to set B.`, 2200);
    }
  }

  markLoopB(): void {
    if (!this.songId) return;
    const b = this.audioService.currentTime();
    const a = this.loopPointA ?? Math.max(0, b - 4);
    const start = Math.min(a, b);
    const end = Math.max(a, b);
    if (end - start < 0.2) {
      this.flash('Move the playhead at least 0.2s from A before setting B.', 2200);
      return;
    }
    this.loopPointA = start;
    this.audioService.setLoop(start, end, 'A–B Loop');
  }

  loopBar(bar: Bar): void {
    this.loopPointA = bar.start;
    this.audioService.setLoop(bar.start, bar.end, `Bar ${bar.index}`);
  }

  toggleLoopActiveBar(): void {
    if (this.audioService.loopRange()) {
      this.audioService.clearLoop();
      this.loopPointA = null;
      return;
    }
    const bars = this.chords?.bars ?? [];
    const t = this.audioService.currentTime();
    const bar = [...bars].reverse().find((b) => b.start <= t) ?? bars[0];
    if (bar) this.loopBar(bar);
  }

  // --- exports -------------------------------------------------------------

  async copySheetToClipboard(): Promise<void> {
    if (!this.sheet) return;
    const text = renderSheetText(this.sheet, this.transpose, this.capo, this.effectiveFlats);
    try {
      await navigator.clipboard.writeText(text);
      this.flash('Copied transposed sheet to clipboard.');
    } catch {
      const area = document.createElement('textarea');
      area.value = text;
      area.style.position = 'fixed';
      area.style.opacity = '0';
      document.body.appendChild(area);
      area.select();
      document.execCommand('copy');
      area.remove();
      this.flash('Copied sheet to clipboard.');
    }
  }

  downloadSheet(format: 'txt' | 'cho' | 'json'): void {
    if (!this.sheet) return;
    const rawArtist = this.sheet.artist || this.source?.artist || '';
    const cleanedTitle = cleanSongbookTitle(
      this.sheet.title || this.source?.title || this.displayTitle,
      rawArtist,
    );
    const base = [format === 'json' ? cleanedTitle : this.displayTitle, this.displayArtist]
      .filter(Boolean)
      .join(' - ')
      .replace(/[<>:"/\\|?*]+/g, '_') || 'vidichord-sheet';

    let content = '';
    let mime = 'text/plain;charset=utf-8';
    if (format === 'txt') {
      content = renderSheetText(this.sheet, this.transpose, this.capo, this.effectiveFlats);
    } else if (format === 'cho') {
      content = renderChordPro(this.sheet, this.transpose, this.capo, this.effectiveFlats);
    } else {
      mime = 'application/json;charset=utf-8';
      const bpm = songbookBpm(this.sheet.bpm);
      const youtubeUrl = songbookYoutubeUrl(this.source);
      const payload: Record<string, unknown> = {
        title: cleanedTitle,
        artist: rawArtist,
        key: this.displayedKey,
      };
      if (bpm !== undefined) payload['bpm'] = bpm;
      payload['isRTL'] = Boolean(this.sheet.is_rtl);
      if (youtubeUrl) payload['youtubeUrl'] = youtubeUrl;
      payload['capo'] = this.capo;
      payload['rawText'] = renderSongbookRawText(this.sheet, this.transpose, this.capo, this.effectiveFlats);
      payload['text'] = renderSheetText(this.sheet, this.transpose, this.capo, this.effectiveFlats);
      payload['chordpro'] = renderChordPro(this.sheet, this.transpose, this.capo, this.effectiveFlats);
      payload['modifiedByUser'] = true;
      content = JSON.stringify(payload, null, 2);
    }

    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${base}.${format}`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  printSheet(): void {
    if (!this.sheet) return;
    this.view = 'sheet';
    this.sheetMode = 'view';
    setTimeout(() => window.print(), 50);
  }

  // --- run on screen -------------------------------------------------------

  private beginRun(
    kind: RunKind,
    heading: string,
    options: { lookup?: ProgressStep; plan?: number[]; lyricsMode?: LyricsMode; choice?: LyricsChoice } = {}
  ): number {
    this.runToken += 1;
    const lookup = options.lookup ?? null;
    const plan = (options.plan ?? []).map((n) => blankStep(`stage-${n}`, options.lyricsMode));
    this.run = {
      kind,
      heading,
      songTitle: this.sheet?.title || this.lyrics?.title || this.knownTitle,
      songArtist: this.sheet?.artist || this.lyrics?.artist || this.knownArtist,
      lookup,
      steps: lookup ? [lookup, ...plan] : plan,
      outcome: 'running',
      lyricsMode: options.lyricsMode ?? 'auto',
      choice: options.choice ?? null,
    };
    return this.runToken;
  }

  private endRun(): void {
    this.runToken += 1;
    this.run = null;
  }

  private showJob(job: Job): void {
    const run = this.run;
    if (!run) return;
    const jobSteps = stepsFromJob(job, run.steps, run.lyricsMode);
    this.run = { ...run, steps: run.lookup ? [run.lookup, ...jobSteps] : jobSteps };
  }

  get runNextText(): string {
    const run = this.run;
    const audio = run ? run.steps.find((step) => step.key === 'stage-1') : undefined;
    const playable = !!this.songId && (!audio || audio.state === 'done');
    return playable ? `${NEXT_TEXT} Meanwhile, you can play the song from the player above.` : NEXT_TEXT;
  }

  // --- starting and following a run ---------------------------------------

  openAddModal(): void {
    this.showAddModal = true;
  }

  onFileInputChange(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0] ?? null;
    if (file) {
      this.selectedFile = file;
    }
  }

  onFileDragOver(event: DragEvent): void {
    event.preventDefault();
    this.isDraggingFile = true;
  }

  onFileDrop(event: DragEvent): void {
    event.preventDefault();
    this.isDraggingFile = false;
    const file = event.dataTransfer?.files?.[0] ?? null;
    if (file) {
      this.selectedFile = file;
      if (!this.showAddModal) {
        void this.startFromFile(file);
      }
    }
  }

  async startFromYoutube(): Promise<void> {
    const url = this.youtubeUrl.trim();
    if (!url || this.isRunning || this.starting) return;
    if (!this.confirmDiscardChanges()) return;

    this.showAddModal = false;
    this.error = '';
    this.success = '';
    this.resetSong();
    this.persistTuning();

    this.starting = true;
    const token = this.beginRun('add', 'Adding your song', {
      lookup: startStep(blankStep('lookup'), 'Asking YouTube about this video…'),
      plan: ADD_SONG_STAGES,
    });
    try {
      const created = await this.api.createFromYoutube(url, {
        language: this.selectedLanguage === 'auto' ? null : this.selectedLanguage,
        fusion: this.fusion,
        cleanup: this.cleanup,
        review: true,
      });
      if (token !== this.runToken || !this.run || !this.run.lookup) return;
      this.songId = created.song_id;
      this.knownTitle = created.title || '';
      this.knownArtist = created.artist || '';
      const found = created.title ? `Found “${created.title}”` : 'Found it';
      const lookup = settleStep(
        this.run.lookup,
        'done',
        created.duration ? `${found}, ${formatClock(created.duration * 1000)} long` : found
      );
      this.run = {
        ...this.run,
        lookup,
        songTitle: this.knownTitle,
        songArtist: this.knownArtist,
        steps: [lookup, ...this.run.steps.slice(1)],
      };
      this.watch(created.job);
    } catch (err) {
      if (token !== this.runToken || !this.run || !this.run.lookup) return;
      const lookup = settleStep(this.run.lookup, 'failed', '', this.describe(err));
      this.run = { ...this.run, lookup, steps: [lookup, ...this.run.steps.slice(1)], outcome: 'failed' };
    } finally {
      this.starting = false;
    }
  }

  async startFromFile(fileArg?: File | null): Promise<void> {
    const file = fileArg ?? this.selectedFile;
    if (!file || this.isRunning || this.starting) return;
    if (file.size === 0) {
      this.error = 'The selected file is empty.';
      return;
    }
    if (!this.confirmDiscardChanges()) return;

    this.lastUploadFile = file;
    this.showAddModal = false;
    this.error = '';
    this.success = '';
    this.resetSong();
    this.persistTuning();

    this.starting = true;
    const token = this.beginRun('upload', 'Importing audio file', {
      lookup: startStep(blankStep('lookup'), `Preparing “${file.name}”…`),
      plan: ADD_SONG_STAGES,
    });
    try {
      const created = await this.api.uploadSong(file, {
        language: this.selectedLanguage === 'auto' ? null : this.selectedLanguage,
        fusion: this.fusion,
        cleanup: this.cleanup,
        review: true,
      });
      if (token !== this.runToken || !this.run || !this.run.lookup) return;
      this.songId = created.song_id;
      this.knownTitle = created.title || '';
      this.knownArtist = created.artist || '';
      const found = created.title ? `Loaded “${created.title}”` : 'Audio ready';
      const lookup = settleStep(
        this.run.lookup,
        'done',
        created.duration ? `${found}, ${formatClock(created.duration * 1000)} long` : found
      );
      this.run = {
        ...this.run,
        lookup,
        songTitle: this.knownTitle,
        songArtist: this.knownArtist,
        steps: [lookup, ...this.run.steps.slice(1)],
      };
      this.audioLoadedFor = this.songId;
      this.audioService.loadTrack(this.api.audioUrl(this.songId), true);
      void this.loadPeaks(this.songId);
      this.selectedFile = null;
      this.watch(created.job);
    } catch (err) {
      if (token !== this.runToken || !this.run || !this.run.lookup) return;
      const lookup = settleStep(this.run.lookup, 'failed', '', this.describe(err));
      this.run = { ...this.run, lookup, steps: [lookup, ...this.run.steps.slice(1)], outcome: 'failed' };
    } finally {
      this.starting = false;
    }
  }

  private watch(job: Job): void {
    if (!this.run) this.beginRun('resume', 'Still working on this song');
    this.job = job;
    this.showJob(job);
    this.stopWatching?.();
    this.stopWatching = this.api.watchJob(
      job.job_id,
      (update) => {
        if (update.song_id && update.song_id !== this.songId) return;
        this.job = update;
        this.showJob(update);
        if (update.stage >= 2 && this.audioLoadedFor !== this.songId) {
          this.audioLoadedFor = this.songId;
          this.audioService.loadTrack(this.api.audioUrl(this.songId), true);
          void this.loadPeaks(this.songId);
        }
      },
      (final) => void this.onJobFinished(final)
    );
  }

  private async onJobFinished(job: Job): Promise<void> {
    if (job.song_id && job.song_id !== this.songId) return;
    if (!this.run) this.beginRun('resume', 'Working on this song');
    this.showJob(job);
    const run = this.run!;

    if (job.state === 'failed') {
      this.run = { ...run, outcome: 'failed' };
      return;
    }

    const token = this.runToken;
    if (job.state === 'needs_input') {
      this.run = { ...run, outcome: 'needs_input' };
      await delay(RUN_DONE_BEAT_MS);
      if (token !== this.runToken) return;
      this.endRun();
      this.lyricsNeedsInput = true;
      this.choiceReason = job.message || DEFAULT_CHOICE_REASON;
      this.showChoiceModal = true;
      return;
    }

    this.run = { ...run, outcome: 'done' };
    await Promise.all([this.loadSong(this.songId, { keepRun: true }), delay(RUN_DONE_BEAT_MS)]);
    if (token !== this.runToken) return;
    this.endRun();
    this.view = 'review';
    this.flash('Lyrics and chords are ready to review.');
    await this.refreshLibrary();
  }

  retryRun(): void {
    const run = this.run;
    const failed = run ? run.steps.find((step) => step.state === 'failed') : undefined;
    if (!run || !failed) return;
    if (failed.key === 'lookup') {
      if (run.kind === 'upload' && this.lastUploadFile) {
        void this.startFromFile(this.lastUploadFile);
      } else {
        void this.startFromYoutube();
      }
      return;
    }
    if (run.kind === 'choice' && run.choice) {
      void this.submitChoice(run.choice);
      return;
    }
    void this.rerun(Number(failed.key.slice('stage-'.length)), { skipConfirm: true });
  }

  dismissRun(): void {
    this.endRun();
  }

  async submitChoice(choice: 'ai' | 'manual' | 'instrumental'): Promise<void> {
    if (!this.songId || this.choiceSubmitting || this.isRunning) return;
    if (choice === 'manual' && !this.manualLyrics.trim()) return;
    this.choiceSubmitting = true;
    try {
      const job = await this.api.submitLyricsChoice(this.songId, choice, {
        lyrics: this.manualLyrics,
        language: this.selectedLanguage === 'auto' ? null : this.selectedLanguage,
        fusion: this.fusion,
        cleanup: this.cleanup,
        review: true,
      });
      this.showChoiceModal = false;
      this.dirty = false;
      this.beginRun('choice', CHOICE_HEADINGS[choice], { lyricsMode: choice, choice });
      this.watch(job);
    } catch (err) {
      this.error = this.describe(err);
    } finally {
      this.choiceSubmitting = false;
    }
  }

  async rerun(stage: number, options: { skipConfirm?: boolean } = {}): Promise<void> {
    if (!this.songId || this.isRunning || this.syncing) return;
    if (!options.skipConfirm && !this.confirmDiscardChanges()) return;
    this.persistTuning();
    try {
      const job = await this.api.rerunStage(this.songId, stage, {
        fusion: this.fusion,
        cleanup: this.cleanup,
        language: this.selectedLanguage === 'auto' ? null : this.selectedLanguage,
        review: true,
      });
      this.showChoiceModal = false;
      this.dirty = false;
      this.beginRun(stage === 5 ? 'stems' : 'rerun', RERUN_HEADINGS[stage] ?? 'Working on this song');
      this.watch(job);
    } catch (err) {
      this.error = this.describe(err);
    }
  }

  // --- loading & closing ---------------------------------------------------

  goHome(): void {
    if (this.songId && !this.confirmDiscardChanges()) return;
    this.resetSong();
    this.showLibrary = false;
  }

  private resetSong(): void {
    this.songLoadToken += 1;
    this.stopWatching?.();
    this.stopWatching = null;
    this.peaksAbort?.abort();
    this.peaksAbort = null;
    this.audioService.unload();
    this.audioLoadedFor = '';
    this.songId = '';
    this.lyrics = null;
    this.chords = null;
    this.sheet = null;
    this.stems = null;
    this.peaks = [];
    this.showMixer = false;
    this.lyricsText = '';
    this.job = null;
    this.view = 'review';
    this.sheetMode = 'view';
    this.sheetUnsaved = false;
    this.dirty = false;
    this.transpose = 0;
    this.capo = 0;
    this.preferFlats = null;
    this.loopPointA = null;
    this.stageFullscreen = false;
    this.endRun();
    this.syncRun = null;
    this.knownTitle = '';
    this.knownArtist = '';
    this.forgetChoice();
  }

  private forgetChoice(): void {
    this.showChoiceModal = false;
    this.choiceReason = '';
    this.lyricsNeedsInput = false;
    this.manualLyrics = '';
  }

  async loadSong(songId: string, options: { keepRun?: boolean } = {}): Promise<void> {
    if (!options.keepRun && songId !== this.songId && !this.confirmDiscardChanges()) return;
    if (songId === this.songId && this.isRunning) {
      this.showLibrary = false;
      return;
    }

    const token = ++this.songLoadToken;
    if (!options.keepRun) this.endRun();
    this.syncRun = null;
    this.busy = true;
    this.error = '';
    this.stopWatching?.();
    this.stopWatching = null;
    this.job = null;
    this.sheetMode = 'view';
    this.sheetUnsaved = false;
    this.transpose = 0;
    this.capo = 0;
    this.preferFlats = null;
    this.loopPointA = null;
    this.stageFullscreen = false;
    this.forgetChoice();

    try {
      this.songId = songId;
      const [detail, source, lyrics, chords, sheet] = await Promise.all([
        this.api.getSong(songId).catch(() => null),
        this.api.getSource(songId).catch(() => null),
        this.api.getLyrics(songId).catch(() => null),
        this.api.getChords(songId).catch(() => null),
        this.api.getSheet(songId).catch(() => null),
      ]);
      if (token !== this.songLoadToken) return;

      this.source = source;
      this.lyrics = lyrics;
      this.chords = chords;
      this.sheet = sheet;
      this.knownTitle = detail ? detail.title : '';
      this.knownArtist = detail ? detail.artist : '';
      this.lyricsText = lyrics ? this.renderLyricsText(lyrics) : '';
      this.dirty = false;

      const stale = this.sheetIsBehind(detail);
      this.view = sheet && !stale ? 'sheet' : 'review';
      this.dirty = stale && !!sheet;

      if (!detail || detail.stages?.['audio'] === 'done') {
        this.audioService.loadTrack(this.api.audioUrl(songId), this.audioLoadedFor !== songId);
        this.audioLoadedFor = songId;
        void this.loadPeaks(songId, token);
      } else {
        this.peaks = [];
      }

      void this.loadStems(songId, token);
      this.showLibrary = false;
      if (!options.keepRun) {
        this.selectedLanguage = 'auto';
      }

      if (detail?.job && (detail.job.state === 'queued' || detail.job.state === 'running')) {
        this.beginRun('resume', 'Still working on this song');
        this.watch(detail.job);
        return;
      }

      if (detail?.stages?.['lyrics'] === 'needs_input') {
        this.lyricsNeedsInput = true;
        this.choiceReason =
          detail.manifest?.stages?.['lyrics']?.message || DEFAULT_CHOICE_REASON;
        this.showChoiceModal = true;
      }
    } catch (err) {
      if (token === this.songLoadToken) {
        this.error = this.describe(err);
      }
    } finally {
      if (token === this.songLoadToken) {
        this.busy = false;
      }
    }
  }

  private async loadPeaks(songId: string, token = this.songLoadToken): Promise<void> {
    this.peaksAbort?.abort();
    const controller = new AbortController();
    this.peaksAbort = controller;
    try {
      const data = await this.api.getPeaks(songId, 160, controller.signal);
      if (token === this.songLoadToken && songId === this.songId) {
        this.peaks = data.peaks;
      }
    } catch {
      // Fall back quietly to uniform baseline bars while offline or before audio exists.
    }
  }

  private sheetIsBehind(detail: SongDetail | null): boolean {
    const stages = detail?.manifest?.stages;
    const builtAt = stages?.['sheet']?.updated_at;
    if (!builtAt) return false;
    const sources: StageName[] = ['lyrics', 'chords'];
    return sources.some((name) => {
      const source = stages[name]?.updated_at;
      return !!source && source > builtAt;
    });
  }

  openLyricsPaste(): void {
    if (!this.songId || this.isRunning || this.syncing) return;
    if (!this.lyricsNeedsInput && this.lyricsText.trim()) {
      this.manualLyrics = this.lyricsText;
    }
    this.showChoiceModal = true;
  }

  dismissChoice(): void {
    this.showChoiceModal = false;
  }

  async refreshLibrary(): Promise<void> {
    try {
      this.library = await this.api.listSongs();
    } catch (err) {
      this.error = this.describe(err);
    }
  }

  async deleteSong(songId: string, event: Event): Promise<void> {
    event.stopPropagation();
    if (!confirm(`Delete "${songId}" and all its files?`)) return;
    try {
      await this.api.deleteSong(songId);
      if (this.songId === songId) this.resetSong();
      await this.refreshLibrary();
    } catch (err) {
      this.error = this.describe(err);
    }
  }

  // --- lyrics editing ------------------------------------------------------

  private renderLyricsText(document: LyricsDoc): string {
    const headings = new Map(document.sections.map((s) => [s.line_start, s.name]));
    const out: string[] = [];
    for (const line of document.lines) {
      const heading = headings.get(line.index);
      if (heading) {
        if (out.length) out.push('');
        out.push(`[${heading}]`);
      }
      out.push(line.text);
    }
    return out.join('\n');
  }

  async sync(): Promise<void> {
    if (!this.songId || this.syncing || !this.lyrics || !this.chords) return;
    if (!this.lyrics.lines.length && this.lyricsText.trim()) {
      const warning =
        'This song has no timed lyrics yet, so the words you typed will be ' +
        'aligned to the audio from stage 2. Chord corrections will be ' +
        're-extracted.\n\nContinue?';
      if (!window.confirm(warning)) return;
      this.manualLyrics = this.lyricsText;
      await this.submitChoice('manual');
      return;
    }
    this.syncing = true;
    this.error = '';
    const started = Date.now();
    let steps = syncSteps();
    const show = (outcome: RunOutcome = 'running') => (this.syncRun = { steps, outcome });
    const doing: Record<string, string> = {
      'save-lyrics': 'Saving the lyrics…',
      'save-chords': 'Saving the chords…',
      'stage-4': 'Placing the chords over the words…',
    };
    const begin = (key: string) => {
      steps = steps.map((step) => (step.key === key ? startStep(step, doing[key]) : step));
      show();
    };
    const finish = (key: string, detail: string) => {
      steps = steps.map((step) => (step.key === key ? settleStep(step, 'done', detail) : step));
      show();
    };
    let current = 'save-lyrics';
    show();
    try {
      const lyrics = this.parseLyricsText(this.lyricsText, this.lyrics);
      begin(current);
      await this.api.putLyrics(this.songId, lyrics, false);
      finish(current, `${lyrics.lines.length} lines saved`);

      current = 'save-chords';
      begin(current);
      await this.api.putChords(this.songId, this.chords, false);
      finish(current, `${this.chords.bars.length} bars saved`);
      this.lyrics = lyrics;

      current = 'stage-4';
      begin(current);
      const sheet = await this.api.syncSheet(this.songId);
      finish(current, sheetSummary(sheet));
      this.sheet = sheet;
      this.dirty = false;

      show('done');
      await delay(Math.max(SYNC_DONE_BEAT_MS, SYNC_MIN_MS - (Date.now() - started)));
      if (!this.syncRun) return;
      this.syncRun = null;
      this.view = 'sheet';
      this.flash('Song sheet generated.');
      await this.refreshLibrary();
    } catch (err) {
      steps = steps.map((step) =>
        step.key === current ? settleStep(step, 'failed', '', this.describe(err)) : step
      );
      show('failed');
    } finally {
      this.syncing = false;
    }
  }

  closeSync(): void {
    this.syncRun = null;
  }

  backToReview(): void {
    this.stageFullscreen = false;
    this.view = 'review';
  }

  private parseLyricsText(text: string, base: LyricsDoc): LyricsDoc {
    const sectionTag = /^\[([^\]]+)\]$/;
    const lines: LyricsDoc['lines'] = [];
    const sections: LyricsDoc['sections'] = [];
    let pendingName: string | null = null;

    for (const raw of text.split('\n')) {
      const trimmed = raw.trim();
      if (!trimmed) continue;

      const tag = trimmed.match(sectionTag);
      if (tag) {
        pendingName = tag[1].trim();
        continue;
      }

      const index = lines.length;
      const original = base.lines[index];
      lines.push({
        index,
        section_index: sections.length ? sections.length - 1 : null,
        time: original?.time ?? (lines[index - 1]?.end ?? 0),
        end: original?.end ?? (lines[index - 1]?.end ?? 0) + 3,
        text: trimmed,
        words: original && original.text === trimmed ? original.words : [],
      });

      if (pendingName !== null) {
        sections.push({
          index: sections.length,
          name: pendingName,
          kind: base.sections.find((s) => s.name === pendingName)?.kind ?? 'other',
          line_start: index,
          line_end: index,
        });
        lines[index].section_index = sections.length - 1;
        pendingName = null;
      } else if (sections.length) {
        sections[sections.length - 1].line_end = index;
      }
    }

    return { ...base, sections, lines };
  }

  // --- chord editing -------------------------------------------------------

  onChordsChanged(document: ChordsDoc): void {
    this.chords = document;
    this.dirty = true;
  }

  // --- sheet editing -------------------------------------------------------

  async onSheetBlockChanged(change: { index: number; block: SheetBlock }): Promise<void> {
    if (!this.sheet || !this.songId) return;
    const blocks = [...this.sheet.blocks];
    blocks[change.index] = change.block;
    this.sheet = { ...this.sheet, blocks };
    const songId = this.songId;
    const sheet = this.sheet;
    this.sheetUnsaved = true;
    this.sheetSaves = this.sheetSaves.then(async () => {
      try {
        await this.api.putSheet(songId, sheet);
        if (this.sheet === sheet) this.sheetUnsaved = false;
      } catch (err) {
        this.error = this.describe(err);
      }
    });
    await this.sheetSaves;
  }

  async exportToSongbook(): Promise<void> {
    if (!this.songId || this.isExporting) return;
    this.isExporting = true;
    this.error = '';
    try {
      await this.sheetSaves;
      if (this.sheetUnsaved && this.sheet) {
        try {
          await this.api.putSheet(this.songId, this.sheet);
          this.sheetUnsaved = false;
        } catch (err) {
          this.error = `Your last edit to the sheet could not be saved, so it was not exported: ${this.describe(err)}`;
          return;
        }
      }
      const result = await this.api.exportToSongbook(this.songId);
      this.flash(
        result.folder ? `Exported "${result.filename}" to ${result.folder}` : `Exported to ${result.path}`,
        10000
      );
    } catch (err) {
      this.error = this.describe(err);
    } finally {
      this.isExporting = false;
    }
  }

  // --- settings ------------------------------------------------------------

  async openSettings(): Promise<void> {
    this.settingsMessage = '';
    this.showSettingsModal = true;
    try {
      this.config = await this.api.getConfig();
      this.configLoaded = true;
    } catch (err) {
      this.settingsMessage = `Could not read the current settings: ${this.describe(err)}`;
    }
  }

  async saveSettings(): Promise<void> {
    if (!this.configLoaded) {
      this.settingsMessage = 'The current settings could not be read, so nothing was saved.';
      return;
    }
    this.settingsMessage = 'Saving...';
    this.persistTuning();
    try {
      this.config = await this.api.saveConfig(this.config);
      this.settingsMessage = 'Saved.';
      this.error = '';
      clearTimeout(this.settingsCloseTimer);
      this.settingsCloseTimer = setTimeout(() => {
        this.showSettingsModal = false;
        this.settingsMessage = '';
      }, 1200);
    } catch (err) {
      this.settingsMessage = this.describe(err);
    }
  }

  resetTuning(): void {
    this.fusion = structuredClone(DEFAULT_FUSION);
    this.cleanup = structuredClone(DEFAULT_CLEANUP);
    this.persistTuning();
  }

  // --- stems ---------------------------------------------------------------

  private async loadStems(songId: string, token = this.songLoadToken): Promise<void> {
    const stems = await this.api.getStems(songId).catch(() => null);
    if (token !== this.songLoadToken || songId !== this.songId) return;
    this.stems = stems;
    if (!stems || stems.unavailable || !stems.stems.length) return;

    const available = new Set(stems.stems.map((stem) => stem.name));
    const urls: Partial<Record<StemName, string>> = {};
    for (const name of STEM_NAMES) {
      if (available.has(name)) urls[name] = this.api.stemUrl(songId, name);
    }

    this.restoreMixerState(songId);
    await this.audioService.loadStems(urls);
  }

  private restoreMixerState(songId: string): void {
    try {
      const stored = localStorage.getItem(MIXER_STORAGE_PREFIX + songId);
      this.audioService.restoreMixerState(stored ? JSON.parse(stored) : {});
    } catch {
      this.audioService.restoreMixerState({});
    }
  }

  get isSeparating(): boolean {
    return !!this.job && this.job.stage === 5 && !this.jobIsFinished;
  }

  private get jobIsFinished(): boolean {
    return (
      !this.job ||
      this.job.state === 'done' ||
      this.job.state === 'failed' ||
      this.job.state === 'needs_input'
    );
  }

  async separateStems(): Promise<void> {
    if (!this.songId || this.isSeparating || this.isRunning) return;
    if (!this.confirmDiscardChanges()) return;
    this.error = '';
    try {
      const job = await this.api.rerunStage(this.songId, 5, {
        fusion: this.fusion,
        cleanup: this.cleanup,
        language: this.selectedLanguage === 'auto' ? null : this.selectedLanguage,
        review: true,
      });
      this.showMixer = false;
      this.showChoiceModal = false;
      this.dirty = false;
      this.beginRun('stems', RERUN_HEADINGS[5]);
      this.watch(job);
    } catch (err) {
      this.error = this.describe(err);
    }
  }

  // --- playback ------------------------------------------------------------

  togglePlayPause(): void {
    this.audioService.togglePlay();
  }

  handleSeek(time: number): void {
    this.audioService.seek(time);
  }

  formatTime(seconds: number): string {
    if (!seconds || isNaN(seconds)) return '00:00.0';
    const minutes = Math.floor(seconds / 60);
    const rest = Math.floor(seconds % 60);
    const tenths = Math.floor((seconds % 1) * 10);
    return `${String(minutes).padStart(2, '0')}:${String(rest).padStart(2, '0')}.${tenths}`;
  }

  handlePlayBarMouseMove(event: MouseEvent): void {
    const container = event.currentTarget as HTMLElement;
    if (!container) return;
    const rect = container.getBoundingClientRect();
    if (rect.width <= 0) return;
    this.hoverLeft = event.clientX - rect.left;
    const ratio = Math.max(0, Math.min(1, this.hoverLeft / rect.width));
    this.hoverTimeText = this.formatTime(ratio * (this.audioService.duration() || 0));
  }
}
