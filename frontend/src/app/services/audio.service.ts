import { Injectable, NgZone, OnDestroy, inject, signal } from '@angular/core';
import { STEM_NAMES, StemName } from '../models/artifacts';

/**
 * Playback, in one of two modes.
 *
 * Without stems it is a plain `<audio>` element streaming the mix, which is
 * what it has always been. With them it is a Web Audio graph - one decoded
 * buffer per stem, each through its own gain - so the four parts can be
 * balanced against each other while the song plays.
 *
 * Four `<audio>` elements would have been far less work, and they drift:
 * nothing keeps their clocks together, and a few tens of milliseconds between
 * the bass and the drums is exactly what a musician hears first. Buffers
 * started against one audio clock cannot drift at all.
 *
 * The public surface is the same in both modes, so everything that plays,
 * seeks or reads the time is unaware of which one is running.
 */

/** Decode at this rate rather than 44.1 kHz: half the memory, no audible cost. */
const MIXER_SAMPLE_RATE = 32000;

/** How the faders sit for each named preset. */
const PRESETS: Record<string, Partial<Record<StemName, number>>> = {
  'Full mix': { vocals: 1, drums: 1, bass: 1, other: 1 },
  'No vocals': { vocals: 0, drums: 1, bass: 1, other: 1 },
  'Vocals only': { vocals: 1, drums: 0, bass: 0, other: 0 },
  'Rhythm section': { vocals: 0, drums: 1, bass: 1, other: 0 },
};

export type MixerLevels = Record<StemName, number>;

function fullMix(): MixerLevels {
  return { vocals: 1, drums: 1, bass: 1, other: 1 };
}

@Injectable({
  providedIn: 'root'
})
export class AudioService implements OnDestroy {
  private readonly zone = inject(NgZone);
  private audio = new Audio();

  // Expose state as Signals
  public isPlaying = signal<boolean>(false);
  public currentTime = signal<number>(0);
  public duration = signal<number>(0);
  public volume = signal<number>(0.8);
  public playbackRate = signal<number>(1.0);
  public currentTrackPath = signal<string>('');
  public loadError = signal<string>('');
  public loopRange = signal<{ start: number; end: number; label: string } | null>(null);

  /** True once the stems are decoded and the faders are live. */
  public mixing = signal<boolean>(false);
  /** True while the stems are being fetched and decoded. */
  public loadingStems = signal<boolean>(false);
  public stemError = signal<string>('');
  public levels = signal<MixerLevels>(fullMix());
  public muted = signal<StemName[]>([]);
  public soloed = signal<StemName[]>([]);

  private listeners: { name: string; handler: any }[] = [];

  // --- the mixer graph -----------------------------------------------------
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private buffers = new Map<StemName, AudioBuffer>();
  private gains = new Map<StemName, GainNode>();
  private sources = new Map<StemName, AudioBufferSourceNode>();
  /** Context time playback started at, and the track position it started from. */
  private startedAt = 0;
  private startOffset = 0;
  private lastUiSync = -1;
  private frame = 0;
  /** Bumped on every load, so a slow decode cannot land on a later song. */
  private loadToken = 0;
  private stemAbort: AbortController | null = null;

  constructor() {
    this.audio.volume = this.volume();

    // Register audio event listeners
    this.addListener('timeupdate', () => {
      if (this.mixing()) return;
      const now = this.audio.currentTime;
      const loop = this.loopRange();
      if (loop && this.isPlaying() && now >= loop.end) {
        this.seek(loop.start);
        return;
      }
      this.currentTime.set(now);
    });

    this.addListener('loadedmetadata', () => {
      if (this.mixing()) return;
      const dur = Number.isFinite(this.audio.duration) ? this.audio.duration : 0;
      this.duration.set(dur);
      this.audio.playbackRate = this.playbackRate();
    });

    this.addListener('error', () => {
      if (!this.currentTrackPath()) return;
      this.isPlaying.set(false);
      this.loadError.set('Audio could not be loaded for this song.');
    });

    this.addListener('ended', () => {
      const loop = this.loopRange();
      if (loop) {
        this.seek(loop.start);
        this.play();
        return;
      }
      this.isPlaying.set(false);
      this.currentTime.set(0);
    });

    this.addListener('pause', () => {
      if (!this.mixing()) this.isPlaying.set(false);
    });

    this.addListener('play', () => {
      if (!this.mixing()) this.isPlaying.set(true);
    });
  }

  private addListener(event: string, handler: any) {
    this.audio.addEventListener(event, handler);
    this.listeners.push({ name: event, handler });
  }

  /**
   * Point the player at a fully-formed audio URL.
   *
   * `force` loads it again even when it is the URL already set: one asked
   * for before the audio existed got a 404, and asking again once it does is
   * the only way the player recovers.
   */
  public loadTrack(url: string, force = false) {
    if (!url || (!force && url === this.currentTrackPath())) return;
    this.teardownMixer();
    this.loadError.set('');
    this.loopRange.set(null);
    this.currentTrackPath.set(url);
    this.audio.src = url;
    this.audio.load();
    this.audio.playbackRate = this.playbackRate();
    this.isPlaying.set(false);
    this.currentTime.set(0);
    this.duration.set(0);
  }

  /** Release current audio and mixer buffers cleanly (e.g. when returning home). */
  public unload(): void {
    this.audio.pause();
    this.teardownMixer();
    this.currentTrackPath.set('');
    this.audio.removeAttribute('src');
    this.audio.load();
    this.loadError.set('');
    this.loopRange.set(null);
    this.isPlaying.set(false);
    this.currentTime.set(0);
    this.duration.set(0);
  }

  public play() {
    if (this.mixing()) {
      void this.startSources(this.currentTime());
      return;
    }
    if (!this.audio.src) return;
    this.audio.playbackRate = this.playbackRate();
    this.audio.play().then(() => {
      this.loadError.set('');
      this.isPlaying.set(true);
    }).catch(err => {
      console.error('Audio playback error:', err);
    });
  }

  public pause() {
    if (this.mixing()) {
      const at = this.positionNow();
      this.stopSources();
      this.currentTime.set(at);
      this.isPlaying.set(false);
      return;
    }
    this.audio.pause();
    this.isPlaying.set(false);
  }

  public togglePlay() {
    if (this.isPlaying()) {
      this.pause();
    } else {
      this.play();
    }
  }

  public seek(time: number) {
    if (!Number.isFinite(time)) return;
    const dur = this.duration();
    const clamped = Math.max(0, dur > 0 ? Math.min(dur, time) : time);
    if (this.mixing()) {
      const wasPlaying = this.isPlaying();
      this.stopSources();
      this.currentTime.set(clamped);
      if (wasPlaying) void this.startSources(clamped);
      return;
    }
    this.audio.currentTime = clamped;
    this.currentTime.set(clamped);
  }

  public seekRelative(offset: number) {
    this.seek((this.mixing() ? this.currentTime() : this.audio.currentTime) + offset);
  }

  public setVolume(vol: number) {
    const safeVol = Math.max(0, Math.min(1, vol));
    this.audio.volume = safeVol;
    if (this.master) this.master.gain.value = safeVol;
    this.volume.set(safeVol);
  }

  public setPlaybackRate(rate: number): void {
    const safe = Math.round(Math.max(0.5, Math.min(1.5, rate)) * 100) / 100;
    if (this.mixing() && this.isPlaying() && this.context) {
      const pos = this.positionNow();
      this.startOffset = pos;
      this.startedAt = this.context.currentTime;
      for (const source of this.sources.values()) {
        source.playbackRate.value = safe;
      }
    }
    this.playbackRate.set(safe);
    this.audio.playbackRate = safe;
  }

  public setLoop(start: number, end: number, label = 'Loop'): void {
    if (!Number.isFinite(start) || !Number.isFinite(end)) return;
    const dur = this.duration();
    const s = Math.max(0, start);
    const e = dur > 0 ? Math.min(dur, end) : end;
    if (e - s < 0.1) return;
    this.loopRange.set({ start: s, end: e, label });
  }

  public clearLoop(): void {
    this.loopRange.set(null);
  }

  // --- the mixer -----------------------------------------------------------

  /**
   * Fetch and decode a song's stems, then play them instead of the mix.
   *
   * Everything is decoded up front because that is what makes the four parts
   * inseparable in time. It costs a few hundred megabytes for a five-minute
   * song, which is why the buffers are dropped the moment another song is
   * opened.
   */
  public async loadStems(urls: Partial<Record<StemName, string>>): Promise<void> {
    const wanted = STEM_NAMES.filter((name) => !!urls[name]);
    if (!wanted.length) return;

    this.stemAbort?.abort();
    const controller = new AbortController();
    this.stemAbort = controller;
    const token = ++this.loadToken;
    this.loadingStems.set(true);
    this.stemError.set('');

    try {
      const context = this.ensureContext();
      if (context.state === 'suspended') {
        await context.resume().catch(() => undefined);
      }
      const decoded = await Promise.all(
        wanted.map(async (name) => {
          const response = await fetch(urls[name] as string, { signal: controller.signal });
          if (!response.ok) {
            throw new Error(`${name}: ${response.status} ${response.statusText}`);
          }
          const raw = await response.arrayBuffer();
          if (token !== this.loadToken || controller.signal.aborted) {
            throw new DOMException('Aborted', 'AbortError');
          }
          return [name, await context.decodeAudioData(raw)] as const;
        })
      );

      // Another song was opened while this one was decoding.
      if (token !== this.loadToken) return;

      // Carry the position over, so turning the mixer on mid-song does not
      // send the listener back to the start.
      const wasPlaying = this.isPlaying();
      const resumeFrom = this.mixing() ? this.currentTime() : this.audio.currentTime;

      // Whatever was playing has to stop before its nodes are replaced -
      // re-opening a song that is already mixing would otherwise leave the
      // old sources running and play it twice.
      this.stopSources();
      for (const gain of this.gains.values()) gain.disconnect();
      this.buffers.clear();
      this.gains.clear();
      let longest = 0;
      for (const [name, buffer] of decoded) {
        this.buffers.set(name, buffer);
        const gain = context.createGain();
        gain.connect(this.master as GainNode);
        this.gains.set(name, gain);
        longest = Math.max(longest, buffer.duration);
      }

      const resumeAt = Math.min(resumeFrom || 0, longest);
      this.audio.pause();

      this.mixing.set(true);
      this.duration.set(longest);
      this.currentTime.set(resumeAt);
      this.applyGains();
      if (wasPlaying) void this.startSources(resumeAt);
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return;
      if (token === this.loadToken) {
        this.stemError.set(error instanceof Error ? error.message : String(error));
        this.mixing.set(false);
      }
    } finally {
      if (token === this.loadToken) this.loadingStems.set(false);
    }
  }

  public setLevel(name: StemName, value: number): void {
    const level = Math.max(0, Math.min(1, value));
    this.levels.set({ ...this.levels(), [name]: level });
    this.applyGains();
  }

  public toggleMute(name: StemName): void {
    const current = this.muted();
    this.muted.set(
      current.includes(name) ? current.filter((n) => n !== name) : [...current, name]
    );
    this.applyGains();
  }

  public toggleSolo(name: StemName): void {
    const current = this.soloed();
    this.soloed.set(
      current.includes(name) ? current.filter((n) => n !== name) : [...current, name]
    );
    this.applyGains();
  }

  public presetNames(): string[] {
    return Object.keys(PRESETS);
  }

  /** Apply a named balance, clearing whatever mutes and solos were set. */
  public applyPreset(name: string): void {
    const preset = PRESETS[name];
    if (!preset) return;
    this.levels.set({ ...fullMix(), ...preset });
    this.muted.set([]);
    this.soloed.set([]);
    this.applyGains();
  }

  public activePreset(): string | null {
    if (this.muted().length || this.soloed().length) return null;
    const current = this.levels();
    for (const [name, target] of Object.entries(PRESETS)) {
      const expected = { ...fullMix(), ...target };
      if (STEM_NAMES.every((s) => Math.abs(current[s] - expected[s]) < 0.005)) {
        return name;
      }
    }
    return null;
  }

  /** The faders as they stand, for storing against a song. */
  public mixerState(): { levels: MixerLevels; muted: StemName[]; soloed: StemName[] } {
    return { levels: this.levels(), muted: this.muted(), soloed: this.soloed() };
  }

  public restoreMixerState(state: {
    levels?: Partial<MixerLevels>;
    muted?: StemName[];
    soloed?: StemName[];
  }): void {
    this.levels.set({ ...fullMix(), ...(state.levels ?? {}) });
    this.muted.set(state.muted ?? []);
    this.soloed.set(state.soloed ?? []);
    this.applyGains();
  }

  /** What a stem is actually contributing, once mutes and solos are applied. */
  public effectiveLevel(name: StemName): number {
    const soloed = this.soloed();
    if (soloed.length) return soloed.includes(name) ? this.levels()[name] : 0;
    return this.muted().includes(name) ? 0 : this.levels()[name];
  }

  private applyGains(): void {
    const context = this.context;
    for (const [name, gain] of this.gains) {
      const target = this.effectiveLevel(name);
      // A short ramp rather than a jump: an instant gain change on a playing
      // buffer is an audible click.
      if (context) {
        gain.gain.setTargetAtTime(target, context.currentTime, 0.01);
      } else {
        gain.gain.value = target;
      }
    }
  }

  private ensureContext(): AudioContext {
    if (!this.context) {
      try {
        this.context = new AudioContext({ sampleRate: MIXER_SAMPLE_RATE });
      } catch {
        // Some devices refuse a rate; the default one works just as well, it
        // only costs more memory.
        this.context = new AudioContext();
      }
      this.master = this.context.createGain();
      this.master.gain.value = this.volume();
      this.master.connect(this.context.destination);
    }
    return this.context;
  }

  /** Where the playhead is right now, from the audio clock rather than a timer. */
  private positionNow(): number {
    if (!this.context || !this.isPlaying()) return this.currentTime();
    // Sources are started a moment in the future, so until that moment
    // arrives the elapsed time is negative. Clamped, rather than shown.
    return Math.max(
      0,
      Math.min(
        this.duration(),
        this.startOffset + Math.max(0, this.context.currentTime - this.startedAt) * this.playbackRate()
      )
    );
  }

  private async startSources(from: number): Promise<void> {
    const context = this.ensureContext();
    if (!this.buffers.size) return;
    if (context.state === 'suspended') {
      await context.resume().catch(() => undefined);
    }
    const token = this.loadToken;
    this.stopSources();
    if (token !== this.loadToken) return;

    const offset = Math.max(0, Math.min(from, this.duration()));
    const rate = this.playbackRate();
    // Created on every start because a buffer source is single-use: once it
    // has been started it can never be started again.
    for (const [name, buffer] of this.buffers) {
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.playbackRate.value = rate;
      source.connect(this.gains.get(name) as GainNode);
      this.sources.set(name, source);
    }

    const when = context.currentTime + 0.02;
    for (const source of this.sources.values()) {
      source.start(when, offset);
    }
    this.startedAt = when;
    this.startOffset = offset;
    this.lastUiSync = offset;
    this.isPlaying.set(true);
    this.zone.runOutsideAngular(() => {
      this.frame = requestAnimationFrame(this.tick);
    });
  }

  private stopSources(): void {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    for (const source of this.sources.values()) {
      try {
        source.stop();
      } catch {
        // Already finished; nothing to stop.
      }
      source.disconnect();
    }
    this.sources.clear();
  }

  /**
   * Follow the audio clock on every frame.
   *
   * The `<audio>` element reports its position about four times a second,
   * which is what made the chord highlighting lurch. Updating outside NgZone
   * avoids full-tree checks at 60 fps while keeping UI highlights smooth.
   */
  private tick = (): void => {
    if (!this.isPlaying() || !this.context) return;
    const at = this.positionNow();
    const loop = this.loopRange();
    if (loop && at >= loop.end) {
      this.zone.run(() => {
        void this.startSources(loop.start);
      });
      return;
    }
    if (at >= this.duration() - 0.005) {
      this.zone.run(() => {
        if (loop) {
          void this.startSources(loop.start);
        } else {
          this.stopSources();
          this.isPlaying.set(false);
          this.currentTime.set(0);
        }
      });
      return;
    }
    if (Math.abs(at - this.lastUiSync) >= 0.04) {
      this.lastUiSync = at;
      this.zone.run(() => this.currentTime.set(at));
    }
    this.frame = requestAnimationFrame(this.tick);
  };

  private teardownMixer(): void {
    this.stemAbort?.abort();
    this.stemAbort = null;
    this.loadToken++;
    this.stopSources();
    for (const gain of this.gains.values()) gain.disconnect();
    this.gains.clear();
    // Hundreds of megabytes of decoded audio; letting go of it is the point.
    this.buffers.clear();
    this.mixing.set(false);
    this.loadingStems.set(false);
    this.stemError.set('');
  }

  ngOnDestroy() {
    this.audio.pause();
    this.teardownMixer();
    void this.context?.close();
    this.context = null;
    this.listeners.forEach(l => {
      this.audio.removeEventListener(l.name, l.handler);
    });
  }
}
