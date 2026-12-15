import { NgZone, provideZoneChangeDetection } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppComponent } from './app.component';
import { Job, SongSummary } from './models/artifacts';
import { ApiService } from './services/api.service';

describe('AppComponent (Angular 22 async reactivity)', () => {
  let fixture: ComponentFixture<AppComponent>;
  let component: AppComponent;
  let zone: NgZone;
  let apiMock: Record<string, any>;

  const sampleSongs: SongSummary[] = [
    {
      song_id: 'Artist - Track [abc123]',
      title: 'Track',
      artist: 'Artist',
      language: 'en',
      updated_at: '2026-12-07T18:00:00Z',
      has_audio: true,
      has_stems: false,
      stages: { audio: 'done', stems: 'done', lyrics: 'done', chords: 'done', sheet: 'done' },
    },
  ];

  beforeEach(async () => {
    vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {});
    vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});

    apiMock = {
      getConfig: vi.fn().mockResolvedValue({
        library_dir: 'songs',
        sheets_dir: '',
        cookies_file: '',
        cookies_browser: '',
        stems_enabled: true,
        stems_model: 'htdemucs',
      }),
      listSongs: vi.fn().mockResolvedValue(sampleSongs),
      createFromYoutube: vi.fn(),
      watchJob: vi.fn(),
      putLyrics: vi.fn().mockResolvedValue({ status: 'ok' }),
      putChords: vi.fn().mockResolvedValue({ status: 'ok' }),
      syncSheet: vi.fn().mockResolvedValue({
        title: 'Track',
        artist: 'Artist',
        key: 'C major',
        bpm: 120,
        is_rtl: false,
        blocks: [{ type: 'lyric', chord_line: 'C', text: 'hello', start: 0, end: 2, line_index: 0, starts_section: true }],
      }),
      audioUrl: vi.fn((id: string) => `/api/songs/${encodeURIComponent(id)}/audio`),
      getPeaks: vi.fn().mockResolvedValue({ bins: 64, duration: 10, peaks: [0.5] }),
      getStems: vi.fn().mockResolvedValue(null),
      getSong: vi.fn().mockResolvedValue({
        ...sampleSongs[0],
        manifest: { song_id: sampleSongs[0].song_id, title: 'Track', artist: 'Artist', language: 'en', created_at: '', updated_at: '', stages: {} },
        job: null,
      }),
      getLyrics: vi.fn().mockResolvedValue({
        title: 'Track', artist: 'Artist', language: 'en', source: 'lrclib',
        sections: [{ index: 0, name: 'Verse', kind: 'verse', line_start: 0, line_end: 0 }],
        lines: [{ index: 0, section_index: 0, time: 0, end: 2, text: 'hello', words: [] }],
      }),
      getChords: vi.fn().mockResolvedValue({
        bpm: 120, time_signature: 4, key: 'C major', pickup_beats: 0, downbeats_tracked: true,
        bars: [{ index: 1, start: 0, end: 2, beats: [{ index: 0, beat_in_bar: 1, start: 0, end: 2, chord: 'C', sources: {} }] }],
      }),
      getSheet: vi.fn().mockResolvedValue(null),
    };

    await TestBed.configureTestingModule({
      imports: [AppComponent],
      providers: [
        provideZoneChangeDetection({ eventCoalescing: true }),
        { provide: ApiService, useValue: apiMock },
      ],
    }).compileComponents();

    zone = TestBed.inject(NgZone);
    fixture = TestBed.createComponent(AppComponent);
    component = fixture.componentInstance;
    fixture.autoDetectChanges();
    await fixture.whenStable();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('compiles AppComponent as Eager rather than Angular 22 default OnPush', () => {
    expect((AppComponent as any).ɵcmp.onPush).toBe(false);
    expect(fixture.nativeElement.textContent).toContain('Open library (1)');
  });

  it('updates live YouTube progress steps via watchJob without stalling on lookup', async () => {
    let onProgress!: (job: Job) => void;
    apiMock['watchJob'].mockImplementation((_id: string, prog: (j: Job) => void) => {
      onProgress = prog;
      return () => {};
    });
    apiMock['createFromYoutube'].mockResolvedValue({
      song_id: 'Artist - Track [abc123]',
      title: 'Track',
      artist: 'Artist',
      duration: 180,
      job: {
        job_id: 'job1',
        song_id: 'Artist - Track [abc123]',
        state: 'running',
        stage: 1,
        stage_label: 'Audio',
        message: '[download] 50.0% of 4.0MiB at 2.0MiB/s ETA 00:02',
        percent: 45,
        error: '',
        options: [],
        updated_at: '',
        version: 1,
        steps: [
          { stage: 1, label: 'Audio', state: 'running', percent: 45, message: '[download] 50.0% of 4.0MiB at 2.0MiB/s ETA 00:02', elapsed: 1.0 },
          { stage: 5, label: 'Stems', state: 'pending', percent: null, message: '', elapsed: null },
        ],
      },
    });

    await zone.run(async () => {
      component.youtubeUrl = 'https://www.youtube.com/watch?v=Ls4giJ64hr8';
      await component.startFromYoutube();
    });
    await new Promise((r) => setTimeout(r, 20));

    expect(fixture.nativeElement.textContent).toContain('Downloading 4.0 MB');

    zone.run(() => {
      onProgress({
        job_id: 'job1',
        song_id: 'Artist - Track [abc123]',
        state: 'running',
        stage: 5,
        stage_label: 'Stems',
        message: 'Separating stems...',
        percent: 60,
        error: '',
        options: [],
        updated_at: '',
        version: 2,
        steps: [
          { stage: 1, label: 'Audio', state: 'done', percent: 100, message: 'Audio ready.', elapsed: 3.0 },
          { stage: 5, label: 'Stems', state: 'running', percent: 60, message: 'Separating stems...', elapsed: 12.0 },
        ],
      });
    });
    await new Promise((r) => setTimeout(r, 20));
    expect(fixture.nativeElement.textContent).toContain('Separating vocals, drums, bass and the rest');
    component.dismissRun();
  });

  it('closes sync overlay and opens sheet view once sync completes without user click', async () => {
    await zone.run(() => component.loadSong('Artist - Track [abc123]'));
    await fixture.whenStable();
    expect(component.view).toBe('review');

    await zone.run(() => component.sync());
    await fixture.whenStable();

    expect(component.syncRun).toBeNull();
    expect(component.view).toBe('sheet');
    expect(fixture.nativeElement.textContent).toContain('Song sheet');
  });
});
