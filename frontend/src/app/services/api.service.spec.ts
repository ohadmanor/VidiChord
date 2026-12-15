import { TestBed } from '@angular/core/testing';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiService } from './api.service';

describe('ApiService', () => {
  let api: ApiService;

  beforeEach(() => {
    TestBed.configureTestingModule({});
    api = TestBed.inject(ApiService);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('uploads audio files via FormData without forcing application/json', async () => {
    const fetchSpy = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({ song_id: 'A - B [1]', title: 'B', artist: 'A', duration: 3.5, job: { job_id: 'j1', song_id: 'A - B [1]', state: 'queued', stage: 0, stage_label: '', message: '', percent: 0, error: '', options: [], updated_at: '', version: 0 } }),
        { status: 201, headers: { 'Content-Type': 'application/json' } }
      )
    );
    vi.stubGlobal('fetch', fetchSpy);

    const file = new File([new Uint8Array([1, 2, 3])], 'Band - Song.wav', { type: 'audio/wav' });
    const created = await api.uploadSong(file, { language: 'en', review: true });

    expect(created.song_id).toBe('A - B [1]');
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const [url, init] = fetchSpy.mock.calls[0] as [string, RequestInit];
    expect(url).toContain('/api/songs/upload');
    expect(init.body).toBeInstanceOf(FormData);
    const headers = init.headers as Record<string, string>;
    expect(headers['Content-Type']).toBeUndefined();
  });

  it('fetches waveform peaks from /api/songs/{id}/peaks', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ bins: 64, duration: 10, peaks: [0.2, 0.8] }), { status: 200 })
      )
    );
    const res = await api.getPeaks('Artist - Song [1]', 64);
    expect(res.bins).toBe(64);
    expect(res.peaks).toEqual([0.2, 0.8]);
  });

  it('ignores malformed SSE payloads and finishes on valid terminal events', () => {
    class MockEventSource {
      onmessage: ((e: MessageEvent) => void) | null = null;
      onerror: ((e: Event) => void) | null = null;
      close = vi.fn();
      constructor(public url: string) {
        MockEventSource.latest = this;
      }
      static latest: MockEventSource | null = null;
    }
    vi.stubGlobal('EventSource', MockEventSource as any);

    const updates: number[] = [];
    const done: string[] = [];
    const stop = api.watchJob(
      'job1',
      (j) => updates.push(j.version),
      (j) => done.push(j.state)
    );

    const src = MockEventSource.latest!;
    expect(() => src.onmessage?.({ data: '{bad-json' } as MessageEvent)).not.toThrow();
    src.onmessage?.({
      data: JSON.stringify({
        job_id: 'job1', song_id: 's1', state: 'done', stage: 4, stage_label: 'Sheet',
        message: 'Done', percent: 100, error: '', options: [], updated_at: '', version: 5,
      }),
    } as MessageEvent);

    expect(updates).toEqual([5]);
    expect(done).toEqual(['done']);
    expect(src.close).toHaveBeenCalled();
    stop();
  });
});
