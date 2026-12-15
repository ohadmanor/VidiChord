import { describe, expect, it } from 'vitest';
import {
  blankStep,
  formatClock,
  liveDetail,
  sheetSummary,
  stepsFromJob,
} from './run-progress.model';

describe('run-progress model helpers', () => {
  it('formats elapsed durations cleanly', () => {
    expect(formatClock(0)).toBe('0:00');
    expect(formatClock(65000)).toBe('1:05');
  });

  it('rewords backend yt-dlp and transcription noise into plain language', () => {
    expect(liveDetail(1, '[download]  42.3% of ~12.4MiB at 2.1MiB/s ETA 00:04')).toBe('Downloading 12.4 MB · about 0:04 left');
    expect(liveDetail(2, 'Transcribing audio... (0:29 done)')).toContain('0:29');
  });

  it('summarises sheets and maps job steps stably', () => {
    expect(
      sheetSummary({
        title: 'T',
        artist: 'A',
        key: 'C',
        bpm: 120,
        is_rtl: false,
        blocks: [
          { type: 'lyric', chord_line: 'C', text: 'line', start: 0, end: 2, line_index: 0, starts_section: true },
          { type: 'instrumental', kind: 'intro', text: '// C //', start: 2, end: 4, bar_indices: [1], starts_section: true },
        ],
      })
    ).toBe('1 lines with chords, 1 instrumental passages');

    const prev = [blankStep('stage-1'), blankStep('stage-2')];
    const next = stepsFromJob(
      {
        job_id: 'j1',
        song_id: 's1',
        state: 'running',
        stage: 2,
        stage_label: 'Lyrics',
        message: 'Running',
        percent: 50,
        error: '',
        options: [],
        updated_at: '',
        version: 1,
        steps: [
          { stage: 1, label: 'Audio', state: 'done', percent: 100, message: 'Audio ready.', elapsed: 1.2 },
          { stage: 2, label: 'Lyrics', state: 'running', percent: 45, message: 'Searching LRClib', elapsed: 0.5 },
        ],
      },
      prev
    );
    expect(next[0].state).toBe('done');
    expect(next[1].state).toBe('running');
    expect(next[1].percent).toBe(45);
  });
});
