import { describe, expect, it } from 'vitest';
import { Bar, Beat, NO_CHORD, SheetDoc } from '../models/artifacts';
import {
  beatConfidence,
  displayChord,
  findWeakestBar,
  isDiatonicToKey,
  prefersFlatsForKey,
  renderChordPro,
  renderSheetText,
  transposeChord,
  transposeChordRow,
  transposeKey,
} from './chords';

function beat(index: number, chord: string, sources: Record<string, string> = {}): Beat {
  return {
    index,
    beat_in_bar: (index % 4) + 1,
    start: index * 0.5,
    end: (index + 1) * 0.5,
    chord,
    sources,
  };
}

describe('chord transposition & diagnostics utils', () => {
  it('transposes simple, slash, and parenthesized chords cleanly', () => {
    expect(transposeChord('C', 2)).toBe('D');
    expect(transposeChord('Am7/G', 2)).toBe('Bm7/A');
    expect(transposeChord('(C)', 5, true)).toBe('(F)');
    expect(transposeChord('Bb', 2, true)).toBe('C');
    expect(transposeChord(NO_CHORD, 3)).toBe(NO_CHORD);
  });

  it('computes net shift with capo and key spelling preference', () => {
    expect(displayChord('D', 0, 2)).toBe('C');
    expect(displayChord('C', 2, 2)).toBe('C');
    expect(prefersFlatsForKey('Bb major')).toBe(true);
    expect(prefersFlatsForKey('D major')).toBe(false);
    expect(transposeKey('A minor', 2)).toBe('B minor');
  });

  it('transposes aligned chord rows while preserving separation', () => {
    const out = transposeChordRow('C        G    Am', 2);
    expect(out.trim()).toBe('D        A    Bm');
  });

  it('scores beat confidence from engine agreement', () => {
    expect(beatConfidence(beat(0, 'Am', { madmom: 'Am', librosa: 'Am', essentia: 'C' }))).toBe('high');
    expect(beatConfidence(beat(1, 'Am', { madmom: 'Am', librosa: 'C', essentia: 'F' }))).toBe('medium');
    expect(beatConfidence(beat(2, 'Am', { madmom: 'C', librosa: 'G', essentia: 'F' }))).toBe('low');
  });

  it('identifies diatonic vs rare-in-key chords', () => {
    expect(isDiatonicToKey('Am', 'C major')).toBe(true);
    expect(isDiatonicToKey('G7', 'C major')).toBe(true);
    expect(isDiatonicToKey('E7', 'A minor')).toBe(true);
    expect(isDiatonicToKey('F#m', 'C major')).toBe(false);
    expect(isDiatonicToKey(NO_CHORD, 'C major')).toBe(true);
  });

  it('finds the weakest bar for practice mode', () => {
    const bars: Bar[] = [
      {
        index: 1,
        start: 0,
        end: 2,
        beats: [0, 1, 2, 3].map((i) => beat(i, 'C', { madmom: 'C', librosa: 'C', essentia: 'C' })),
      },
      {
        index: 2,
        start: 2,
        end: 4,
        beats: [
          beat(4, 'F#m', { madmom: 'C', librosa: 'A', essentia: 'F' }),
          beat(5, 'F#m', { madmom: 'C', librosa: 'A', essentia: 'F' }),
          beat(6, 'G', { madmom: 'G', librosa: 'G', essentia: 'G' }),
          beat(7, 'G', { madmom: 'G', librosa: 'G', essentia: 'G' }),
        ],
      },
    ];
    expect(findWeakestBar(bars, 'C major')).toBe(2);
  });

  it('renders transposed plain text and ChordPro sheets', () => {
    const sheet: SheetDoc = {
      title: 'Sample',
      artist: 'Artist',
      key: 'C major',
      bpm: 120,
      is_rtl: false,
      blocks: [
        { type: 'instrumental', kind: 'intro', text: '// C / G //', start: 0, end: 2, bar_indices: [1, 2], starts_section: true },
        { type: 'lyric', chord_line: 'C      G', text: 'Hello world', start: 2, end: 4, line_index: 0, starts_section: true },
      ],
    };

    const txt = renderSheetText(sheet, 2, 0);
    expect(txt).toContain('Key: D major');
    expect(txt).toContain('// D / A //');
    expect(txt).toContain('D      A');

    const cho = renderChordPro(sheet, 2, 0);
    expect(cho).toContain('{title: Sample}');
    expect(cho).toContain('{key: D major}');
    expect(cho).toContain('[D]Hello w[A]orld');
  });
});
