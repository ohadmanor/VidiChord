import { describe, expect, it } from 'vitest';
import { NO_CHORD } from '../models/artifacts';
import { lookupGuitarVoicing, lookupPianoNotes, uniqueSongChords } from './chord-diagrams';

describe('chord-diagrams utils', () => {
  it('resolves open and moveable guitar chord voicings', () => {
    const c = lookupGuitarVoicing('C');
    expect(c).not.toBeNull();
    expect(c!.frets).toEqual([-1, 3, 2, 0, 1, 0]);
    expect(c!.baseFret).toBe(1);

    const bbm = lookupGuitarVoicing('Bbm');
    expect(bbm).not.toBeNull();
    expect(bbm!.frets.length).toBe(6);
    expect(bbm!.frets.some((f) => f > 0)).toBe(true);

    expect(lookupGuitarVoicing(NO_CHORD)).toBeNull();
  });

  it('builds piano key offsets and filters unique playable chords', () => {
    const cmaj7 = lookupPianoNotes('Cmaj7');
    expect(cmaj7).not.toBeNull();
    expect(cmaj7!.notes).toEqual([0, 4, 7, 11]);
    expect(cmaj7!.labels).toEqual(['C', 'E', 'G', 'B']);

    expect(uniqueSongChords(['C', NO_CHORD, 'G', 'C', '-', 'Am'])).toEqual(['C', 'G', 'Am']);
  });
});
