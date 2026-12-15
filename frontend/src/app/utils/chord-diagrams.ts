import { NO_CHORD } from '../models/artifacts';
import { normalizePitchClass, parseChord, pitchClassName } from './chords';

export interface GuitarVoicing {
  chord: string;
  baseFret: number;
  /** Standard tuning E2 A2 D3 G3 B3 E4. `-1` muted, `0` open, `>0` fret offset or absolute fret. */
  frets: [number, number, number, number, number, number];
  fingers?: [number, number, number, number, number, number];
}

export interface PianoVoicing {
  chord: string;
  /** Semitone offsets `0..23` from C4 (`0` = C4, `12` = C5). */
  notes: number[];
  labels: string[];
}

const OPEN_GUITAR_VOICINGS: Record<string, { frets: [number, number, number, number, number, number]; fingers?: [number, number, number, number, number, number] }> = {
  'C':     { frets: [-1, 3, 2, 0, 1, 0], fingers: [0, 3, 2, 0, 1, 0] },
  'Cmaj7': { frets: [-1, 3, 2, 0, 0, 0], fingers: [0, 3, 2, 0, 0, 0] },
  'C7':    { frets: [-1, 3, 2, 3, 1, 0], fingers: [0, 3, 2, 4, 1, 0] },
  'Cadd9': { frets: [-1, 3, 2, 0, 3, 0], fingers: [0, 2, 1, 0, 3, 0] },
  'D':     { frets: [-1, -1, 0, 2, 3, 2], fingers: [0, 0, 0, 1, 3, 2] },
  'Dm':    { frets: [-1, -1, 0, 2, 3, 1], fingers: [0, 0, 0, 2, 3, 1] },
  'D7':    { frets: [-1, -1, 0, 2, 1, 2], fingers: [0, 0, 0, 2, 1, 3] },
  'Dm7':   { frets: [-1, -1, 0, 2, 1, 1], fingers: [0, 0, 0, 2, 1, 1] },
  'Dmaj7': { frets: [-1, -1, 0, 2, 2, 2], fingers: [0, 0, 0, 1, 1, 1] },
  'Dsus2': { frets: [-1, -1, 0, 2, 3, 0], fingers: [0, 0, 0, 1, 3, 0] },
  'Dsus4': { frets: [-1, -1, 0, 2, 3, 3], fingers: [0, 0, 0, 1, 2, 3] },
  'E':     { frets: [0, 2, 2, 1, 0, 0], fingers: [0, 2, 3, 1, 0, 0] },
  'Em':    { frets: [0, 2, 2, 0, 0, 0], fingers: [0, 2, 3, 0, 0, 0] },
  'E7':    { frets: [0, 2, 0, 1, 0, 0], fingers: [0, 2, 0, 1, 0, 0] },
  'Em7':   { frets: [0, 2, 2, 0, 3, 0], fingers: [0, 1, 2, 0, 3, 0] },
  'Emaj7': { frets: [0, 2, 1, 1, 0, 0], fingers: [0, 3, 1, 2, 0, 0] },
  'Esus4': { frets: [0, 2, 2, 2, 0, 0], fingers: [0, 2, 3, 4, 0, 0] },
  'F':     { frets: [1, 3, 3, 2, 1, 1], fingers: [1, 3, 4, 2, 1, 1] },
  'Fmaj7': { frets: [-1, -1, 3, 2, 1, 0], fingers: [0, 0, 3, 2, 1, 0] },
  'G':     { frets: [3, 2, 0, 0, 0, 3], fingers: [2, 1, 0, 0, 0, 3] },
  'G7':    { frets: [3, 2, 0, 0, 0, 1], fingers: [3, 2, 0, 0, 0, 1] },
  'Gmaj7': { frets: [3, 2, 0, 0, 0, 2], fingers: [3, 2, 0, 0, 0, 1] },
  'A':     { frets: [-1, 0, 2, 2, 2, 0], fingers: [0, 0, 1, 2, 3, 0] },
  'Am':    { frets: [-1, 0, 2, 2, 1, 0], fingers: [0, 0, 2, 3, 1, 0] },
  'A7':    { frets: [-1, 0, 2, 0, 2, 0], fingers: [0, 0, 2, 0, 3, 0] },
  'Am7':   { frets: [-1, 0, 2, 0, 1, 0], fingers: [0, 0, 2, 0, 1, 0] },
  'Amaj7': { frets: [-1, 0, 2, 1, 2, 0], fingers: [0, 0, 2, 1, 3, 0] },
  'Asus2': { frets: [-1, 0, 2, 2, 0, 0], fingers: [0, 0, 1, 2, 0, 0] },
  'Asus4': { frets: [-1, 0, 2, 2, 3, 0], fingers: [0, 0, 1, 2, 3, 0] },
  'B7':    { frets: [-1, 2, 1, 2, 0, 2], fingers: [0, 2, 1, 3, 0, 4] },
};

const E_SHAPES: Record<string, [number, number, number, number, number, number]> = {
  '':      [0, 2, 2, 1, 0, 0],
  'm':     [0, 2, 2, 0, 0, 0],
  '7':     [0, 2, 0, 1, 0, 0],
  'm7':    [0, 2, 0, 0, 0, 0],
  'maj7':  [0, 2, 1, 1, 0, 0],
  'sus4':  [0, 2, 2, 2, 0, 0],
};

const A_SHAPES: Record<string, [number, number, number, number, number, number]> = {
  '':      [-1, 0, 2, 2, 2, 0],
  'm':     [-1, 0, 2, 2, 1, 0],
  '7':     [-1, 0, 2, 0, 2, 0],
  'm7':    [-1, 0, 2, 0, 1, 0],
  'maj7':  [-1, 0, 2, 1, 2, 0],
  'sus2':  [-1, 0, 2, 2, 0, 0],
  'sus4':  [-1, 0, 2, 2, 3, 0],
  'dim':   [-1, 0, 1, 2, 1, -1],
  'm7b5':  [-1, 0, 1, 0, 1, -1],
  'aug':   [-1, 0, 3, 2, 2, -1],
};

function toCanonicalRoot(pc: number): string {
  const flatBias = new Set([1, 3, 8, 10]); // Db/C#, Eb, Ab, Bb -> use common guitar lookup
  if (pc === 1) return 'C#';
  if (pc === 6) return 'F#';
  return pitchClassName(pc, flatBias.has(pc));
}

function finalizeFrets(raw: [number, number, number, number, number, number]): GuitarVoicing['baseFret'] {
  const played = raw.filter((f) => f > 0);
  if (played.length === 0) return 1;
  const max = Math.max(...played);
  const min = Math.min(...played);
  return max <= 4 ? 1 : min;
}

export function lookupGuitarVoicing(chord: string): GuitarVoicing | null {
  const parsed = parseChord(chord);
  if (!parsed) return null;

  const qNorm = parsed.quality.replace(/add/i, 'add').replace(/min/i, 'm');
  const openKey = `${pitchClassName(parsed.pc, parsed.root.includes('b'))}${qNorm}`;
  const canonicalOpenKey = `${toCanonicalRoot(parsed.pc)}${qNorm}`;
  const direct = OPEN_GUITAR_VOICINGS[openKey] ?? OPEN_GUITAR_VOICINGS[canonicalOpenKey];
  if (direct) {
    return {
      chord,
      baseFret: finalizeFrets(direct.frets),
      frets: [...direct.frets] as [number, number, number, number, number, number],
      fingers: direct.fingers,
    };
  }

  // Fallback quality key supported by moveable E- or A-shape templates.
  const qKey = qNorm in A_SHAPES ? qNorm : (qNorm.startsWith('m') && !qNorm.startsWith('maj') ? 'm' : '');
  const eRootFret = (parsed.pc - 4 + 12) % 12; // E = 4
  const aRootFret = (parsed.pc - 9 + 12) % 12; // A = 9

  let rawFrets: [number, number, number, number, number, number];
  if (qKey in E_SHAPES && (eRootFret <= aRootFret || !(qKey in A_SHAPES)) && eRootFret > 0) {
    const template = E_SHAPES[qKey];
    rawFrets = template.map((f) => (f < 0 ? -1 : f + eRootFret)) as [number, number, number, number, number, number];
  } else {
    const fret = aRootFret === 0 ? 0 : aRootFret;
    const template = A_SHAPES[qKey] ?? A_SHAPES[''];
    rawFrets = template.map((f) => (f < 0 ? -1 : f + fret)) as [number, number, number, number, number, number];
  }

  return {
    chord,
    baseFret: finalizeFrets(rawFrets),
    frets: rawFrets,
  };
}

function chordIntervals(quality: string): number[] {
  const q = quality.toLowerCase();
  if (q === 'dim' || q === 'dim7') return q === 'dim7' ? [0, 3, 6, 9] : [0, 3, 6];
  if (q === 'm7b5') return [0, 3, 6, 10];
  if (q === 'aug' || q === '+') return [0, 4, 8];
  if (q === 'sus2') return [0, 2, 7];
  if (q === 'sus4' || q === 'sus') return [0, 5, 7];
  if (q === '7sus4') return [0, 5, 7, 10];
  if (q === '5') return [0, 7];
  if (q === 'add9') return [0, 4, 7, 14];
  if (q === 'madd9') return [0, 3, 7, 14];
  if (q === 'm') return [0, 3, 7];
  if (q === 'm7') return [0, 3, 7, 10];
  if (q === 'mmaj7') return [0, 3, 7, 11];
  if (q === 'm6') return [0, 3, 7, 9];
  if (q === 'maj7') return [0, 4, 7, 11];
  if (q === '7') return [0, 4, 7, 10];
  if (q === '6') return [0, 4, 7, 9];
  if (q === '9') return [0, 4, 7, 10, 14];
  return [0, 4, 7];
}

export function lookupPianoNotes(chord: string): PianoVoicing | null {
  if (!chord || chord === NO_CHORD) return null;
  const parsed = parseChord(chord);
  if (!parsed) return null;
  const useFlats = parsed.root.includes('b');
  const intervals = chordIntervals(parsed.quality);
  const notes = intervals.map((semi) => parsed.pc + semi).filter((n) => n < 24);
  if (parsed.bassPc !== null && parsed.bassPc !== parsed.pc) {
    notes.unshift(parsed.bassPc);
  }
  const uniqueNotes = [...new Set(notes)].sort((a, b) => a - b);
  const labels = uniqueNotes.map((n) => pitchClassName(n % 12, useFlats));
  return { chord, notes: uniqueNotes, labels };
}

export function uniqueSongChords(chords: string[]): string[] {
  const seen = new Set<string>();
  const list: string[] = [];
  for (const c of chords) {
    const trimmed = (c ?? '').trim();
    if (!trimmed || trimmed === NO_CHORD || trimmed === '-') continue;
    if (seen.has(trimmed)) continue;
    if (normalizePitchClass(parseChord(trimmed)?.root ?? '') === null) continue;
    seen.add(trimmed);
    list.push(trimmed);
  }
  return list;
}
