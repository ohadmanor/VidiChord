import { Bar, Beat, NO_CHORD, SheetDoc, SourceDoc } from '../models/artifacts';

export const SHARP_NOTES = [
  'C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B',
] as const;

export const FLAT_NOTES = [
  'C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B',
] as const;

const NOTE_TO_PC: Record<string, number> = {
  C: 0, 'B#': 0,
  'C#': 1, Db: 1,
  D: 2,
  'D#': 3, Eb: 3,
  E: 4, Fb: 4,
  F: 5, 'E#': 5,
  'F#': 6, Gb: 6,
  G: 7,
  'G#': 8, Ab: 8,
  A: 9,
  'A#': 10, Bb: 10,
  B: 11, Cb: 11,
};

const CHORD_RE = /^([A-G](?:#|b)?)([^/]*?)(?:\/([A-G](?:#|b)?))?$/;
const KEY_RE = /^([A-G](?:#|b)?)\s*(major|minor|maj|min|m)?$/i;
const FLAT_KEY_PCS = new Set([5, 10, 3, 8, 1, 6]); // F, Bb, Eb, Ab, Db, Gb major equivalents

export interface ParsedChord {
  root: string;
  pc: number;
  quality: string;
  bass: string;
  bassPc: number | null;
}

export function normalizePitchClass(note: string): number | null {
  if (!note) return null;
  const normalized = note[0].toUpperCase() + note.slice(1);
  return NOTE_TO_PC[normalized] ?? null;
}

export function parseChord(raw: string): ParsedChord | null {
  const trimmed = (raw ?? '').trim();
  if (!trimmed || trimmed === NO_CHORD || trimmed === '-') return null;
  const unwrapped = trimmed.startsWith('(') && trimmed.endsWith(')')
    ? trimmed.slice(1, -1).trim()
    : trimmed;
  const match = CHORD_RE.exec(unwrapped);
  if (!match) return null;
  const root = match[1];
  const pc = normalizePitchClass(root);
  if (pc === null) return null;
  const quality = match[2] ?? '';
  const bass = match[3] ?? '';
  const bassPc = bass ? normalizePitchClass(bass) : null;
  if (bass && bassPc === null) return null;
  return { root, pc, quality, bass, bassPc };
}

export function pitchClassName(pc: number, preferFlats: boolean): string {
  const idx = ((pc % 12) + 12) % 12;
  return preferFlats ? FLAT_NOTES[idx] : SHARP_NOTES[idx];
}

export function prefersFlatsForKey(key: string): boolean {
  const trimmed = (key ?? '').trim();
  if (!trimmed) return false;
  const match = KEY_RE.exec(trimmed);
  if (!match) return trimmed.includes('b');
  if (match[1].includes('b')) return true;
  if (match[1].includes('#')) return false;
  const pc = normalizePitchClass(match[1]);
  if (pc === null) return false;
  const mode = (match[2] ?? 'major').toLowerCase();
  const isMinor = mode === 'm' || mode === 'min' || mode === 'minor';
  // Relative major pitch class (+3 semitones for minor keys).
  const relativeMajorPc = isMinor ? (pc + 3) % 12 : pc;
  return FLAT_KEY_PCS.has(relativeMajorPc);
}

export function transposeChord(
  chord: string,
  semitones: number,
  preferFlats = false,
): string {
  const trimmed = (chord ?? '').trim();
  if (!trimmed || trimmed === NO_CHORD || trimmed === '-') return chord;
  const shift = ((semitones % 12) + 12) % 12;
  if (shift === 0 && !trimmed.includes('#') && !trimmed.includes('b')) {
    return chord;
  }
  const hasParens = trimmed.startsWith('(') && trimmed.endsWith(')');
  const parsed = parseChord(trimmed);
  if (!parsed) return chord;

  const nextRoot = pitchClassName(parsed.pc + shift, preferFlats);
  const nextBass = parsed.bassPc !== null
    ? `/${pitchClassName(parsed.bassPc + shift, preferFlats)}`
    : '';
  const core = `${nextRoot}${parsed.quality}${nextBass}`;
  return hasParens ? `(${core})` : core;
}

export function displayChord(
  chord: string,
  transpose: number,
  capo: number,
  preferFlats?: boolean,
): string {
  const netShift = transpose - capo;
  if (netShift === 0 && preferFlats === undefined) return chord;
  return transposeChord(chord, netShift, preferFlats ?? false);
}

export function transposeKey(
  key: string,
  semitones: number,
  preferFlats?: boolean,
): string {
  const trimmed = (key ?? '').trim();
  if (!trimmed || trimmed.toLowerCase() === 'unknown') return key;
  const match = KEY_RE.exec(trimmed);
  if (!match) return key;
  const pc = normalizePitchClass(match[1]);
  if (pc === null) return key;
  const shift = ((semitones % 12) + 12) % 12;
  const useFlats = preferFlats ?? match[1].includes('b');
  const nextRoot = pitchClassName(pc + shift, useFlats);
  const suffix = match[2] ? ` ${match[2]}` : '';
  return `${nextRoot}${suffix}`;
}

export function transposeChordRow(
  chordLine: string,
  semitones: number,
  preferFlats = false,
): string {
  if (!chordLine || semitones === 0) return chordLine;
  const matches = [...chordLine.matchAll(/\S+/g)];
  if (matches.length === 0) return chordLine;

  let out = '';
  let cursor = 0;
  for (const match of matches) {
    const start = match.index ?? 0;
    const token = match[0];
    const transposed = transposeChord(token, semitones, preferFlats);
    const gap = Math.max(cursor === 0 ? start : 1, start - cursor);
    out += ' '.repeat(gap) + transposed;
    cursor = out.length;
  }
  return out;
}

export function transposeInstrumentalText(
  text: string,
  semitones: number,
  preferFlats = false,
): string {
  if (!text || semitones === 0) return text;
  return text.replace(/(?<![A-Za-z0-9#b])([A-G](?:#|b)?[^\s/]*(?:\/[A-G](?:#|b)?)?)/g, (tok) =>
    transposeChord(tok, semitones, preferFlats),
  );
}

export type ChordConfidence = 'high' | 'medium' | 'low';

function normalizedTriadKey(chord: string): string {
  const parsed = parseChord(chord);
  if (!parsed) return NO_CHORD;
  const q = parsed.quality.toLowerCase();
  if (q.startsWith('dim') || q.startsWith('m7b5')) return `${parsed.pc}:dim`;
  if (q.startsWith('m') && !q.startsWith('maj')) return `${parsed.pc}:m`;
  if (q.startsWith('aug')) return `${parsed.pc}:aug`;
  return `${parsed.pc}:maj`;
}

export function beatConfidence(beat: Beat): ChordConfidence {
  const values = Object.values(beat.sources ?? {}).filter((v) => v && v !== '');
  if (values.length === 0) return 'high';
  const target = normalizedTriadKey(beat.chord);
  let matching = 0;
  for (const val of values) {
    if (normalizedTriadKey(val) === target) matching++;
  }
  if (values.length >= 3 && matching >= 2) return 'high';
  if (values.length === 2 && matching === 2) return 'high';
  if (values.length === 1 && matching === 1) return 'high';
  if (matching >= 1) return 'medium';
  return 'low';
}

export function isDiatonicToKey(chord: string, key: string): boolean {
  const parsedChord = parseChord(chord);
  if (!parsedChord) return true;
  const trimmedKey = (key ?? '').trim();
  if (!trimmedKey || trimmedKey.toLowerCase() === 'unknown') return true;
  const keyMatch = KEY_RE.exec(trimmedKey);
  if (!keyMatch) return true;
  const keyPc = normalizePitchClass(keyMatch[1]);
  if (keyPc === null) return true;
  const mode = (keyMatch[2] ?? 'major').toLowerCase();
  const isMinor = mode === 'm' || mode === 'min' || mode === 'minor';

  const deg = ((parsedChord.pc - keyPc) % 12 + 12) % 12;
  const q = parsedChord.quality.toLowerCase();
  const isMin = q.startsWith('m') && !q.startsWith('maj');
  const isDim = q.startsWith('dim') || q.startsWith('m7b5');
  const isMajLike = !isMin && !isDim;

  if (!isMinor) {
    // Major key: I, IV, V (maj/sus), ii, iii, vi (m), vii (dim)
    if (deg === 0 || deg === 5 || deg === 7) return isMajLike;
    if (deg === 2 || deg === 4 || deg === 9) return isMin;
    if (deg === 11) return isDim || isMin;
    return false;
  }

  // Minor key: i, iv, v (m) + harmonic minor V/V7; III, VI, VII (maj); ii° (dim)
  if (deg === 0 || deg === 5) return isMin;
  if (deg === 7) return isMin || isMajLike; // v or V(7)
  if (deg === 3 || deg === 8 || deg === 10) return isMajLike;
  if (deg === 2) return isDim || isMin;
  return false;
}

export function findWeakestBar(bars: Bar[], key: string): number | null {
  let worstIndex: number | null = null;
  let worstScore = 0;

  for (const bar of bars) {
    let score = 0;
    let prev = '';
    for (const beat of bar.beats) {
      const conf = beatConfidence(beat);
      if (conf === 'low') score += 3;
      else if (conf === 'medium') score += 1;
      if (!isDiatonicToKey(beat.chord, key)) score += 2;
      if (prev && beat.chord !== prev && beat.chord !== NO_CHORD && prev !== NO_CHORD) {
        score += 1;
      }
      prev = beat.chord;
    }
    if (score > worstScore) {
      worstScore = score;
      worstIndex = bar.index;
    }
  }
  return worstIndex;
}

const UPLOAD_NOISE_BODY =
  'official\\b[^)\\]]*' +
  '|(?:music\\s+|lyric\\s+|lyrics\\s+|audio\\s+|video\\s+)?(?:video|audio|lyrics?|visualizer|clip)' +
  '|(?:with|w/)\\s+lyrics?' +
  '|(?:full\\s+)?(?:hd|hq|4k|8k|1080p|720p|audio\\s+only)' +
  '|(?:prod\\.?\\s*by|produced\\s+by)\\b[^)\\]]*' +
  '|ה?קליפ(?:\\s+ה?רשמי|\\s+מילים)?' +
  '|ה?אודיו(?:\\s+ה?רשמי)?' +
  '|ה?שיר\\s+ה?רשמי' +
  '|וידאו(?:\\s+קליפ)?' +
  '|(?:עם\\s+)?מילים';

const BRACKET_NOISE_RE = new RegExp(`\\s*[(\\[]\\s*(?:${UPLOAD_NOISE_BODY})\\s*[)\\]]`, 'gi');
const TRAILING_DASH_NOISE_RE = new RegExp(`\\s*[-–—]\\s*(?:${UPLOAD_NOISE_BODY})\\s*$`, 'i');
const TRAILING_PIPE_RE = /\s+\|\s*\S.*$/;
const YOUTUBE_ID_RE = /^[A-Za-z0-9_-]{11}$/;
const YOUTUBE_HOST_RE = /^https?:\/\/(?:www\.|m\.|music\.)?(?:youtube\.com|youtu\.be|youtube-nocookie\.com)\//i;

export function cleanSongbookTitle(title: string | null | undefined, artist?: string | null): string {
  const raw = (title ?? '').replace(/\s+/g, ' ').trim();
  if (!raw) return '';

  let cleaned = raw;
  const cleanArtist = (artist ?? '').replace(/\s+/g, ' ').trim();
  if (cleanArtist && cleanArtist.toLowerCase() !== 'unknown') {
    const artistPattern = cleanArtist
      .split(' ')
      .map((part) => part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
      .join('\\s+');
    const stripped = cleaned.replace(new RegExp(`^${artistPattern}\\s*[-–—:|]\\s*`, 'i'), '').trim();
    if (stripped) cleaned = stripped;
  }

  const pipeStripped = cleaned.replace(TRAILING_PIPE_RE, '').trim();
  if (pipeStripped) cleaned = pipeStripped;

  while (true) {
    const stripped = cleaned
      .replace(BRACKET_NOISE_RE, '')
      .replace(TRAILING_DASH_NOISE_RE, '');
    if (stripped === cleaned) break;
    const updated = stripped
      .replace(/\s+/g, ' ')
      .trim()
      .replace(/[-–—:|]+$/, '')
      .trim();
    if (!updated) break;
    cleaned = updated;
  }

  return cleaned || raw;
}

export function songbookBpm(bpm: number | null | undefined): number | undefined {
  if (typeof bpm !== 'number' || !Number.isFinite(bpm) || bpm <= 0) return undefined;
  const rounded = Math.round(bpm);
  return rounded >= 40 && rounded <= 250 ? rounded : undefined;
}

export function songbookYoutubeUrl(source: SourceDoc | null | undefined): string {
  if (!source || source.kind !== 'youtube') return '';
  const videoId = (source.video_id ?? '').trim();
  if (YOUTUBE_ID_RE.test(videoId)) {
    return `https://www.youtube.com/watch?v=${videoId}`;
  }
  const url = (source.url ?? '').trim();
  return YOUTUBE_HOST_RE.test(url) ? url : '';
}

export function renderSongbookRawText(
  sheet: SheetDoc,
  transpose = 0,
  capo = 0,
  preferFlats?: boolean,
): string {
  const shift = transpose - capo;
  const useFlats = preferFlats ?? prefersFlatsForKey(transposeKey(sheet.key, shift));
  const lines: string[] = [];
  sheet.blocks.forEach((block, i) => {
    if (block.starts_section && i > 0) lines.push('');
    if (block.type === 'instrumental') {
      lines.push(transposeInstrumentalText(block.text, shift, useFlats));
    } else {
      const chords = transposeChordRow(block.chord_line, shift, useFlats);
      if (chords.trim()) lines.push(chords);
      lines.push(block.text);
    }
  });
  return lines.join('\n').trimEnd() + '\n';
}

export function renderSheetText(
  sheet: SheetDoc,
  transpose = 0,
  capo = 0,
  preferFlats?: boolean,
): string {
  const shift = transpose - capo;
  const useFlats = preferFlats ?? prefersFlatsForKey(transposeKey(sheet.key, shift));
  const lines: string[] = [];
  if (sheet.title || sheet.artist) {
    lines.push([sheet.title, sheet.artist].filter(Boolean).join(' - '));
  }
  const meta: string[] = [];
  if (sheet.key) meta.push(`Key: ${transposeKey(sheet.key, transpose, useFlats)}`);
  if (capo > 0) meta.push(`Capo ${capo} (shapes: ${transposeKey(sheet.key || 'C', shift, useFlats)})`);
  if (sheet.bpm > 0) meta.push(`${Math.round(sheet.bpm)} BPM`);
  if (meta.length) lines.push(meta.join(' | '));
  if (lines.length) lines.push('');

  sheet.blocks.forEach((block, i) => {
    if (block.starts_section && i > 0) lines.push('');
    if (block.type === 'instrumental') {
      lines.push(transposeInstrumentalText(block.text, shift, useFlats));
    } else {
      const chords = transposeChordRow(block.chord_line, shift, useFlats);
      if (chords.trim()) lines.push(chords);
      lines.push(block.text);
    }
  });
  return lines.join('\n').trimEnd() + '\n';
}

export function renderChordPro(
  sheet: SheetDoc,
  transpose = 0,
  capo = 0,
  preferFlats?: boolean,
): string {
  const shift = transpose - capo;
  const useFlats = preferFlats ?? prefersFlatsForKey(transposeKey(sheet.key, shift));
  const out: string[] = [];
  if (sheet.title) out.push(`{title: ${sheet.title}}`);
  if (sheet.artist) out.push(`{artist: ${sheet.artist}}`);
  if (sheet.key) out.push(`{key: ${transposeKey(sheet.key, transpose, useFlats)}}`);
  if (sheet.bpm > 0) out.push(`{tempo: ${Math.round(sheet.bpm)}}`);
  if (capo > 0) out.push(`{capo: ${capo}}`);
  out.push('');

  sheet.blocks.forEach((block, i) => {
    if (block.starts_section && i > 0) out.push('');
    if (block.type === 'instrumental') {
      const text = transposeInstrumentalText(block.text, shift, useFlats)
        .replace(/^\/\/\s*/, '')
        .replace(/\s*\/\/$/, '')
        .trim();
      out.push(`{comment: Instrumental${block.kind && block.kind !== 'other' ? ` (${block.kind})` : ''}}`);
      out.push(text.replace(/([A-G](?:#|b)?[^\s/]*(?:\/[A-G](?:#|b)?)?)/g, '[$1]'));
      return;
    }

    const row = transposeChordRow(block.chord_line, shift, useFlats);
    if (!row.trim()) {
      out.push(block.text);
      return;
    }
    const tokens = [...row.matchAll(/\S+/g)]
      .map((m) => ({ col: m.index ?? 0, chord: m[0] }))
      .sort((a, b) => a.col - b.col);

    const lyric = block.text ?? '';
    let built = '';
    let pos = 0;
    for (const tok of tokens) {
      const insertAt = Math.min(tok.col, lyric.length);
      if (insertAt > pos) {
        built += lyric.slice(pos, insertAt);
        pos = insertAt;
      } else if (tok.col > lyric.length && pos >= lyric.length) {
        built += ' ';
      }
      built += `[${tok.chord}]`;
    }
    if (pos < lyric.length) {
      built += lyric.slice(pos);
    }
    out.push(built);
  });

  return out.join('\n').trimEnd() + '\n';
}
