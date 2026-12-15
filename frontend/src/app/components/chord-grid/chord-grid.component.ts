import { ChangeDetectionStrategy, Component, computed, input, output, signal } from '@angular/core';
import { Bar, Beat, ChordsDoc, NO_CHORD } from '../../models/artifacts';
import {
  beatConfidence,
  displayChord,
  findWeakestBar,
  isDiatonicToKey,
  prefersFlatsForKey,
  transposeChord,
  transposeKey,
} from '../../utils/chords';

/**
 * Editable bar-by-bar view of the chords from stage 3.
 */
@Component({
  selector: 'app-chord-grid',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './chord-grid.component.html',
  styleUrls: ['./chord-grid.component.css'],
})
export class ChordGridComponent {
  readonly chords = input<ChordsDoc | null>(null);
  readonly currentTime = input(0);
  readonly transpose = input(0);
  readonly capo = input(0);
  readonly preferFlats = input<boolean | null>(null);
  readonly loopRange = input<{ start: number; end: number; label: string } | null>(null);

  readonly chordsChanged = output<ChordsDoc>();
  readonly seek = output<number>();
  readonly loopBar = output<Bar>();
  readonly clearLoop = output<void>();

  readonly undoStack = signal<ChordsDoc[]>([]);
  readonly meterOptions = [2, 3, 4, 5, 6] as const;

  readonly bars = computed(() => this.chords()?.bars ?? []);
  readonly effectiveShift = computed(() => this.transpose() - this.capo());
  readonly effectiveFlats = computed(() => {
    const explicit = this.preferFlats();
    if (explicit !== null) return explicit;
    const key = this.chords()?.key ?? '';
    return prefersFlatsForKey(transposeKey(key, this.effectiveShift()));
  });
  readonly displayKey = computed(() => {
    const key = this.chords()?.key ?? '';
    return key ? transposeKey(key, this.transpose(), this.effectiveFlats()) : '';
  });
  readonly concertKey = computed(() => this.chords()?.key ?? '');

  readonly activeBarIndex = computed(() => {
    const time = this.currentTime();
    const bars = this.bars();
    for (let i = bars.length - 1; i >= 0; i--) {
      if (bars[i].start <= time) return i;
    }
    return -1;
  });

  readonly activeBeatIndex = computed(() => {
    const idx = this.activeBarIndex();
    if (idx < 0) return -1;
    const bar = this.bars()[idx];
    const time = this.currentTime();
    for (let j = bar.beats.length - 1; j >= 0; j--) {
      if (bar.beats[j].start <= time) return bar.beats[j].index;
    }
    return -1;
  });

  readonly weakestBarIndex = computed(() => {
    const doc = this.chords();
    if (!doc || !doc.bars.length) return null;
    return findWeakestBar(doc.bars, doc.key);
  });

  isRepeat(barIndex: number, position: number): boolean {
    const bars = this.bars();
    const bar = bars[barIndex];
    if (!bar) return false;
    const beat = bar.beats[position];
    if (!beat || beat.chord === NO_CHORD) return false;
    if (position > 0) return bar.beats[position - 1].chord === beat.chord;
    const previous = bars[barIndex - 1];
    const last = previous?.beats[previous.beats.length - 1];
    return last?.chord === beat.chord;
  }

  beatLabel(beat: Beat, repeated: boolean): string {
    if (beat.chord === NO_CHORD) return '-';
    const shown = displayChord(beat.chord, this.transpose(), this.capo(), this.effectiveFlats());
    return repeated ? `(${shown})` : shown;
  }

  confidenceOf(beat: Beat): 'high' | 'medium' | 'low' {
    return beatConfidence(beat);
  }

  isRareInBar(bar: Bar): boolean {
    const key = this.concertKey();
    if (!key) return false;
    return bar.beats.some((b) => !isDiatonicToKey(b.chord, key));
  }

  isBarLooped(bar: Bar): boolean {
    const loop = this.loopRange();
    if (!loop) return false;
    return Math.abs(loop.start - bar.start) < 0.05 && Math.abs(loop.end - bar.end) < 0.05;
  }

  beatTooltip(beat: Beat): string {
    const entries = Object.entries(beat.sources ?? {}).filter(([, val]) => !!val);
    const rare = this.concertKey() && !isDiatonicToKey(beat.chord, this.concertKey());
    const parts: string[] = [];
    if (entries.length) {
      parts.push(entries.map(([k, v]) => `${k}: ${v}`).join(' · '));
    }
    if (rare) {
      parts.push(`Rare in ${this.concertKey()}`);
    }
    return parts.join(' | ');
  }

  timestamp(seconds: number): string {
    const minutes = Math.floor(seconds / 60);
    const rest = Math.floor(seconds % 60);
    const tenths = Math.floor((seconds % 1) * 10);
    return `${String(minutes).padStart(2, '0')}:${String(rest).padStart(2, '0')}.${tenths}`;
  }

  onChordKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter') {
      event.preventDefault();
      (event.target as HTMLElement).blur();
    } else if (event.key === 'Escape') {
      const target = event.target as HTMLElement;
      target.dataset['cancel'] = '1';
      target.blur();
    }
  }

  onChordEdit(barIndex: number, beatIndexInBar: number, event: Event): void {
    const doc = this.chords();
    if (!doc) return;
    const bar = doc.bars[barIndex];
    const beat = bar?.beats[beatIndexInBar];
    if (!bar || !beat) return;

    const element = event.target as HTMLElement;
    const repeated = this.isRepeat(barIndex, beatIndexInBar);
    if (element.dataset['cancel'] === '1') {
      delete element.dataset['cancel'];
      element.innerText = this.beatLabel(beat, repeated);
      return;
    }

    let text = (element.innerText ?? '').replace(/[\n\r]/g, '').trim();
    text = text.replace(/^\((.+)\)$/, '$1').trim();
    if (text === '-' || text === '') {
      text = NO_CHORD;
    } else if (this.effectiveShift() !== 0) {
      text = transposeChord(text, -this.effectiveShift());
    }

    if (text === beat.chord) {
      element.innerText = this.beatLabel(beat, repeated);
      return;
    }

    const updated = structuredClone(doc);
    updated.bars[barIndex].beats[beatIndexInBar].chord = text;
    this.commitChange(doc, updated);
  }

  changeMeter(event: Event): void {
    const doc = this.chords();
    if (!doc) return;
    const nextMeter = +(event.target as HTMLSelectElement).value;
    if (!Number.isFinite(nextMeter) || nextMeter < 2 || nextMeter === doc.time_signature) return;

    const flat = doc.bars.flatMap((b) => b.beats);
    const pickup = Math.min(doc.pickup_beats || 0, Math.max(0, nextMeter - 1));
    const updated = this.rebuildDoc(doc, flat, doc.bpm, nextMeter, pickup);
    this.commitChange(doc, updated);
  }

  setBarOne(bar: Bar): void {
    const doc = this.chords();
    if (!doc || !bar.beats.length) return;
    const meter = doc.time_signature || 4;
    const flat = doc.bars.flatMap((b) => b.beats);
    const firstIdx = flat.findIndex((b) => b.index === bar.beats[0].index);
    if (firstIdx < 0) return;

    const pickup = firstIdx % meter;
    const updated = this.rebuildDoc(doc, flat, doc.bpm, meter, pickup);
    this.commitChange(doc, updated);
  }

  changeResolution(factor: 2 | 0.5): void {
    const doc = this.chords();
    if (!doc) return;

    const flat = doc.bars.flatMap((bar) => bar.beats);
    if (flat.length < 2) return;

    let rebuilt: Beat[];
    if (factor === 2) {
      rebuilt = flat.flatMap((beat) => {
        const middle = (beat.start + beat.end) / 2;
        return [
          { ...structuredClone(beat), end: middle },
          { ...structuredClone(beat), start: middle },
        ];
      });
    } else {
      rebuilt = [];
      for (let i = 0; i < flat.length; i += 2) {
        const first = flat[i];
        const second = flat[i + 1];
        rebuilt.push({
          ...structuredClone(first),
          end: second ? second.end : first.end,
          chord: first.chord !== NO_CHORD ? first.chord : second?.chord ?? NO_CHORD,
        });
      }
    }

    const meter = doc.time_signature || 4;
    const pickup = factor === 2
      ? (doc.pickup_beats || 0) * 2
      : Math.floor((doc.pickup_beats || 0) / 2);
    const nextBpm = Math.round(doc.bpm * factor * 100) / 100;
    const updated = this.rebuildDoc(doc, rebuilt, nextBpm, meter, pickup % meter);
    this.commitChange(doc, updated);
  }

  toggleLoopForBar(bar: Bar): void {
    if (this.isBarLooped(bar)) {
      this.clearLoop.emit();
    } else {
      this.loopBar.emit(bar);
    }
  }

  practiseWeakest(): void {
    const targetIdx = this.weakestBarIndex();
    if (targetIdx === null) return;
    const bar = this.bars().find((b) => b.index === targetIdx);
    if (!bar) return;
    this.loopBar.emit(bar);
    this.seek.emit(bar.start);
  }

  undo(): void {
    const stack = this.undoStack();
    const doc = this.chords();
    if (!stack.length || !doc) return;
    const previous = stack[stack.length - 1];
    this.undoStack.set(stack.slice(0, -1));
    this.chordsChanged.emit(previous);
  }

  private commitChange(previous: ChordsDoc, next: ChordsDoc): void {
    this.undoStack.update((stack) => [...stack.slice(-19), structuredClone(previous)]);
    this.chordsChanged.emit(next);
  }

  private rebuildDoc(
    doc: ChordsDoc,
    flat: Beat[],
    bpm: number,
    meter: number,
    pickup: number,
  ): ChordsDoc {
    const bars: Bar[] = [];
    let cursor = 0;

    if (pickup > 0 && pickup < flat.length) {
      const pickupBeats = flat.slice(0, pickup).map((b, j) => ({
        ...b,
        index: j,
        beat_in_bar: meter - pickup + 1 + j,
      }));
      bars.push({
        index: 0,
        start: pickupBeats[0].start,
        end: pickupBeats[pickupBeats.length - 1].end,
        beats: pickupBeats,
      });
      cursor = pickup;
    }

    let barNum = 1;
    while (cursor < flat.length) {
      const slice = flat.slice(cursor, cursor + meter).map((b, j) => ({
        ...b,
        index: cursor + j,
        beat_in_bar: j + 1,
      }));
      bars.push({
        index: barNum++,
        start: slice[0].start,
        end: slice[slice.length - 1].end,
        beats: slice,
      });
      cursor += meter;
    }

    return {
      ...doc,
      bpm,
      time_signature: meter,
      pickup_beats: pickup,
      bars,
    };
  }
}
