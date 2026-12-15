import { ComponentRef } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ChordsDoc, NO_CHORD } from '../../models/artifacts';
import { ChordGridComponent } from './chord-grid.component';

function sampleChords(): ChordsDoc {
  return {
    bpm: 120,
    time_signature: 4,
    key: 'C major',
    pickup_beats: 0,
    downbeats_tracked: true,
    bars: [
      {
        index: 1,
        start: 0,
        end: 2,
        beats: [
          { index: 0, beat_in_bar: 1, start: 0, end: 0.5, chord: 'C', sources: { madmom: 'C', librosa: 'C', essentia: 'C' } },
          { index: 1, beat_in_bar: 2, start: 0.5, end: 1.0, chord: 'C', sources: { madmom: 'C', librosa: 'C', essentia: 'C' } },
          { index: 2, beat_in_bar: 3, start: 1.0, end: 1.5, chord: 'G', sources: { madmom: 'G', librosa: 'G', essentia: 'G' } },
          { index: 3, beat_in_bar: 4, start: 1.5, end: 2.0, chord: 'G', sources: { madmom: 'G', librosa: 'G', essentia: 'G' } },
        ],
      },
      {
        index: 2,
        start: 2,
        end: 4,
        beats: [
          { index: 4, beat_in_bar: 1, start: 2.0, end: 2.5, chord: 'F#m', sources: { madmom: 'Am', librosa: 'C', essentia: 'F' } },
          { index: 5, beat_in_bar: 2, start: 2.5, end: 3.0, chord: 'Am', sources: { madmom: 'Am', librosa: 'Am', essentia: 'Am' } },
          { index: 6, beat_in_bar: 3, start: 3.0, end: 3.5, chord: NO_CHORD, sources: { madmom: 'N' } },
          { index: 7, beat_in_bar: 4, start: 3.5, end: 4.0, chord: NO_CHORD, sources: { madmom: 'N' } },
        ],
      },
    ],
  };
}

describe('ChordGridComponent', () => {
  let fixture: ComponentFixture<ChordGridComponent>;
  let component: ChordGridComponent;
  let ref: ComponentRef<ChordGridComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ChordGridComponent],
    }).compileComponents();

    fixture = TestBed.createComponent(ChordGridComponent);
    component = fixture.componentInstance;
    ref = fixture.componentRef;
    ref.setInput('chords', sampleChords());
    fixture.detectChanges();
  });

  it('strips full outer parentheses when editing a repeated chord', () => {
    const emitSpy = vi.spyOn(component.chordsChanged, 'emit');
    const beats = fixture.nativeElement.querySelectorAll('.beat') as NodeListOf<HTMLElement>;
    beats[1].innerText = '(Am)';
    beats[1].dispatchEvent(new Event('blur'));

    expect(emitSpy).toHaveBeenCalledTimes(1);
    const updated = emitSpy.mock.calls[0][0];
    expect(updated.bars[0].beats[1].chord).toBe('Am');
  });

  it('doubles resolution immutably and supports undo', () => {
    const emitted: ChordsDoc[] = [];
    component.chordsChanged.subscribe((doc) => {
      emitted.push(doc);
      ref.setInput('chords', doc);
      fixture.detectChanges();
    });

    component.changeResolution(2);
    expect(emitted).toHaveLength(1);
    expect(emitted[0].bpm).toBe(240);
    expect(emitted[0].bars.flatMap((b) => b.beats)).toHaveLength(16);
    expect(component.undoStack()).toHaveLength(1);

    component.undo();
    expect(emitted).toHaveLength(2);
    expect(emitted[1].bpm).toBe(120);
    expect(emitted[1].bars.flatMap((b) => b.beats)).toHaveLength(8);
  });

  it('detects rare-in-key chords and starts practice loop on weakest bar', () => {
    const loopSpy = vi.spyOn(component.loopBar, 'emit');
    const seekSpy = vi.spyOn(component.seek, 'emit');
    expect(component.weakestBarIndex()).toBe(2);

    component.practiseWeakest();
    expect(loopSpy).toHaveBeenCalledWith(expect.objectContaining({ index: 2 }));
    expect(seekSpy).toHaveBeenCalledWith(2);
  });

  it('realigns pickup beats cleanly with setBarOne', () => {
    const emitSpy = vi.spyOn(component.chordsChanged, 'emit');
    component.setBarOne(sampleChords().bars[1]);
    expect(emitSpy).toHaveBeenCalledTimes(1);
    const updated = emitSpy.mock.calls[0][0];
    expect(updated.pickup_beats).toBe(0);
    expect(updated.bars[0].beats[0].index).toBe(0);
  });
});
