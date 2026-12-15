import { ComponentRef } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { SheetDoc } from '../../models/artifacts';
import { SheetViewComponent } from './sheet-view.component';

function sampleSheet(): SheetDoc {
  return {
    title: 'Sample Song',
    artist: 'The Band',
    key: 'C major',
    bpm: 120,
    is_rtl: false,
    blocks: [
      {
        type: 'lyric',
        chord_line: 'C       G',
        text: 'Hello   world',
        start: 1.0,
        end: 3.0,
        line_index: 0,
        starts_section: true,
      },
      {
        type: 'lyric',
        chord_line: '',
        text: 'Second line',
        start: 3.5,
        end: 5.0,
        line_index: 1,
        starts_section: false,
      },
    ],
  };
}

describe('SheetViewComponent', () => {
  let fixture: ComponentFixture<SheetViewComponent>;
  let component: SheetViewComponent;
  let ref: ComponentRef<SheetViewComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [SheetViewComponent],
    }).compileComponents();

    fixture = TestBed.createComponent(SheetViewComponent);
    component = fixture.componentInstance;
    ref = fixture.componentRef;
    ref.setInput('sheet', sampleSheet());
    fixture.detectChanges();
  });

  it('renders transposed chord rows and capo badge', () => {
    ref.setInput('transpose', 2);
    ref.setInput('capo', 0);
    fixture.detectChanges();

    const chordRow = fixture.nativeElement.querySelector('.chord-row') as HTMLElement;
    expect(chordRow.textContent?.trim()).toBe('D       A');
    expect(component.key()).toBe('D major');

    ref.setInput('capo', 2);
    fixture.detectChanges();
    expect(chordRow.textContent?.trim()).toBe('C       G');
    expect(fixture.nativeElement.querySelector('.capo-badge')?.textContent).toContain('Capo 2');
  });

  it('seeks on block click only when not editable', () => {
    const seekSpy = vi.spyOn(component.seek, 'emit');
    const block = fixture.nativeElement.querySelector('.block') as HTMLElement;
    block.click();
    expect(seekSpy).toHaveBeenCalledWith(1.0);

    seekSpy.mockClear();
    ref.setInput('editable', true);
    fixture.detectChanges();
    block.click();
    expect(seekSpy).not.toHaveBeenCalled();
  });

  it('ignores placeholder space on empty chord-row blur', () => {
    ref.setInput('editable', true);
    fixture.detectChanges();

    const emitSpy = vi.spyOn(component.blockChanged, 'emit');
    const rows = fixture.nativeElement.querySelectorAll('.chord-row') as NodeListOf<HTMLElement>;
    rows[1].innerText = ' ';
    rows[1].dispatchEvent(new Event('blur'));
    expect(emitSpy).not.toHaveBeenCalled();
  });
});
