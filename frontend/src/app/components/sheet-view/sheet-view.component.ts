import {
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  computed,
  effect,
  inject,
  input,
  output,
} from '@angular/core';
import {
  InstrumentalBlock,
  LyricBlock,
  SheetBlock,
  SheetDoc,
} from '../../models/artifacts';
import {
  prefersFlatsForKey,
  transposeChordRow,
  transposeInstrumentalText,
  transposeKey,
} from '../../utils/chords';

/**
 * Renders a `SheetDoc` produced by stage 4 with non-destructive transposition,
 * font scaling, and playback follow-scroll.
 */
@Component({
  selector: 'app-sheet-view',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './sheet-view.component.html',
  styleUrls: ['./sheet-view.component.css'],
})
export class SheetViewComponent {
  private readonly hostRef = inject(ElementRef<HTMLElement>);

  readonly sheet = input<SheetDoc | null>(null);
  readonly currentTime = input(0);
  readonly editable = input(false);
  readonly transpose = input(0);
  readonly capo = input(0);
  readonly preferFlats = input<boolean | null>(null);
  readonly follow = input(true);
  readonly fontScale = input(1);
  readonly isPlaying = input(false);

  readonly blockChanged = output<{ index: number; block: SheetBlock }>();
  readonly seek = output<number>();

  readonly blocks = computed(() => this.sheet()?.blocks ?? []);
  readonly isRtl = computed(() => this.sheet()?.is_rtl ?? false);
  readonly effectiveShift = computed(() => this.transpose() - this.capo());
  readonly effectiveFlats = computed(() => {
    const explicit = this.preferFlats();
    if (explicit !== null) return explicit;
    return prefersFlatsForKey(transposeKey(this.sheet()?.key ?? '', this.effectiveShift()));
  });

  readonly title = computed(() => this.sheet()?.title ?? '');
  readonly artist = computed(() => this.sheet()?.artist ?? '');
  readonly key = computed(() => {
    const raw = this.sheet()?.key ?? '';
    return raw ? transposeKey(raw, this.transpose(), this.effectiveFlats()) : '';
  });
  readonly hasHeading = computed(() => !!(this.title() || this.artist()));

  readonly activeIndex = computed(() => {
    const time = this.currentTime();
    const blocks = this.blocks();
    let active = -1;
    for (let i = 0; i < blocks.length; i++) {
      const start = blocks[i].start ?? 0;
      if (start <= time) {
        active = i;
      } else {
        break;
      }
    }
    return active;
  });

  constructor() {
    effect(() => {
      const active = this.activeIndex();
      if (active < 0 || !this.follow() || this.editable() || !this.isPlaying()) return;
      const host = this.hostRef.nativeElement;
      const el = host.querySelector(`[data-block-index="${active}"]`) as HTMLElement | null;
      if (el && typeof el.scrollIntoView === 'function') {
        el.scrollIntoView({ block: 'center', behavior: 'smooth' });
      }
    });
  }

  startsSection(block: SheetBlock): boolean {
    return block.starts_section;
  }

  isInstrumental(block: SheetBlock): block is InstrumentalBlock {
    return block.type === 'instrumental';
  }

  isLyric(block: SheetBlock): block is LyricBlock {
    return block.type === 'lyric';
  }

  displayedChordLine(block: LyricBlock): string {
    const shift = this.effectiveShift();
    if (!block.chord_line) return '';
    return shift === 0
      ? block.chord_line
      : transposeChordRow(block.chord_line, shift, this.effectiveFlats());
  }

  displayedInstrumental(block: InstrumentalBlock): string {
    const shift = this.effectiveShift();
    return shift === 0
      ? block.text
      : transposeInstrumentalText(block.text, shift, this.effectiveFlats());
  }

  onEditableKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter') {
      event.preventDefault();
      (event.target as HTMLElement).blur();
    } else if (event.key === 'Escape') {
      const target = event.target as HTMLElement;
      target.dataset['cancel'] = '1';
      target.blur();
    }
  }

  onLyricEdit(index: number, block: LyricBlock, event: Event): void {
    const element = event.target as HTMLElement;
    if (element.dataset['cancel'] === '1') {
      delete element.dataset['cancel'];
      element.innerText = block.text;
      return;
    }
    const text = (element.innerText ?? '').replace(/\n/g, '').trim();
    if (text === block.text) return;
    this.blockChanged.emit({ index, block: { ...block, text } });
  }

  onChordEdit(index: number, block: LyricBlock, event: Event): void {
    const element = event.target as HTMLElement;
    const shown = this.displayedChordLine(block);
    if (element.dataset['cancel'] === '1') {
      delete element.dataset['cancel'];
      element.innerText = shown || ' ';
      return;
    }
    // Preserve leading spacing when genuine chords were typed; ignore the `' '` placeholder.
    let chordLine = (element.innerText ?? '').replace(/[\n\r]/g, '');
    if (!chordLine.trim()) chordLine = '';
    if (chordLine === shown) return;
    const shift = this.effectiveShift();
    const stored = shift === 0 || !chordLine
      ? chordLine
      : transposeChordRow(chordLine, -shift);
    if (stored === block.chord_line) return;
    this.blockChanged.emit({ index, block: { ...block, chord_line: stored } });
  }

  onInstrumentalEdit(index: number, block: InstrumentalBlock, event: Event): void {
    const element = event.target as HTMLElement;
    const shown = this.displayedInstrumental(block);
    if (element.dataset['cancel'] === '1') {
      delete element.dataset['cancel'];
      element.innerText = shown;
      return;
    }
    const text = (element.innerText ?? '').trim();
    if (text === shown) return;
    const shift = this.effectiveShift();
    const stored = shift === 0 || !text
      ? text
      : transposeInstrumentalText(text, -shift);
    if (stored === block.text) return;
    this.blockChanged.emit({ index, block: { ...block, text: stored } });
  }

  onBlockClick(block: SheetBlock): void {
    if (this.editable()) return;
    this.seek.emit(block.start ?? 0);
  }
}
