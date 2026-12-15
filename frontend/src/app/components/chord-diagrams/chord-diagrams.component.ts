import {
  ChangeDetectionStrategy,
  Component,
  computed,
  input,
  signal,
} from '@angular/core';
import {
  GuitarVoicing,
  PianoVoicing,
  lookupGuitarVoicing,
  lookupPianoNotes,
  uniqueSongChords,
} from '../../utils/chord-diagrams';

interface PianoKeySpec {
  offset: number;
  black: boolean;
  x: number;
}

function buildPianoKeys(): PianoKeySpec[] {
  const keys: PianoKeySpec[] = [];
  const isBlack = [false, true, false, true, false, false, true, false, true, false, true, false];
  let whiteIdx = 0;
  for (let i = 0; i < 24; i++) {
    const black = isBlack[i % 12];
    if (!black) {
      keys.push({ offset: i, black: false, x: whiteIdx * 10 });
      whiteIdx++;
    } else {
      keys.push({ offset: i, black: true, x: whiteIdx * 10 - 3 });
    }
  }
  return keys;
}

const PIANO_KEYS = buildPianoKeys();

@Component({
  selector: 'app-chord-diagrams',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div class="cd-strip" role="region" aria-label="Chord voicings">
      <div class="cd-head">
        <span class="cd-title">Voicings</span>
        <div class="cd-toggle" role="group" aria-label="Instrument diagram">
          <button
            type="button"
            [class.active]="instrument() === 'guitar'"
            [attr.aria-pressed]="instrument() === 'guitar'"
            (click)="instrument.set('guitar')"
          >
            Guitar
          </button>
          <button
            type="button"
            [class.active]="instrument() === 'piano'"
            [attr.aria-pressed]="instrument() === 'piano'"
            (click)="instrument.set('piano')"
          >
            Piano
          </button>
        </div>
      </div>

      @if (cards().length === 0) {
        <p class="cd-empty">No chords in this song yet.</p>
      } @else {
        <div class="cd-grid">
          @if (instrument() === 'guitar') {
            @for (card of guitarCards(); track card.chord) {
              <div
                class="cd-card"
                [class.active]="card.chord === activeChord()"
                [attr.aria-label]="card.chord + ' guitar fingering'"
              >
                <div class="cd-name">{{ card.chord }}</div>
                <svg viewBox="0 0 84 92" class="cd-svg-guitar" aria-hidden="true">
                  @if (card.baseFret === 1) {
                    <line x1="16" y1="18" x2="66" y2="18" class="cd-nut" />
                  } @else {
                    <text x="6" y="30" class="cd-fret-label">{{ card.baseFret }}fr</text>
                  }
                  @for (s of strings; track s) {
                    <line [attr.x1]="16 + s * 10" y1="18" [attr.x2]="16 + s * 10" y2="82" class="cd-wire" />
                  }
                  @for (f of frets; track f) {
                    <line x1="16" [attr.y1]="18 + f * 16" x2="66" [attr.y2]="18 + f * 16" class="cd-wire" />
                  }
                  @for (fret of card.frets; track $index) {
                    @if (fret < 0) {
                      <text [attr.x]="16 + $index * 10" y="13" class="cd-mark">×</text>
                    } @else if (fret === 0) {
                      <circle [attr.cx]="16 + $index * 10" cy="10" r="2.7" class="cd-open" />
                    } @else {
                      <circle
                        [attr.cx]="16 + $index * 10"
                        [attr.cy]="18 + (fret - card.baseFret + 0.5) * 16"
                        r="3.8"
                        class="cd-dot"
                      />
                    }
                  }
                </svg>
              </div>
            }
          } @else {
            @for (card of pianoCards(); track card.chord) {
              <div
                class="cd-card cd-card-piano"
                [class.active]="card.chord === activeChord()"
                [attr.aria-label]="card.chord + ' piano voicing'"
              >
                <div class="cd-head-row">
                  <span class="cd-name">{{ card.chord }}</span>
                  <span class="cd-notes">{{ card.labels.join(' · ') }}</span>
                </div>
                <svg viewBox="0 0 140 50" class="cd-svg-piano" aria-hidden="true">
                  @for (k of whiteKeys; track k.offset) {
                    <rect
                      [attr.x]="k.x"
                      y="2"
                      width="9.5"
                      height="46"
                      rx="1"
                      class="cd-white-key"
                      [class.lit]="card.notes.includes(k.offset)"
                    />
                  }
                  @for (k of blackKeys; track k.offset) {
                    <rect
                      [attr.x]="k.x"
                      y="2"
                      width="6"
                      height="29"
                      rx="1"
                      class="cd-black-key"
                      [class.lit]="card.notes.includes(k.offset)"
                    />
                  }
                </svg>
              </div>
            }
          }
        </div>
      }
    </div>
  `,
  styles: [`
    .cd-strip {
      display: flex;
      flex-direction: column;
      gap: 10px;
      padding: 12px 14px;
      border-radius: 12px;
      background: var(--inset-bg);
      border: 1px solid var(--border-color);
    }
    .cd-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .cd-title {
      font-size: 0.78rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
    }
    .cd-toggle {
      display: inline-flex;
      border: 1px solid var(--border-color);
      border-radius: 8px;
      overflow: hidden;
      background: var(--card-bg);
    }
    .cd-toggle button {
      border: 0;
      background: transparent;
      color: var(--text-muted);
      padding: 4px 10px;
      font-size: 0.76rem;
      font-weight: 600;
      cursor: pointer;
    }
    .cd-toggle button.active {
      background: var(--accent);
      color: var(--on-accent);
    }
    .cd-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .cd-card {
      padding: 8px 10px;
      border-radius: 10px;
      border: 1px solid var(--border-color);
      background: var(--card-bg);
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 4px;
      min-width: 82px;
      transition: border-color 140ms ease, box-shadow 140ms ease;
    }
    .cd-card.active {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px var(--accent-tint);
    }
    .cd-card-piano {
      min-width: 152px;
      align-items: stretch;
    }
    .cd-head-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 6px;
    }
    .cd-name {
      font-family: var(--font-mono);
      font-weight: 700;
      font-size: 0.84rem;
      color: var(--accent);
    }
    .cd-notes {
      font-size: 0.7rem;
      color: var(--text-muted);
      font-family: var(--font-mono);
    }
    .cd-svg-guitar {
      width: 78px;
      height: 86px;
    }
    .cd-svg-piano {
      width: 144px;
      height: 48px;
    }
    .cd-nut {
      stroke: var(--text-main);
      stroke-width: 2.5;
    }
    .cd-wire {
      stroke: var(--border-strong, rgba(140, 150, 170, 0.45));
      stroke-width: 1;
    }
    .cd-fret-label {
      font-size: 7px;
      fill: var(--text-muted);
      font-family: var(--font-sans);
    }
    .cd-mark {
      font-size: 9px;
      fill: var(--text-muted);
      text-anchor: middle;
      font-family: var(--font-sans);
    }
    .cd-open {
      fill: none;
      stroke: var(--text-muted);
      stroke-width: 1.4;
    }
    .cd-dot {
      fill: var(--accent);
    }
    .cd-white-key {
      fill: #ffffff;
      stroke: #9ca3af;
      stroke-width: 0.8;
    }
    .cd-white-key.lit {
      fill: var(--accent);
      stroke: var(--accent);
    }
    .cd-black-key {
      fill: #1e293b;
      stroke: #0f172a;
      stroke-width: 0.6;
    }
    .cd-black-key.lit {
      fill: var(--accent-2);
    }
    .cd-empty {
      margin: 0;
      font-size: 0.82rem;
      color: var(--text-muted);
    }
  `],
})
export class ChordDiagramsComponent {
  readonly chords = input<string[]>([]);
  readonly activeChord = input('');

  readonly instrument = signal<'guitar' | 'piano'>('guitar');

  readonly strings = [0, 1, 2, 3, 4, 5];
  readonly frets = [0, 1, 2, 3, 4];
  readonly whiteKeys = PIANO_KEYS.filter((k) => !k.black);
  readonly blackKeys = PIANO_KEYS.filter((k) => k.black);

  readonly cards = computed(() => uniqueSongChords(this.chords()));
  readonly guitarCards = computed<GuitarVoicing[]>(() =>
    this.cards()
      .map((c) => lookupGuitarVoicing(c))
      .filter((v): v is GuitarVoicing => v !== null)
  );
  readonly pianoCards = computed<PianoVoicing[]>(() =>
    this.cards()
      .map((c) => lookupPianoNotes(c))
      .filter((v): v is PianoVoicing => v !== null)
  );
}
