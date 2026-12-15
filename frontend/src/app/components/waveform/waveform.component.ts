import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  NgZone,
  OnDestroy,
  effect,
  inject,
  input,
  output,
  viewChild,
} from '@angular/core';

@Component({
  selector: 'app-waveform',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  template: `
    <div
      #host
      class="wave-host"
      role="slider"
      tabindex="0"
      aria-label="Audio timeline"
      [attr.aria-valuemin]="0"
      [attr.aria-valuemax]="duration()"
      [attr.aria-valuenow]="currentTime()"
      (pointerdown)="onPointerDown($event)"
      (pointermove)="onPointerMove($event)"
      (pointerup)="onPointerUp($event)"
      (pointerleave)="hoverRatio = null; draw()"
      (keydown)="onKeyDown($event)"
    >
      <canvas #canvas class="wave-canvas"></canvas>
    </div>
  `,
  styles: [`
    :host {
      display: block;
      width: 100%;
      height: 100%;
    }
    .wave-host {
      position: relative;
      width: 100%;
      height: 100%;
      cursor: pointer;
      touch-action: none;
      border-radius: 6px;
      outline-offset: 2px;
    }
    .wave-canvas {
      width: 100%;
      height: 100%;
      display: block;
    }
  `],
})
export class WaveformComponent implements AfterViewInit, OnDestroy {
  readonly duration = input(0);
  readonly currentTime = input(0);
  readonly peaks = input<number[]>([]);
  readonly loopStart = input<number | null>(null);
  readonly loopEnd = input<number | null>(null);
  readonly onSeek = output<number>();

  private readonly hostRef = viewChild<ElementRef<HTMLElement>>('host');
  private readonly canvasRef = viewChild<ElementRef<HTMLCanvasElement>>('canvas');
  private readonly zone = inject(NgZone);
  private readonly elRef = inject(ElementRef<HTMLElement>);

  private resizeObserver: ResizeObserver | null = null;
  private themeObserver: MutationObserver | null = null;
  private dragging = false;
  protected hoverRatio: number | null = null;
  private palette = {
    accent: '#2563eb',
    accent2: '#8b5cf6',
    idleColor: 'rgba(120, 130, 150, 0.28)',
    loopBg: 'rgba(37, 99, 235, 0.14)',
  };

  constructor() {
    effect(() => {
      this.duration();
      this.currentTime();
      this.peaks();
      this.loopStart();
      this.loopEnd();
      this.draw();
    });
  }

  ngAfterViewInit(): void {
    this.refreshPalette();
    const host = this.hostRef()?.nativeElement;
    if (host && typeof ResizeObserver !== 'undefined') {
      this.zone.runOutsideAngular(() => {
        this.resizeObserver = new ResizeObserver(() => this.draw());
        this.resizeObserver.observe(host);
      });
    }
    if (typeof MutationObserver !== 'undefined' && typeof document !== 'undefined') {
      this.themeObserver = new MutationObserver(() => {
        this.refreshPalette();
        this.draw();
      });
      this.themeObserver.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['data-theme'],
      });
    }
    this.draw();
  }

  private refreshPalette(): void {
    const style = getComputedStyle(this.elRef.nativeElement);
    this.palette = {
      accent: style.getPropertyValue('--accent').trim() || '#2563eb',
      accent2: style.getPropertyValue('--accent-2').trim() || '#8b5cf6',
      idleColor: style.getPropertyValue('--wave-idle').trim() || 'rgba(120, 130, 150, 0.28)',
      loopBg: style.getPropertyValue('--accent-tint').trim() || 'rgba(37, 99, 235, 0.14)',
    };
  }

  ngOnDestroy(): void {
    this.resizeObserver?.disconnect();
    this.themeObserver?.disconnect();
  }

  protected draw(): void {
    const canvas = this.canvasRef()?.nativeElement;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = canvas.offsetWidth;
    const height = canvas.offsetHeight;
    if (width <= 0 || height <= 0) return;

    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const pxWidth = Math.round(width * dpr);
    const pxHeight = Math.round(height * dpr);
    if (canvas.width !== pxWidth || canvas.height !== pxHeight) {
      canvas.width = pxWidth;
      canvas.height = pxHeight;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const { accent, accent2, idleColor, loopBg } = this.palette;

    const dur = this.duration();
    const cur = this.currentTime();
    const lStart = this.loopStart();
    const lEnd = this.loopEnd();
    if (dur > 0 && lStart !== null && lEnd !== null && lEnd > lStart) {
      const lx1 = Math.max(0, (lStart / dur) * width);
      const lx2 = Math.min(width, (lEnd / dur) * width);
      ctx.fillStyle = loopBg;
      ctx.fillRect(lx1, 0, Math.max(2, lx2 - lx1), height);
    }

    const rawPeaks = this.peaks();
    const bars = rawPeaks.length > 0
      ? rawPeaks
      : new Array<number>(96).fill(0.18);

    const barWidth = width / bars.length;
    const gap = Math.min(2, Math.max(0.8, barWidth * 0.25));
    const progress = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;

    const grad = ctx.createLinearGradient(0, 0, width, 0);
    grad.addColorStop(0, accent);
    grad.addColorStop(1, accent2);

    bars.forEach((rawVal, idx) => {
      const val = Math.max(0.08, Math.min(1, rawVal));
      const x = idx * barWidth;
      const barH = Math.max(3, val * (height - 6));
      const y = (height - barH) / 2;
      const centerRatio = (idx + 0.5) / bars.length;
      const passed = centerRatio <= progress;

      ctx.beginPath();
      const w = Math.max(1, barWidth - gap);
      if (typeof ctx.roundRect === 'function') {
        ctx.roundRect(x + gap / 2, y, w, barH, Math.min(2, w / 2));
      } else {
        ctx.rect(x + gap / 2, y, w, barH);
      }
      ctx.fillStyle = passed ? grad : idleColor;
      ctx.fill();
    });

    if (this.hoverRatio !== null && dur > 0) {
      const hx = Math.max(0, Math.min(width, this.hoverRatio * width));
      ctx.fillStyle = accent;
      ctx.fillRect(hx - 1, 0, 2, height);
    }
  }

  protected onPointerDown(e: PointerEvent): void {
    if (this.duration() <= 0) return;
    this.dragging = true;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    this.seekFromEvent(e);
  }

  protected onPointerMove(e: PointerEvent): void {
    const canvas = this.canvasRef()?.nativeElement;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    this.hoverRatio = ratio;
    if (this.dragging && this.duration() > 0) {
      this.onSeek.emit(ratio * this.duration());
    } else {
      this.draw();
    }
  }

  protected onPointerUp(e: PointerEvent): void {
    if (!this.dragging) return;
    this.dragging = false;
    try {
      (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if pointer capture already released.
    }
  }

  protected onKeyDown(e: KeyboardEvent): void {
    if (this.duration() <= 0) return;
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      this.onSeek.emit(Math.min(this.duration(), this.currentTime() + 5));
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      this.onSeek.emit(Math.max(0, this.currentTime() - 5));
    }
  }

  private seekFromEvent(e: PointerEvent): void {
    const canvas = this.canvasRef()?.nativeElement;
    if (!canvas || this.duration() <= 0) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    this.onSeek.emit(ratio * this.duration());
  }
}
