import {
  ChangeDetectionStrategy,
  Component,
  OnDestroy,
  effect,
  input,
  output,
  signal,
  untracked,
} from '@angular/core';
import { ProgressStep, RunOutcome, StepState, formatClock } from './run-progress.model';

const STATE_WORDS: Record<StepState, string> = {
  pending: 'Not started',
  running: 'In progress',
  done: 'Done',
  skipped: 'Skipped',
  failed: 'Stopped',
  needs_input: 'Needs your answer',
};

/**
 * One run, step by step: what is done, what is running and how far it has
 * got, and what comes next.
 */
@Component({
  selector: 'app-run-progress',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './run-progress.component.html',
  styleUrls: ['./run-progress.component.css'],
})
export class RunProgressComponent implements OnDestroy {
  readonly steps = input<ProgressStep[]>([]);
  readonly heading = input('Working…');
  readonly doneHeading = input('Done');
  readonly songTitle = input('');
  readonly songArtist = input('');
  readonly outcome = input<RunOutcome>('running');
  readonly nextText = input('');
  readonly retryLabel = input('Try again');
  readonly dismissLabel = input('Close');
  readonly retry = output<void>();
  readonly dismiss = output<void>();

  readonly now = signal(Date.now());
  private timer: ReturnType<typeof setInterval> | null = null;

  constructor() {
    effect(() => {
      const outcome = this.outcome();
      this.steps();
      untracked(() => this.now.set(Date.now()));
      if (outcome === 'running') {
        if (!this.timer) this.timer = setInterval(() => this.now.set(Date.now()), 1000);
      } else {
        this.stopTimer();
      }
    });
  }

  ngOnDestroy(): void {
    this.stopTimer();
  }

  private stopTimer(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  private get focus(): number {
    return this.steps().findIndex(
      (step) => step.state === 'running' || step.state === 'failed' || step.state === 'needs_input'
    );
  }

  get position(): number {
    const list = this.steps();
    if (this.outcome() === 'done') return list.length;
    const at = this.focus;
    if (at >= 0) return at + 1;
    const finished = list.filter((s) => s.state === 'done' || s.state === 'skipped').length;
    return Math.max(1, Math.min(list.length, finished + 1));
  }

  private get totalMs(): number {
    const t = this.now();
    return this.steps().reduce(
      (total, step) =>
        total +
        (step.state === 'running'
          ? step.startedAt === null ? 0 : Math.max(0, t - step.startedAt)
          : step.durationMs ?? 0),
      0
    );
  }

  get headline(): string {
    if (this.outcome() === 'done') return this.doneHeading();
    if (this.outcome() === 'needs_input') return 'Waiting for your answer';
    if (this.outcome() === 'failed') {
      const failed = this.steps().find((step) => step.state === 'failed');
      return failed ? `Stopped at “${failed.title}”` : 'This run stopped';
    }
    return this.heading();
  }

  get metaLine(): string {
    const count = this.steps().length;
    const total = formatClock(this.totalMs);
    switch (this.outcome()) {
      case 'done':
        return this.totalMs < 1000 ? `All ${count} steps done` : `All ${count} steps done in ${total}`;
      case 'failed':
        return `Stopped at step ${this.position} of ${count} · ${total}`;
      case 'needs_input':
        return `Paused at step ${this.position} of ${count}: your answer is needed`;
      default:
        return this.totalMs > 0 ? `Step ${this.position} of ${count} · ${total} elapsed` : 'Getting ready…';
    }
  }

  get announcement(): string {
    const running = this.steps().find((step) => step.state === 'running');
    return running && this.outcome() === 'running'
      ? `Step ${this.position} of ${this.steps().length}: ${running.title}`
      : this.headline;
  }

  sideText(step: ProgressStep, index: number): string {
    switch (step.state) {
      case 'running':
        return step.startedAt === null ? '' : formatClock(this.now() - step.startedAt);
      case 'done':
        return step.durationMs !== null && step.durationMs >= 1000
          ? `Done · ${formatClock(step.durationMs)}`
          : 'Done';
      case 'skipped':
        return 'Skipped';
      case 'failed':
        return 'Stopped';
      case 'needs_input':
        return 'Needs your answer';
      default: {
        const upNext =
          this.outcome() === 'running' && index === this.steps().findIndex((s) => s.state === 'pending');
        if (!upNext) return step.typicalShort;
        return step.typicalShort ? `Up next · ${step.typicalShort}` : 'Up next';
      }
    }
  }

  stateWord(step: ProgressStep): string {
    return STATE_WORDS[step.state];
  }

  barValue(step: ProgressStep): number | null {
    if (step.percent === null || step.percent <= 0) return null;
    return Math.min(99, Math.max(1, Math.round(step.percent)));
  }

  isSlow(step: ProgressStep): boolean {
    return (
      step.state === 'running' &&
      step.startedAt !== null &&
      (this.now() - step.startedAt) / 1000 > step.slowAfter
    );
  }
}
