import { ChangeDetectionStrategy, Component, inject, input, output } from '@angular/core';
import { STEM_NAMES, StemName } from '../../models/artifacts';
import { AudioService } from '../../services/audio.service';

/**
 * Four faders over the separated parts of the song.
 */
@Component({
  selector: 'app-stem-mixer',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './stem-mixer.component.html',
  styleUrls: ['./stem-mixer.component.css'],
})
export class StemMixerComponent {
  readonly audio = inject(AudioService);

  /** Why there are no stems, when there are none worth mixing. */
  readonly unavailable = input('');
  /** True while a separation job is running for this song. */
  readonly separating = input(false);
  readonly separate = output<void>();

  readonly stems = STEM_NAMES;

  readonly labels: Record<StemName, string> = {
    vocals: 'Vocals',
    drums: 'Drums',
    bass: 'Bass',
    other: 'Other',
  };

  readonly hints: Record<StemName, string> = {
    vocals: 'The singing',
    drums: 'Kit and percussion',
    bass: 'Bass guitar, synth bass',
    other: 'Guitars, keys, strings - everything else',
  };

  isMuted(name: StemName): boolean {
    return this.audio.muted().includes(name);
  }

  isSoloed(name: StemName): boolean {
    return this.audio.soloed().includes(name);
  }

  /** Dim a fader that is being silenced by somebody else's solo. */
  isSilenced(name: StemName): boolean {
    return this.audio.effectiveLevel(name) === 0;
  }

  percent(name: StemName): number {
    return Math.round(this.audio.levels()[name] * 100);
  }

  onLevel(name: StemName, event: Event): void {
    this.audio.setLevel(name, +(event.target as HTMLInputElement).value);
  }

  resetLevel(name: StemName): void {
    this.audio.setLevel(name, 1);
  }
}
