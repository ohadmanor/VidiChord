import { ComponentFixture, TestBed } from '@angular/core/testing';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AudioService } from '../../services/audio.service';
import { StemMixerComponent } from './stem-mixer.component';

describe('StemMixerComponent', () => {
  let fixture: ComponentFixture<StemMixerComponent>;
  let component: StemMixerComponent;
  let audio: AudioService;

  beforeEach(async () => {
    vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {});
    vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
    await TestBed.configureTestingModule({
      imports: [StemMixerComponent],
    }).compileComponents();

    audio = TestBed.inject(AudioService);
    fixture = TestBed.createComponent(StemMixerComponent);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('offers separation trigger when not mixing', () => {
    const spy = vi.spyOn(component.separate, 'emit');
    const btn = fixture.nativeElement.querySelector('.mixer-action') as HTMLButtonElement;
    expect(btn.textContent).toContain('Separate stems');
    btn.click();
    expect(spy).toHaveBeenCalledTimes(1);
  });

  it('shows active preset highlight and resets fader on double-click', () => {
    audio.mixing.set(true);
    audio.applyPreset('No vocals');
    fixture.detectChanges();

    const activePresetBtn = fixture.nativeElement.querySelector('.presets button.active') as HTMLButtonElement;
    expect(activePresetBtn.textContent?.trim()).toBe('No vocals');

    component.resetLevel('vocals');
    expect(audio.levels().vocals).toBe(1);
  });
});
