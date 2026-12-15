import { ComponentRef } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { WaveformComponent } from './waveform.component';

describe('WaveformComponent', () => {
  let fixture: ComponentFixture<WaveformComponent>;
  let component: WaveformComponent;
  let ref: ComponentRef<WaveformComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [WaveformComponent],
    }).compileComponents();

    fixture = TestBed.createComponent(WaveformComponent);
    component = fixture.componentInstance;
    ref = fixture.componentRef;
    ref.setInput('duration', 100);
    ref.setInput('currentTime', 25);
    ref.setInput('peaks', [0.2, 0.8, 0.5, 0.9]);
    fixture.detectChanges();
  });

  it('exposes accessible slider attributes and seeks via keyboard', () => {
    const seekSpy = vi.spyOn(component.onSeek, 'emit');
    const host = fixture.nativeElement.querySelector('[role="slider"]') as HTMLElement;
    expect(host.getAttribute('aria-valuemax')).toBe('100');
    expect(host.getAttribute('aria-valuenow')).toBe('25');

    host.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    expect(seekSpy).toHaveBeenCalledWith(30);

    host.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));
    expect(seekSpy).toHaveBeenCalledWith(20);
  });
});
