import { TestBed } from '@angular/core/testing';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AudioService } from './audio.service';

describe('AudioService', () => {
  let service: AudioService;

  beforeEach(() => {
    vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {});
    vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);
    TestBed.configureTestingModule({});
    service = TestBed.inject(AudioService);
  });

  afterEach(() => {
    service.ngOnDestroy();
    vi.restoreAllMocks();
  });

  it('clamps negative seek targets to zero', () => {
    service.duration.set(60);
    service.currentTime.set(0.05);
    service.seekRelative(-0.1);
    expect(service.currentTime()).toBe(0);
  });

  it('clamps playback rate within 0.5x to 1.5x', () => {
    service.setPlaybackRate(0.2);
    expect(service.playbackRate()).toBe(0.5);
    service.setPlaybackRate(2.5);
    expect(service.playbackRate()).toBe(1.5);
    service.setPlaybackRate(0.85);
    expect(service.playbackRate()).toBe(0.85);
  });

  it('manages stem presets, mute, and solo calculations', () => {
    service.applyPreset('No vocals');
    expect(service.activePreset()).toBe('No vocals');
    expect(service.effectiveLevel('vocals')).toBe(0);
    expect(service.effectiveLevel('drums')).toBe(1);

    service.toggleSolo('bass');
    expect(service.activePreset()).toBeNull();
    expect(service.effectiveLevel('bass')).toBe(1);
    expect(service.effectiveLevel('drums')).toBe(0);

    service.toggleSolo('bass');
    service.toggleMute('drums');
    expect(service.effectiveLevel('drums')).toBe(0);
  });

  it('sets and clears valid loop intervals', () => {
    service.duration.set(120);
    service.setLoop(12, 16, 'Bar 4');
    expect(service.loopRange()).toEqual({ start: 12, end: 16, label: 'Bar 4' });
    service.clearLoop();
    expect(service.loopRange()).toBeNull();
  });
});
