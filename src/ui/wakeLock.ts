/**
 * Lightweight Screen Wake Lock helper (`navigator.wakeLock?.request('screen')`).
 * Keeps mobile screens awake during local audio separation or lyric generation,
 * re-acquires cleanly on `visibilitychange`, and degrades to a safe no-op where unsupported.
 */

interface WakeLockSentinelLike {
  readonly released?: boolean;
  release(): Promise<void>;
}

interface NavigatorWithWakeLock {
  readonly wakeLock?: {
    request(type: 'screen'): Promise<WakeLockSentinelLike>;
  };
}

/**
 * Acquire a screen wake lock if supported by the current browser.
 * Returns an idempotent cleanup callback that removes the visibility listener
 * and releases any held sentinel cleanly.
 */
export async function acquireScreenWakeLock(): Promise<() => void> {
  if (typeof navigator === 'undefined') {
    return () => undefined;
  }
  const wakeLock = (navigator as unknown as NavigatorWithWakeLock).wakeLock;
  if (!wakeLock || typeof wakeLock.request !== 'function') {
    return () => undefined;
  }

  let released = false;
  let sentinel: WakeLockSentinelLike | null = null;

  const requestLock = async (): Promise<void> => {
    if (released) return;
    try {
      const next = await wakeLock.request('screen');
      if (released) {
        await next.release().catch(() => undefined);
        return;
      }
      sentinel = next;
    } catch {
      // Ignore transient permission, low-battery, or hidden-tab rejections.
    }
  };

  const handleVisibilityChange = (): void => {
    if (released) return;
    if (typeof document !== 'undefined' && document.visibilityState === 'visible') {
      if (!sentinel || sentinel.released) {
        void requestLock();
      }
    }
  };

  await requestLock();

  if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
    document.addEventListener('visibilitychange', handleVisibilityChange);
  }

  return () => {
    if (released) return;
    released = true;
    if (typeof document !== 'undefined' && typeof document.removeEventListener === 'function') {
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    }
    const active = sentinel;
    sentinel = null;
    if (active) {
      void active.release().catch(() => undefined);
    }
  };
}
