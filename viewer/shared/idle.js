/* Idle sign-out, shared by both interfaces.

   Five minutes with no interaction signs the workspace out and returns to the
   sign-in screen. It counts real interaction only - a pointer, a key, a wheel, a
   touch, a scroll - not the wall clock since sign-in, so a coach reading a match
   for twenty minutes stays signed in, and a laptop left open on the desk does
   not. Nothing is shown while the clock runs: the only visible event is the
   sign-in screen at the end. A tab that comes back into view re-arms the clock
   rather than signing out immediately for time spent in another tab. */
(function () {
  const MINUTES = 5;
  const EVENTS = ['pointerdown', 'keydown', 'wheel', 'touchstart', 'scroll', 'mousemove'];
  let timer = 0;
  let handler = null;
  let armed = false;

  const arm = () => {
    if (!handler) return;
    clearTimeout(timer);
    timer = setTimeout(() => {
      const run = handler;
      handler = null;
      try { run(); } catch { /* the caller's own failure must not loop */ }
    }, MINUTES * 60 * 1000);
  };

  function start(onIdle) {
    if (armed) return;
    armed = true;
    handler = onIdle;
    EVENTS.forEach(name => window.addEventListener(name, arm, { passive: true }));
    document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible') arm(); });
    arm();
  }

  /* a screen that already signs out (a button, a failed session) can stop the clock */
  function stop() {
    clearTimeout(timer);
    handler = null;
  }

  window.ReplayIdle = { start, stop, get minutes() { return MINUTES; } };
})();
