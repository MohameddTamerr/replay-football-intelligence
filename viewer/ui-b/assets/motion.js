/* One motion system for RE:PLAY.

   Everything that moves reads from here, so the whole site feels like one hand
   instead of a different easing per element:
     - the numbers live in CSS custom properties on :root (--motion-*), so a
       stylesheet transition and a scripted animation share the same curve;
     - spring(target, keyframes, options) is the scripted path: it builds the
       curve from the same tokens and drives the element with the Web Animations
       API, which is what the sheets, cards and counters use when a CSS
       transition cannot express the travel;
     - prefers-reduced-motion collapses everything to a short, still fade.

   No dependencies, no build step. */
(function () {
  const root = document.documentElement;

  /* the spring: fast, damped, never cartoonish. Two of them, because a sheet
     travelling half the screen and a button pressing in are not the same
     gesture. */
  const TOKENS = {
    '--motion-spring-sheet': 'cubic-bezier(.22,1.12,.32,1)',
    '--motion-spring-card': 'cubic-bezier(.2,.9,.24,1)',
    '--motion-spring-press': 'cubic-bezier(.34,1.56,.64,1)',
    '--motion-sheet-ms': '420ms',
    '--motion-card-ms': '320ms',
    '--motion-press-ms': '140ms',
    '--motion-screen-ms': '300ms',
    '--motion-stagger-ms': '40ms',
  };
  for (const name of Object.keys(TOKENS)) {
    if (!root.style.getPropertyValue(name)) root.style.setProperty(name, TOKENS[name]);
  }

  const reduced = () => {
    try { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; } catch (err) { return false; }
  };

  const token = name => getComputedStyle(root).getPropertyValue(name).trim();

  /* the sheet's curve is the spring; a CSS transition can take it directly */
  function curve(kind) {
    const map = { sheet: '--motion-spring-sheet', card: '--motion-spring-card', press: '--motion-spring-press' };
    return token(map[kind] || map.card) || TOKENS['--motion-spring-card'];
  }

  function duration(kind) {
    const map = { sheet: '--motion-sheet-ms', card: '--motion-card-ms', press: '--motion-press-ms', screen: '--motion-screen-ms' };
    return parseInt(token(map[kind] || map.card) || '320', 10);
  }

  /* spring(element, keyframes, { kind, delay, fill, onDone }) -> the Animation
     A keyframe list is the normal WAAPI shape; the easing is the spring token
     for that kind, and reduced motion turns the travel into a still fade. */
  function spring(element, keyframes, options) {
    const opts = options || {};
    if (!element || typeof element.animate !== 'function') {
      if (typeof opts.onDone === 'function') opts.onDone();
      return null;
    }
    const still = reduced();
    const frames = still
      ? keyframes.map((frame, index) => (index === 0 ? { opacity: 0 } : { opacity: frame.opacity === undefined ? 1 : frame.opacity }))
      : keyframes;
    const timing = {
      duration: still ? 120 : (opts.duration || duration(opts.kind)),
      delay: opts.delay || 0,
      easing: still ? 'linear' : (opts.easing || curve(opts.kind)),
      fill: opts.fill || 'both',
    };
    const animation = element.animate(frames, timing);
    if (typeof opts.onDone === 'function') {
      animation.addEventListener('finish', () => opts.onDone(), { once: true });
    }
    return animation;
  }

  /* the sheet gesture: up from the bottom, with a small overshoot the spring
     already carries. Used by assets/picker-sheet.js and by any panel that
     arrives from the edge. */
  function sheetIn(element, from) {
    const start = from || 'translate3d(0, 100%, 0)';
    return spring(element, [
      { transform: start, opacity: 0.6 },
      { transform: 'translate3d(0, 0, 0)', opacity: 1 },
    ], { kind: 'sheet' });
  }

  function sheetOut(element, to) {
    const end = to || 'translate3d(0, 100%, 0)';
    return spring(element, [
      { transform: 'translate3d(0, 0, 0)', opacity: 1 },
      { transform: end, opacity: 0 },
    ], { kind: 'sheet' });
  }

  /* cards, list rows and screens: a short rise and fade, staggered by index so
     a list arrives as one gesture rather than ten separate ones */
  function rise(element, index) {
    const stagger = parseInt(token('--motion-stagger-ms') || '40', 10);
    return spring(element, [
      { transform: 'translate3d(0, 10px, 0)', opacity: 0 },
      { transform: 'translate3d(0, 0, 0)', opacity: 1 },
    ], { kind: 'card', delay: Math.min(index || 0, 8) * stagger });
  }

  /* the counters: one number climbing to another, on the same curve */
  function count(element, from, to, options) {
    const opts = options || {};
    if (!element) return null;
    if (reduced()) {
      element.textContent = String(to);
      if (typeof opts.onDone === 'function') opts.onDone();
      return null;
    }
    const span = duration('card') * 3;
    const start = performance.now();
    let frame = 0;
    const step = now => {
      const progress = Math.min(1, (now - start) / span);
      /* the same spring shape, sampled: quick out, settled in */
      const eased = 1 - Math.pow(1 - progress, 3);
      element.textContent = String(Math.round(from + (to - from) * eased));
      if (progress < 1) frame = requestAnimationFrame(step);
      else if (typeof opts.onDone === 'function') opts.onDone();
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }

  /* a screen change: the panel that leaves steps back, the one that arrives
     rises, both on the card curve */
  function screen(element) {
    return spring(element, [
      { transform: 'translate3d(0, 14px, 0)', opacity: 0 },
      { transform: 'translate3d(0, 0, 0)', opacity: 1 },
    ], { kind: 'screen' });
  }

  window.ReplayMotion = {
    tokens: TOKENS, curve, duration, spring, sheetIn, sheetOut, rise, count, screen,
    get reduced() { return reduced(); },
  };
})();
