/* RE:PLAY - the interaction layer.
   Figures count up when a screen lands, and every chart bar answers a pointer,
   a finger or the keyboard with its own value. Nothing here invents a number:
   it only reveals the ones the screen already holds. */
(function () {
  const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- figures count up ---------- */
  const FIGURES = '.statcard .r b, .rail .big b, .today b, .mtile b, .mhero b';

  /* A figure reads its value from the first frame. It used to count up over
     620 ms, which meant a refresh could show 87 matches where the page held 128:
     the same page looked like it held different numbers on every load. */
  function animateNumber(el) {
    if (!el || el.dataset.counted) return;
    el.dataset.counted = '1';
    return;
    const raw = (el.textContent || '').trim();
    const m = raw.match(/^([^\d]*)(\d[\d,]*(?:\.\d+)?)(.*)$/);
    if (!m) return;
    const target = Number(m[2].replace(/,/g, ''));
    el.dataset.counted = '1';
    if (!isFinite(target) || target === 0) return;
    if (reduceMotion) return;
    const prefix = m[1];
    const suffix = m[3];
    const decimals = (m[2].split('.')[1] || '').length;
    const started = performance.now();
    const span = 620;
    function frame(now) {
      const p = Math.min(1, (now - started) / span);
      const eased = 1 - Math.pow(1 - p, 3);
      const v = target * eased;
      el.textContent = prefix + (decimals ? v.toFixed(decimals) : String(Math.round(v))) + suffix;
      if (p < 1) requestAnimationFrame(frame);
      else el.textContent = raw;
    }
    requestAnimationFrame(frame);
  }

  function countUp(root) {
    (root || document).querySelectorAll(FIGURES).forEach(animateNumber);
  }

  /* ---------- a chart bar tells its value ---------- */
  let tip = null;

  function ensureTip() {
    if (tip && tip.isConnected) return tip;
    tip = document.createElement('div');
    tip.className = 'chart-tip';
    tip.setAttribute('role', 'status');
    tip.setAttribute('aria-live', 'polite');
    document.body.appendChild(tip);
    return tip;
  }

  function showTip(bar) {
    const value = bar.getAttribute('data-value');
    if (value === null) return;
    const el = ensureTip();
    el.textContent = value;
    el.classList.add('on');
    const r = bar.getBoundingClientRect();
    const half = el.offsetWidth / 2 || 30;
    const left = Math.min(window.innerWidth - half - 6, Math.max(half + 6, r.left + r.width / 2));
    el.style.left = left + 'px';
    el.style.top = Math.max(6, r.top - 34) + 'px';
  }

  function hideTip() {
    if (tip) tip.classList.remove('on');
  }

  const barOf = node => (node && node.closest ? node.closest('[data-value]') : null);

  document.addEventListener('pointerover', e => { const b = barOf(e.target); if (b) showTip(b); });
  document.addEventListener('pointerout', e => { const b = barOf(e.target); if (b) hideTip(); });
  document.addEventListener('focusin', e => { const b = barOf(e.target); if (b) showTip(b); });
  document.addEventListener('focusout', hideTip);
  document.addEventListener('click', e => {
    const b = barOf(e.target);
    if (!b) return;
    showTip(b);
    window.clearTimeout(showTip.timer);
    showTip.timer = window.setTimeout(hideTip, 1800);
  });

  /* ---------- run again whenever a screen is rendered ---------- */
  function boot() {
    countUp(document);
    const stage = document.getElementById('role-stage');
    if (!stage || !window.MutationObserver) return;
    new MutationObserver(list => {
      for (const mut of list) {
        if (mut.type === 'childList' && mut.addedNodes.length) { countUp(stage); return; }
      }
    }).observe(stage, { childList: true });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();

  window.ReplayInteract = { countUp };
})();
