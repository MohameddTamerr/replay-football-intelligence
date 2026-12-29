/* The match that plays beside the account request.

   The panel on the right of REQUEST AN ACCOUNT is a pitch with player dots and
   a flagged-mistake card. Left still it is a picture; moving, it says what
   RE:PLAY does without a word: the ball travels, one player picks the wrong
   option, the pass path draws, the card comes in and its numbers settle.

   Rules it keeps: transform and opacity only, so nothing reflows and the form
   beside it never moves; one loop every nine seconds; and a calm, complete
   still for anyone who asked for reduced motion. */
(function () {
  const LOOP = 9000;
  const PASS_START = 800;
  const PASS_END = 4000;
  const CARD_IN = 4400;
  const COUNT_FROM = 5600;
  const COUNT_TO = 7200;
  const CARD_OUT = 8200;

  let raf = 0;
  let state = null;

  const reduceMotion = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function build(root) {
    const field = root.querySelector('.auth-field');
    if (!field) return null;
    const dots = [...field.querySelectorAll('.dots i')];
    if (dots.length < 3) return null;
    const card = field.querySelector('.auth-flag');
    const line = field.querySelector('.dots svg line');
    let ball = field.querySelector('.auth-ball');
    if (!ball) {
      ball = document.createElement('span');
      ball.className = 'auth-ball';
      ball.setAttribute('aria-hidden', 'true');
      field.append(ball);
    }
    /* the "21 → 92" on the card is the only pair of numbers worth counting */
    const counters = [];
    field.querySelectorAll('.auth-flag-body .c b').forEach(el => {
      const match = /^(\d+)\s*→\s*(\d+)$/.exec(el.textContent.trim());
      if (!match) return;
      el.textContent = '';
      const a = document.createElement('span');
      const arrow = document.createTextNode(' → ');
      const b = document.createElement('span');
      el.append(a, arrow, b);
      counters.push({ el: a, to: Number(match[1]) }, { el: b, to: Number(match[2]) });
    });
    const length = line && line.getTotalLength ? line.getTotalLength() : 0;
    return { field, dots, card, line, ball, counters, length, points: [] };
  }

  function measure(s) {
    const box = s.field.getBoundingClientRect();
    s.points = s.dots.map(dot => {
      const r = dot.getBoundingClientRect();
      return { x: r.left - box.left + r.width / 2, y: r.top - box.top + r.height / 2 };
    });
    s.width = box.width;
    s.height = box.height;
  }

  const ease = t => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
  const clamp = (v, min, max) => Math.max(min, Math.min(max, v));

  function paintBall(s, x, y, opacity) {
    s.ball.style.transform = `translate3d(${x - 7}px, ${y - 7}px, 0)`;
    s.ball.style.opacity = String(opacity);
  }

  function still(s) {
    if (s.ball) s.ball.style.opacity = '0';
    if (s.card) { s.card.style.opacity = '1'; s.card.style.transform = 'none'; }
    if (s.line) { s.line.style.strokeDashoffset = '0'; s.line.style.opacity = '1'; }
    s.counters.forEach(c => { c.el.textContent = String(c.to); });
  }

  function frame(now) {
    const s = state;
    if (!s) return;
    if (document.hidden || s.width === 0) { raf = requestAnimationFrame(frame); return; }
    const t = (now - s.startedAt) % LOOP;
    const pts = s.points;

    if (t < PASS_START) {
      paintBall(s, pts[0].x, pts[0].y, clamp(t / 260, 0, 1));
    } else if (t < PASS_END) {
      const legs = pts.length - 1;
      const progress = (t - PASS_START) / (PASS_END - PASS_START);
      const leg = Math.min(legs - 1, Math.floor(progress * legs));
      const within = ease((progress * legs) - leg);
      const from = pts[leg];
      const to = pts[leg + 1];
      /* a slight lift between players, so the ball reads as a pass not a slide */
      const lift = Math.sin(Math.PI * within) * 10;
      paintBall(s, from.x + (to.x - from.x) * within, from.y + (to.y - from.y) * within - lift, 1);
    } else if (t < CARD_IN) {
      const last = pts[pts.length - 1];
      paintBall(s, last.x, last.y, 1);
    } else {
      const last = pts[pts.length - 1];
      paintBall(s, last.x, last.y, t < CARD_OUT ? 1 : clamp(1 - (t - CARD_OUT) / 400, 0, 1));
    }

    if (s.line) {
      const draw = clamp((t - CARD_IN) / 1100, 0, 1);
      s.line.style.strokeDashoffset = String(s.length * (1 - draw));
      s.line.style.opacity = t < CARD_OUT ? '1' : String(clamp(1 - (t - CARD_OUT) / 400, 0, 1));
    }

    if (s.card) {
      const inT = clamp((t - CARD_IN) / 500, 0, 1);
      const outT = clamp((t - CARD_OUT) / 400, 0, 1);
      const shown = t < CARD_OUT ? ease(inT) : 1 - ease(outT);
      s.card.style.opacity = String(shown);
      s.card.style.transform = `translate3d(0, ${(1 - shown) * 14}px, 0)`;
    }

    const countT = clamp((t - COUNT_FROM) / (COUNT_TO - COUNT_FROM), 0, 1);
    s.counters.forEach(c => { c.el.textContent = String(Math.round(c.to * ease(countT))); });

    raf = requestAnimationFrame(frame);
  }

  function start(s) {
    if (raf) cancelAnimationFrame(raf);
    s.startedAt = performance.now();
    raf = requestAnimationFrame(frame);
  }

  function mount(root) {
    const host = root || document;
    /* only the account request screen: the sign-in screen keeps its own look */
    if (!host.querySelector('[data-auth-apply]')) return;
    const s = build(host);
    if (!s) return;
    state = s;
    measure(s);
    if (reduceMotion()) {
      still(s);
      s.field.classList.add('is-still');
      return;
    }
    s.field.classList.add('is-live');
    start(s);
    let resize = 0;
    window.addEventListener('resize', () => {
      clearTimeout(resize);
      resize = setTimeout(() => { if (state === s) measure(s); }, 150);
    });
  }

  window.ReplayAuthPitch = { mount };
})();
