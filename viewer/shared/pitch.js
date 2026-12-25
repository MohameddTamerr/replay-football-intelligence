/* A top-down pitch drawn from the reconstructed positions.

   Metres in, pixels out. The far touchline is at the top, as in the broadcast.
   Only positions the pipeline produced are drawn: observed samples are solid,
   inferred ones are hollow, and a missing player is simply not there. */
(function () {
  const HALF_L = 52.5;
  const HALF_W = 34;
  const MARGIN = 3.5;
  const TEAM = { TEAM_A: ['#FFD200', '#14181F'], TEAM_B: ['#E8112D', '#FFFFFF'] };
  const OTHER = ['#DDE4F2', '#14181F'];

  class PitchView {
    constructor(canvas, { players, onPick } = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.players = new Map((players || []).map(player => [player.track_id, player]));
      this.frame = null;
      this.options = { selected: null, names: true, trail: null, heat: null, decision: null };
      this.spots = [];
      new ResizeObserver(() => this.draw()).observe(canvas);
      if (onPick) {
        const pick = event => {
          const box = canvas.getBoundingClientRect();
          const x = event.clientX - box.left;
          const y = event.clientY - box.top;
          let best = null;
          for (const spot of this.spots) {
            const distance = Math.hypot(spot.x - x, spot.y - y);
            if (distance < Math.max(14, spot.r * 1.6) && (!best || distance < best.distance)) best = { ...spot, distance };
          }
          return best;
        };
        canvas.addEventListener('click', event => onPick(pick(event)?.id ?? null));
        canvas.addEventListener('pointermove', event => { canvas.style.cursor = pick(event) ? 'pointer' : 'default'; });
      }
    }

    set(frame, options) {
      this.frame = frame;
      Object.assign(this.options, options);
      this.draw();
    }

    draw() {
      const { canvas, ctx } = this;
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (!width || !height) return;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
        canvas.width = Math.round(width * ratio);
        canvas.height = Math.round(height * ratio);
      }
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      const scale = Math.min(width / (2 * (HALF_L + MARGIN)), height / (2 * (HALF_W + MARGIN)));
      const X = x => width / 2 + x * scale;
      const Y = y => height / 2 - y * scale;
      const style = getComputedStyle(canvas);
      const turf = style.getPropertyValue('--rp-pitch').trim() || '#0B5C38';
      const stripe = style.getPropertyValue('--rp-pitch-alt').trim() || '#0E6640';
      ctx.fillStyle = turf;
      ctx.fillRect(0, 0, width, height);
      ctx.fillStyle = stripe;
      const band = width / 10;
      for (let i = 1; i < 10; i += 2) ctx.fillRect(i * band, 0, band, height);
      this.lines(X, Y, scale);
      this.spots = [];
      const { heat, trail, decision } = this.options;
      if (heat) this.heat(heat, X, Y, scale);
      if (trail) this.trail(trail, X, Y);
      if (decision) this.decision(decision, X, Y, false);
      if (this.frame) this.entities(X, Y, scale);
      if (decision) this.decision(decision, X, Y, true);
    }

    lines(X, Y, scale) {
      const { ctx } = this;
      ctx.strokeStyle = 'rgba(255,255,255,.5)';
      ctx.fillStyle = 'rgba(255,255,255,.6)';
      ctx.lineWidth = Math.max(1, scale * 0.16);
      ctx.setLineDash([]);
      const rect = (x0, y0, x1, y1) => ctx.strokeRect(X(x0), Y(y1), (x1 - x0) * scale, (y1 - y0) * scale);
      rect(-HALF_L, -HALF_W, HALF_L, HALF_W);
      ctx.beginPath(); ctx.moveTo(X(0), Y(HALF_W)); ctx.lineTo(X(0), Y(-HALF_W)); ctx.stroke();
      ctx.beginPath(); ctx.arc(X(0), Y(0), 9.15 * scale, 0, Math.PI * 2); ctx.stroke();
      for (const side of [-1, 1]) {
        const box = (depth, half) => rect(Math.min(side * HALF_L, side * (HALF_L - depth)), -half, Math.max(side * HALF_L, side * (HALF_L - depth)), half);
        box(16.5, 20.16);
        box(5.5, 9.16);
        ctx.beginPath(); ctx.arc(X(side * (HALF_L - 11)), Y(0), Math.max(1.2, scale * 0.25), 0, Math.PI * 2); ctx.fill();
        const reach = Math.acos(5.5 / 9.15);
        const facing = side > 0 ? Math.PI : 0;
        ctx.beginPath(); ctx.arc(X(side * (HALF_L - 11)), Y(0), 9.15 * scale, facing - reach, facing + reach); ctx.stroke();
      }
    }

    entities(X, Y, scale) {
      const { ctx } = this;
      const { selected, names } = this.options;
      const radius = Math.max(6, Math.min(12, scale * 1.35));
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const drawOne = ([id, x, y, observed]) => {
        const player = this.players.get(id);
        /* referees are tracked but not positioned, so the map never draws one */
        if (player && (player.team === 'REFEREE' || player.role === 'referee')) return;
        const [fill, ink] = TEAM[player?.team] || OTHER;
        const px = X(x);
        const py = Y(y);
        const chosen = id === selected;
        this.spots.push({ id, x: px, y: py, r: radius });
        if (chosen) {
          ctx.beginPath(); ctx.arc(px, py, radius + 5, 0, Math.PI * 2);
          ctx.strokeStyle = '#FFFFFF'; ctx.lineWidth = 2.5; ctx.setLineDash([]); ctx.stroke();
        }
        ctx.beginPath(); ctx.arc(px, py, radius, 0, Math.PI * 2);
        ctx.setLineDash(observed ? [] : [3, 2]);
        ctx.fillStyle = observed ? fill : 'rgba(5,10,24,.45)';
        ctx.strokeStyle = observed ? 'rgba(5,10,24,.55)' : fill;
        ctx.lineWidth = observed ? 1 : 2;
        ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
        if (names && radius >= 7) {
          ctx.fillStyle = observed ? ink : '#FFFFFF';
          ctx.font = `700 ${Math.round(radius * 0.95)}px system-ui, sans-serif`;
          ctx.fillText(String(id), px, py + 0.5);
        }
      };
      const rows = this.frame.e;
      rows.filter(row => row[0] !== selected).forEach(drawOne);
      rows.filter(row => row[0] === selected).forEach(drawOne);
      if (this.frame.b) {
        const [x, y, observed] = this.frame.b;
        ctx.beginPath(); ctx.arc(X(x), Y(y), Math.max(3.5, radius * 0.45), 0, Math.PI * 2);
        ctx.setLineDash(observed ? [] : [2, 2]);
        ctx.fillStyle = observed ? '#FFFFFF' : 'transparent';
        ctx.strokeStyle = observed ? '#14181F' : '#FFFFFF';
        ctx.lineWidth = 1.5;
        ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
      }
    }

    trail(points, X, Y) {
      const { ctx } = this;
      ctx.lineWidth = 2.5;
      ctx.lineJoin = 'round';
      ctx.strokeStyle = 'rgba(255,255,255,.75)';
      ctx.beginPath();
      let last = null;
      for (const [t, x, y] of points) {
        /* a gap in tracking stays a gap in the line */
        if (last === null || t - last > 200) ctx.moveTo(X(x), Y(y)); else ctx.lineTo(X(x), Y(y));
        last = t;
      }
      ctx.stroke();
    }

    heat(grid, X, Y, scale) {
      const { ctx } = this;
      const peak = Math.max(1, ...grid.flat());
      const w = (2 * HALF_L / grid[0].length) * scale;
      const h = (2 * HALF_W / grid.length) * scale;
      grid.forEach((row, r) => row.forEach((value, c) => {
        if (!value) return;
        ctx.fillStyle = `rgba(255,210,0,${0.12 + 0.6 * Math.sqrt(value / peak)})`;
        ctx.fillRect(X(-HALF_L) + c * w + 1, Y(HALF_W) + r * h + 1, w - 2, h - 2);
      }));
    }

    /* the choice that was made, the best-scored alternative, and who made it */
    decision(decision, X, Y, actorPass) {
      const { ctx } = this;
      const from = decision.actor_position;
      if (!from) return;
      if (actorPass) {
        const size = 13;
        ctx.strokeStyle = '#E8112D'; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
        ctx.strokeRect(X(from.x) - size, Y(from.y) - size, size * 2, size * 2);
        ctx.setLineDash([]);
        ctx.beginPath(); ctx.arc(X(from.x), Y(from.y), 7, 0, Math.PI * 2);
        ctx.fillStyle = '#FFD200'; ctx.fill(); ctx.strokeStyle = '#14181F'; ctx.lineWidth = 1; ctx.stroke();
        return;
      }
      const arrow = (to, color, dash, stretch = 0) => {
        let [ex, ey] = [X(to.x), Y(to.y)];
        const [sx, sy] = [X(from.x), Y(from.y)];
        const length = Math.hypot(ex - sx, ey - sy);
        /* a short carry would be hidden under the marker: keep its direction, make it visible */
        if (stretch && length < stretch) { ex = sx + (ex - sx) / length * stretch; ey = sy + (ey - sy) / length * stretch; }
        const angle = Math.atan2(ey - sy, ex - sx);
        ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 3; ctx.setLineDash(dash);
        ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke(); ctx.setLineDash([]);
        ctx.beginPath(); ctx.moveTo(ex, ey);
        ctx.lineTo(ex - 11 * Math.cos(angle - 0.45), ey - 11 * Math.sin(angle - 0.45));
        ctx.lineTo(ex - 11 * Math.cos(angle + 0.45), ey - 11 * Math.sin(angle + 0.45));
        ctx.closePath(); ctx.fill();
      };
      const best = decision.options.find(option => option.option_id === decision.best_option_id);
      if (best && best.x !== null) arrow(best, '#00D672', [9, 6]);
      if (decision.actual_endpoint) arrow(decision.actual_endpoint, '#FFD200', [], 44);
    }
  }

  window.ReplayPitch = { PitchView, HALF_L, HALF_W };
})();
