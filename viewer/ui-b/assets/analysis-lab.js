/* RE:PLAY · the Analysis lab.
   Every number and every cell here comes from window.replayAnalysis, which
   tools/build_analysis.py generates from the tracking run in
   outputs/sample_match. Nothing is typed in by hand: if the run has no frames
   for a player or an interval, the panel says so instead of drawing a guess. */
(function () {
  const T = (en, ar) => ((window.ReplayI18n && window.ReplayI18n.lang) === 'ar' ? ar : en);
  const DATA = () => window.replayAnalysis || null;

  const COLS = 12;
  const ROWS = 8;

  function heatGrid(player, interval) {
    if (!player) return null;
    if (interval === null || interval === undefined || interval < 0) return player.heat;
    const slot = player.intervals && player.intervals[interval];
    return slot ? slot.heat : null;
  }

  function maxOf(grid) {
    let m = 0;
    (grid || []).forEach((row) => row.forEach((v) => { if (v > m) m = v; }));
    return m;
  }

  /* the pitch is drawn, not photographed: the same thin single-colour line
     language as the rest of the product, with the density as its only fill */
  function pitchSvg(grid, label) {
    const max = maxOf(grid);
    const W = 600;
    const H = 400;
    const cw = W / COLS;
    const ch = H / ROWS;
    let cells = '';
    if (grid && max > 0) {
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          const v = grid[r][c];
          if (!v) continue;
          const a = 0.10 + 0.72 * (v / max);
          cells += `<rect x="${(c * cw).toFixed(1)}" y="${(r * ch).toFixed(1)}" width="${cw.toFixed(1)}" height="${ch.toFixed(1)}" style="fill:var(--red);opacity:${a.toFixed(2)}"/>`;
        }
      }
    }
    const lines = `
      <rect x="1" y="1" width="${W - 2}" height="${H - 2}" fill="none" stroke="currentColor" stroke-width="1.2"/>
      <line x1="${W / 2}" y1="1" x2="${W / 2}" y2="${H - 1}" stroke="currentColor" stroke-width="1.2"/>
      <circle cx="${W / 2}" cy="${H / 2}" r="${H * 0.14}" fill="none" stroke="currentColor" stroke-width="1.2"/>
      <rect x="1" y="${H / 2 - H * 0.16}" width="${W * 0.055}" height="${H * 0.32}" fill="none" stroke="currentColor" stroke-width="1.2"/>
      <rect x="${W - 1 - W * 0.055}" y="${H / 2 - H * 0.16}" width="${W * 0.055}" height="${H * 0.32}" fill="none" stroke="currentColor" stroke-width="1.2"/>`;
    const empty = (!grid || max === 0)
      ? `<text x="${W / 2}" y="${H / 2 - 8}" text-anchor="middle" style="font:600 12px Inter,sans-serif;fill:currentColor;opacity:.6">${T('No tracked frames for this player in this interval', 'لا إطارات مرصودة لهذا اللاعب في هذه الفترة')}</text>`
      : '';
    return `<svg class="an-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}">
      <g style="color:var(--ink)">${cells}${lines}</g>${empty}
    </svg>`;
  }

  function options(list, selected, withAll, allLabel) {
    const first = withAll ? `<option value="">${allLabel}</option>` : '';
    return first + list.map((p) => `<option value="${p.id}"${String(p.id) === String(selected) ? ' selected' : ''}>${p.label} · ${p.team}</option>`).join('');
  }

  function shell(d) {
    const m = d.match;
    const teams = [...new Set(d.players.map((p) => p.team))].filter(Boolean);
    return `<div class="role-report an-lab" data-an-lab>
      <div class="pagehead">
        <div class="eyebrow"><i class="sq"></i>${T('CLUB · ANALYSIS', 'النادي · التحليل')}</div>
        <h1>${T('MATCH', 'تحليل')} <em>${T('INTELLIGENCE', 'المباراة')}</em></h1>
      </div>
      <div class="an-stats">
        <div class="an-stat"><b>${m.coverage}%</b><span>${T('BALL COVERAGE', 'تغطية الكرة')}</span><i>${m.ballObserved} ${T('observed', 'مرصودة')} + ${m.ballPredicted} ${T('predicted', 'متوقعة')} / ${m.frames}</i></div>
        <div class="an-stat"><b>${m.tracks}</b><span>${T('TRACKS', 'المسارات')}</span><i>${m.playerTracks} ${T('player tracks', 'مسار لاعب')}</i></div>
        <div class="an-stat"><b>${d.players.length}</b><span>${T('PLAYERS TRACKED', 'لاعبون مرصودون')}</span><i>${m.onPitchPoints} ${T('pitch points', 'نقطة على الأرض')}</i></div>
        <div class="an-stat"><b>${d.mistakes.decisionMistakes}</b><span>${T('DECISION MISTAKES', 'أخطاء قرار')}</span><i>${T('of', 'من')} ${d.mistakes.assessed} ${T('assessed', 'تم تقييمها')}</i></div>
      </div>
      <div class="an-controls">
        <label><span>${T('Player', 'اللاعب')}</span><select data-an-player>${options(d.players, d.players[0] && d.players[0].id, false, '')}</select></label>
        <label><span>${T('Compare with', 'قارن مع')}</span><select data-an-compare>${options(d.players, d.players[1] && d.players[1].id, true, T('Nobody', 'لا أحد'))}</select></label>
        <label><span>${T('Interval', 'الفترة')}</span><select data-an-interval><option value="-1">${T('Whole run', 'كل المدة')}</option>${d.intervals.map((iv, i) => `<option value="${i}">${iv.label}</option>`).join('')}</select></label>
        <label><span>${T('Team', 'الفريق')}</span><select data-an-team><option value="">${T('Both teams', 'الفريقان')}</option>${teams.map((t) => `<option value="${t}">${t}</option>`).join('')}</select></label>
      </div>
      <div class="an-grid">
        <figure class="an-pitch" data-an-pitch></figure>
        <div class="an-side" data-an-side></div>
      </div>
      <div class="an-feed">
        <h3>${T('WHAT THE RUN ASSESSED', 'ما قيّمته الجولة')}</h3>
        <div class="an-feed-rows">
          <div class="an-feed-row"><b>${d.mistakes.assessed}</b><span>${T('events assessed', 'حدث تم تقييمه')}</span></div>
          <div class="an-feed-row"><b>${d.mistakes.playerLevel}</b><span>${T('player-level decisions', 'قرار على مستوى اللاعب')}</span></div>
          <div class="an-feed-row"><b>${d.mistakes.teamContext}</b><span>${T('team context only', 'سياق فريق فقط')}</span></div>
          <div class="an-feed-row"><b>${d.mistakes.insufficient}</b><span>${T('insufficient evidence', 'أدلة غير كافية')}</span></div>
          <div class="an-feed-row"><b>${d.mistakes.positioningEligible}</b><span>${T('positioning opportunities eligible', 'فرصة تمركز مؤهلة')}</span></div>
        </div>
        <p class="an-note">${T(
          'Counts come from the mistake stage of the same run. Only one decision mistake carries player-level evidence, so the feed does not attribute the rest to a player.',
          'الأرقام من مرحلة الأخطاء في نفس الجولة. خطأ قرار واحد فقط لديه دليل على مستوى اللاعب، ولذلك لا تُنسب البقية إلى لاعب.'
        )}</p>
      </div>
    </div>`;
  }

  function sideHtml(player, compare, interval, d) {
    if (!player) return '';
    const grid = heatGrid(player, interval);
    const total = (grid || []).reduce((s, row) => s + row.reduce((a, b) => a + b, 0), 0);
    const slot = interval >= 0 ? player.intervals[interval] : null;
    const frames = slot ? slot.frames : player.frames;
    const rows = [
      [T('Team', 'الفريق'), player.team || '—'],
      [T('Frames on pitch', 'إطارات على الأرض'), `${frames}`],
      [T('Predicted frames', 'إطارات متوقعة'), `${player.predictedFrames}`],
      [T('Mean position', 'متوسط التمركز'), `${player.meanX} , ${player.meanY} m`],
      [T('Cells with data', 'خلايا فيها بيانات'), `${(grid || []).flat().filter((v) => v > 0).length} / ${COLS * ROWS}`],
    ];
    const compareBlock = compare ? `
      <div class="an-compare">
        <h4>${T('AGAINST', 'مقابل')} ${compare.label}</h4>
        <div class="an-compare-grid">${pitchSvg(heatGrid(compare, interval), compare.label)}</div>
        <p>${T('Frames', 'إطارات')} ${interval >= 0 && compare.intervals[interval] ? compare.intervals[interval].frames : compare.frames} · ${T('Mean', 'المتوسط')} ${compare.meanX} , ${compare.meanY} m</p>
      </div>` : '';
    return `<div class="an-profile">
        <h3>${player.label}</h3>
        <dl>${rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('')}</dl>
        <p class="an-note">${T('Track label from the run. Jersey identity is unknown in this export, so the profile names the track, not the squad member.', 'تسمية المسار من الجولة. هوية القميص غير معروفة في هذا التصدير، فالبطاقة تسمي المسار لا اللاعب.')}</p>
      </div>
      ${compareBlock}`;
  }

  function paint(root) {
    const d = DATA();
    if (!d || !root) return;
    const sel = root.querySelector('[data-an-player]');
    const cmp = root.querySelector('[data-an-compare]');
    const itv = root.querySelector('[data-an-interval]');
    const tm = root.querySelector('[data-an-team]');
    const pitch = root.querySelector('[data-an-pitch]');
    const side = root.querySelector('[data-an-side]');
    if (!sel || !pitch || !side) return;

    const paintOptions = () => {
      const team = tm ? tm.value : '';
      const list = d.players.filter((p) => !team || p.team === team);
      const keep = sel.value;
      sel.innerHTML = options(list, keep, false, '');
      cmp.innerHTML = options(list, cmp.value, true, T('Nobody', 'لا أحد'));
      if (!list.some((p) => String(p.id) === String(sel.value)) && list[0]) sel.value = String(list[0].id);
    };

    const draw = () => {
      const player = d.players.find((p) => String(p.id) === String(sel.value));
      const compare = d.players.find((p) => String(p.id) === String(cmp.value));
      const interval = Number(itv.value);
      const grid = heatGrid(player, interval);
      const caption = player
        ? `${player.label} · ${interval >= 0 ? d.intervals[interval].label : T('whole run', 'كل المدة')}`
        : '';
      pitch.innerHTML = pitchSvg(grid, caption) + `<figcaption>${caption}</figcaption>`;
      side.innerHTML = sideHtml(player, compare, interval, d);
    };

    if (!root.dataset.anBound) {
      root.dataset.anBound = '1';
      sel.addEventListener('change', draw);
      cmp.addEventListener('change', draw);
      itv.addEventListener('change', draw);
      tm.addEventListener('change', () => { paintOptions(); draw(); });
    }
    paintOptions();
    draw();
  }

  function render() {
    const d = DATA();
    if (!d) {
      return `<div class="role-report"><div class="pagehead">
        <div class="eyebrow"><i class="sq"></i>${T('CLUB · ANALYSIS', 'النادي · التحليل')}</div>
        <h1>${T('MATCH', 'تحليل')} <em>${T('INTELLIGENCE', 'المباراة')}</em></h1>
      </div><p class="fx-empty">${T('The analysis data has not been generated for this build.', 'لم تُنشأ بيانات التحليل في هذا البناء.')}</p></div>`;
    }
    return shell(d);
  }

  window.ReplayAnalysisLab = { render, paint };
})();
