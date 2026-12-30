/* Fixtures, results and the match view, in UI A.

   Same source as UI B: SportScore, through the one data API in
   viewer/ui-b/assets/fixtures.js (schedule, match, standings, headToHead). This
   file only draws. A club whose name SportScore does not know says so quietly
   instead of showing an empty box, and every number on screen comes from their
   payload. */
(function () {
  const api = window.ReplayApi;
  const { escape: esc, seconds } = api;
  const T = window.replayTeamData;

  const crest = (src, name) => (src
    ? `<img class="fx-crest" src="${esc(src)}" alt="" loading="lazy">`
    : `<span class="fx-crest is-empty" aria-hidden="true">${esc(String(name || '?').trim().charAt(0))}</span>`);

  const when = match => {
    const labels = window.ReplayFixtures.labels;
    const date = new Date(match.time);
    if (isNaN(date.getTime())) return '';
    return `${labels.day(match.time)} · ${labels.time(match.time)}`;
  };

  const score = match => (match.homeScore === null || match.homeScore === undefined
    ? 'v' : `${match.homeScore}–${match.awayScore}`);

  /* the club whose schedule SportScore actually knows: the demo clubs are design
     names, so the first club that resolves is the one the card speaks for */
  async function schedule(app) {
    const fixtures = window.ReplayFixtures;
    if (!fixtures?.schedule) return { club: null, team: null, matches: [], reason: 'no_api' };
    /* the club this person is signed in to first: that is the club whose
       fixtures belong on the screen. The team list is the fallback. */
    const signed = window.replayClub;
    const clubs = [
      ...(signed ? [{ name: signed.name, slug: signed.slug || signed.id }] : []),
      ...(app.teams?.clubs || []),
    ];
    for (const club of clubs.slice(0, 3)) {
      try {
        const data = await fixtures.schedule({ name: club.name, slug: club.id });
        if (data?.team && data.matches?.length) return { club, team: data.team, matches: data.matches };
      } catch { /* try the next club */ }
    }
    return { club: clubs[0] || null, team: null, matches: [], reason: 'no_team' };
  }

  /* SportScore asks for one visible credit wherever its data is drawn. UI A
     reads the same source as UI B, so its cards carry the same quiet line. */
  const credit = '<p class="fine fx-credit"><a href="https://sportscore.com/" target="_blank" rel="dofollow">Powered by SportScore</a></p>';

  const upcoming = matches => matches.filter(m => m.status === 'upcoming')
    .sort((a, b) => new Date(a.time) - new Date(b.time));
  const played = matches => matches.filter(m => m.status !== 'upcoming' && m.homeScore !== null && m.homeScore !== undefined)
    .sort((a, b) => new Date(b.time) - new Date(a.time));

  function nextCard(data) {
    if (data.reason === 'no_api') return '';
    const next = upcoming(data.matches)[0];
    if (!next) {
      return `<section class="card fx-card"><h2>Next fixture</h2><p class="fine">${data.team
        ? 'SportScore has no fixture ahead for this club.'
        : 'SportScore does not know this club. The club list is the sample from the design.'}</p></section>`;
    }
    const home = data.team && next.homeSlug === data.team.slug;
    return `<section class="card fx-card">
      <h2>Next fixture <small>${esc(next.competition || '')}</small></h2>
      <div class="fx-line">
        <span class="fx-side">${crest(next.homeLogo, next.home)}<b>${esc(next.home)}</b></span>
        <span class="fx-when">${esc(when(next))}<em>${home ? 'home' : 'away'}</em></span>
        <span class="fx-side">${crest(next.awayLogo, next.away)}<b>${esc(next.away)}</b></span>
      </div>
      <p class="fine">From SportScore, the same source UI B reads. Times are Cairo time.</p>
      ${credit}
    </section>`;
  }

  function resultsCard(data) {
    const rows = played(data.matches).slice(0, 5);
    if (!rows.length) return '';
    return `<section class="card fx-card"><h2>Recent results <small>last ${rows.length}</small></h2>
      <ul class="fx-results">${rows.map(match => `<li>
        <button type="button" class="fx-result" data-fx-match="${esc(match.id)}">
          <span class="fx-date">${esc(when(match))}</span>
          <span class="fx-team">${crest(match.homeLogo, match.home)}${esc(match.home)}</span>
          <b class="fx-score">${esc(score(match))}</b>
          <span class="fx-team away">${esc(match.away)}${crest(match.awayLogo, match.away)}</span>
          <span class="fx-comp">${esc(match.competition || '')}</span>
        </button></li>`).join('')}</ul>
      <p class="fine">Open a result for the line-up, the table and the head-to-head.</p>${credit}</section>`;
  }

  /* -- the match view ------------------------------------------------------- */
  function lineupTable(lineups) {
    const side = (team, title) => {
      const rows = (team?.players || []).map(player => `<tr>
        <td class="fx-num">${esc(player.number ?? '')}</td>
        <td>${player.photo ? `<img class="fx-face" src="${esc(player.photo)}" alt="" loading="lazy">` : '<span class="fx-face is-empty"></span>'}${esc(player.name || '')}</td>
        <td class="fx-pos">${esc(player.position || player.pos || '')}</td></tr>`).join('');
      return `<div class="fx-lineup"><h3>${esc(title)}</h3>${rows
        ? `<table class="table"><thead><tr><th>#</th><th>Player</th><th>Pos</th></tr></thead><tbody>${rows}</tbody></table>`
        : '<p class="fine">No line-up in SportScore for this match.</p>'}</div>`;
    };
    if (!lineups) return '<p class="fine">No line-up in SportScore for this match.</p>';
    const home = lineups.home || lineups[0];
    const away = lineups.away || lineups[1];
    return `<div class="fx-lineups">${side(home, home?.name || 'Home')}${side(away, away?.name || 'Away')}</div>`;
  }

  /* SportScore answers a competition with tables[] - one per group - and each
     table holds rows[]: pos, team, team_logo, team_slug, p, w, d, l, gf, ga, gd,
     pts. Those are the names read here. The older spellings stay as fallbacks so
     a table cached by an earlier build cannot come back blank. */
  const ROW_FIELDS = {
    pos: ['pos', 'position', 'rank'],
    team: ['team', 'name'],
    logo: ['team_logo', 'logo'],
    slug: ['team_slug', 'slug'],
    p: ['p', 'played', 'games'],
    w: ['w', 'won', 'wins'],
    d: ['d', 'drawn', 'draws'],
    l: ['l', 'lost', 'losses'],
    gd: ['gd', 'goal_difference'],
    pts: ['pts', 'points'],
  };

  function cell(row, field) {
    for (const key of ROW_FIELDS[field]) {
      const value = row[key];
      if (value !== null && value !== undefined && value !== '') return value;
    }
    return '';
  }

  /* every group that actually carries rows, so a cup with two groups shows both
     instead of silently dropping the second one */
  function standingsGroups(table) {
    if (!table) return [];
    const groups = Array.isArray(table.tables)
      ? table.tables.map(entry => ({ group: (entry && entry.group) || '', rows: (entry && Array.isArray(entry.rows)) ? entry.rows : [] }))
      : [{ group: '', rows: table.standings || table.table || table.rows }];
    return groups.filter(entry => Array.isArray(entry.rows) && entry.rows.length);
  }

  function standingsTable(table) {
    const groups = standingsGroups(table);
    if (!groups.length) return '<p class="fine">SportScore has no table for this competition.</p>';
    const club = window.replayClub || null;
    const ours = row => Boolean(club) && (
      (club.slug && String(cell(row, 'slug')) === String(club.slug))
      || (club.name && String(cell(row, 'team')).trim().toLowerCase() === String(club.name).trim().toLowerCase()));
    const competition = (table && table.competition) || '';
    return groups.map(entry => `${groups.length > 1 && entry.group ? `<h4 class="fx-group">${esc(entry.group)}</h4>` : ''}
      <table class="table fx-table"><thead><tr><th>#</th><th>Team</th><th>P</th><th>W</th><th>D</th><th>L</th><th>GD</th><th>Pts</th></tr></thead>
      <tbody>${entry.rows.map(row => `<tr${ours(row) ? ' class="is-club"' : ''}>
        <td>${esc(cell(row, 'pos'))}</td>
        <td>${crest(cell(row, 'logo'), cell(row, 'team'))}${esc(cell(row, 'team'))}</td>
        <td>${esc(cell(row, 'p'))}</td><td>${esc(cell(row, 'w'))}</td>
        <td>${esc(cell(row, 'd'))}</td><td>${esc(cell(row, 'l'))}</td>
        <td>${esc(cell(row, 'gd'))}</td><td><b>${esc(cell(row, 'pts'))}</b></td></tr>`).join('')}</tbody></table>`).join('')
      + (competition ? `<p class="fine">${esc(competition)}</p>` : '');
  }

  function h2hList(meetings) {
    const list = (meetings || []).slice(0, 5);
    if (!list.length) return '<p class="fine">SportScore has no earlier meetings on file.</p>';
    return `<ul class="fx-h2h">${list.map(m => `<li><span>${esc(m.time ? new Date(m.time).toLocaleDateString() : '')}</span>
      <span>${esc(m.home || '')} ${esc(score({ homeScore: m.homeScore ?? m.home_score, awayScore: m.awayScore ?? m.away_score }))} ${esc(m.away || '')}</span>
      <span>${esc(m.competition || '')}</span></li>`).join('')}</ul>`;
  }

  async function openMatch(app, matchId) {
    const fixtures = window.ReplayFixtures;
    const dialog = document.createElement('dialog');
    dialog.className = 'fx-view';
    dialog.setAttribute('aria-label', 'Match view');
    dialog.innerHTML = `<div class="fx-view-head"><h2>Match</h2><button type="button" class="btn ghost" data-fx-close>Close</button></div>
      <p class="fine" role="status">Reading the match from SportScore…</p>`;
    document.body.append(dialog);
    dialog.addEventListener('close', () => dialog.remove());
    dialog.querySelector('[data-fx-close]').addEventListener('click', () => dialog.close());
    dialog.showModal();
    try {
      const match = await fixtures.match(matchId);
      const [table, h2h] = await Promise.all([
        fixtures.standings(match.competitionSlug || (match.competition || '').toLowerCase().replace(/\s+/g, '-')),
        fixtures.headToHead(match.homeSlug, match.awaySlug),
      ]);
      const meetings = (h2h && (h2h.matches || h2h.meetings || h2h.results)) || [];
      dialog.innerHTML = `<div class="fx-view-head">
          <div><p class="eyebrow">${esc(match.competition || 'Match')}${match.round ? ` · ${esc(match.round)}` : ''}</p>
            <h2>${esc(match.home)} ${esc(score(match))} ${esc(match.away)}</h2>
            <p class="fine">${esc(when(match))}${match.venue ? ` · ${esc(match.venue)}` : ''}</p></div>
          <button type="button" class="btn ghost" data-fx-close>Close</button></div>
        <div class="fx-view-grid">
          <section><h3>Line-up</h3>${lineupTable(match.lineups)}</section>
          <section><h3>Table</h3>${standingsTable(table)}</section>
          <section><h3>Head to head</h3>${h2hList(meetings)}</section>
        </div>${credit}`;
      dialog.querySelector('[data-fx-close]').addEventListener('click', () => dialog.close());
    } catch (error) {
      dialog.querySelector('[role=status]').textContent = `SportScore did not answer. ${error.message}`;
    }
  }

  /* paint into a host element; returns a function that removes the listeners */
  async function paint(app, host, which) {
    if (!host) return () => {};
    const data = await schedule(app);
    /* the credit is on the section, not on one card: every page that draws
       SportScore data carries it, including the ones with nothing to draw */
    host.innerHTML = `${nextCard(data)}${resultsCard(data)}${credit}`;
    const onClick = event => {
      const button = event.target.closest('[data-fx-match]');
      if (button) openMatch(app, button.dataset.fxMatch);
    };
    host.addEventListener('click', onClick);
    return () => host.removeEventListener('click', onClick);
  }

  window.ReplayUiAFixtures = { paint, openMatch, schedule, standingsGroups, standingsTable };
})();
