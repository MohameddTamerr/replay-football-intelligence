/* The coach's home: his club's next match and his league table.

   A coach signing in wants two things before anything else - when do we play
   next, and where are we in the table. This block puts both at the top of the
   coach home:

     - the next match: opponent, competition, the date and kickoff in the
       visitor's own timezone, home or away, and a countdown that keeps ticking;
     - the league table for that club's competition, with his club's row marked
       and scrolled into view, and his position and points read off the row.

   The data is the site's own: assets/fixtures.js (SportScore) for the fixtures
   and the table. Nothing is invented - when SportScore has no fixture inside the
   window, or no table for the competition, the card says so in one calm line
   instead of showing a broken panel.

   The block is inserted at the top of the coach home only, and only once, so a
   repaint does not stack copies. */
(function () {
  const T = (en, ar) => (window.ReplayI18n && window.ReplayI18n.lang === 'ar' ? ar : en);
  const esc = value => String(value === null || value === undefined ? '' : value)
    .replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));

  /* SportScore names the same column differently across competitions, so the
     row is read through the spellings it actually sends */
  const FIELDS = {
    pos: ['pos', 'position', 'rank'],
    team: ['team', 'name'],
    slug: ['team_slug', 'slug'],
    p: ['p', 'played'],
    w: ['w', 'won'],
    d: ['d', 'drawn'],
    l: ['l', 'lost'],
    gd: ['gd', 'goal_difference'],
    pts: ['pts', 'points'],
  };
  function cell(row, field) {
    for (const key of FIELDS[field]) {
      const value = row[key];
      if (value !== null && value !== undefined && value !== '') return value;
    }
    return '';
  }

  function groupsOf(table) {
    if (!table) return [];
    const groups = Array.isArray(table.tables)
      ? table.tables.map(entry => ({ group: (entry && entry.group) || '', rows: (entry && entry.rows) || [] }))
      : [{ group: '', rows: table.standings || table.table || table.rows || [] }];
    return groups.filter(g => Array.isArray(g.rows) && g.rows.length);
  }

  /* the club row in Supabase says "Tottenham", the table says "Tottenham
     Hotspur", and the fixture feed has its own slug: all three name the same
     club, so the row is matched on slug, then on name, then on one name
     containing the other */
  const norm = value => String(value || '').toLowerCase().replace(/[^a-z0-9\u0600-\u06ff]+/g, ' ').trim();
  function sameClub(row, club, team) {
    const rowSlug = String(cell(row, 'slug') || '').toLowerCase();
    const rowName = norm(cell(row, 'team'));
    const candidates = [club, team].filter(Boolean);
    for (const candidate of candidates) {
      const slug = String(candidate.slug || '').toLowerCase();
      const name = norm(candidate.name);
      if (slug && rowSlug && slug === rowSlug) return true;
      if (name && rowName && name === rowName) return true;
      if (name.length >= 5 && rowName && (rowName.includes(name) || name.includes(rowName))) return true;
    }
    return false;
  }

  function minutesTo(iso) {
    const then = new Date(iso).getTime();
    if (isNaN(then)) return null;
    return Math.round((then - Date.now()) / 60000);
  }

  function countdownText(iso) {
    const minutes = minutesTo(iso);
    if (minutes === null) return '';
    if (minutes <= 0) return T('KICK OFF', '\u0627\u0646\u0637\u0644\u0642\u062a');
    const days = Math.floor(minutes / 1440);
    const hours = Math.floor((minutes % 1440) / 60);
    const mins = minutes % 60;
    if (days > 0) return `${days}d ${hours}h`;
    if (hours > 0) return `${hours}h ${String(mins).padStart(2, '0')}m`;
    return `${mins}m`;
  }

  /* the kickoff is shown where the visitor is, not where the match is */
  function kickoffText(iso) {
    const date = new Date(iso);
    if (isNaN(date.getTime())) return '';
    const locale = (window.ReplayI18n && window.ReplayI18n.lang === 'ar') ? 'ar-EG' : 'en-GB';
    const zone = (window.ReplayFixtures && window.ReplayFixtures.zoneLabel) ? window.ReplayFixtures.zoneLabel() : '';
    const day = date.toLocaleDateString(locale, { weekday: 'short', day: 'numeric', month: 'short' });
    const time = date.toLocaleTimeString(locale, { hour: '2-digit', minute: '2-digit' });
    return `${day} · ${time}${zone ? ' ' + zone : ''}`;
  }

  function matchCard(match, team, club) {
    if (!match) {
      return `<article class="ch-card ch-empty" data-ch-next>
        <p class="ch-tag">${T('NEXT MATCH', '\u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629 \u0627\u0644\u0642\u0627\u062f\u0645\u0629')}</p>
        <h3>${T('No fixture in the next 14 days', '\u0644\u0627 \u0645\u0628\u0627\u0631\u064a\u0627\u062a \u062e\u0644\u0627\u0644 \u0627\u0644\u0640\u0661\u0664 \u064a\u0648\u0645 \u0627\u0644\u0642\u0627\u062f\u0645\u0629')}</h3>
        <p class="ch-sub">${T('The prep session and the 3D review are ready until a match is imported.', '\u062c\u0644\u0633\u0629 \u0627\u0644\u062a\u062d\u0636\u064a\u0631 \u0648\u0645\u0631\u0627\u062c\u0639\u0629 \u0627\u0644\u0640\u0663D \u062c\u0627\u0647\u0632\u0629 \u062d\u062a\u0649 \u062a\u062a\u0633\u062c\u0644 \u0645\u0628\u0627\u0631\u0627\u0629.')}</p>
      </article>`;
    }
    const ours = String(team && team.slug || '').toLowerCase();
    const homeSlug = String(match.homeSlug || match.home_slug || '').toLowerCase();
    const atHome = ours ? homeSlug === ours : false;
    const opponent = atHome ? match.away : match.home;
    return `<article class="ch-card" data-ch-next>
      <p class="ch-tag">${T('NEXT MATCH', '\u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629 \u0627\u0644\u0642\u0627\u062f\u0645\u0629')}${match.competition ? ` · ${esc(match.competition)}` : ''}</p>
      <h3 class="ch-opponent">${esc(opponent || T('Opponent', '\u0627\u0644\u0645\u0646\u0627\u0641\u0633'))}</h3>
      <p class="ch-where">${atHome ? T('HOME', '\u0623\u0631\u0636\u0646\u0627') : T('AWAY', '\u062e\u0627\u0631\u062c \u0623\u0631\u0636\u0646\u0627')}${match.venue ? ` · ${esc(match.venue)}` : ''}</p>
      <p class="ch-kick">${esc(kickoffText(match.time))}</p>
      <p class="ch-count" data-ch-countdown>${esc(countdownText(match.time))}</p>
    </article>`;
  }

  function tableCard(table, club, team) {
    const groups = groupsOf(table);
    if (!groups.length) {
      return `<article class="ch-card ch-empty" data-ch-table>
        <p class="ch-tag">${T('LEAGUE TABLE', '\u062c\u062f\u0648\u0644 \u0627\u0644\u062f\u0648\u0631\u064a')}</p>
        <h3>${T('No table for this competition yet', '\u0645\u0641\u064a\u0634 \u062c\u062f\u0648\u0644 \u0644\u0644\u062f\u0648\u0631\u064a \u062f\u0647 \u0644\u0633\u0647')}</h3>
        <p class="ch-sub">${T('SportScore has no table for it. The rest of the workspace is unaffected.', 'SportScore \u0645\u0639\u0646\u062f\u0647\u0627\u0634 \u062c\u062f\u0648\u0644 \u0644\u0644\u062f\u0648\u0631\u064a \u062f\u0647. \u0628\u0627\u0642\u064a \u0627\u0644\u0648\u0648\u0631\u0643\u0633\u0628\u064a\u0633 \u0632\u064a \u0645\u0627 \u0647\u0648.')}</p>
      </article>`;
    }
    const rows = groups[0].rows;
    const mine = rows.find(row => sameClub(row, club, team)) || null;
    const body = rows.map(row => {
      const ours = sameClub(row, club, team);
      return `<tr${ours ? ' class="is-club" data-ch-club-row' : ''}>
        <td>${esc(cell(row, 'pos'))}</td>
        <td class="ch-team">${esc(cell(row, 'team'))}</td>
        <td>${esc(cell(row, 'p'))}</td>
        <td>${esc(cell(row, 'gd'))}</td>
        <td><b>${esc(cell(row, 'pts'))}</b></td>
      </tr>`;
    }).join('');
    return `<article class="ch-card ch-table-card" data-ch-table>
      <div class="ch-table-head">
        <p class="ch-tag">${T('LEAGUE TABLE', '\u062c\u062f\u0648\u0644 \u0627\u0644\u062f\u0648\u0631\u064a')}${(table && table.competition) ? ` · ${esc(table.competition)}` : ''}</p>
        ${mine ? `<p class="ch-standing"><b>${esc(cell(mine, 'pos'))}</b><span>${T('POS', '\u0627\u0644\u062a\u0631\u062a\u064a\u0628')}</span><b>${esc(cell(mine, 'pts'))}</b><span>${T('PTS', '\u0646\u0642\u0637\u0629')}</span></p>` : ''}
      </div>
      <div class="ch-table-scroll">
        <table class="table ch-table">
          <thead><tr><th>#</th><th>${T('Team', '\u0627\u0644\u0641\u0631\u064a\u0642')}</th><th>P</th><th>GD</th><th>Pts</th></tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    </article>`;
  }

  function skeleton() {
    return `<section class="ch-row" data-coach-next>
      <article class="ch-card is-loading"><p class="ch-tag">${T('NEXT MATCH', '\u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629 \u0627\u0644\u0642\u0627\u062f\u0645\u0629')}</p><h3>&nbsp;</h3><p class="ch-sub">${T('Reading the fixtures…', '\u0628\u0642\u0631\u0623 \u0627\u0644\u0645\u0628\u0627\u0631\u064a\u0627\u062a…')}</p></article>
      <article class="ch-card is-loading"><p class="ch-tag">${T('LEAGUE TABLE', '\u062c\u062f\u0648\u0644 \u0627\u0644\u062f\u0648\u0631\u064a')}</p><h3>&nbsp;</h3><p class="ch-sub">${T('Reading the table…', '\u0628\u0642\u0631\u0623 \u0627\u0644\u062c\u062f\u0648\u0644…')}</p></article>
    </section>`;
  }

  let timer = null;

  async function mount(root, role, route) {
    if (role !== 'coach') return;
    if (route && route !== 'home') return;
    /* the coach home is the home screen itself: the shell keeps one section per
       route and fills it for the signed-in role */
    /* the shell hands over the stage it just painted: that is the coach home,
       whichever id it carries */
    const host = (root && root.nodeType === 1)
      ? root
      : document.querySelector('#role-stage:not([hidden])') || document.querySelector('#web-home');
    if (!host) return;
    const existing = host.querySelector('[data-coach-next]');
    if (existing && existing.dataset.done === '1') return;
    const fx = window.ReplayFixtures;
    if (!fx || !fx.schedule) return;

    if (!existing) {
      host.insertAdjacentHTML('afterbegin', skeleton());
      const block = host.querySelector('[data-coach-next]');
      if (window.ReplayMotion && block) window.ReplayMotion.rise(block, 0);
    }
    const block = host.querySelector('[data-coach-next]');
    if (!block) return;

    const club = window.replayClub || null;
    let data = null;
    try {
      data = club ? await fx.schedule(club) : null;
    } catch (err) {
      data = null;
    }
    if (block.dataset.done === '1') return;

    const now = Date.now();
    const matches = ((data && data.matches) || [])
      .filter(m => m && m.time && new Date(m.time).getTime() > now)
      .sort((a, b) => new Date(a.time) - new Date(b.time));
    const next = matches[0] || null;
    const team = (data && data.team) || (club ? { name: club.name, slug: club.slug } : null);

    let table = null;
    const slug = next && (next.competitionSlug || String(next.competition || '').toLowerCase().replace(/\s+/g, '-'));
    if (slug && fx.standings) {
      try { table = await fx.standings(slug); } catch (err) { table = null; }
    }

    block.innerHTML = matchCard(next, team, club) + tableCard(table, club, team);
    block.dataset.done = '1';
    if (window.ReplayMotion) {
      const cards = block.querySelectorAll('.ch-card');
      cards.forEach((card, index) => window.ReplayMotion.rise(card, index));
    }

    /* the row that matters has to be visible without hunting for it */
    const mine = block.querySelector('[data-ch-club-row]');
    if (mine) {
      const scroller = block.querySelector('.ch-table-scroll');
      if (scroller) {
        const offset = mine.offsetTop - scroller.clientHeight / 2 + mine.clientHeight / 2;
        scroller.scrollTop = Math.max(0, offset);
      }
    }

    /* one countdown, replaced rather than stacked on every repaint */
    if (timer) clearInterval(timer);
    if (next && next.time) {
      const node = block.querySelector('[data-ch-countdown]');
      timer = setInterval(() => {
        if (!node || !node.isConnected) { clearInterval(timer); timer = null; return; }
        node.textContent = countdownText(next.time);
      }, 30000);
    }
  }

  window.ReplayCoachHome = { mount };
})();
