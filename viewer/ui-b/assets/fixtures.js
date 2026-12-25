/* Upcoming fixtures and match detail, from SportScore.
   Two sources on one screen: the played matches come from the club's imported
   TactiCore data, this strip is SportScore's own schedule. It sits low on the
   Matches screen and never blocks the rest of the page.

   SportScore's date endpoint is not usable for this: a day holds more matches
   than its 100 (or even 200) cap returns, so a club is simply missing from the
   slice. The team endpoint does the filtering on their side and returns the
   club's whole schedule, cups included:
     GET /api/v1/team/?slug=<team slug>   -> { team, matches[] }
   The team slug is resolved from their own search, never guessed, and a club
   whose row name differs from theirs ("Al Ahly SC" vs "Al Ahly FC") is found by
   searching the name with its club suffix dropped and with FC on either side.
   The resolved club is the candidate whose own schedule actually contains
   matches in the window, so a reserve side or a namesake in another country
   never stands in for it. Everything is cached for six hours. */
(function () {
  const API = 'https://sportscore.com/api/v1';
  const TTL = 6 * 60 * 60 * 1000;
  const GAP_MS = 1100;
  const PAST_DAYS = 30;
  const AHEAD_DAYS = 14;
  const UPCOMING_MAX = 5;
  const RESULTS_MAX = 2;
  const STORE_PREFIX = 'replay.sportscore.v2.';

  const norm = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  const slugify = (s) => norm(s).replace(/ /g, '-');
  const words = (name) => String(name || '').trim().split(/\s+/).filter(Boolean).length;
  /* reserve sides, youth sides and other sports share a club's name but are not
     the club: "Tottenham Hotspur U21", "F.C.Barcelona Futsal", "Barcelona BA" */
  const NOT_THE_CLUB = /(^| )(u ?\d{2}|women|womens|futsal|beach|reserves?|youth|academy|primavera|atletico|atletic|atl|ba|ii|iii|b|legends?)( |$)/;
  const CLUB_SUFFIX = /\s+(sc|fc|cf|afc|ac|club|calcio|sporting)$/i;

  function key(club) { return STORE_PREFIX + (club.slug || slugify(club.name)); }

  function read(club) {
    try {
      const raw = localStorage.getItem(key(club));
      if (!raw) return null;
      const hit = JSON.parse(raw);
      if (!hit || !hit.at || Date.now() - hit.at > TTL) return null;
      return hit;
    } catch (err) { return null; }
  }

  function write(club, value) {
    try { localStorage.setItem(key(club), JSON.stringify(value)); } catch (err) { /* private mode, full quota */ }
  }

  function getJSON(url) {
    return fetch(url, { headers: { accept: 'application/json' } }).then((res) => {
      if (!res.ok) throw new Error('sportscore ' + res.status);
      return res.json();
    });
  }

  const wait = (ms) => new Promise((done) => setTimeout(done, ms));

  /* the names to search for: the row's own name, the same without its club
     suffix, and with FC on either side, which is how "Barcelona" reaches
     "FC Barcelona" - SportScore's search matches names, not clubs */
  function searchTerms(name) {
    const base = String(name || '').trim();
    if (!base) return [];
    const bare = base.replace(CLUB_SUFFIX, '').trim();
    const out = [];
    [base, bare, 'FC ' + bare, bare + ' FC'].forEach((term) => {
      const t = term.trim();
      if (t && out.indexOf(t) === -1) out.push(t);
    });
    return out;
  }

  function candidatesFrom(teams) {
    return (teams || [])
      .filter((t) => t && t.slug && t.name && !NOT_THE_CLUB.test(norm(t.name)))
      .map((t) => ({ name: t.name, slug: t.slug }));
  }

  /* is this side of a fixture the club? SportScore names the same team two
     ways ("Barcelona" in search, "FC Barcelona" in a fixture), so a slug that
     ends in the club's slug counts, and so does a name that ends in the club's
     name. Reserve, youth and other-sport sides are never the club. */
  function isTeam(sideName, sideSlug, team) {
    const slug = team && team.slug;
    const name = norm(team && team.name);
    if (slug && sideSlug && (sideSlug === slug || sideSlug.slice(-(slug.length + 1)) === '-' + slug)) return true;
    const n = norm(sideName);
    return Boolean(name) && (n === name || n.slice(-(name.length + 1)) === ' ' + name) && !NOT_THE_CLUB.test(n);
  }

  function withinWindow(iso) {
    const t = new Date(iso).getTime();
    if (isNaN(t)) return false;
    const now = Date.now();
    return t >= now - PAST_DAYS * 864e5 && t <= now + AHEAD_DAYS * 864e5;
  }

  function matchId(m) {
    if (m.id) return m.id;
    const url = String(m.url || '');
    const parts = url.split('/').filter(Boolean);
    return parts.length ? parts[parts.length - 1] : '';
  }

  function slim(m) {
    return {
      id: matchId(m),
      home: m.home, away: m.away,
      homeSlug: m.home_slug, awaySlug: m.away_slug,
      homeLogo: m.home_logo, awayLogo: m.away_logo,
      homeScore: m.home_score, awayScore: m.away_score,
      status: m.status, statusText: m.status_text,
      time: m.time, competition: m.competition, competitionSlug: m.competition_slug,
    };
  }

  /* resolve the club's SportScore team, then take its own schedule */
  async function pull(club) {
    const cached = read(club);
    if (cached) return cached;

    const seen = {};
    const candidates = [];
    for (const term of searchTerms(club.name)) {
      let found = null;
      try { found = await getJSON(API + '/search/?q=' + encodeURIComponent(term)); } catch (err) { found = null; }
      candidatesFrom(found && found.teams).forEach((c) => {
        if (seen[c.slug]) return;
        seen[c.slug] = true;
        candidates.push(c);
      });
      if (candidates.length >= 5) break;
      await wait(GAP_MS);
    }

    if (!candidates.length) {
      const none = { at: Date.now(), team: null, matches: [], reason: 'no_team' };
      write(club, none);
      return none;
    }

    let best = null;
    for (const candidate of candidates.slice(0, 5)) {
      let page = null;
      try { page = await getJSON(API + '/team/?slug=' + encodeURIComponent(candidate.slug)); } catch (err) { page = null; }
      const list = (page && page.matches) || [];
      const own = list.filter((m) => isTeam(m.home, m.home_slug, candidate) || isTeam(m.away, m.away_slug, candidate));
      const inWindow = own.filter((m) => withinWindow(m.time)).length;
      const score = inWindow * 10 + (words(candidate.name) === words(club.name) ? 1 : 0);
      if (!best || score > best.score) best = { team: candidate, score, matches: own };
      await wait(GAP_MS);
    }

    const result = {
      at: Date.now(),
      team: best ? { name: best.team.name, slug: best.team.slug } : null,
      matches: best ? best.matches.map(slim) : [],
    };
    write(club, result);
    return result;
  }

  const LOCALE = () => (window.ReplayI18n && window.ReplayI18n.lang === 'ar' ? 'ar-EG' : 'en-GB');
  const isArabic = () => Boolean(window.ReplayI18n && window.ReplayI18n.lang === 'ar');

  function dayLabel(iso) {
    const d = new Date(iso);
    if (isNaN(d.getTime())) return '';
    return d.toLocaleDateString(LOCALE(), { weekday: 'short', day: '2-digit', month: 'short' }).toUpperCase();
  }

  function timeLabel(iso) {
    const d = new Date(iso);
    if (isNaN(d.getTime())) return '';
    return d.toLocaleTimeString(LOCALE(), { hour: '2-digit', minute: '2-digit', hour12: false });
  }

  function played(m) {
    return m.status !== 'upcoming' && m.homeScore !== null && m.homeScore !== undefined
      && m.awayScore !== null && m.awayScore !== undefined;
  }

  const crest = (src, cls) => (src
    ? `<img class="fx-crest${cls ? ' ' + cls : ''}" src="${src}" alt="" loading="lazy">`
    : `<span class="fx-crest${cls ? ' ' + cls : ''} is-empty"></span>`);

  const dateKey = (iso) => {
    const d = new Date(iso);
    return isNaN(d.getTime()) ? '' : `${d.getFullYear()}-${d.getMonth() + 1}-${d.getDate()}`;
  };

  const groundWord = (home) => (home
    ? (isArabic() ? 'على أرضه' : 'HOME')
    : (isArabic() ? 'خارج الأرض' : 'AWAY'));

  /* one compact card per match, in the same family as the NEXT MATCH card
     above but never as big: time and ground, both crests, the fixture, the
     competition. A played match puts the result where the kick-off goes and
     carries its outcome as a chip. */
  function cardUpcoming(m, team) {
    const home = isTeam(m.home, m.homeSlug, team);
    return `<li class="fx-mcard" data-fx-match="${m.id}" tabindex="0" role="button" aria-expanded="false">
      <span class="fx-mc-top"><b>${timeLabel(m.time)}</b><i>${groundWord(home)}</i></span>
      <span class="fx-mc-crests">${crest(m.homeLogo, 'is-card')}<span class="fx-mc-vs">${isArabic() ? '\u0636\u062f' : 'vs'}</span>${crest(m.awayLogo, 'is-card')}</span>
      <span class="fx-mc-name">${isArabic() ? '\u0636\u062f' : (home ? 'vs' : 'at')} ${home ? m.away : m.home}</span>
      <span class="fx-mc-comp">${m.competition || ''}</span>
    </li>`;
  }

  function cardResult(m, team) {
    const home = isTeam(m.home, m.homeSlug, team);
    const ours = home ? m.homeScore : m.awayScore;
    const theirs = home ? m.awayScore : m.homeScore;
    const outcome = ours > theirs ? 'W' : ours < theirs ? 'L' : 'D';
    const mark = isArabic() ? ({ W: '\u0641', D: '\u062a', L: '\u062e' })[outcome] : outcome;
    return `<li class="fx-mcard is-done" data-fx-match="${m.id}" tabindex="0" role="button" aria-expanded="false">
      <span class="fx-mc-top"><b>${isArabic() ? '\u0627\u0646\u062a\u0647\u062a' : 'FT'}</b><span class="fx-chip is-${outcome.toLowerCase()}">${mark}</span></span>
      <span class="fx-mc-crests">${crest(m.homeLogo, 'is-card')}<span class="fx-mc-score">${m.homeScore}\u2013${m.awayScore}</span>${crest(m.awayLogo, 'is-card')}</span>
      <span class="fx-mc-name">${m.home} <i>\u00b7</i> ${m.away}</span>
      <span class="fx-mc-comp">${m.competition || ''} \u00b7 ${groundWord(home)}</span>
    </li>`;
  }

  /* the fixtures read as a fixture list: one day header, then that day's cards */
  function dayGroups(list, team, renderCard) {
    const groups = [];
    list.forEach((m) => {
      const k = dateKey(m.time);
      let g = groups.filter((x) => x.key === k)[0];
      if (!g) { g = { key: k, time: m.time, items: [] }; groups.push(g); }
      g.items.push(m);
    });
    return groups.map((g) => `<div class="fx-daygroup">
      <div class="fx-dayhead"><span>${dayLabel(g.time)}</span><i></i></div>
      <ul class="fx-cards">${g.items.map((m) => renderCard(m, team)).join('')}</ul>
    </div>`).join('');
  }

  /* the next fixture is a card, not a countdown: both crests, the competition,
     the kick-off and the ground, with the countdown kept as a quiet label */
  function paintHero(strip, data) {
    const scope = strip.closest('.role-list-page') || document;
    const tag = scope.querySelector('[data-fx-hero-tag]');
    const value = scope.querySelector('[data-fx-hero-value]');
    const title = scope.querySelector('[data-fx-hero-title]');
    const note = scope.querySelector('[data-fx-hero-note]');
    const crestBox = scope.querySelector('[data-fx-hero-crests]');
    if (!value || !title) return;

    const team = { name: (data.team && data.team.name) || '', slug: (data.team && data.team.slug) || '' };
    const next = (data.matches || [])
      .filter((m) => !played(m) && new Date(m.time).getTime() > Date.now() - 36e5)
      .sort((a, b) => new Date(a.time) - new Date(b.time))[0];

    if (!next) {
      if (tag) tag.textContent = isArabic() ? 'تحضير المباراة' : 'MATCH PREP';
      value.hidden = true;
      title.hidden = true;
      if (crestBox) { crestBox.hidden = true; crestBox.innerHTML = ''; }
      if (note) {
        note.textContent = isArabic()
          ? 'لا مباريات قادمة خلال الأيام الـ14 القادمة. جلسة التحضير ومراجعة المباراة بالـ3D جاهزة.'
          : 'No fixture in the next 14 days. Prep session and 3D match review ready.';
      }
      return;
    }

    const kick = new Date(next.time);
    const now = new Date();
    const startOf = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
    const days = Math.max(0, Math.round((startOf(kick) - startOf(now)) / 864e5));
    const home = isTeam(next.home, next.homeSlug, team);
    const opponent = home ? next.away : next.home;
    const countdown = days === 0
      ? (isArabic() ? 'اليوم' : 'TODAY')
      : days === 1
        ? (isArabic() ? 'غدًا' : 'TOMORROW')
        : (isArabic() ? `بعد ${days} يوم` : `IN ${days} DAYS`);

    if (tag) tag.textContent = `${isArabic() ? 'المباراة القادمة' : 'NEXT MATCH'} · ${countdown}`;
    if (crestBox) {
      crestBox.innerHTML = `${crest(next.homeLogo, 'is-lg')}<span class="fx-vs">${isArabic() ? 'ضد' : 'vs'}</span>${crest(next.awayLogo, 'is-lg')}`;
      crestBox.hidden = false;
    }
    const clubName = (window.replayClub && window.replayClub.name) || (data.team && data.team.name) || 'Club';
    value.hidden = false;
    title.hidden = false;
    value.textContent = `${clubName} ${home ? 'vs' : 'at'} ${opponent}`.toUpperCase();
    title.textContent = `${next.competition || ''} · ${groundWord(home)} · ${dayLabel(next.time)} ${timeLabel(next.time)}`;
    if (note) {
      note.textContent = isArabic()
        ? 'جلسة التحضير ومراجعة المباراة بالـ3D جاهزة.'
        : 'Prep session and 3D match review ready.';
    }
  }

  function paint(strip, data, club) {
    const body = strip.querySelector('[data-fx-body]');
    const note = strip.querySelector('[data-fx-note]');
    if (!body) return;
    const team = { name: (data.team && data.team.name) || club.name, slug: (data.team && data.team.slug) || '' };
    paintHero(strip, data);

    const all = (data.matches || []).slice().sort((a, b) => new Date(a.time) - new Date(b.time));
    const upcoming = all.filter((m) => !played(m));
    const results = all.filter(played);

    if (!upcoming.length && !results.length) {
      body.innerHTML = `<p class="fx-empty">${isArabic()
        ? 'لا توجد مباريات لهذا الفريق في الأيام الـ14 القادمة.'
        : 'No fixtures for this club in the next 14 days.'}</p>`;
      if (note) note.textContent = isArabic() ? '14 يوم · SportScore' : 'Next 14 days · SportScore';
      strip.hidden = false;
      return;
    }

    const head = upcoming.slice(0, UPCOMING_MAX);
    const past = results.slice(-RESULTS_MAX).reverse();
    body.innerHTML = `
      ${head.length ? dayGroups(head, team, cardUpcoming) : ''}
      ${past.length ? `<div class="fx-sub">${isArabic() ? 'نتائج' : 'RESULTS'}</div>
        ${dayGroups(past, team, cardResult)}` : ''}`;
    if (note) {
      const shown = head.length;
      const when = upcoming.length
        ? (shown < upcoming.length
          ? (isArabic() ? `${shown} من ${upcoming.length} قادمة` : `${shown} of ${upcoming.length} upcoming`)
          : (isArabic() ? `${upcoming.length} مباراة قادمة` : `${upcoming.length} upcoming`))
        : (isArabic() ? 'لا مباريات قادمة' : 'No upcoming matches');
      note.textContent = `${when} · SportScore`;
    }
    strip.hidden = false;
  }

  /* ---------- match detail ---------- */
  /* the widget answers in the same snake_case shape as the rest of the API, so
     it is folded into the same fields the strip uses before anything renders */
  function slimWidget(m) {
    return {
      id: matchId(m),
      home: m.home, away: m.away,
      homeSlug: m.home_slug, awaySlug: m.away_slug,
      homeLogo: m.home_logo, awayLogo: m.away_logo,
      homeScore: m.home_score, awayScore: m.away_score,
      status: m.status, statusText: m.status_text,
      time: m.time, competition: m.competition, competitionSlug: m.competition_slug,
      round: m.round, referee: m.referee,
      incidents: m.incidents || [], stats: m.stats || [],
    };
  }

  /* timeline icons: a ball, the two cards, and the swap for a substitution.
     They ride beside the word, never instead of it, and use only the brand
     yellow/red for the cards - everything else is the row's own ink. */
  const EV_ICON = {
    goal: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.1" fill="none" stroke="currentColor" stroke-width="1.4"/><path d="M8 5.05 10.45 6.83 9.51 9.72H6.49L5.55 6.83Z" fill="currentColor"/></svg>',
    yellow: '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="5.2" y="2.4" width="5.6" height="11.2" rx="1" fill="#FFB21E"/></svg>',
    red: '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="5.2" y="2.4" width="5.6" height="11.2" rx="1" fill="#E90436"/></svg>',
    sub: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 6h8.2l-2-2M13 10H4.8l2 2" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  };

  function evIcon(type) {
    const s = String(type || '').toLowerCase();
    if (s.indexOf('sub') >= 0) return EV_ICON.sub;
    if (s.indexOf('yellow') >= 0) return EV_ICON.yellow;
    if (s.indexOf('red') >= 0) return EV_ICON.red;
    if (s.indexOf('goal') >= 0) return EV_ICON.goal;
    return '';
  }

  const detailCache = {};

  function detailHTML(m) {
    const kick = new Date(m.time);
    const done = played(m);
    const score = done ? `${m.homeScore} \u2013 ${m.awayScore}` : (isArabic() ? 'ضد' : 'vs');
    const meta = [
      m.competition || '',
      m.round || '',
      `${dayLabel(m.time)} ${timeLabel(m.time)}`,
      m.referee ? (isArabic() ? `الحكم ${m.referee}` : `Referee ${m.referee}`) : '',
    ].filter(Boolean).join(' · ');

    const events = (m.incidents || []).map((ev) => {
      const side = ev.side === 'home' ? m.home : m.away;
      const minute = ev.time !== null && ev.time !== undefined ? `${ev.time}'` : '';
      /* substitutions carry player_in / player_out and an empty player field */
      const who = ev.is_sub
        ? [ev.player_in, ev.player_out].filter(Boolean).join(isArabic() ? ' \u0628\u062f\u0644 ' : ' for ')
        : (ev.player || '');
      const score = ev.is_goal && ev.home_score !== null && ev.home_score !== undefined ? ` <b>${ev.home_score}\u2013${ev.away_score}</b>` : '';
      return `<li class="fx-ev${ev.is_goal ? ' is-goal' : ''}"><span class="fx-ev-min">${minute}</span><span class="fx-ev-type">${evIcon(ev.type)}${ev.type || ''}</span><span class="fx-ev-who">${who}<i>${side}</i></span>${score}</li>`;
    }).join('');

    const stats = (m.stats || []).map((s) => {
      const label = s.name || s.label || s.type || '';
      const home = s.home !== undefined ? s.home : (s.home_value !== undefined ? s.home_value : '');
      const away = s.away !== undefined ? s.away : (s.away_value !== undefined ? s.away_value : '');
      return `<li class="fx-stat"><b>${home}</b><span>${label}</span><b>${away}</b></li>`;
    }).join('');

    const empty = !done
      ? `<p class="fx-d-empty">${isArabic() ? 'الأحداث والتشكيل تظهر بعد صافرة البداية.' : 'Events and line-ups appear here once it kicks off.'}</p>`
      : `<p class="fx-d-empty">${isArabic() ? 'لا توجد أحداث مسجلة لهذه المباراة.' : 'No events were recorded for this match.'}</p>`;

    return `<div class="fx-detail-in">
      <div class="fx-d-head">
        <div class="fx-d-side">${crest(m.homeLogo)}<b>${m.home}</b></div>
        <div class="fx-d-score">${score}</div>
        <div class="fx-d-side is-away"><b>${m.away}</b>${crest(m.awayLogo)}</div>
      </div>
      <p class="fx-d-meta">${meta}</p>
      ${done && events ? `<ul class="fx-events">${events}</ul>` : empty}
      ${stats ? `<ul class="fx-stats">${stats}</ul>` : ''}
      <p class="fx-d-credit"><a href="https://sportscore.com/" target="_blank" rel="dofollow">Powered by SportScore</a></p>
    </div>`;
  }

  function closeDetail(rowEl) {
    const next = rowEl.nextElementSibling;
    if (next && next.classList.contains('fx-detail')) next.remove();
    rowEl.classList.remove('is-open');
    rowEl.setAttribute('aria-expanded', 'false');
  }

  function openDetail(rowEl) {
    if (rowEl.classList.contains('is-open')) { closeDetail(rowEl); return; }
    const id = rowEl.getAttribute('data-fx-match');
    if (!id) return;
    rowEl.classList.add('is-open');
    rowEl.setAttribute('aria-expanded', 'true');
    const holder = document.createElement('li');
    holder.className = 'fx-detail';
    holder.innerHTML = `<div class="fx-detail-in"><p class="fx-d-empty">${isArabic() ? 'جارٍ تحميل تفاصيل المباراة…' : 'Loading the match…'}</p></div>`;
    rowEl.after(holder);

    const paintDetail = (m) => { holder.innerHTML = detailHTML(m); };
    if (detailCache[id]) { paintDetail(detailCache[id]); return; }
    getJSON('https://sportscore.com/api/widget/match/?sport=football&id=' + encodeURIComponent(id))
      .then((res) => {
        const raw = (res && res.match) || null;
        if (!raw) throw new Error('no match');
        const m = slimWidget(raw);
        detailCache[id] = m;
        paintDetail(m);
      })
      .catch(() => {
        holder.innerHTML = `<div class="fx-detail-in"><p class="fx-d-empty">${isArabic() ? 'تعذّر تحميل تفاصيل المباراة الآن.' : 'The match detail could not be loaded right now.'}</p><p class="fx-d-credit"><a href="https://sportscore.com/" target="_blank" rel="dofollow">Powered by SportScore</a></p></div>`;
      });
  }

  document.addEventListener('click', (event) => {
    const rowEl = event.target.closest ? event.target.closest('[data-fx-match]') : null;
    if (!rowEl) return;
    event.preventDefault();
    openDetail(rowEl);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const rowEl = event.target.closest ? event.target.closest('[data-fx-match]') : null;
    if (!rowEl) return;
    event.preventDefault();
    openDetail(rowEl);
  });

  const inFlight = new WeakMap();

  /* quiet: the strip fills in when the list arrives, and a failure says so in
     one line instead of leaving an empty box or blocking the screen */
  function hydrate(rootEl) {
    const strip = rootEl && rootEl.querySelector ? rootEl.querySelector('[data-fixture-strip]') : null;
    if (!strip || inFlight.has(strip)) return;
    const club = window.replayClub;
    if (!club || !club.name) {
      strip.hidden = true;
      return;
    }
    inFlight.set(strip, true);
    const cached = read(club);
    if (cached) {
      paint(strip, cached, club);
      return;
    }
    strip.hidden = false;
    pull(club)
      .then((data) => paint(strip, data, club))
      .catch(() => {
        const body = strip.querySelector('[data-fx-body]');
        if (body) {
          body.innerHTML = `<p class="fx-empty">${isArabic()
            ? 'تعذّر تحميل جدول المباريات الآن.'
            : 'The fixture list could not be loaded right now.'}</p>`;
        }
        strip.hidden = false;
      });
  }

  window.ReplayFixtures = { hydrate, pull, searchTerms, _key: key };
})();
