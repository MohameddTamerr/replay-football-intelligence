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
  /* a shared link names the match in the query. The shell rewrites the address
     bar on every route change, so the id is read once, here, before any of that
     happens; the query is then free to carry only what the current screen needs */
  const INITIAL_MATCH = (() => {
    try { return new URLSearchParams(window.location.search).get('match'); } catch (err) { return null; }
  })();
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

  /* kick-offs are shown in Cairo time, or in the club's own zone when the
     reader asks for it - a Madrid club reads its own clock, not Cairo's */
  const CLUB_ZONES = {
    'al-ahly': 'Africa/Cairo', 'el-zohour': 'Africa/Cairo', 'nile-fc': 'Africa/Cairo',
    'realmadrid': 'Europe/Madrid', 'real-madrid': 'Europe/Madrid', 'barcelona': 'Europe/Madrid',
    'tottenham': 'Europe/London', 'tottenham-hotspur': 'Europe/London',
  };
  function prefZone() {
    const p = (window.ReplayPrefs && window.ReplayPrefs()) || {};
    if (p.timezone !== 'club') return 'Africa/Cairo';
    const slug = String((window.replayClub && window.replayClub.slug) || '').toLowerCase();
    return CLUB_ZONES[slug] || 'Africa/Cairo';
  }
  function zoneLabel() {
    const z = prefZone();
    if (z === 'Africa/Cairo') return isArabic() ? '\u0627\u0644\u0642\u0627\u0647\u0631\u0629' : 'Cairo';
    return z.split('/')[1].replace(/_/g, ' ');
  }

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

  /* every date the fixtures print is formatted in the interface's language, not
     a fixed one: a German page was printing SUN 03 JAN under a German header */
  const LOCALE = () => ({
    en: 'en-GB', ar: 'ar-EG', fr: 'fr-FR', es: 'es-ES', pt: 'pt-PT', de: 'de-DE', it: 'it-IT', tr: 'tr-TR',
  }[(window.ReplayI18n && window.ReplayI18n.lang) || 'en'] || 'en-GB');
  /* month and weekday names are language, not data: the calendar asks the
     interface's own language for them, so a German page does not print JANUARY */
  const UI_LOCALE = () => ({
    en: 'en-GB', ar: 'ar-EG', fr: 'fr-FR', es: 'es-ES', pt: 'pt-PT', de: 'de-DE', it: 'it-IT', tr: 'tr-TR',
  }[(window.ReplayI18n && window.ReplayI18n.lang) || 'en'] || 'en-GB');
  const isArabic = () => Boolean(window.ReplayI18n && window.ReplayI18n.lang === 'ar');

  function dayLabel(iso) {
    const d = new Date(iso);
    if (isNaN(d.getTime())) return '';
    return d.toLocaleDateString(LOCALE(), { weekday: 'short', day: '2-digit', month: 'short', timeZone: prefZone() }).toUpperCase();
  }

  function timeLabel(iso) {
    const d = new Date(iso);
    if (isNaN(d.getTime())) return '';
    return d.toLocaleTimeString(LOCALE(), { hour: '2-digit', minute: '2-digit', hour12: false, timeZone: prefZone() });
  }

  /* a meeting from an earlier season needs its year */
  function dayLabelFull(iso) {
    const d = new Date(iso);
    if (isNaN(d.getTime())) return '';
    return d.toLocaleDateString(LOCALE(), { day: '2-digit', month: 'short', year: 'numeric', timeZone: prefZone() }).toUpperCase();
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
    if (isNaN(d.getTime())) return '';
    const parts = new Intl.DateTimeFormat('en-CA', { timeZone: prefZone(), year: 'numeric', month: '2-digit', day: '2-digit' }).formatToParts(d);
    const get = (t) => (parts.find((x) => x.type === t) || {}).value || '';
    return `${get('year')}-${get('month')}-${get('day')}`;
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
      <span class="fx-mc-name">${home ? m.away : m.home}</span>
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
    /* the card stops waiting the moment the source answers */
    const heroCard = value.closest('.workspace-card');
    if (heroCard) heroCard.classList.remove('is-awaiting');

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

  /* quiet placeholders while a request is in flight: same surfaces, same rules,
     a slow breath instead of a shimmer that fights the cream and navy */
  function skelLines(widths) {
    return widths.map((w, i) => `<span class="fx-skel-line${i ? ' is-dim' : ''}" style="width:${w}%"></span>`).join('');
  }
  function skelList(n, label) {
    let items = '';
    for (let i = 0; i < n; i++) {
      items += `<div class="fx-skel-item"><span class="fx-skel-block"></span><div class="fx-skel-lines">${skelLines([62 - (i % 3) * 9, 34 + (i % 2) * 12])}</div></div>`;
    }
    return `<div class="fx-skel" role="status" aria-busy="true"><span class="fx-skel-sr">${label || ''}</span>${items}</div>`;
  }
  /* the pitch placeholder is the pitch: same panel, same halfway line, same
     formation lines and the same chip geometry, so nothing moves when the
     real line-up paints over it */
  function skelPitch(label) {
    const chip = '<div class="fx-pl is-skel"><span class="fx-pl-photo is-skel"></span><span class="fx-pl-name is-skel"></span></div>';
    const lines = [1, 4, 2, 3, 1];
    const half = (side) => `<div class="fx-pitch-half is-${side}">
        <div class="fx-pitch-rows">${lines.map((n) => `<div class="fx-pitch-row">${chip.repeat(n)}</div>`).join('')}</div>
      </div>`;
    return `<div class="fx-skel is-pitch" role="status" aria-busy="true"><span class="fx-skel-sr">${label || ''}</span>
      <div class="fx-pitch">${half('away')}${half('home')}</div></div>`;
  }
  /* the table placeholder keeps the real columns: position, crest and name, then
     the six number columns */
  function skelTable(label) {
    const row = (head) => `<tr>${head
      ? '<th>#</th><th>Team</th><th>P</th><th>W</th><th>D</th><th>L</th><th>GD</th><th>Pts</th>'
      : '<td class="c-pos"><span class="fx-skel-line"></span></td><td class="c-team"><span class="fx-skel-crest"></span><span class="fx-skel-line is-name"></span></td>'
        + '<td><span class="fx-skel-line is-num"></span></td>'.repeat(6)}</tr>`;
    let body = '';
    for (let k = 0; k < 9; k++) body += row(false);
    return `<div class="fx-skel is-table" role="status" aria-busy="true"><span class="fx-skel-sr">${label || ''}</span>
      <div class="fx-tablewrap"><table class="fx-table"><thead>${row(true)}</thead><tbody>${body}</tbody></table></div></div>`;
  }
  function skelH2h(label) {
    const stat = '<div><b><span class="fx-skel-line is-stat"></span></b><span><span class="fx-skel-line is-cap"></span></span></div>';
    const row = '<li><span class="fx-h2h-date"><span class="fx-skel-line"></span></span><span class="fx-h2h-teams"><span class="fx-skel-line is-name"></span></span><span class="fx-h2h-comp"><span class="fx-skel-line is-comp"></span></span></li>';
    return `<div class="fx-skel is-h2h" role="status" aria-busy="true"><span class="fx-skel-sr">${label || ''}</span>
      <div class="fx-h2h-sum">${stat.repeat(4)}</div>
      <ul class="fx-h2h-list">${row.repeat(5)}</ul></div>`;
  }

  function paint(strip, data, club) {
    const body = strip.querySelector('[data-fx-body]');
    const note = strip.querySelector('[data-fx-note]');
    if (!body) return;
    const team = { name: (data.team && data.team.name) || club.name, slug: (data.team && data.team.slug) || '' };
    paintHero(strip, data);

    const all = (data.matches || []).slice().sort((a, b) => new Date(a.time) - new Date(b.time));
    /* the labels say 14 days, so the lists are the 14-day window: the next
       fourteen days ahead and the fourteen behind. Nothing is widened quietly -
       a window a club's data cannot fill says so. */
    const WINDOW_MS = 14 * 24 * 60 * 60 * 1000;
    const NOW = Date.now();
    const ahead = (m) => { const t = new Date(m.time).getTime(); return !isNaN(t) && t >= NOW - 3 * 60 * 60 * 1000 && t <= NOW + WINDOW_MS; };
    const behind = (m) => { const t = new Date(m.time).getTime(); return !isNaN(t) && t >= NOW - WINDOW_MS && t < NOW; };
    const upcoming = all.filter((m) => !played(m) && ahead(m));
    const results = all.filter((m) => played(m) && behind(m));
    CLUB_TEAM = team;
    all.forEach((m) => { const id = matchId(m); if (id) MATCHES[id] = m; });
    paintCalendar(all, team);

    if (!upcoming.length && !results.length) {
      body.innerHTML = `<p class="fx-empty">${isArabic()
        ? 'لا توجد مباريات لهذا الفريق في الأيام الـ14 القادمة ولا الـ14 الماضية.'
        : 'No fixtures for this club in the next or the last 14 days.'}</p>`;
      if (note) note.textContent = isArabic() ? '14 يوم · SportScore' : 'Next 14 days · SportScore';
      strip.hidden = false;
      return;
    }

    const head = upcoming.slice(0, UPCOMING_MAX);
    const past = results.slice(-RESULTS_MAX).reverse();
    /* when the screen has its own results column, the real results go there and
       the strip keeps to the upcoming list - one list of results, from the source */
    /* the space under the next-match card carries the source's own count, so the
       column is not half blank while the results run long on the right */
    const sumBox = document.querySelector('[data-fx-summary]');
    if (sumBox) {
      const ar = isArabic();
      sumBox.innerHTML = `<span class="tag">${ar ? 'المصدر' : 'SOURCE'}</span>
        <h2 style="margin-top:12px;line-height:1">${all.length}</h2>
        <p style="font-weight:800;color:var(--navy);margin-top:8px">${ar ? 'مباراة مقروءة من SportScore' : 'matches read from SportScore'}</p>
        <p class="fx-sum-line">${upcoming.length} ${ar ? 'قادمة' : 'upcoming'} \u00b7 ${results.length} ${ar ? 'نتيجة' : 'results'}${moreInCalendar(all, upcoming, results)}</p>`;
      sumBox.hidden = false;
    }
    const resultsBox = document.querySelector('[data-fx-results]');
    if (resultsBox) paintResults(resultsBox, results.slice(-10).reverse(), team);
    body.innerHTML = `
      ${head.length ? dayGroups(head, team, cardUpcoming) : `<p class="fx-empty">${isArabic() ? 'لا مباريات قادمة خلال 14 يوماً.' : 'No fixtures in the next 14 days.'}</p>`}
      ${(!resultsBox && past.length) ? `<div class="fx-sub">${isArabic() ? 'نتائج' : 'RESULTS'}</div>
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
    openFromQuery();
  }

  /* ---------- the month calendar ----------
     The club's own matches only, which is what the source actually returns.
     Every month is reachable, including the empty ones: a month with no match
     is a fact about the season, not something to hide. A day with a match is a
     button, and the match opens the same view the lists open. */
  const CAL = { month: null, all: [], team: null };

  /* five words the calendar says, in the eight languages the interface has:
     a date grid that prints English under a German header would undo the
     language work the rest of the page just got */
  const CAL_WORDS = {
    en: { cal: 'CALENDAR', month: (n) => `${n} ${n === 1 ? 'match' : 'matches'} this month`, none: 'No matches this month', played: 'played', toCome: 'to come' },
    more: (n) => ` \u00b7 ${n} more in the calendar`,
    ar: { cal: '\u0627\u0644\u062a\u0642\u0648\u064a\u0645', month: (n) => `${n} \u0645\u0628\u0627\u0631\u0627\u0629 \u0641\u064a \u0627\u0644\u0634\u0647\u0631`, none: '\u0644\u0627 \u0645\u0628\u0627\u0631\u064a\u0627\u062a \u0641\u064a \u0647\u0630\u0627 \u0627\u0644\u0634\u0647\u0631', played: '\u0644\u0639\u0628\u062a', toCome: '\u0642\u0627\u062f\u0645\u0629' },
    more: (n) => ` \u00b7 ${n} \u0623\u062e\u0631\u0649 \u0641\u064a \u0627\u0644\u062a\u0642\u0648\u064a\u0645`,
    fr: { cal: 'CALENDRIER', month: (n) => `${n} match${n > 1 ? 's' : ''} ce mois-ci`, none: 'Aucun match ce mois-ci', played: 'jou\u00e9s', toCome: '\u00e0 venir' },
    more: (n) => ` \u00b7 ${n} de plus au calendrier`,
    es: { cal: 'CALENDARIO', month: (n) => `${n} partido${n > 1 ? 's' : ''} este mes`, none: 'Ning\u00fan partido este mes', played: 'jugados', toCome: 'por jugar' },
    more: (n) => ` \u00b7 ${n} m\u00e1s en el calendario`,
    pt: { cal: 'CALEND\u00c1RIO', month: (n) => `${n} jogo${n > 1 ? 's' : ''} este m\u00eas`, none: 'Nenhum jogo este m\u00eas', played: 'jogados', toCome: 'por jogar' },
    more: (n) => ` \u00b7 mais ${n} no calend\u00e1rio`,
    de: { cal: 'KALENDER', month: (n) => `${n} ${n === 1 ? 'Spiel' : 'Spiele'} in diesem Monat`, none: 'Keine Spiele in diesem Monat', played: 'gespielt', toCome: 'ausstehend' },
    more: (n) => ` \u00b7 ${n} weitere im Kalender`,
    it: { cal: 'CALENDARIO', month: (n) => `${n} partit${n === 1 ? 'a' : 'e'} questo mese`, none: 'Nessuna partita questo mese', played: 'giocate', toCome: 'in arrivo' },
    more: (n) => ` \u00b7 altre ${n} nel calendario`,
    tr: { cal: 'TAKV\u0130M', month: (n) => `Bu ay ${n} ma\u00e7`, none: 'Bu ay ma\u00e7 yok', played: 'oynand\u0131', toCome: 'yakla\u015fan' },
    more: (n) => ` \u00b7 takvimde ${n} ma\u00e7 daha`,
  };
  const calWords = () => CAL_WORDS[(window.ReplayI18n && window.ReplayI18n.lang) || 'en'] || CAL_WORDS.en;

  /* what the calendar adds beyond the two 14-day lists: the count that used to
     be labelled "14-day window" even after the calendar made it untrue */
  function moreInCalendar(all, upcoming, results) {
    const rest = all.length - upcoming.length - results.length;
    if (rest <= 0) return '';
    const w = calWords();
    return w.more ? w.more(rest) : ` \u00b7 ${rest} more in the calendar`;
  }

  const monthStart = (d) => new Date(d.getFullYear(), d.getMonth(), 1);
  const monthKey = (d) => `${d.getFullYear()}-${d.getMonth()}`;

  function calIndex(all) {
    const byDay = {};
    all.forEach((m) => {
      const k = dateKey(m.time);
      if (!k) return;
      (byDay[k] = byDay[k] || []).push(m);
    });
    return byDay;
  }

  function calMonthLabel(d) {
    return new Intl.DateTimeFormat(UI_LOCALE(), { month: 'long', year: 'numeric' }).format(d).toUpperCase();
  }

  /* a badge is not enough on a phone: the day cell carries a quiet three-letter
     code as well, built from the club's own name (Manchester City -> MCI) */
  function shortCode(name) {
    const words = String(name || '').replace(/[^\p{L}\s]/gu, ' ').trim().split(/\s+/).filter(Boolean);
    if (!words.length) return '';
    if (words.length === 1) return words[0].slice(0, 3).toUpperCase();
    let code = words.map((w) => w[0]).join('');
    const first = words[0];
    for (let i = 1; code.length < 3 && i < first.length; i += 1) code += first[i];
    return code.slice(0, 3).toUpperCase();
  }

  function calChip(m, team) {
    const done = played(m);
    const id = matchId(m);
    const home = m.home === team.name || m.homeSlug === team.slug;
    const opp = home ? m.away : m.home;
    const logo = home ? m.awayLogo : m.homeLogo;
    const score = done ? `${home ? m.homeScore : m.awayScore}\u2013${home ? m.awayScore : m.homeScore}` : timeLabel(m.time);
    return `<button type="button" class="fx-cal-chip${done ? ' is-done' : ''}" data-fx-match="${id}" title="${(opp || '').replace(/"/g, '')}">
      ${logo ? `<img class="fx-cal-crest" src="${logo}" alt="" loading="lazy">` : '<span class="fx-cal-crest is-empty"></span>'}
      <i class="fx-cal-ha" title="${home ? 'Home' : 'Away'}">${home ? 'H' : 'A'}</i>
      <span class="fx-cal-opp">${opp || ''}</span>
      <span class="fx-cal-code" aria-hidden="true">${shortCode(opp)}</span>
      <b class="fx-cal-score">${score}</b>
    </button>`;
  }

  function paintCalendar(all, team) {
    const host = document.querySelector('[data-fixture-cal]');
    if (!host) return;
    CAL.all = all;
    CAL.team = team;
    if (!CAL.month) {
      /* open on the month of the next match, so the calendar starts where the
         season is, and fall back to this month when the club has no fixtures */
      const now = Date.now();
      const next = all
        .map((m) => ({ m, t: new Date(m.time).getTime() }))
        .filter((x) => !isNaN(x.t) && x.t >= now)
        .sort((a, b) => a.t - b.t)[0];
      CAL.month = monthStart(next ? new Date(next.m.time) : new Date());
    }
    calRender(host);
  }

  function calRender(host) {
    const grid = host.querySelector('[data-fx-cal-grid]');
    const week = host.querySelector('[data-fx-cal-week]');
    const label = host.querySelector('[data-fx-cal-month]');
    const note = host.querySelector('[data-fx-cal-note]');
    if (!grid || !label) return;
    host.hidden = false;

    const month = CAL.month || monthStart(new Date());
    const words = calWords();
    label.textContent = calMonthLabel(month);
    const eyebrow = host.querySelector('[data-fx-cal-eyebrow]');
    if (eyebrow) eyebrow.innerHTML = `<i class="sq"></i>${words.cal}`;

    if (week && !week.childElementCount) {
      const fmt = new Intl.DateTimeFormat(UI_LOCALE(), { weekday: 'short' });
      let html = '';
      for (let i = 0; i < 7; i += 1) {
        /* Monday first: a football week starts after the weekend's round */
        const d = new Date(2024, 0, 1 + i); // 1 Jan 2024 was a Monday
        html += `<span>${fmt.format(d).replace('.', '').toUpperCase()}</span>`;
      }
      week.innerHTML = html;
    }

    const byDay = calIndex(CAL.all);
    const first = monthStart(month);
    const startPad = (first.getDay() + 6) % 7; // Monday = 0
    const daysInMonth = new Date(month.getFullYear(), month.getMonth() + 1, 0).getDate();
    const todayKey = dateKey(new Date().toISOString());
    const shown = [];

    let html = '';
    for (let i = 0; i < startPad; i += 1) html += '<span class="fx-cal-cell is-blank" aria-hidden="true"></span>';
    for (let day = 1; day <= daysInMonth; day += 1) {
      const d = new Date(month.getFullYear(), month.getMonth(), day);
      const k = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(day).padStart(2, '0')}`;
      const list = byDay[k] || [];
      list.forEach((m) => shown.push(m));
      const chips = list.slice(0, 2).map((m) => calChip(m, CAL.team || {})).join('');
      const more = list.length > 2 ? `<span class="fx-cal-more">+${list.length - 2}</span>` : '';
      html += `<div class="fx-cal-cell${k === todayKey ? ' is-today' : ''}${list.length ? ' has-match' : ''}">
        <span class="fx-cal-day">${day}</span>
        <div class="fx-cal-chips">${chips}${more}</div>
      </div>`;
    }
    grid.innerHTML = html;

    if (note) {
      if (!shown.length) {
        note.textContent = words.none;
      } else {
        /* a month with matches says how many are played and how many are to come */
        const done = shown.filter(played).length;
        const aheadCount = shown.length - done;
        note.textContent = `${words.month(shown.length)} \u00b7 ${done} ${words.played} \u00b7 ${aheadCount} ${words.toCome}`;
      }
    }
  }

  function calStep(delta) {
    const base = CAL.month || monthStart(new Date());
    CAL.month = new Date(base.getFullYear(), base.getMonth() + delta, 1);
    const host = document.querySelector('[data-fixture-cal]');
    if (host) calRender(host);
  }

  /* the results column: the same card language as the fixtures, with the
     outcome carried by colour - win green, draw yellow, loss red - in both
     palettes. Only what the source returned, and each card opens its match. */
  function paintResults(box, past, team) {
    if (!past.length) {
      box.innerHTML = `<div class="finding-empty"><h4>${isArabic() ? 'لا نتائج في آخر 14 يوماً' : 'No results in the last 14 days'}</h4><p>${isArabic() ? 'النتائج تظهر هنا عندما يعيد المصدر مباريات لعبت في آخر أسبوعين.' : 'Results appear here when the source returns matches played in the last two weeks.'}</p></div>`;
      return;
    }
    box.classList.add('is-cards');
    box.innerHTML = `<ul class="fx-cards">${past.map((m) => cardResult(m, team)).join('')}</ul>`;
  }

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

  /* ---------- full match view ---------- */
  /* a card opens the whole match rather than a panel under it: a header, then
     four tabs. Each payload is fetched once and kept, one request at a time
     with the same spacing the strip uses, and every screen that renders their
     data carries their credit. */
  const MV = { cache: {}, table: {}, h2h: {}, id: null, data: null, tab: 'incidents', pane: '', tableDone: false, h2hDone: false };
  const MATCHES = {};
  let CLUB_TEAM = null;
  let lastCallAt = 0;

  const T = (en, ar) => (isArabic() ? ar : en);
  /* a score inside an Arabic paragraph would be reordered by bidi, so every
     score is wrapped in an isolate and always reads home then away */
  const LRI = '\u2066';
  const PDI = '\u2069';
  const scoreText = (a, b) => `${LRI}${a} \u2013 ${b}${PDI}`;

  async function spacedJSON(url) {
    const gap = GAP_MS - (Date.now() - lastCallAt);
    if (gap > 0) await wait(gap);
    lastCallAt = Date.now();
    return getJSON(url);
  }

  function matchData(id) {
    if (MV.cache[id]) return Promise.resolve(MV.cache[id]);
    return spacedJSON(API + '/match/?sport=football&id=' + encodeURIComponent(id)).then((res) => {
      const raw = (res && res.match) || null;
      if (!raw) throw new Error('no match');
      const m = slimWidget(raw);
      m.venue = raw.venue || '';
      m.venueCity = raw.venue_city || '';
      m.htScore = (raw.home_ht_score !== null && raw.home_ht_score !== undefined
        && raw.away_ht_score !== null && raw.away_ht_score !== undefined)
        ? scoreText(raw.home_ht_score, raw.away_ht_score) : '';
      m.lineups = raw.lineups || null;
      MV.cache[id] = m;
      return m;
    });
  }

  function tableData(slug) {
    if (!slug) return Promise.resolve(null);
    if (MV.table[slug]) return Promise.resolve(MV.table[slug]);
    return spacedJSON(API + '/standings/?sport=football&slug=' + encodeURIComponent(slug)).then((res) => {
      MV.table[slug] = res || null;
      return MV.table[slug];
    });
  }

  function h2hData(a, b) {
    if (!a || !b) return Promise.resolve(null);
    const k = a + '|' + b;
    if (MV.h2h[k]) return Promise.resolve(MV.h2h[k]);
    return spacedJSON(API + '/h2h/?sport=football&team1=' + encodeURIComponent(a) + '&team2=' + encodeURIComponent(b))
      .then((res) => { MV.h2h[k] = res || null; return MV.h2h[k]; });
  }

  /* the timeline: minute, icon and word, the player, and the running score on
     a goal. A substitution reads the two players the payload carries. */
  function eventRows(m) {
    return (m.incidents || []).map((ev) => {
      const side = ev.side === 'home' ? m.home : m.away;
      const minute = ev.time !== null && ev.time !== undefined ? `${ev.time}'` : '';
      const who = ev.is_sub
        ? [ev.player_in, ev.player_out].filter(Boolean).join(T(' for ', ' \u0628\u062f\u0644 '))
        : (ev.player || '');
      const score = ev.is_goal && ev.home_score !== null && ev.home_score !== undefined
        ? ` <b>${scoreText(ev.home_score, ev.away_score)}</b>` : '';
      return `<li class="fx-ev${ev.is_goal ? ' is-goal' : ''}"><span class="fx-ev-min">${minute}</span><span class="fx-ev-type">${evIcon(ev.type)}${ev.type || ''}</span><span class="fx-ev-who">${who} <i>${side}</i></span>${score}</li>`;
    }).join('');
  }

  function incidentsTab(m) {
    const rows = eventRows(m);
    if (rows) return `<ul class="fx-events">${rows}</ul>`;
    return `<p class="fx-d-empty">${played(m)
      ? T('No events were recorded for this match.', '\u0644\u0627 \u062a\u0648\u062c\u062f \u0623\u062d\u062f\u0627\u062b \u0645\u0633\u062c\u0644\u0629 \u0644\u0647\u0630\u0647 \u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629.')
      : T('Events and line-ups appear here once it kicks off.', '\u0627\u0644\u0623\u062d\u062f\u0627\u062b \u0648\u0627\u0644\u062a\u0634\u0643\u064a\u0644 \u062a\u0638\u0647\u0631 \u0628\u0639\u062f \u0635\u0627\u0641\u0631\u0629 \u0627\u0644\u0628\u062f\u0627\u064a\u0629.')}</p>`;
  }

  /* ---- line-up ---- */
  function formationRows(str) {
    const nums = String(str || '').split(/[^0-9]+/).filter(Boolean).map(Number).filter((n) => n > 0);
    return nums.length && nums.reduce((a, b) => a + b, 0) >= 9 ? nums : [];
  }

  /* the payload's XI is not ordered by line, so the keeper is taken by the
     position they publish and the outfield players are sorted back to front
     (defenders, then midfielders, then forwards) before the formation string
     cuts them into lines */
  const POS_ORDER = { G: 0, D: 1, M: 2, F: 3 };
  const posRank = (p) => {
    const k = String((p && p.position) || '').toUpperCase().charAt(0);
    return POS_ORDER[k] === undefined ? 2 : POS_ORDER[k];
  };

  function linesFrom(list, formation) {
    const xi = list.slice();
    if (!xi.length) return [];
    const keeper = xi.filter((p) => posRank(p) === 0)[0] || xi[0];
    const outfield = xi.filter((p) => p !== keeper)
      .sort((a, b) => (posRank(a) - posRank(b)) || ((a.number || 99) - (b.number || 99)));
    const out = [[keeper]];
    const rows = formationRows(formation);
    if (rows.length) {
      let i = 0;
      rows.forEach((n) => { out.push(outfield.slice(i, i + n)); i += n; });
      if (i < outfield.length) out[out.length - 1] = out[out.length - 1].concat(outfield.slice(i));
    } else {
      [1, 2, 3].forEach((rank) => {
        const line = outfield.filter((p) => posRank(p) === rank);
        if (line.length) out.push(line);
      });
      const rest = outfield.filter((p) => posRank(p) > 3);
      if (rest.length) out.push(rest);
    }
    return out.filter((row) => row.length);
  }

  function cardMarks(m) {
    const marks = {};
    (m.incidents || []).forEach((ev) => {
      const type = String(ev.type || '').toLowerCase();
      if (!ev.player || (type.indexOf('yellow') < 0 && type.indexOf('red') < 0)) return;
      const k = norm(ev.player);
      if (!marks[k]) marks[k] = [];
      marks[k].push(type.indexOf('red') >= 0 ? 'r' : 'y');
    });
    return marks;
  }

  function playerChip(p, marks) {
    const full = String(p.name || '').trim();
    const parts = full.split(/\s+/).filter(Boolean);
    const short = parts.length > 1 ? parts[parts.length - 1] : full;
    const photo = p.logo ? `<img src="${p.logo}" alt="" loading="lazy">` : '';
    const num = (p.number !== null && p.number !== undefined) ? `<b>${p.number}</b>` : '';
    const cards = (marks[norm(full)] || []).map((c) => `<i class="fx-mk is-${c}"></i>`).join('');
    return `<div class="fx-pl" title="${full}">
      <span class="fx-pl-photo">${num}${photo}</span>
      <span class="fx-pl-name" dir="ltr">${short}${p.captain ? '<i class="fx-pl-cap">C</i>' : ''}</span>
      ${cards ? `<span class="fx-pl-cards">${cards}</span>` : ''}
    </div>`;
  }

  function pitchHalf(name, list, formation, side, marks) {
    const lines = linesFrom(list, formation);
    const ordered = side === 'home' ? lines.slice().reverse() : lines;
    return `<div class="fx-pitch-half is-${side}">
      <div class="fx-pitch-rows">${ordered.map((row) => `<div class="fx-pitch-row">${row.map((p) => playerChip(p, marks)).join('')}</div>`).join('')}</div>
      <span class="fx-pitch-tag" dir="ltr">${name}${formation ? ` \u00b7 ${formation}` : ''}</span>
    </div>`;
  }

  function subRows(m, side) {
    return (m.incidents || [])
      .filter((ev) => ev.is_sub && ev.side === side)
      .map((ev) => `<li><span class="fx-sub-min">${ev.time !== null && ev.time !== undefined ? ev.time + "'" : ''}</span><span class="fx-sub-in">${ev.player_in || ''}</span><span class="fx-sub-out">${ev.player_out || ''}</span></li>`)
      .join('');
  }

  function lineupTab(m) {
    const L = m.lineups || null;
    const homeXI = (L && L.home_xi) || [];
    const awayXI = (L && L.away_xi) || [];
    if (!homeXI.length || !awayXI.length) {
      return `<p class="fx-d-empty">${T('Line-ups are not published for this match yet.', '\u0627\u0644\u062a\u0634\u0643\u064a\u0644 \u0645\u0634 \u0645\u0646\u0634\u0648\u0631 \u0644\u0644\u0645\u0628\u0627\u0631\u0627\u0629 \u062f\u064a \u0644\u0633\u0647.')}</p>`;
    }
    const marks = cardMarks(m);
    const homeSubs = subRows(m, 'home');
    const awaySubs = subRows(m, 'away');
    return `<div class="fx-pitch">
        ${pitchHalf(m.away, awayXI, L.away_formation, 'away', marks)}
        ${pitchHalf(m.home, homeXI, L.home_formation, 'home', marks)}
      </div>
      <div class="fx-lineup-subs">
        <div class="fx-subs-col"><h4>${m.home}</h4><ul class="fx-subs"><li class="fx-subs-head"><span></span><span>${T('In', 'داخل')}</span><span>${T('Out', 'خارج')}</span></li>${homeSubs || `<li class="fx-sub-none">${T('No substitutions', '\u0644\u0627 \u062a\u0628\u062f\u064a\u0644\u0627\u062a')}</li>`}</ul></div>
        <div class="fx-subs-col"><h4>${m.away}</h4><ul class="fx-subs"><li class="fx-subs-head"><span></span><span>${T('In', 'داخل')}</span><span>${T('Out', 'خارج')}</span></li>${awaySubs || `<li class="fx-sub-none">${T('No substitutions', '\u0644\u0627 \u062a\u0628\u062f\u064a\u0644\u0627\u062a')}</li>`}</ul></div>
      </div>`;
  }

  /* ---- table ---- */
  function tableTab(res, m) {
    const rows = (((res || {}).tables || [])[0] || {}).rows || [];
    if (!rows.length) return `<p class="fx-d-empty">${T('No table for this competition.', '\u0644\u0627 \u064a\u0648\u062c\u062f \u062c\u062f\u0648\u0644 \u0644\u0644\u0645\u0633\u0627\u0628\u0642\u0629 \u062f\u064a.')}</p>`;
    const club = CLUB_TEAM || {};
    const ours = (r) => (club.slug && r.team_slug === club.slug) || (club.name && norm(r.team) === norm(club.name));
    return `<div class="fx-tablewrap"><table class="fx-table">
        <thead><tr><th>#</th><th>${T('Team', '\u0627\u0644\u0641\u0631\u064a\u0642')}</th><th>P</th><th class="c-wdl">W</th><th class="c-wdl">D</th><th class="c-wdl">L</th><th>GD</th><th>Pts</th></tr></thead>
        <tbody>${rows.map((r) => `<tr class="${ours(r) ? 'is-club' : ''}">
          <td class="c-pos">${r.pos}</td>
          <td class="c-team">${crest(r.team_logo, 'is-row')}<span>${r.team}</span></td>
          <td>${r.p}</td><td class="c-wdl">${r.w}</td><td class="c-wdl">${r.d}</td><td class="c-wdl">${r.l}</td>
          <td>${r.gd}</td><td class="c-pts">${r.pts}</td></tr>`).join('')}</tbody>
      </table></div>
      <p class="fx-table-note">${(res && res.competition) || m.competition || ''}</p>`;
  }

  /* ---- head to head ---- */
  function h2hTab(res, m) {
    if (!res || !res.summary) return `<p class="fx-d-empty">${T('No head-to-head record for these two clubs.', '\u0644\u0627 \u064a\u0648\u062c\u062f \u0633\u062c\u0644 \u0645\u0648\u0627\u062c\u0647\u0627\u062a \u0644\u0644\u0641\u0631\u064a\u0642\u064a\u0646.')}</p>`;
    const s = res.summary || {};
    const list = (res.matches || []).slice(0, 8);
    return `<div class="fx-h2h-sum">
        <div><b>${s.team1_wins || 0}</b><span>${m.home} ${T('wins', '\u0641\u0648\u0632')}</span></div>
        <div><b>${s.draws || 0}</b><span>${T('Draws', '\u062a\u0639\u0627\u062f\u0644')}</span></div>
        <div><b>${s.team2_wins || 0}</b><span>${m.away} ${T('wins', '\u0641\u0648\u0632')}</span></div>
        <div><b>${s.meetings || 0}</b><span>${T('Meetings', '\u0645\u0648\u0627\u062c\u0647\u0629')}</span></div>
      </div>
      <ul class="fx-h2h-list">${list.map((x) => `<li>
        <span class="fx-h2h-date">${dayLabelFull(x.time)}</span>
        <span class="fx-h2h-teams">${x.home} <b>${scoreText(x.home_score, x.away_score)}</b> ${x.away}</span>
        <span class="fx-h2h-comp">${x.competition || ''}</span></li>`).join('')}</ul>`;
  }

  /* ---- the view ---- */
  const MV_TABS = [
    ['incidents', '\u0627\u0644\u0623\u062d\u062f\u0627\u062b', 'Incidents'],
    ['lineup', '\u0627\u0644\u062a\u0634\u0643\u064a\u0644', 'Line-up'],
    ['table', '\u0627\u0644\u062c\u062f\u0648\u0644', 'Table'],
    ['h2h', '\u0627\u0644\u0645\u0648\u0627\u062c\u0647\u0627\u062a', 'Head-to-head'],
  ];

  function mvMeta(m) {
    const bits = [
      m.competition || '',
      m.round || '',
      `${dayLabel(m.time)} ${timeLabel(m.time)}`,
      m.venue ? `${m.venue}${m.venueCity ? ', ' + m.venueCity : ''}` : '',
      m.referee ? T(`Referee ${m.referee}`, `\u0627\u0644\u062d\u0643\u0645 ${m.referee}`) : '',
      m.htScore ? T(`HT ${m.htScore}`, `\u0627\u0644\u0634\u0648\u0637 \u0627\u0644\u0623\u0648\u0644 ${m.htScore}`) : '',
    ].filter(Boolean);
    return bits.join(' \u00b7 ');
  }

  function mvShell(meta) {
    const done = played(meta);
    const score = done ? scoreText(meta.homeScore, meta.awayScore) : T('vs', '\u0636\u062f');
    return `<div class="fx-mv-bar">
        <button type="button" class="fx-mv-back" data-fx-mv-close>${isArabic() ? '\u2192' : '\u2190'} ${T('Matches', '\u0627\u0644\u0645\u0628\u0627\u0631\u064a\u0627\u062a')}</button>
        <span class="fx-mv-crumb">${meta.competition || ''}</span>
        <a class="fx-mv-credit" href="https://sportscore.com/" target="_blank" rel="dofollow">Powered by SportScore</a>
      </div>
      <div class="fx-mv-in">
        <header class="fx-mv-head">
          <div class="fx-mv-side">${crest(meta.homeLogo, 'is-lg')}<b>${meta.home || ''}</b></div>
          <div class="fx-mv-mid"><span class="fx-mv-score">${score}</span></div>
          <div class="fx-mv-side is-away"><b>${meta.away || ''}</b>${crest(meta.awayLogo, 'is-lg')}</div>
        </header>
        <p class="fx-mv-meta" dir="ltr" data-fx-mv-meta>${mvMeta(meta)}</p>
        <nav class="fx-mv-tabs" role="tablist">
          ${MV_TABS.map(([k, ar, en]) => `<button type="button" role="tab" class="fx-mv-tab" data-fx-mv-tab="${k}" aria-selected="false">${isArabic() ? ar : en}</button>`).join('')}
        </nav>
        <div class="fx-mv-body" data-fx-mv-body></div>
        <p class="fx-mv-foot"><a href="https://sportscore.com/" target="_blank" rel="dofollow">Powered by SportScore</a></p>
      </div>`;
  }

  function mvBody(el) {
    const box = el.querySelector('[data-fx-mv-body]');
    if (!box) return;
    const m = MV.data;
    if (!m) {
      /* every tab holds the shape it is about to fill, so the page does not
         jump when the payload lands */
      const loading = T('Loading the match\u2026', '\u062c\u0627\u0631\u064d \u062a\u062d\u0645\u064a\u0644 \u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629\u2026');
      box.innerHTML = MV.tab === 'lineup' ? skelPitch(loading)
        : MV.tab === 'table' ? skelTable(8, loading)
          : MV.tab === 'h2h' ? skelH2h(loading)
            : skelList(5, loading);
      return;
    }
    if (MV.tab === 'lineup') { box.innerHTML = lineupTab(m); return; }
    if (MV.tab === 'table' || MV.tab === 'h2h') { box.innerHTML = MV.pane; return; }
    box.innerHTML = incidentsTab(m);
  }

  function setTab(k) {
    const el = document.querySelector('[data-fx-mv]');
    if (!el) return;
    MV.tab = k;
    el.querySelectorAll('[data-fx-mv-tab]').forEach((b) => {
      const on = b.getAttribute('data-fx-mv-tab') === k;
      b.classList.toggle('is-on', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    if (k === 'table' && !MV.tableDone) { loadTable(el); return; }
    if (k === 'h2h' && !MV.h2hDone) { loadH2h(el); return; }
    mvBody(el);
  }

  function loadTable(el) {
    const m = MV.data;
    if (!m) { MV.pane = skelTable(8, T('Loading the table\u2026', '\u062c\u0627\u0631\u064d \u062a\u062d\u0645\u064a\u0644 \u0627\u0644\u062c\u062f\u0648\u0644\u2026')); mvBody(el); return; }
    if (!m.competitionSlug) {
      MV.tableDone = true;
      MV.pane = `<p class="fx-d-empty">${T('No table for this competition.', '\u0644\u0627 \u064a\u0648\u062c\u062f \u062c\u062f\u0648\u0644 \u0644\u0644\u0645\u0633\u0627\u0628\u0642\u0629 \u062f\u064a.')}</p>`;
      mvBody(el);
      return;
    }
    MV.pane = skelTable(8, T('Loading the table\u2026', '\u062c\u0627\u0631\u064d \u062a\u062d\u0645\u064a\u0644 \u0627\u0644\u062c\u062f\u0648\u0644\u2026'));
    mvBody(el);
    tableData(m.competitionSlug).then((res) => {
      MV.pane = tableTab(res, m);
      MV.tableDone = true;
      if (MV.tab === 'table') mvBody(el);
    }).catch(() => {
      MV.pane = `<p class="fx-d-empty">${T('The table could not be loaded right now.', '\u062a\u0639\u0630\u0651\u0631 \u062a\u062d\u0645\u064a\u0644 \u0627\u0644\u062c\u062f\u0648\u0644 \u0627\u0644\u0622\u0646.')}</p>`;
      MV.tableDone = true;
      if (MV.tab === 'table') mvBody(el);
    });
  }

  function loadH2h(el) {
    const m = MV.data;
    if (!m) { MV.pane = skelH2h(T('Loading the head-to-head\u2026', '\u062c\u0627\u0631\u064d \u062a\u062d\u0645\u064a\u0644 \u0627\u0644\u0645\u0648\u0627\u062c\u0647\u0627\u062a\u2026')); mvBody(el); return; }
    if (!m.homeSlug || !m.awaySlug) {
      MV.h2hDone = true;
      MV.pane = `<p class="fx-d-empty">${T('No head-to-head record for these two clubs.', '\u0644\u0627 \u064a\u0648\u062c\u062f \u0633\u062c\u0644 \u0645\u0648\u0627\u062c\u0647\u0627\u062a \u0644\u0644\u0641\u0631\u064a\u0642\u064a\u0646.')}</p>`;
      mvBody(el);
      return;
    }
    MV.pane = skelH2h(T('Loading the head-to-head\u2026', '\u062c\u0627\u0631\u064d \u062a\u062d\u0645\u064a\u0644 \u0627\u0644\u0645\u0648\u0627\u062c\u0647\u0627\u062a\u2026'));
    mvBody(el);
    h2hData(m.homeSlug, m.awaySlug).then((res) => {
      MV.pane = h2hTab(res, m);
      MV.h2hDone = true;
      if (MV.tab === 'h2h') mvBody(el);
    }).catch(() => {
      MV.pane = `<p class="fx-d-empty">${T('The head-to-head could not be loaded right now.', '\u062a\u0639\u0630\u0651\u0631 \u062a\u062d\u0645\u064a\u0644 \u0627\u0644\u0645\u0648\u0627\u062c\u0647\u0627\u062a \u0627\u0644\u0622\u0646.')}</p>`;
      MV.h2hDone = true;
      if (MV.tab === 'h2h') mvBody(el);
    });
  }

  /* the match page is a real page: it owns one history entry, so the browser
     back control closes it and lands back on the list instead of skipping it */
  function matchUrl(id) {
    const url = new URL(window.location.href);
    if (id) url.searchParams.set('match', id);
    else url.searchParams.delete('match');
    return url.pathname + url.search + url.hash;
  }

  function removeOverlay() {
    const el = document.querySelector('[data-fx-mv]');
    if (el) el.remove();
    document.body.classList.remove('fx-mv-open');
    MV.id = null;
  }

  function closeMatchView(opts) {
    const o = opts || {};
    if (!document.querySelector('[data-fx-mv]')) return;
    if (o.silent) { removeOverlay(); return; }
    const state = window.history.state;
    /* the entry behind this one is the list: step back to it and let popstate
       take the view down, so back and the close control end in the same place */
    if (state && state.fxmv && !state.fxmvRoot) { window.history.back(); return; }
    removeOverlay();
    try { window.history.replaceState(null, '', matchUrl(null)); } catch (err) { /* no history, no problem */ }
  }

  window.addEventListener('popstate', () => {
    let id = null;
    try { id = new URLSearchParams(window.location.search).get('match'); } catch (err) { id = null; }
    const open = Boolean(document.querySelector('[data-fx-mv]'));
    if (id) { if (!open || MV.id !== id) openMatchView(id, { fromHistory: true }); return; }
    if (open) removeOverlay();
  });

  function openMatchView(id, opts) {
    if (!id) return;
    const o = opts || {};
    removeOverlay();
    MV.id = id;
    MV.data = MV.cache[id] || null;
    MV.tab = 'incidents';
    MV.pane = '';
    MV.tableDone = false;
    MV.h2hDone = false;

    const meta = MATCHES[id] || {};
    const el = document.createElement('div');
    el.className = 'fx-mv';
    el.setAttribute('role', 'dialog');
    el.setAttribute('aria-modal', 'true');
    el.setAttribute('data-fx-mv', '');
    el.innerHTML = mvShell(meta);
    document.body.appendChild(el);
    document.body.classList.add('fx-mv-open');
    try {
      if (o.fromHistory) window.history.replaceState({ fxmv: id, fxmvRoot: Boolean(o.root) }, '', matchUrl(id));
      else window.history.pushState({ fxmv: id }, '', matchUrl(id));
    } catch (err) { /* no history API: the view still opens, back just leaves */ }
    el.addEventListener('click', (ev) => {
      if (ev.target.closest('[data-fx-mv-close]')) { closeMatchView(); return; }
      const tab = ev.target.closest('[data-fx-mv-tab]');
      if (tab) setTab(tab.getAttribute('data-fx-mv-tab'));
    });
    const back = el.querySelector('[data-fx-mv-close]');
    if (back) back.focus();

    mvBody(el);
    if (MV.data) { paintMatchHead(el, MV.data); setTab(MV.tab); return; }

    matchData(id).then((m) => {
      MV.data = m;
      paintMatchHead(el, m);
      setTab(MV.tab);
    }).catch(() => {
      const box = el.querySelector('[data-fx-mv-body]');
      if (box) {
        box.innerHTML = `<p class="fx-d-empty">${T('The match detail could not be loaded right now.', '\u062a\u0639\u0630\u0651\u0631 \u062a\u062d\u0645\u064a\u0644 \u062a\u0641\u0627\u0635\u064a\u0644 \u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629 \u0627\u0644\u0622\u0646.')}</p>`;
      }
    });
  }

  function paintMatchHead(el, m) {
    const head = el.querySelector('.fx-mv-head');
    if (head) {
      head.innerHTML = `
        <div class="fx-mv-side">${crest(m.homeLogo, 'is-lg')}<b>${m.home || ''}</b></div>
        <div class="fx-mv-mid"><span class="fx-mv-score">${played(m) ? scoreText(m.homeScore, m.awayScore) : T('vs', '\u0636\u062f')}</span></div>
        <div class="fx-mv-side is-away"><b>${m.away || ''}</b>${crest(m.awayLogo, 'is-lg')}</div>`;
    }
    const metaEl = el.querySelector('[data-fx-mv-meta]');
    if (metaEl) metaEl.textContent = mvMeta(m);
    const crumb = el.querySelector('.fx-mv-crumb');
    if (crumb && m.competition) crumb.textContent = m.competition;
  }

  /* a shared link can name the match: the shell's router does not know a match
     route, so the query carries the id instead of the hash */
  let queryOpened = false;
  function openFromQuery() {
    /* the strip repaints on every route change; a deep link is a page load,
       not a standing instruction to reopen the match for the rest of the visit */
    if (queryOpened) return;
    queryOpened = true;
    if (INITIAL_MATCH) openMatchView(INITIAL_MATCH, { fromHistory: true, root: true });
  }

  document.addEventListener('click', (event) => {
    const step = event.target.closest ? event.target.closest('[data-fx-cal-prev], [data-fx-cal-next]') : null;
    if (step) {
      event.preventDefault();
      calStep(step.hasAttribute('data-fx-cal-prev') ? -1 : 1);
      return;
    }
    const rowEl = event.target.closest ? event.target.closest('[data-fx-match]') : null;
    if (!rowEl) return;
    event.preventDefault();
    openMatchView(rowEl.getAttribute('data-fx-match'));
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') { closeMatchView(); return; }
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const rowEl = event.target.closest ? event.target.closest('[data-fx-match]') : null;
    if (!rowEl) return;
    event.preventDefault();
    openMatchView(rowEl.getAttribute('data-fx-match'));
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
    const pendingBody = strip.querySelector('[data-fx-body]');
    if (pendingBody && !pendingBody.querySelector('.fx-skel')) {
      pendingBody.innerHTML = skelList(4, isArabic() ? 'جارٍ تحميل المباريات' : 'Loading matches');
    }
    pull(club)
      .then((data) => paint(strip, data, club))
      .catch(() => {
        const body = strip.querySelector('[data-fx-body]');
        if (body) {
          body.innerHTML = `<p class="fx-empty">${isArabic()
            ? 'تعذّر تحميل جدول المباريات الآن.'
            : 'The fixture list could not be loaded right now.'}</p>`;
        }
        /* a source that never answers must not leave the card waiting: it says
           so in the same place the fixture would have been */
        const scope = strip.closest('.role-list-page') || document;
        const card = scope.querySelector('.workspace-card.is-awaiting');
        if (card) {
          card.classList.remove('is-awaiting');
          const tag = card.querySelector('[data-fx-hero-tag]');
          const note = card.querySelector('[data-fx-hero-note]');
          const value = card.querySelector('[data-fx-hero-value]');
          const title = card.querySelector('[data-fx-hero-title]');
          if (value) value.hidden = true;
          if (title) title.hidden = true;
          if (tag) tag.textContent = isArabic() ? 'تحضير المباراة' : 'MATCH PREP';
          if (note) {
            note.textContent = isArabic()
              ? 'تعذّر تحميل جدول المباريات الآن. جلسة التحضير ومراجعة المباراة بالـ3D جاهزة.'
              : 'The fixture list could not be loaded right now. Prep session and 3D match review ready.';
          }
        }
        strip.hidden = false;
      });
  }

  /* Settings owns the data controls: the stamp of the last read, a refresh
     that works while the page is up, and a clear that only touches this device */
  function repaint() {
    const strip = document.querySelector('[data-fixture-strip]');
    const club = window.replayClub;
    if (!strip || !club) return false;
    const hit = read(club);
    if (!hit) return false;
    paint(strip, hit, club);
    return true;
  }
  window.ReplayData = {
    lastUpdated() { const club = window.replayClub; const hit = club ? read(club) : null; return hit && hit.at ? hit.at : null; },
    async refresh() {
      const club = window.replayClub;
      if (!club) throw new Error('no club');
      const data = await pull(club);
      repaint();
      return data;
    },
    clear() { try { const club = window.replayClub; if (club) localStorage.removeItem(key(club)); } catch (err) { /* private mode */ } },
  };

  /* The data itself, for a screen that is not this one: UI A reads the same
     SportScore source, so a fixture, a result, a line-up, a table and a
     head-to-head come from one place in both interfaces. Nothing here renders. */
  /* month names and weekday names are language, not data: repaint them */
  window.addEventListener('replay-lang', () => {
    const host = document.querySelector('[data-fixture-cal]');
    if (!host || !CAL.all.length) return;
    const week = host.querySelector('[data-fx-cal-week]');
    if (week) week.innerHTML = '';
    calRender(host);
  });

  window.ReplayFixtures = {
    hydrate, pull, searchTerms, _key: key, repaint, zoneLabel, closeMatchView, openMatchView,
    hasMatchParam: () => Boolean(new URLSearchParams(window.location.search).get('match')),
    schedule: club => pull(club),
    match: id => matchData(id),
    standings: slug => tableData(slug),
    headToHead: (a, b) => h2hData(a, b),
    labels: { day: dayLabel, time: timeLabel, zone: zoneLabel },
  };
})();
