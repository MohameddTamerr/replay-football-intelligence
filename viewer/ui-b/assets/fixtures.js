/* Upcoming fixtures, from SportScore.
   Two sources on one screen: the played matches come from the club's imported
   TactiCore data, this strip is SportScore's live fixture list. It sits low on
   the Matches screen and never blocks the rest of the page.

   SportScore has no "next games for this club" endpoint, so: resolve the club's
   team slug once, pull the next 14 days of football (one request per day, at
   least a second apart), then keep the club's matches. The combined result is
   cached for six hours so a reload does not refetch. */
(function () {
  const API = 'https://sportscore.com/api/v1';
  const DAYS = 14;
  const TTL = 6 * 60 * 60 * 1000;
  const GAP_MS = 1100;
  const STORE_PREFIX = 'replay.sportscore.v1.';

  const norm = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  const slugify = (s) => norm(s).replace(/ /g, '-');
  /* reserve sides, youth sides and other sports share a club's name but are not
     the club: "Tottenham Hotspur U21", "F.C.Barcelona Futsal", "Barcelona BA" */
  const NOT_THE_CLUB = /(^| )(u ?\d{2}|women|womens|futsal|beach|reserves?|youth|academy|primavera|atletico|atl|ba|ii|iii|b|legends?)( |$)/;
  const CLUB_SUFFIX = /\s+(sc|fc|cf|afc|ac|club|calcio|sporting)$/i;
  function searchTerms(name) {
    const base = String(name || '').trim();
    const bare = base.replace(CLUB_SUFFIX, '').trim();
    return bare && bare !== base ? [base, bare] : [base];
  }

  const words = (name) => String(name || '').trim().split(/\s+/).filter(Boolean).length;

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

  /* the club's teams on SportScore: an exact name or slug, or a name that
     starts with the club's and carries no reserve/youth/other-sport marker.
     Which of them is the club is settled by the fixture list itself, below -
     a name alone cannot tell "Tottenham Hotspur" from "Tottenham (R)". */
  function candidates(teams, name) {
    const want = norm(name);
    if (!want) return [];
    const list = (teams || []).filter((t) => t && t.name && t.slug);
    const exact = list.filter((t) => norm(t.name) === want || t.slug === slugify(name));
    const near = list.filter((t) => {
      const n = norm(t.name);
      return n.indexOf(want + ' ') === 0 && !NOT_THE_CLUB.test(n);
    });
    const seen = {};
    return exact.concat(near).filter((t) => {
      if (seen[t.slug]) return false;
      seen[t.slug] = true;
      return true;
    });
  }

  function slim(m) {
    return {
      home: m.home, away: m.away,
      homeSlug: m.home_slug, awaySlug: m.away_slug,
      time: m.time, competition: m.competition,
      status: m.status, statusText: m.status_text,
      homeScore: m.home_score, awayScore: m.away_score,
    };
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

  function forClub(matches, team) {
    return matches.filter((m) => isTeam(m.home, m.homeSlug, team) || isTeam(m.away, m.awaySlug, team));
  }

  /* one request per day, a second apart, then the club's own matches. The team
     is the candidate the pulled list actually contains - most fixtures first,
     then the plainest name - so a reserve side never stands in for the club. */
  async function pull(club) {
    const cached = read(club);
    if (cached) return cached;

    /* the club row may carry its suffix ("Al Ahly SC") while SportScore files
       the team without it ("Al Ahly FC"), so a bare search is tried too */
    let options = [];
    for (const term of searchTerms(club.name)) {
      const found = await getJSON(API + '/search/?q=' + encodeURIComponent(term));
      options = candidates(found && found.teams, term);
      if (options.length) break;
    }
    if (!options.length) {
      const none = { at: Date.now(), team: null, matches: [], reason: 'no_team' };
      write(club, none);
      return none;
    }

    const today = new Date();
    const collected = [];
    for (let i = 0; i < DAYS; i += 1) {
      const day = new Date(today.getFullYear(), today.getMonth(), today.getDate() + i);
      const stamp = [
        day.getFullYear(),
        String(day.getMonth() + 1).padStart(2, '0'),
        String(day.getDate()).padStart(2, '0'),
      ].join('-');
      try {
        const page = await getJSON(API + '/fixtures/?sport=football&date=' + stamp + '&limit=100');
        (page && page.matches ? page.matches : []).forEach((m) => collected.push(slim(m)));
      } catch (err) {
        if (i === 0) throw err;
      }
      if (i < DAYS - 1) await wait(GAP_MS);
    }

    const ranked = options
      .map((t) => ({ team: t, count: forClub(collected, t).length }))
      .sort((a, b) => (b.count - a.count) || (words(a.team.name) - words(b.team.name)) || (a.team.name.length - b.team.name.length));
    const best = ranked[0] && ranked[0].count > 0 ? ranked[0].team : options[0];

    const result = {
      at: Date.now(),
      team: { name: best.name, slug: best.slug },
      matches: forClub(collected, best),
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

  function row(m, team) {
    const home = isTeam(m.home, m.homeSlug, team);
    const opponent = home ? m.away : m.home;
    const done = played(m);
    const score = done ? `${m.homeScore}\u2013${m.awayScore}` : '';
    const where = home ? (isArabic() ? '\u0639\u0644\u0649 \u0623\u0631\u0636\u0647' : 'HOME') : (isArabic() ? '\u062e\u0627\u0631\u062c \u0627\u0644\u0623\u0631\u0636' : 'AWAY');
    return `<li class="fx-row${done ? ' is-done' : ''}">
      <span class="fx-day">${dayLabel(m.time)}</span>
      <span class="fx-time">${done ? (isArabic() ? '\u0627\u0646\u062a\u0647\u062a' : 'FT') : timeLabel(m.time)}</span>
      <span class="fx-opp">${isArabic() ? '\u0636\u062f' : (home ? 'vs' : 'at')} ${opponent}${score ? ` <b>${score}</b>` : ''}</span>
      <span class="fx-comp">${m.competition || ''} \u00b7 ${where}</span>
    </li>`;
  }

  /* the NEXT MATCH card above the strip is the same fixture data, so the two
     can never disagree. No upcoming fixture means the card makes no claim:
     the countdown and the opponent line go, and it is a prep-session card. */
  function paintHero(strip, data) {
    const scope = strip.closest('.role-list-page') || document;
    const tag = scope.querySelector('[data-fx-hero-tag]');
    const value = scope.querySelector('[data-fx-hero-value]');
    const title = scope.querySelector('[data-fx-hero-title]');
    const note = scope.querySelector('[data-fx-hero-note]');
    if (!value || !title) return;

    const team = { name: (data.team && data.team.name) || '', slug: (data.team && data.team.slug) || '' };
    const next = (data.matches || [])
      .filter((m) => !played(m))
      .sort((a, b) => new Date(a.time) - new Date(b.time))[0];

    if (!next) {
      if (tag) tag.textContent = isArabic() ? '\u062a\u062d\u0636\u064a\u0631 \u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629' : 'MATCH PREP';
      value.hidden = true;
      title.hidden = true;
      if (note) {
        note.textContent = isArabic()
          ? '\u0644\u0627 \u0645\u0628\u0627\u0631\u064a\u0627\u062a \u0642\u0627\u062f\u0645\u0629 \u062e\u0644\u0627\u0644 \u0627\u0644\u0623\u064a\u0627\u0645 \u0627\u0644\u0661\u0664 \u0627\u0644\u0642\u0627\u062f\u0645\u0629. \u062c\u0644\u0633\u0629 \u0627\u0644\u062a\u062d\u0636\u064a\u0631 \u0648\u0645\u0631\u0627\u062c\u0639\u0629 \u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629 \u0628\u0627\u0644\u0663D \u062c\u0627\u0647\u0632\u0629.'
          : 'No fixture in the next 14 days. Prep session and 3D match review ready.';
      }
      return;
    }

    const kick = new Date(next.time);
    const now = new Date();
    const dayMs = 24 * 60 * 60 * 1000;
    const startOf = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
    const days = Math.max(0, Math.round((startOf(kick) - startOf(now)) / dayMs));
    const home = isTeam(next.home, next.homeSlug, team);
    const opponent = home ? next.away : next.home;

    if (tag) tag.textContent = isArabic() ? '\u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629 \u0627\u0644\u0642\u0627\u062f\u0645\u0629' : 'NEXT MATCH';
    value.hidden = false;
    title.hidden = false;
    value.textContent = days === 0
      ? (isArabic() ? '\u0627\u0644\u064a\u0648\u0645' : 'TODAY')
      : days === 1
        ? (isArabic() ? '\u063a\u062f\u064b\u0627' : 'TOMORROW')
        : (isArabic() ? `\u0628\u0639\u062f ${days} \u064a\u0648\u0645` : `${days} DAYS`);
    title.textContent = `${clubNameSafe(data)} ${home ? 'vs' : 'at'} ${opponent}`.toUpperCase();
    if (note) {
      const when = days === 0
        ? (isArabic() ? '\u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629 \u0627\u0644\u064a\u0648\u0645' : 'Kicks off today')
        : (isArabic() ? `\u0628\u0627\u0642\u064a ${days} \u064a\u0648\u0645 \u0639\u0644\u0649 \u0627\u0644\u0628\u062f\u0627\u064a\u0629` : `${days} day${days === 1 ? '' : 's'} to kick off`);
      const comp = next.competition ? ` \u00b7 ${next.competition}` : '';
      const where = home ? (isArabic() ? '\u0639\u0644\u0649 \u0623\u0631\u0636\u0647' : 'HOME') : (isArabic() ? '\u062e\u0627\u0631\u062c \u0627\u0644\u0623\u0631\u0636' : 'AWAY');
      note.textContent = `${when} \u00b7 ${dayLabel(next.time)} ${timeLabel(next.time)}${comp} \u00b7 ${where}. Prep session and 3D match review ready.`;
    }
  }

  function clubNameSafe(data) {
    const c = window.replayClub;
    return (c && c.name) || (data && data.team && data.team.name) || 'Club';
  }

  function paint(strip, data, club) {
    const body = strip.querySelector('[data-fx-body]');
    const note = strip.querySelector('[data-fx-note]');
    if (!body) return;
    const team = { name: (data.team && data.team.name) || club.name, slug: (data.team && data.team.slug) || '' };
    paintHero(strip, data);
    const list = (data.matches || []).slice().sort((a, b) => new Date(a.time) - new Date(b.time));
    const upcoming = list.filter((m) => !played(m));
    const results = list.filter(played);

    if (!list.length) {
      body.innerHTML = `<p class="fx-empty">${isArabic()
        ? 'لا توجد مباريات لهذا الفريق في الأيام الـ14 القادمة.'
        : 'No fixtures for this club in the next 14 days.'}</p>`;
      if (note) note.textContent = isArabic() ? '١٤ يوم · SportScore' : 'Next 14 days · SportScore';
      strip.hidden = false;
      return;
    }

    const head = upcoming.slice(0, 5);
    const past = results.slice(-2).reverse();
    body.innerHTML = `
      ${head.length ? `<ul class="fx-list">${head.map((m) => row(m, team)).join('')}</ul>` : ''}
      ${past.length ? `<div class="fx-sub">${isArabic() ? 'نتائج' : 'RESULTS'}</div>
        <ul class="fx-list">${past.map((m) => row(m, team)).join('')}</ul>` : ''}`;
    if (note) {
      const when = upcoming.length
        ? (isArabic() ? `${upcoming.length} مباراة قادمة` : `${upcoming.length} upcoming`)
        : (isArabic() ? 'لا مباريات قادمة' : 'No upcoming matches');
      note.textContent = `${when} · ${isArabic() ? 'SportScore' : 'SportScore'}`;
    }
    strip.hidden = false;
  }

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

  window.ReplayFixtures = { hydrate, pull, candidates, _key: key };
})();
