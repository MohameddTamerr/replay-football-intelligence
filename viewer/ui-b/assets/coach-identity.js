/* The coach the header greets, from API-Football.

   The club row in Supabase knows the club, not the coach: API-Football holds the
   coach for a team id. Three pieces keep that apart:
     - assets/coach-teams.json  which API-Football team a RE:PLAY club is (data)
     - supabase/functions/coach the one endpoint that holds the API-Football key
                                as a project secret and answers only this question
     - this file                one request per club, then a week of cache
   No key is in this file or in the page. With no mapping, no function, or no
   answer, the caller gets null and the header keeps its initials - it never
   shows a broken face. */
(function () {
  /* the data file sits beside this script, not beside the page: a page under
     web.html would resolve "coach-teams.json" to the wrong folder */
  const HERE = (document.currentScript && document.currentScript.src)
    ? new URL('.', document.currentScript.src)
    : new URL('.', document.baseURI);
  const CACHE_PREFIX = 'replay.coach.v1.';
  const TTL = 7 * 24 * 60 * 60 * 1000;

  let mappingPromise = null;
  const inflight = new Map();
  /* bumped on every header sync, so an answer for the previous club cannot paint
     over the club that is on screen now */
  let generation = 0;

  const norm = value => String(value || '').toLowerCase().replace(/[^a-z0-9\u0600-\u06ff]+/g, ' ').trim();

  function loadMapping() {
    if (!mappingPromise) {
      mappingPromise = fetch(new URL('coach-teams.json', HERE).href)
        .then(res => (res.ok ? res.json() : null))
        .catch(() => null);
    }
    return mappingPromise;
  }

  /* the site's own Supabase project answers this: its coach function holds the
     API-Football key, so the browser only ever sends the public anon key */
  function endpoint(teamId) {
    const project = window.ReplaySupabase || null;
    if (!project || !project.url || !project.anonKey) return null;
    return {
      url: `${String(project.url).replace(/\/$/, '')}/functions/v1/coach?team=${encodeURIComponent(teamId)}`,
      key: project.anonKey,
    };
  }

  /* the club row's slug, or failing that one of the spellings the club is known
     by in API-Football: "Al Ahly SC" and "Al Ahly" are the same club */
  function teamIdFor(club) {
    if (!club) return Promise.resolve(null);
    return loadMapping().then(data => {
      const rows = (data && data.clubs) || [];
      const slug = String(club.slug || club.id || '');
      const name = norm(club.name);
      const row = rows.find(entry => entry.slug && String(entry.slug) === slug)
        || rows.find(entry => (entry.names || []).some(alias => norm(alias) === name));
      return row && row.teamId ? { teamId: Number(row.teamId), name: row.name || club.name } : null;
    });
  }

  /* /coachs?team= answers every coach who ever worked there. The current one is
     the career entry with no end date; when nobody is recorded open-ended, the
     latest start date wins. */
  function currentCoach(response, teamId) {
    const list = (response || []).filter(Boolean);
    const entryFor = coach => (coach.career || []).find(entry => Number(entry.team && entry.team.id) === Number(teamId));
    const open = list.find(coach => {
      const entry = entryFor(coach);
      return entry && !entry.end;
    });
    if (open) return open;
    const dated = list
      .map(coach => ({ coach, entry: entryFor(coach) }))
      .filter(item => item.entry && item.entry.start)
      .sort((a, b) => String(b.entry.start).localeCompare(String(a.entry.start)));
    return dated.length ? dated[0].coach : null;
  }

  const cacheKey = club => CACHE_PREFIX + ((club && (club.id || club.slug)) || norm(club && club.name) || 'club');

  function readCache(club) {
    try {
      const raw = JSON.parse(localStorage.getItem(cacheKey(club)) || 'null');
      if (raw && raw.name && Date.now() - Number(raw.at || 0) < TTL) return raw;
    } catch (err) { /* private mode, or a value from an older build */ }
    return null;
  }

  function writeCache(club, value) {
    try { localStorage.setItem(cacheKey(club), JSON.stringify(Object.assign({}, value, { at: Date.now() }))); } catch (err) { /* this tab only */ }
  }

  /* a coach signing in twice on the same laptop costs one request, not two: the
     answer is cached per club for a week and two sign-ins share one in-flight call */
  function forClub(club) {
    if (!club) return Promise.resolve(null);
    const cached = readCache(club);
    if (cached) return Promise.resolve(cached);
    const key = cacheKey(club);
    if (inflight.has(key)) return inflight.get(key);
    const job = teamIdFor(club)
      .then(mapped => {
        if (!mapped) return null;
        const call = endpoint(mapped.teamId);
        if (!call) return null;
        return fetch(call.url, { headers: { apikey: call.key, authorization: `Bearer ${call.key}` } })
          .then(res => (res.ok ? res.json() : null))
          .then(body => {
            const coach = body && body.coach;
            if (!coach || !coach.name) return null;
            const value = {
              name: coach.name,
              coachId: coach.id || null,
              photo: coach.photo || '',
              teamId: mapped.teamId,
            };
            writeCache(club, value);
            return value;
          });
      })
      .catch(() => null)
      .finally(() => inflight.delete(key));
    inflight.set(key, job);
    return job;
  }

  function initials(text) {
    const words = String(text || '').trim().split(/\s+/).filter(Boolean);
    if (!words.length) return '';
    if (words.length === 1) return words[0].slice(0, 2).toUpperCase();
    return (words[0][0] + words[words.length - 1][0]).toUpperCase();
  }

  /* white or navy, whichever a person can actually read on the club colour */
  function inkOn(hex) {
    const value = String(hex || '').replace('#', '');
    if (value.length !== 6) return '#0B1226';
    const channel = offset => {
      const part = parseInt(value.slice(offset, offset + 2), 16) / 255;
      return part <= 0.03928 ? part / 12.92 : Math.pow((part + 0.055) / 1.055, 2.4);
    };
    const luminance = 0.2126 * channel(0) + 0.7152 * channel(2) + 0.0722 * channel(4);
    return luminance > 0.45 ? '#0B1226' : '#FFFFFF';
  }

  function headerParts() {
    const header = document.querySelector('.site-header');
    if (!header) return null;
    const right = header.querySelector('.right');
    const avatar = header.querySelector('.avatar');
    if (!right || !avatar) return null;
    let hello = right.querySelector('[data-coach-hello]');
    if (!hello) {
      hello = document.createElement('span');
      hello.className = 'coach-hello';
      hello.setAttribute('data-coach-hello', '');
      hello.hidden = true;
      right.insertBefore(hello, avatar);
    }
    return { avatar, hello };
  }

  function clear(parts) {
    parts.hello.textContent = '';
    parts.hello.hidden = true;
    parts.avatar.classList.remove('has-photo');
    parts.avatar.style.removeProperty('background');
    parts.avatar.style.removeProperty('color');
  }

  function paint(parts, club, coach) {
    const name = (coach && coach.name) || '';
    parts.hello.textContent = name ? `Hello Mr ${name}` : '';
    parts.hello.hidden = !name;
    const colour = (club && (club.primary || club.accent)) || '';
    parts.avatar.style.background = colour || '';
    parts.avatar.style.color = inkOn(colour);
    if (coach && coach.photo) {
      let img = parts.avatar.querySelector('img');
      if (!img) {
        parts.avatar.textContent = '';
        img = document.createElement('img');
        img.alt = '';
        parts.avatar.append(img);
        /* a photo that does not load leaves the initials in place rather than an
           empty circle: the club's coach is still named next to it */
        img.addEventListener('error', () => {
          parts.avatar.classList.remove('has-photo');
          parts.avatar.textContent = initials(name) || (club && club.crest) || 'C';
        });
      }
      img.src = coach.photo;
      parts.avatar.classList.add('has-photo');
      return;
    }
    parts.avatar.textContent = initials(name) || (club && club.crest) || initials(club && club.name) || 'C';
    parts.avatar.classList.remove('has-photo');
  }

  /* the greeting belongs to the coach workspace: club, admin and player accounts
     keep the plain badge they had */
  function syncHeader(options) {
    const opts = options || {};
    const role = opts.role || '';
    const club = opts.club || window.replayClub || null;
    const parts = headerParts();
    if (!parts) return Promise.resolve(null);
    const mark = ++generation;
    if (role !== 'coach') { clear(parts); return Promise.resolve(null); }
    const cached = club ? readCache(club) : null;
    if (cached) paint(parts, club, cached);
    else if (club) paint(parts, club, null);
    if (!club) return Promise.resolve(null);
    return forClub(club).then(coach => {
      if (mark !== generation) return null;
      paint(parts, club, coach);
      return coach;
    });
  }

  window.ReplayCoachIdentity = {
    forClub, teamIdFor, syncHeader, currentCoach, cacheKey, clearCache() {
      try {
        Object.keys(localStorage)
          .filter(key => key.indexOf(CACHE_PREFIX) === 0)
          .forEach(key => localStorage.removeItem(key));
      } catch (err) { /* nothing to clear */ }
    },
  };
})();
