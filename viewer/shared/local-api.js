/* The published copy: the same API, answered from this browser.

   UI A talks to one client (assets/api.js). When no server answers, that client
   asks this file instead. Everything that can live in a browser does: teams,
   preferences, review sessions, notes and coach verdicts are kept in local
   storage, and the bundled match's analysis is read from the JSON files the
   pipeline produced (viewer/shared/sample/). Anything that needs the pipeline
   itself - uploading a match, running tracking, sending to a headset - is
   refused with a plain sentence instead of failing halfway.

   Nothing here invents a number: every analysis value comes from those files. */
(function () {
  const HERE = new URL('.', document.currentScript.src);
  const SAMPLE = new URL('sample/', HERE);
  const KEY = {
    sessions: 'replay.local.sessions', workspace: 'replay.local.workspace',
    reviews: 'replay.local.reviews', matches: 'replay.local.matches', audit: 'replay.local.audit',
  };
  const MEDIA = {
    broadcast: '../ui-b/media/sample_match_source.mp4',
    tactical: '../ui-b/media/match-tactical.mp4',
    third: '../ui-b/media/match-third-person.mp4',
    first: '../ui-b/media/match-first-person.mp4',
  };
  const UPLOAD_NEEDS_SERVER = 'Uploading a match needs the RE:PLAY server on a machine with the pipeline. '
    + 'This published copy can review the bundled match.';

  /* -- storage ------------------------------------------------------------ */
  const read = (key, fallback) => {
    try {
      const raw = localStorage.getItem(key);
      return raw === null ? fallback : JSON.parse(raw);
    } catch { return fallback; }
  };
  const write = (key, value) => {
    try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; }
  };
  const now = () => new Date().toISOString();
  const id = prefix => `${prefix}_${Math.random().toString(16).slice(2, 10)}${Date.now().toString(16).slice(-4)}`;

  function log(kind, detail) {
    const rows = read(KEY.audit, []);
    rows.unshift({ at: now(), kind, detail });
    write(KEY.audit, rows.slice(0, 200));
  }

  function refuse(message, code = 'unsupported') {
    const error = new Error(message);
    error.name = 'ApiError';
    error.status = 0;
    error.code = code;
    error.body = { error: { code, message } };
    return error;
  }

  /* -- the bundled run ---------------------------------------------------- */
  const cache = new Map();
  async function file(name) {
    if (!cache.has(name)) {
      cache.set(name, fetch(new URL(name, SAMPLE)).then(response => {
        if (!response.ok) throw new Error(`The bundled data file ${name} is missing.`);
        return response.json();
      }).catch(error => { cache.delete(name); throw error; }));
    }
    return cache.get(name);
  }

  const withMedia = match => ({ ...match, media: { ...MEDIA } });

  function matchOverrides() { return read(KEY.matches, {}); }

  async function matches() {
    const data = await file('matches.json');
    const changes = matchOverrides();
    return { matches: data.matches.map(item => withMedia({ ...item, ...(changes[item.id] || {}) })) };
  }

  async function match(matchId) {
    const data = await file('match.json');
    if (data.id !== matchId) throw refuse('That match is not in this published copy.', 'not_found');
    return withMedia({ ...data, ...(matchOverrides()[matchId] || {}) });
  }

  async function events(matchId) {
    const data = await file('events.json');
    const reviews = read(KEY.reviews, {});
    return {
      events: data.events.map(event => {
        const review = reviews[`${matchId}:${event.event_id}`];
        return review
          ? { ...event, review, review_state: review.verdict }
          : { ...event, review: null, review_state: event.review_state || 'candidate' };
      }),
    };
  }

  /* -- sessions ----------------------------------------------------------- */
  function sessions() { return read(KEY.sessions, {}); }
  function saveSessions(all) { write(KEY.sessions, all); }
  function publicSession(session) {
    const { notes, ...rest } = session;
    return { ...rest, note_count: (notes || []).length };
  }

  function newSession(body, interfaceName) {
    const stamp = now();
    return {
      id: id('ses'), match_id: body.match_id, title: body.title || 'Review session', status: 'active',
      interface: interfaceName || 'ui-a',
      state: { timestamp_ms: 0, selected_track_id: null, selected_event_id: null, camera: 'tactical', route: null, overlays: {} },
      version: 1, created_at: stamp, updated_at: stamp, notes: [],
    };
  }

  function patchSession(session, body) {
    if (body.version !== session.version) {
      const error = refuse('Another window saved first.', 'conflict');
      error.status = 409;
      error.body = { error: { code: 'conflict', message: 'Another window saved first.' }, current: publicSession(session) };
      throw error;
    }
    const next = { ...session };
    if (body.title) next.title = body.title;
    if (body.status) next.status = body.status;
    if (body.match_id) next.match_id = body.match_id;
    if (body.interface) next.interface = body.interface;
    if (body.state) {
      const state = { ...next.state, ...body.state };
      if (body.state.overlays) state.overlays = { ...next.state.overlays, ...body.state.overlays };
      next.state = state;
    }
    next.version = session.version + 1;
    next.updated_at = now();
    return next;
  }

  /* -- the answers -------------------------------------------------------- */
  async function answer(method, path, body) {
    const url = new URL(path, 'http://replay.invalid');
    const route = url.pathname.replace(/\/+$/, '') || '/';
    const query = url.searchParams;
    const parts = route.split('/').filter(Boolean);

    if (route === '/health') {
      return { status: 'ok', mode: 'browser', capabilities: { sample_analysis: true, viewer_3d: false, tracking_weights: false, upload: false, headset: false } };
    }

    if (parts[0] === 'workspace' && parts.length === 2) {
      const key = `${KEY.workspace}.${parts[1]}`;
      if (method === 'GET') {
        const doc = read(key, null);
        return { key: parts[1], value: doc?.value ?? null, version: doc?.version ?? 0, updated_at: doc?.updated_at ?? null };
      }
      if (method === 'PUT') {
        const doc = read(key, null);
        const current = doc?.version ?? 0;
        if ((body?.version ?? 0) !== current) {
          const error = refuse('Another window saved this first.', 'conflict');
          error.status = 409;
          error.body = { error: { code: 'conflict', message: 'Another window saved this first.' }, current: { key: parts[1], value: doc?.value ?? null, version: current } };
          throw error;
        }
        const next = { version: current + 1, value: body?.value ?? null, updated_at: now() };
        write(key, next);
        return { key: parts[1], ...next };
      }
    }

    if (parts[0] === 'matches') {
      if (parts.length === 1) {
        if (method === 'GET') return matches();
        if (method === 'POST') throw refuse(UPLOAD_NEEDS_SERVER);
      }
      const matchId = parts[1];
      if (parts.length === 2) {
        if (method === 'GET') return match(matchId);
        if (method === 'PATCH') {
          const changes = matchOverrides();
          changes[matchId] = { ...(changes[matchId] || {}), ...body };
          write(KEY.matches, changes);
          log('match_edited', `${matchId} renamed or reassigned in this browser`);
          return match(matchId);
        }
        if (method === 'DELETE') throw refuse('The bundled match cannot be deleted. It ships with the published copy.');
      }
      if (parts[2] === 'events' && parts.length === 3 && method === 'GET') return events(matchId);
      if (parts[2] === 'summary' && method === 'GET') return file('summary.json');
      if (parts[2] === 'players' && method === 'GET') return file('players.json');
      if (parts[2] === 'positioning' && method === 'GET') {
        const data = await file('positioning.json');
        const status = query.get('status');
        const track = query.get('track_id');
        const context = query.get('context');
        return {
          ...data,
          episodes: data.episodes.filter(row => (!status || row.status === status)
            && (track === null || String(row.track_id) === String(track))
            && (!context || row.context === context)),
        };
      }
      if (parts[2] === 'frames' && method === 'GET') {
        const data = await file('frames.json');
        const from = Number(query.get('start_ms') ?? 0);
        const to = Number(query.get('end_ms') ?? Number.MAX_SAFE_INTEGER);
        const boxes = query.get('boxes') === '1';
        return {
          ...data,
          frames: data.frames.filter(frame => frame.t >= from && frame.t <= to)
            .map(frame => (boxes ? frame : { ...frame, e: frame.e.map(entity => entity.slice(0, 4)) })),
        };
      }
      if (parts[2] === 'events' && parts[4] === 'review') {
        const key = `${matchId}:${parts[3]}`;
        const reviews = read(KEY.reviews, {});
        if (method === 'PUT') {
          const review = { verdict: body.verdict, note: body.note || '', author: body.author || 'Coach', updated_at: now() };
          reviews[key] = review;
          write(KEY.reviews, reviews);
          log('verdict', `${parts[3]} marked ${review.verdict} in this browser`);
          return review;
        }
        if (method === 'DELETE') { delete reviews[key]; write(KEY.reviews, reviews); return null; }
      }
      if (parts[2] === 'media') {
        throw refuse('Media is served by the bundled copy of this match.', 'not_found');
      }
    }

    if (parts[0] === 'alerts' && method === 'GET') return file('alerts.json');

    if (parts[0] === 'audit' && method === 'GET') {
      const limit = Number(query.get('limit') || 200);
      return { entries: read(KEY.audit, []).slice(0, limit) };
    }

    if (parts[0] === 'sessions') {
      const all = sessions();
      if (parts.length === 1) {
        if (method === 'GET') {
          const status = query.get('status');
          const matchId = query.get('match_id');
          const rows = Object.values(all)
            .filter(row => (!status || row.status === status) && (!matchId || row.match_id === matchId))
            .sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)))
            .map(publicSession);
          return { sessions: rows };
        }
        if (method === 'POST') {
          const session = newSession(body || {}, body?.interface);
          all[session.id] = session;
          saveSessions(all);
          log('session_started', session.title);
          return publicSession(session);
        }
      }
      const session = all[parts[1]];
      if (!session) { const error = refuse('That review session is not in this browser.', 'not_found'); error.status = 404; throw error; }
      if (parts.length === 2) {
        if (method === 'GET') return publicSession(session);
        if (method === 'PATCH') {
          all[session.id] = patchSession(session, body || {});
          saveSessions(all);
          return publicSession(all[session.id]);
        }
        if (method === 'DELETE') { delete all[session.id]; saveSessions(all); return null; }
      }
      if (parts[2] === 'annotations') {
        session.notes = session.notes || [];
        if (parts.length === 3) {
          if (method === 'GET') return { annotations: session.notes };
          if (method === 'POST') {
            const note = { id: id('note'), session_id: session.id, match_id: session.match_id, timestamp_ms: body.timestamp_ms, track_id: body.track_id ?? null, event_id: body.event_id ?? null, text: body.text, author: body.author || 'Coach', created_at: now(), updated_at: now() };
            session.notes.push(note);
            saveSessions(all);
            return note;
          }
        }
        const note = session.notes.find(row => row.id === parts[3]);
        if (!note) { const error = refuse('That note is not here.', 'not_found'); error.status = 404; throw error; }
        if (method === 'PATCH') { note.text = body.text; note.updated_at = now(); saveSessions(all); return note; }
        if (method === 'DELETE') { session.notes = session.notes.filter(row => row.id !== note.id); saveSessions(all); return null; }
      }
    }

    if (parts[0] === 'jobs') {
      throw refuse('Running the pipeline needs the RE:PLAY server on a machine with the model weights.');
    }

    throw refuse(`This published copy has no answer for ${method} ${route}.`, 'not_found');
  }

  window.ReplayLocal = {
    answer,
    uploadMessage: UPLOAD_NEEDS_SERVER,
    /* a screen can ask before offering a button that cannot work here */
    supports: what => (what === 'upload' || what === 'tracking' || what === 'headset' ? false : true),
    reset() {
      [KEY.sessions, KEY.workspace, KEY.reviews, KEY.matches, KEY.audit].forEach(key => { try { localStorage.removeItem(key); } catch { /* nothing stored */ } });
    },
  };
})();
