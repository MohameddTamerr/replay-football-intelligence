/* One review session, shared by UI A and UI B.

   The server copy is the truth. This keeps a working copy, sends changes in
   small batches, and when another tab or the other interface saved first it
   takes the newer copy and puts only this tab's unsent changes on top. */
(function () {
  const KEY = 'replay.session.id';
  const DELAY = 500;
  const remembered = {
    get() { try { return localStorage.getItem(KEY); } catch { return null; } },
    set(id) { try { if (id) localStorage.setItem(KEY, id); else localStorage.removeItem(KEY); } catch { /* this tab only */ } },
  };

  function create(ui) {
    const api = window.ReplayApi;
    const events = new EventTarget();
    const channel = 'BroadcastChannel' in window ? new BroadcastChannel('replay-session') : null;
    let current = null;
    let pending = null;
    let sending = null;
    let timer = 0;
    let status = 'saved';

    const emit = (type, detail) => events.dispatchEvent(new CustomEvent(type, { detail }));
    const setStatus = next => { if (next !== status) { status = next; emit('status', next); } };
    const combine = (base, extra) => ({ ...base, ...extra, state: { ...base?.state, ...extra.state } });
    const view = () => (current && pending ? { ...current, ...pending, state: { ...current.state, ...pending.state } } : current);

    function adopt(session, source) {
      const switched = current?.id !== session?.id;
      current = session;
      remembered.set(session?.id);
      emit(switched ? 'open' : 'change', { session: view(), source });
    }

    async function send() {
      clearTimeout(timer);
      if (sending) return sending;
      if (!pending || !current) return undefined;
      const batch = pending;
      const id = current.id;
      pending = null;
      setStatus('saving');
      sending = (async () => {
        const body = version => ({ version, interface: ui, ...batch });
        try {
          let saved;
          try {
            saved = await api.patch(`/sessions/${id}`, body(current.version));
          } catch (error) {
            if (error.status !== 409) throw error;
            saved = await api.patch(`/sessions/${id}`, body(error.body.current.version));
          }
          if (current?.id === id) { current = saved; emit('change', { session: view(), source: 'local' }); }
          channel?.postMessage({ id, version: saved.version });
          setStatus(pending ? 'saving' : 'saved');
        } catch (error) {
          if (error.status === 404) { pending = null; adopt(null, 'missing'); setStatus('saved'); return; }
          if (error.status === 422) { setStatus('error'); emit('error', error); return; }
          pending = combine(batch, pending || {});
          setStatus('offline');
          timer = setTimeout(send, 4000);
        }
      })();
      await sending;
      sending = null;
      if (pending && status !== 'offline') return send();
      return undefined;
    }

    function update(changes, now = false) {
      if (!current) return;
      const state = changes.state && Object.fromEntries(Object.entries(changes.state)
        .filter(([key, value]) => JSON.stringify(view().state[key]) !== JSON.stringify(value)));
      const next = { ...changes };
      delete next.state;
      if (state && Object.keys(state).length) next.state = state;
      if (!Object.keys(next).length) return;
      pending = combine(pending || {}, next);
      if (!Object.keys(pending.state).length) delete pending.state;
      clearTimeout(timer);
      if (now) send(); else timer = setTimeout(send, DELAY);
    }

    async function refresh() {
      if (!current || pending || sending) return;
      try {
        const latest = await api.get(`/sessions/${current.id}`);
        if (current && latest.id === current.id && latest.version > current.version && !pending) adopt(latest, 'remote');
      } catch (error) {
        if (error.status === 404) adopt(null, 'missing');
      }
    }

    async function open(id) {
      await send();
      adopt(await api.get(`/sessions/${id}`), 'open');
      return view();
    }

    async function start(matchId, title) {
      await send();
      const session = await api.post('/sessions', { match_id: matchId, title: title || null, interface: ui });
      adopt(session, 'open');
      return view();
    }

    /* back to where this person was: the remembered session, else the latest */
    async function resume(matchId) {
      const id = remembered.get();
      if (id) {
        try {
          const session = await api.get(`/sessions/${id}`);
          if (session.status === 'active' && (!matchId || session.match_id === matchId)) { adopt(session, 'open'); return view(); }
        } catch (error) { if (error.status !== 404) throw error; }
      }
      const { sessions } = await api.get(`/sessions?status=active${matchId ? `&match_id=${encodeURIComponent(matchId)}` : ''}`);
      if (sessions.length) return open(sessions[0].id);
      return null;
    }

    channel?.addEventListener('message', ({ data }) => { if (data?.id === current?.id) refresh(); });
    document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible') refresh(); });
    window.addEventListener('focus', refresh);
    window.addEventListener('pagehide', () => {
      if (!pending || !current) return;
      /* the page is going away: one last write that outlives it */
      api.patch(`/sessions/${current.id}`, { version: current.version, interface: ui, ...pending }, { keepalive: true }).catch(() => {});
      pending = null;
    });

    const notes = () => `/sessions/${current.id}/annotations`;
    const changed = result => { emit('notes'); return result; };
    return {
      get current() { return view(); },
      get status() { return status; },
      on(type, handler) { const wrapped = event => handler(event.detail); events.addEventListener(type, wrapped); return () => events.removeEventListener(type, wrapped); },
      open, start, resume, refresh, flush: send,
      saveState: (state, now) => update({ state }, now),
      rename: title => update({ title }, true),
      async archive(id) {
        const target = id === current?.id ? (await send(), current) : await api.get(`/sessions/${id}`);
        const saved = await api.patch(`/sessions/${id}`, { version: target.version, status: target.status === 'archived' ? 'active' : 'archived' });
        if (id === current?.id && saved.status === 'archived') adopt(null, 'archived');
        return saved;
      },
      async remove(id) { if (id === current?.id) { pending = null; clearTimeout(timer); } await api.remove(`/sessions/${id}`); if (id === current?.id) adopt(null, 'removed'); },
      listNotes: async () => (current ? (await api.get(notes())).annotations : []),
      addNote: note => api.post(notes(), note).then(changed),
      editNote: (id, text) => api.patch(`${notes()}/${id}`, { text }).then(changed),
      removeNote: id => api.remove(`${notes()}/${id}`).then(changed),
    };
  }

  /* a small JSON document both interfaces edit, such as teams or preferences */
  function workspace(key) {
    let version = 0;
    let queue = Promise.resolve();
    return {
      async load() { const doc = await window.ReplayApi.get(`/workspace/${key}`); version = doc.version; return doc.value; },
      save(value) {
        const run = async () => {
          try { version = (await window.ReplayApi.put(`/workspace/${key}`, { version, value })).version; return value; }
          catch (error) {
            if (error.status !== 409) throw error;
            version = error.body.current.version;
            throw Object.assign(error, { latest: error.body.current.value });
          }
        };
        queue = queue.then(run, run);
        return queue;
      },
    };
  }

  window.ReplaySession = { create, workspace };
})();
