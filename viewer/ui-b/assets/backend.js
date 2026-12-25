/* Connects UI B to the local RE:PLAY server (python -m replay serve).

   Without that server, for example on GitHub Pages or from a plain static host,
   this file does nothing and UI B keeps working on its bundled data. */
(async function () {
  const SAMPLE = 'sample_match';
  const ui = window.ReplayUIB;
  if (!ui || !location.pathname.includes('/ui-b/')) return;
  /* A published copy has no server. The same screens then run on the browser's
     own copy of the data (viewer/shared/local-api.js): teams, sessions, notes and
     coach verdicts are kept here, and the actions that need the pipeline say so. */
  const offlineHealth = {
    status: 'ok', mode: 'browser',
    capabilities: { sample_analysis: true, viewer_3d: false, tracking_weights: false, upload: false, headset: false },
  };
  let health;
  try {
    const answer = await fetch('/api/health', { headers: { Accept: 'application/json' } });
    if (!answer.ok || !answer.headers.get('content-type')?.includes('json')) health = offlineHealth;
    else {
      health = await answer.json();
      if (health.status !== 'ok' || !health.capabilities) health = offlineHealth;
    }
  } catch { health = offlineHealth; }
  const browserOnly = health.mode === 'browser';

  const sheet = href => { const link = document.createElement('link'); link.rel = 'stylesheet'; link.href = href; document.head.append(link); };
  const load = src => new Promise((done, fail) => { const tag = document.createElement('script'); tag.src = src; tag.onload = done; tag.onerror = fail; document.body.append(tag); });
  ['../shared/tokens.css', '../shared/review.css', 'assets/backend.css'].forEach(sheet);
  try { for (const name of ['config', 'local-api', 'api', 'session', 'pitch', 'review']) await load(`../shared/${name}.js`); }
  catch { ui.showToast('Part of the server connection could not load. Refresh the page.'); return; }

  const api = window.ReplayApi;
  const { escape: esc, STATUS, statusDetail } = api;
  const session = window.ReplaySession.create('ui-b');
  const page = ui.root('matches');
  const workspace = page.querySelector('.workspace-page');
  const comparison = ui.comparison;
  const $ = (selector, scope = workspace) => scope.querySelector(selector);
  const prefs = await window.ReplaySession.workspace('preferences').load().catch(() => ({})) || {};
  const author = () => ui.user?.name || prefs.display_name || 'Coach';
  let matches = [];
  let shown = SAMPLE;
  let view = null;
  let decision = null;
  let sampleEvents = [];

  /* -- page -------------------------------------------------------------- */
  page.querySelector('h1').innerHTML = 'UPLOAD &amp; <em>REVIEW</em>';
  comparison.insertAdjacentHTML('beforebegin', `
    <div class="bk"><div class="bk-desk">
      <form class="bk-drop"><input type="file" id="bk-video" accept="video/*,.mkv,.avi">
        <label class="bk-pick" for="bk-video"><svg viewBox="0 0 24 22" aria-hidden="true"><path d="M12 1 23 21H1z"/></svg><b>Drop a match video</b><span data-file>or pick a file</span></label>
        <div class="bk-fields"><label>Match name<input name="title" maxlength="120"></label><label>Team<select name="team"></select></label><label>Competition<input name="competition" maxlength="80"></label></div>
        <div class="bk-meter" hidden><i></i></div><p class="bk-error" role="alert"></p>
        <div class="bk-row"><button class="app-cta" data-send disabled>Upload video</button><button type="button" class="app-cta ghost" data-stop hidden>Cancel upload</button><span class="bk-fine" role="status"></span></div></form>
      <section><h2>Processing queue</h2><ul class="bk-queue"></ul></section>
    </div></div>
    <div class="bk-line" tabindex="-1"><h2></h2><span data-saved role="status"></span><span class="bk-grow"></span><button type="button" data-rename>Rename session</button><button type="button" data-new>New session</button><a class="app-cta ghost" data-ui-a href="../ui-a/">Open in UI A</a></div>
    <div data-uploaded hidden></div>`);
  comparison.insertAdjacentHTML('afterend', `<div class="bk-sample rv">
    <section class="rv-card"><h2>Moments</h2><ul class="rv-moments"></ul></section>
    <section class="rv-card"><h2>Decision</h2><div data-decision></div></section>
    <section class="rv-card"><h2>Notes</h2><div data-notes></div></section></div>`);
  const sampleArea = $('.bk-sample');
  const uploadedArea = $('[data-uploaded]');
  document.querySelector('[data-other-layout]')?.closest('.review-actions').insertAdjacentHTML('beforeend', '<a href="../ui-a/">Switch to UI A</a>');
  const storageNote = document.querySelector('[data-storage-note]');
  if (storageNote) storageNote.textContent = 'Added clubs and activity are saved on this computer and shared with UI A.';

  /* -- session ----------------------------------------------------------- */
  const onSample = () => session.current?.match_id === SAMPLE;
  const title = id => matches.find(match => match.id === id)?.title || 'Match';
  let applying = false;

  function paintSession() {
    const current = session.current;
    const words = { saved: 'saved', saving: 'saving…', offline: 'not saved, retrying', error: 'not saved' };
    const line = current ? `${current.title}, ${words[session.status]}` : 'No review session yet';
    $('.bk-line h2').textContent = title(shown);
    $('[data-saved]').textContent = line;
    $('[data-rename]').hidden = !current;
    $('[data-ui-a]').href = `../ui-a/#review/${shown}`;
    document.querySelectorAll('.screen:not(#role-stage) .statusbar').forEach(bar => { bar.innerHTML = '<span class="match"></span><span class="right">Saved on this computer</span>'; bar.querySelector('.match').textContent = line; });
  }
  async function ensureSession(id) {
    if (session.current?.match_id === id) return;
    const { sessions } = await api.get(`/sessions?status=active&match_id=${encodeURIComponent(id)}`);
    if (sessions.length) await session.open(sessions[0].id); else await session.start(id);
  }
  /* the saved place, on the existing comparison player */
  function applySession() {
    if (!onSample()) return;
    const { state } = session.current;
    applying = true;
    if (ui.video.src && Math.abs(ui.timeMs - state.timestamp_ms) >= 40 && ui.video.paused) ui.seekMatch(state.timestamp_ms);
    else if (!ui.video.src) ui.seekMatch(state.timestamp_ms);
    const camera = ['tactical', 'third', 'first'].includes(state.camera) ? state.camera : 'tactical';
    if (ui.video.src && comparison.querySelector('[data-camera][aria-pressed=true]')?.dataset.camera !== camera) ui.setRecording(camera);
    applying = false;
    pickEvent(sampleEvents.find(event => event.event_id === state.selected_event_id) || null);
  }
  async function record(state, now) {
    if (applying || ui.route !== 'matches' || shown !== SAMPLE) return;
    if (!onSample()) await ensureSession(SAMPLE);
    session.saveState(state, now);
  }
  const place = () => { notes.time(ui.timeMs); return { timestamp_ms: Math.round(ui.timeMs) }; };
  const failed = error => ui.showToast(error.message);
  let lastSaved = 0;
  ui.video.addEventListener('timeupdate', () => { const state = place(); if (!ui.video.paused && Date.now() - lastSaved > 1000) { lastSaved = Date.now(); record(state).catch(failed); } });
  for (const type of ['pause', 'seeked']) ui.video.addEventListener(type, () => { if (ui.video.dataset.touched) record(place()).catch(failed); });
  for (const type of ['play', 'pointerdown', 'keydown']) ui.video.addEventListener(type, () => { ui.video.dataset.touched = '1'; });
  comparison.querySelector('[data-comparison-scrub]').addEventListener('input', () => record(place()).catch(failed));
  comparison.addEventListener('click', event => { const button = event.target.closest('[data-camera]'); if (button) record({ camera: button.dataset.camera }, true).catch(failed); });
  for (const type of ['open', 'change', 'status']) session.on(type, paintSession);
  session.on('open', () => { if (session.current) applySession(); });
  session.on('change', detail => { if (detail.source === 'remote') { applySession(); } });
  session.on('error', failed);

  /* -- moments, decision and notes under the comparison ------------------- */
  const moments = $('.rv-moments', sampleArea);
  function paintMoments() {
    moments.innerHTML = sampleEvents.length ? sampleEvents.map(event => {
      const state = window.ReplayReview.eventState(event);
      return `<li><button type="button" data-event="${esc(event.event_id)}" aria-pressed="${decision?.event?.event_id === event.event_id}"><i class="${state.tone}"></i><span>${esc(api.sentence(window.ReplayReview.eventTitle(event)))}<small>${esc(state.text)}</small></span><time>${api.seconds(event.timestamp_ms)}</time></button></li>`;
    }).join('') : '<li class="rv-empty">No analysed moments.</li>';
  }
  function pickEvent(event) { decision?.show(event); paintMoments(); }
  function seekTo(ms) { ui.seekMatch(ms); record(place(), true).catch(failed); }
  decision = window.ReplayReview.decisionPanel($('[data-decision]', sampleArea), { matchId: SAMPLE, author, onChange: paintMoments, onSeek: seekTo });
  const notes = window.ReplayReview.notesPanel($('[data-notes]', sampleArea), { session, author, onSeek: seekTo, context: () => ({ timestamp_ms: Math.round(ui.timeMs), track_id: session.current?.state.selected_track_id ?? null, event_id: decision.event?.event_id ?? null }) });
  async function chooseEvent(event) {
    await ensureSession(SAMPLE);
    pickEvent(event);
    ui.seekMatch(event.timestamp_ms);
    await record({ timestamp_ms: event.timestamp_ms, selected_event_id: event.event_id, selected_track_id: event.actor_track_id }, true);
  }
  moments.addEventListener('click', click => {
    const button = click.target.closest('[data-event]');
    if (button) chooseEvent(sampleEvents.find(event => event.event_id === button.dataset.event)).catch(failed);
  });

  /* -- which match is on screen ------------------------------------------- */
  async function show(id, focus = true) {
    ui.video.pause();
    view?.destroy();
    view = null;
    shown = id;
    const sample = id === SAMPLE;
    comparison.hidden = !sample;
    sampleArea.hidden = !sample;
    uploadedArea.hidden = sample;
    await ensureSession(id);
    paintSession();
    if (!sample) view = await window.ReplayReview.mount(uploadedArea, { matchId: id, session, author, capabilities: health.capabilities, autoplay: Boolean(prefs.autoplay) });
    else applySession();
    if (focus) { $('.bk-line').scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }); $('.bk-line').focus({ preventScroll: true }); }
  }
  window.addEventListener('replay-ui-review', async event => {
    try {
      const ms = event.detail;
      if (shown !== SAMPLE) await show(SAMPLE); else { await ensureSession(SAMPLE); $('.bk-line').scrollIntoView({ block: 'start' }); }
      const flagged = sampleEvents.find(item => item.timestamp_ms === ms);
      if (flagged) await chooseEvent(flagged); else seekTo(ms);
    } catch (error) { failed(error); }
  });
  $('[data-rename]').addEventListener('click', () => ask('Rename session', session.current.title, 'Save name').then(name => name && session.rename(name)));
  $('[data-new]').addEventListener('click', async () => {
    const name = await ask('Start a new session', `${title(shown)} review`, 'Start session');
    if (!name) return;
    try { await session.start(shown, name); if (shown !== SAMPLE) await show(shown, false); } catch (error) { failed(error); }
  });

  function ask(heading, value, action, danger) {
    return new Promise(done => {
      const dialog = document.createElement('dialog');
      dialog.className = 'club-dialog bk-rename';
      dialog.innerHTML = `<div class="dialog-head"><h2></h2><button type="button" data-close aria-label="Close">×</button></div><div class="dialog-content"><form>${danger ? `<p>${esc(danger)}</p>` : '<label>Session name<input name="value" maxlength="120" required></label>'}<button class="app-cta">${esc(action)}</button></form></div>`;
      dialog.querySelector('h2').textContent = heading;
      dialog.setAttribute('aria-label', heading);
      if (!danger) dialog.querySelector('input').value = value;
      let result = null;
      dialog.querySelector('form').addEventListener('submit', event => { event.preventDefault(); result = danger ? true : dialog.querySelector('input').value.trim() || null; dialog.close(); });
      dialog.querySelector('[data-close]').addEventListener('click', () => dialog.close());
      dialog.addEventListener('close', () => { dialog.remove(); done(result); });
      document.body.append(dialog);
      dialog.showModal();
      dialog.querySelector('input')?.select();
    });
  }

  /* -- queue -------------------------------------------------------------- */
  const queue = $('.bk-queue');
  function paintQueue() {
    const html = matches.slice(0, 8).map(match => {
      const status = STATUS[match.status];
      const working = ['queued', 'processing'].includes(match.status);
      const p = match.job?.progress;
      return `<li data-bk-match="${esc(match.id)}" class="${status.tone}"><i></i><strong>${esc(match.title)}</strong><span class="bk-state">${status.label}</span>
        <small>${esc([match.team, statusDetail(match)].filter(Boolean).join(' · '))}</small>
        ${working && p ? `<div class="bk-meter" role="progressbar" aria-label="Steps finished" aria-valuemin="0" aria-valuemax="${p.total_steps}" aria-valuenow="${p.finished_steps}"><i style="width:${p.finished_steps / p.total_steps * 100}%"></i></div>` : ''}
        <div class="bk-row">${match.media.broadcast && match.status !== 'failed' ? '<button type="button" data-act="open">Open in review</button>' : ''}${working ? '<button type="button" data-act="cancel">Cancel</button>' : ''}${['failed', 'cancelled'].includes(match.status) ? '<button type="button" data-act="retry">Retry</button>' : ''}${match.origin === 'upload' && !working ? '<button type="button" data-act="delete">Delete</button>' : ''}</div></li>`;
    }).join('');
    if (queue.dataset.html !== html) { queue.dataset.html = html; queue.innerHTML = html; }
  }
  let timer;
  async function refresh() {
    clearTimeout(timer);
    try { matches = (await api.get('/matches')).matches; paintQueue(); } catch { /* shown by the session line */ }
    const busy = matches.some(match => ['queued', 'processing'].includes(match.status));
    timer = setTimeout(refresh, busy && document.visibilityState === 'visible' ? 1000 : 10000);
  }
  queue.addEventListener('click', async event => {
    const act = event.target.closest('[data-act]')?.dataset.act;
    if (!act) return;
    const match = matches.find(item => item.id === event.target.closest('[data-bk-match]').dataset.bkMatch);
    try {
      if (act === 'open') { await show(match.id); return; }
      if (act === 'cancel') await api.post(`/jobs/${match.job.id}/cancel`);
      if (act === 'retry') await api.post(`/jobs/${match.job.id}/retry`);
      if (act === 'delete') {
        if (!await ask(`Delete ${match.title}?`, '', 'Delete match', 'The video, its sessions and its notes are deleted from this computer. This cannot be undone.')) return;
        await api.remove(`/matches/${match.id}`);
        if (session.current?.match_id === match.id) await session.refresh();
        if (shown === match.id) await show(SAMPLE, false);
      }
      await refresh();
    } catch (error) { failed(error); }
  });

  /* -- upload ------------------------------------------------------------- */
  const form = $('.bk-drop');
  const input = $('#bk-video');
  const say = text => { $('.bk-error', form).textContent = text; };
  if (browserOnly) {
    /* no pipeline here: say it once, plainly, instead of failing on upload */
    $('[data-file]', form).textContent = 'Uploading needs the RE:PLAY server on a machine with the pipeline.';
    $('.bk-fine', form).textContent = 'This published copy reviews the bundled match.';
    form.querySelector('.bk-pick').setAttribute('aria-disabled', 'true');
  }
  let file = null;
  let upload = null;
  const choose = next => {
    if (upload) return;
    file = next || null;
    say('');
    if (file && !/\.(mp4|mov|mkv|avi|m4v|webm)$/i.test(file.name)) { say('Choose a video file: MP4, MOV, MKV, AVI or WebM.'); file = null; }
    $('[data-file]', form).textContent = file ? `${file.name}, ${(file.size / 1048576).toFixed(1)} MB` : 'or pick a file';
    $('[data-send]', form).disabled = !file;
    if (file && !form.elements.title.value) form.elements.title.value = file.name.replace(/\.[^.]+$/, '').slice(0, 120);
  };
  const paintTeams = () => { const select = form.elements.team; const kept = select.value; select.replaceChildren(new Option('No team', ''), ...window.replayTeams.clubs.map(club => new Option(club.name))); select.value = kept; };
  input.addEventListener('change', () => choose(input.files[0]));
  for (const type of ['dragenter', 'dragover']) form.addEventListener(type, event => { event.preventDefault(); form.classList.add('over'); });
  for (const type of ['dragleave', 'drop']) form.addEventListener(type, event => { event.preventDefault(); if (type === 'drop' || !form.contains(event.relatedTarget)) form.classList.remove('over'); });
  form.addEventListener('drop', event => choose(event.dataTransfer.files[0]));
  $('[data-stop]', form).addEventListener('click', () => upload?.cancel());
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (!file || upload) return;
    const meter = $('.bk-meter', form);
    const status = $('[role=status]', form);
    const fields = Object.fromEntries(new FormData(form));
    $('[data-send]', form).disabled = true;
    $('[data-stop]', form).hidden = false;
    meter.hidden = false;
    upload = api.upload(file, { title: fields.title.trim(), team: fields.team, competition: fields.competition.trim() }, part => { $('i', meter).style.width = `${part * 100}%`; status.textContent = part < 1 ? `Uploading, ${Math.round(part * 100)}%` : 'Saving…'; });
    try { const match = await upload.done; ui.showToast(`${match.title} uploaded. Processing has started.`); form.reset(); file = null; }
    catch (error) { if (error.code !== 'cancelled') say(error.message); }
    upload = null;
    meter.hidden = true;
    status.textContent = '';
    $('[data-stop]', form).hidden = true;
    choose(file);
    await refresh();
  });
  window.addEventListener('beforeunload', event => { if (upload) event.preventDefault(); });

  /* -- teams: one list for both interfaces --------------------------------- */
  const teamsDoc = window.ReplaySession.workspace('teams');
  /* this tab's edits, put on top of a copy that was saved elsewhere */
  function merge(before, mine, latest) {
    const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
    const old = new Map(before.clubs.map(club => [club.id, club]));
    const kept = new Map(mine.clubs.map(club => [club.id, club]));
    const clubs = latest.clubs.filter(club => kept.has(club.id) || !old.has(club.id)).map(club => (kept.has(club.id) && !same(kept.get(club.id), old.get(club.id)) ? kept.get(club.id) : club));
    for (const club of mine.clubs) if (!old.has(club.id) && !clubs.some(item => item.id === club.id)) clubs.push(club);
    return { clubs, selectedId: mine.selectedId };
  }
  let base = await teamsDoc.load().catch(() => null);
  const saveTeams = async next => { try { await teamsDoc.save(next); base = next; } catch (error) { if (!error.latest) throw error; base = error.latest; } };
  /* clubs added in this browser before the server existed are carried over once */
  const MOVED = 'replay-ui-b-teams-moved';
  let own = null;
  try { own = !localStorage.getItem(MOVED) && localStorage.getItem('replay-ui-b-teams-v1'); } catch { /* nothing stored here */ }
  try {
    if (!base?.clubs?.length) await saveTeams(window.replayTeams.snapshot());
    else if (own) await saveTeams(merge({ clubs: window.replayTeamData.seed() }, window.replayTeams.snapshot(), base));
    try { localStorage.setItem(MOVED, '1'); } catch { /* tried again next time, same result */ }
  } catch (error) { failed(error); }
  if (base?.clubs?.length) window.replayTeams.replace(base);
  window.addEventListener('replay-teams-save', async () => {
    const mine = window.replayTeams.snapshot();
    try { await teamsDoc.save(mine); base = mine; }
    catch (error) {
      if (!error.latest) { ui.showToast(`Teams not saved. ${error.message}`); return; }
      const merged = merge(base, mine, error.latest);
      try { await teamsDoc.save(merged); base = merged; window.replayTeams.replace(merged); } catch (again) { failed(again); }
    }
  });
  window.addEventListener('replay-teams-change', paintTeams);
  window.addEventListener('focus', async () => {
    const latest = await teamsDoc.load().catch(() => null);
    if (latest?.clubs?.length && JSON.stringify(latest) !== JSON.stringify(base)) { base = latest; window.replayTeams.replace(latest); }
  });
  paintTeams();

  /* -- sign-in screen: this computer's workspace needs no account ---------- */
  function offerLocal() {
    const login = document.querySelector('[data-auth-login]');
    if (ui.role !== 'login' || !login || document.querySelector('.bk-login')) return;
    login.insertAdjacentHTML('afterend', '<div class="bk-login"><button type="button" class="app-cta ghost">Continue without an account</button><p class="bk-fine">Opens the matches saved on this computer.</p></div>');
    document.querySelector('.bk-login button').addEventListener('click', () => { try { sessionStorage.setItem('replay-ui-b-local', '1'); } catch { /* ask again */ } ui.enterLocal(); });
  }
  /* opening Matches loads the players with their defaults, so the saved place goes on top */
  window.addEventListener('replay-ui-route', event => { offerLocal(); paintSession(); if (event.detail === 'matches' && shown === SAMPLE) applySession(); });

  /* -- two admin pages that showed example rows now list what is really here -- */
  const extra = window.replayRoles.ADMIN_EXTRA;
  const listPage = (eyebrow, em, rows, none) => `<div class="role-report"><div class="pagehead"><div class="eyebrow"><i class="sq"></i>${eyebrow}</div><h1>ALL <em>${em}</em></h1></div><div class="bk bk-list"><ul class="bk-queue">${rows || `<li class="blue"><i></i><strong>${none}</strong></li>`}</ul></div></div><div class="statusbar"><span class="match">RE:PLAY · ${eyebrow}</span><span class="right">Saved on this computer</span></div>`;
  let alerts = [];
  extra['admin-matches'] = () => listPage('ADMIN · MATCHES', 'MATCHES', matches.map(match => `<li class="${STATUS[match.status].tone}"><i></i><strong>${esc(match.title)}</strong><span class="bk-state">${STATUS[match.status].label}</span><small>${esc([match.team, match.competition, statusDetail(match)].filter(Boolean).join(' · '))}</small>${match.media.broadcast ? `<div class="bk-row"><button type="button" data-bk-open="${esc(match.id)}">Open in review</button></div>` : ''}</li>`).join(''), 'No matches yet');
  extra.alerts = () => listPage('ADMIN · ALERTS', 'ALERTS', alerts.map(alert => `<li class="${{ error: 'red', review: 'red', warning: 'yellow', info: 'blue' }[alert.level]}"><i></i><strong>${esc(alert.title)}</strong><small>${esc([alert.detail, api.when(alert.at)].filter(Boolean).join(' · '))}</small><div class="bk-row"><button type="button" data-bk-open="${esc(alert.match_id)}" data-bk-event="${esc(alert.event_id || '')}">Open</button></div></li>`).join(''), 'Nothing waiting');
  let asked = 0;
  window.addEventListener('replay-ui-route', async event => {
    if (event.detail !== 'alerts' || ui.role !== 'admin' || Date.now() - asked < 1500) return;
    asked = Date.now();
    try { alerts = (await api.get('/alerts')).alerts; if (ui.route === 'alerts') ui.go('alerts', 'replace'); } catch (error) { failed(error); }
  });
  document.addEventListener('click', async event => {
    const button = event.target.closest('[data-bk-open]');
    if (!button) return;
    ui.go('matches');
    try { await show(button.dataset.bkOpen); const found = sampleEvents.find(item => item.event_id === button.dataset.bkEvent); if (found) await chooseEvent(found); } catch (error) { failed(error); }
  });

  /* -- start -------------------------------------------------------------- */
  const wanted = window.ReplayUIB.bootRoute;
  await refresh();
  sampleEvents = matches.some(match => match.id === SAMPLE && match.analysis_available) ? (await api.get(`/matches/${SAMPLE}/events`)).events : [];
  paintMoments();
  notes.time(ui.timeMs);
  await session.resume().catch(failed);
  if (session.current && session.current.match_id !== SAMPLE) await show(session.current.match_id, false).catch(failed);
  paintSession();
  let local = false;
  try { local = sessionStorage.getItem('replay-ui-b-local') === '1'; } catch { /* sign in again */ }
  if (ui.role === 'login' && local) { ui.enterLocal(); if (wanted && wanted !== 'login') ui.go(wanted, 'replace'); }
  offerLocal();
  document.body.dataset.backend = 'ready';
})();
