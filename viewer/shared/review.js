/* The match review workspace: broadcast, reconstruction, decisions, players and
   notes on one clock. The broadcast video is the clock; everything else follows. */
(function () {
  const { escape: esc, seconds, sentence, words } = window.ReplayApi;
  const api = window.ReplayApi;
  const VIEWS = { tactical: 'Tactical map', third: 'Third person', first: 'First person' };
  const VERDICTS = { confirmed: 'Confirmed mistake', rejected: 'Not a mistake', needs_evidence: 'Needs evidence' };
  const ASSESSED = {
    MISTAKE: { text: 'Candidate mistake', tone: 'red' }, INSUFFICIENT_EVIDENCE: { text: 'Not enough evidence', tone: 'grey' },
    NOT_ASSESSED: { text: 'Not assessed', tone: 'grey' },
  };
  const h = html => { const box = document.createElement('template'); box.innerHTML = html.trim(); return box.content.firstElementChild; };

  function eventState(event) {
    if (event.review) return { text: VERDICTS[event.review.verdict], tone: { confirmed: 'red', rejected: 'green', needs_evidence: 'yellow' }[event.review.verdict] };
    return ASSESSED[event.assessment] || { text: sentence(event.assessment), tone: 'grey' };
  }
  const eventTitle = event => `${event.actor ? `${event.actor} ` : ''}${words(event.action)}`;

  /* -- decision and verdict ------------------------------------------------ */
  function decisionPanel(host, { matchId, author, onChange, onSeek }) {
    let event = null;
    function render() {
      if (!event) { host.innerHTML = '<p class="rv-empty">Choose a moment to see what the analysis found.</p>'; return; }
      const d = event.decision;
      const state = eventState(event);
      const chosen = d?.options.find(o => o.chosen);
      const best = d?.options[0];
      const name = o => ({ PASS: `Pass to ${o.target}`, CARRY: 'Carry', HOLD: 'Hold the ball', SHOT: 'Shoot' })[o.family] || sentence(o.family);
      const scores = d ? d.options.map(o => o.score) : [];
      const low = Math.min(0, ...scores);
      const span = Math.max(0.0001, Math.max(0, ...scores) - low);
      const shown = d ? [...d.options.slice(0, 5), ...(chosen && chosen.rank > 5 ? [chosen] : [])] : [];
      host.innerHTML = `
        <div class="rv-decision-head"><h3>${esc(sentence(eventTitle(event)))}</h3><span class="rv-pill ${state.tone}">${esc(state.text)}</span></div>
        <p class="rv-reason">${chosen && best && event.flagged
          ? `Chose option ${chosen.rank} of ${d.options.length}. ${esc(name(best))} scored ${d.value_gap.toFixed(2)} higher.`
          : event.assessment === 'INSUFFICIENT_EVIDENCE' ? 'The pipeline could not confirm enough to judge this decision.' : esc(event.reason)}</p>
        ${shown.length ? `<div class="rv-options" role="img" aria-label="Scored options">${shown.map(o => `
          <div class="rv-option${o.chosen ? ' chosen' : ''}${o === best ? ' best' : ''}">
            <span>${esc(name(o))}${o.chosen ? ' <em>chosen</em>' : ''}</span>
            <i><b style="left:${(Math.min(o.score, 0) - low) / span * 100}%;width:${Math.max(1.5, Math.abs(o.score) / span * 100)}%"></b></i>
            <output>${o.score.toFixed(2)}</output>
          </div>`).join('')}</div>
          ${chosen ? '' : '<p class="rv-fine">The action actually taken could not be confirmed, so no option is marked as chosen.</p>'}
          <button type="button" class="rv-link" data-decision-time="${d.timestamp_ms}">Go to the decision at ${seconds(d.timestamp_ms)}</button>` : ''}
        <fieldset class="rv-verdict"><legend>Coach verdict</legend>
          ${Object.entries(VERDICTS).map(([id, text]) => `<button type="button" data-verdict="${id}" aria-pressed="${event.review?.verdict === id}">${text}</button>`).join('')}
          ${event.review ? '<button type="button" class="rv-link" data-verdict="">Clear</button>' : ''}
          <p class="rv-fine" role="status">${event.review ? `Set by ${esc(event.review.author)}, ${esc(api.when(event.review.updated_at))}.` : 'This stays a candidate until a coach decides.'}</p>
        </fieldset>`;
    }
    host.addEventListener('click', async click => {
      const jump = click.target.closest('[data-decision-time]');
      if (jump) return onSeek(Number(jump.dataset.decisionTime));
      const button = click.target.closest('[data-verdict]');
      if (!button) return undefined;
      const path = `/matches/${matchId}/events/${event.event_id}/review`;
      host.querySelectorAll('[data-verdict]').forEach(item => { item.disabled = true; });
      try {
        const review = button.dataset.verdict ? await api.put(path, { verdict: button.dataset.verdict, author: author() }) : (await api.remove(path), null);
        event.review = review;
        event.review_state = review?.verdict || 'candidate';
        render();
        onChange?.(event);
      } catch (error) {
        render();
        host.querySelector('[role=status]').textContent = `Not saved. ${error.message}`;
      }
      return undefined;
    });
    render();
    return { show(next) { event = next; render(); }, get event() { return event; } };
  }

  /* -- notes --------------------------------------------------------------- */
  function notesPanel(host, { session, author, context, onSeek }) {
    host.innerHTML = `
      <form class="rv-note-form"><label for="rv-note">Note at <output data-note-time></output></label>
        <textarea id="rv-note" rows="2" maxlength="2000" placeholder="What should the player see here?"></textarea>
        <div class="rv-row"><button type="submit" class="rv-button">Add note</button><span class="rv-fine" role="status"></span></div></form>
      <ol class="rv-notes"></ol>`;
    const form = host.querySelector('form');
    const input = form.querySelector('textarea');
    const say = text => { host.querySelector('[role=status]').textContent = text; };
    const list = host.querySelector('ol');
    let notes = [];
    async function load() {
      const id = session.current?.id;
      if (!id) { notes = []; list.innerHTML = '<li class="rv-empty">Notes are saved with a session.</li>'; return; }
      try {
        const loaded = await session.listNotes();
        if (session.current?.id !== id) return;
        notes = loaded;
        list.innerHTML = notes.length ? notes.map(n => `
          <li data-note="${n.id}"><button type="button" class="rv-time" data-note-seek="${n.timestamp_ms}">${seconds(n.timestamp_ms)}</button>
            <p>${esc(n.text)}</p><small>${esc(n.author)}${n.track_id === null ? '' : ` · P${String(n.track_id).padStart(3, '0')}`}</small>
            <button type="button" class="rv-link" data-note-edit>Edit</button><button type="button" class="rv-link" data-note-delete>Delete</button></li>`).join('')
          : '<li class="rv-empty">No notes yet.</li>';
      } catch (error) { say(error.message); }
    }
    form.addEventListener('submit', async event => {
      event.preventDefault();
      const text = input.value.trim();
      if (!text) { say('Write something first.'); input.focus(); return; }
      if (!session.current) { say('Start a session first.'); return; }
      try { await session.addNote({ ...context(), text, author: author() }); input.value = ''; say('Saved.'); }
      catch (error) { say(`Not saved. ${error.message}`); }
    });
    list.addEventListener('click', async event => {
      const row = event.target.closest('[data-note]');
      if (!row) return;
      const note = notes.find(item => item.id === row.dataset.note);
      if (event.target.closest('[data-note-seek]')) onSeek(note.timestamp_ms);
      else if (event.target.closest('[data-note-delete]')) { try { await session.removeNote(note.id); } catch (error) { say(error.message); } }
      else if (event.target.closest('[data-note-edit]')) {
        row.innerHTML = `<form><textarea rows="2" maxlength="2000" aria-label="Edit note">${esc(note.text)}</textarea><div class="rv-row"><button class="rv-button">Save</button><button type="button" class="rv-link" data-cancel>Cancel</button></div></form>`;
        row.querySelector('textarea').focus();
        row.querySelector('[data-cancel]').addEventListener('click', load);
        row.querySelector('form').addEventListener('submit', async submit => {
          submit.preventDefault();
          const text = row.querySelector('textarea').value.trim();
          if (!text) return;
          try { await session.editNote(note.id, text); } catch (error) { say(error.message); }
        });
      }
    });
    const off = [session.on('notes', load), session.on('open', load)];
    load();
    return { time(ms) { host.querySelector('[data-note-time]').textContent = seconds(ms); }, destroy() { off.forEach(fn => fn()); } };
  }

  /* -- the full workspace -------------------------------------------------- */
  async function mount(host, { matchId, session, author = () => 'Coach', capabilities = {}, autoplay = false }) {
    host.innerHTML = '<p class="rv-empty" role="status">Loading the match…</p>';
    const match = await api.get(`/matches/${matchId}`);
    const analysed = match.analysis_available;
    const [framesBody, playersBody, eventsBody] = analysed
      ? await Promise.all([api.get(`/matches/${matchId}/frames?boxes=1`), api.get(`/matches/${matchId}/players`), api.get(`/matches/${matchId}/events`)])
      : [{ frames: [], fps: match.metadata?.fps || 25 }, { players: [] }, { events: [] }];
    const frames = framesBody.frames;
    const players = playersBody.players;
    const events = eventsBody.events;
    const step = 1000 / framesBody.fps;
    const duration = match.metadata?.duration_ms || (frames.length ? frames.at(-1).t + step : 0);
    const views = Object.keys(VIEWS).filter(id => (id === 'tactical' ? analysed : match.media[id]));
    const saved = session.current?.match_id === matchId ? session.current.state : {};
    const state = {
      ms: Math.min(saved.timestamp_ms || 0, Math.max(0, duration - step)),
      camera: views.includes(saved.camera) ? saved.camera : views[0],
      track: saved.selected_track_id ?? null,
      event: saved.selected_event_id ?? null,
      overlays: { boxes: true, names: true, trail: true, heat: false, ...saved.overlays },
    };

    const root = h(`<div class="rv${analysed ? '' : ' rv-video-only'}">
      <div class="rv-toolbar">
        ${views.length > 1 ? `<div class="rv-segment" role="group" aria-label="Reconstruction view">${views.map(id => `<button type="button" data-view="${id}">${VIEWS[id]}</button>`).join('')}</div>` : ''}
        ${analysed ? `<div class="rv-checks" role="group" aria-label="Overlays">${[['boxes', 'Boxes'], ['names', 'Numbers'], ['trail', 'Path'], ['heat', 'Heatmap']].map(([id, text]) => `<label><input type="checkbox" data-overlay="${id}"> ${text}</label>`).join('')}</div>` : ''}
        <span class="rv-grow"></span>
        ${matchId === 'sample_match' && capabilities.viewer_3d ? '<a class="rv-button ghost" data-open-3d target="_blank" rel="noopener">Open in 3D</a>' : ''}
        <button type="button" class="rv-button ghost" data-fullscreen>Full screen</button>
      </div>
      <div class="rv-panels">
        <figure class="rv-figure"><figcaption>Broadcast</figcaption>
          <div class="rv-media"><video playsinline preload="auto" aria-label="Broadcast video"></video><canvas data-boxes aria-hidden="true"></canvas><p class="rv-media-error" hidden></p></div></figure>
        ${analysed ? `<figure class="rv-figure"><figcaption><span data-view-title></span><span class="rv-legend"><i class="solid"></i>seen <i class="hollow"></i>estimated</span></figcaption>
          <div class="rv-media"><canvas data-pitch role="img" aria-label="Tactical map. Use the players list to select a player."></canvas><video data-camera muted playsinline preload="auto" hidden></video><p class="rv-media-error" hidden></p></div></figure>` : ''}
      </div>
      <div class="rv-transport">
        <button type="button" class="rv-button" data-play aria-label="Play">Play</button>
        <button type="button" class="rv-button ghost" data-step="-1" aria-label="Previous frame">‹</button>
        <button type="button" class="rv-button ghost" data-step="1" aria-label="Next frame">›</button>
        <div class="rv-track"><input type="range" min="0" max="${Math.round(duration)}" step="${step}" aria-label="Match timeline"><div class="rv-marks"></div></div>
        <output class="rv-clock"></output>
        <label class="rv-speed">Speed <select><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option></select></label>
      </div>
      <div class="rv-grid">
        ${analysed ? `<section class="rv-card"><h2>Moments</h2><ul class="rv-moments"></ul></section>
        <section class="rv-card"><h2>Decision</h2><div data-decision></div></section>
        <section class="rv-card"><h2>Players <small>tracker IDs, not names</small></h2><div data-player></div><ul class="rv-players"></ul></section>`
          : `<section class="rv-card"><h2>Processing</h2><div data-job></div></section>`}
        <section class="rv-card"><h2>Notes</h2><div data-notes></div></section>
      </div></div>`);
    host.replaceChildren(root);
    const $ = selector => root.querySelector(selector);
    const video = $('.rv-figure video');
    const camera = $('[data-camera]');
    const boxes = $('[data-boxes]');
    const scrub = $('.rv-track input');
    const pitch = analysed ? new window.ReplayPitch.PitchView($('[data-pitch]'), { players, onPick: id => selectTrack(id) }) : null;
    const byId = new Map(players.map(player => [player.track_id, player]));
    const off = [];
    let dead = false;
    let lastSave = 0;

    const frameAt = ms => {
      if (!frames.length) return null;
      const index = Math.min(frames.length - 1, Math.max(0, Math.floor((ms + 1) / step)));
      return frames[index];
    };
    const trailOf = id => {
      const out = [];
      for (const frame of frames) {
        if (frame.t < state.ms - 3000 || frame.t > state.ms) continue;
        const row = frame.e.find(entry => entry[0] === id);
        if (row) out.push([frame.t, row[1], row[2]]);
      }
      return out;
    };

    function drawBoxes(frame) {
      const ratio = Math.min(devicePixelRatio || 1, 2);
      const width = boxes.clientWidth;
      const height = boxes.clientHeight;
      if (!width) return;
      if (boxes.width !== Math.round(width * ratio)) { boxes.width = Math.round(width * ratio); boxes.height = Math.round(height * ratio); }
      const ctx = boxes.getContext('2d');
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, width, height);
      if (!frame || !state.overlays.boxes || !video.videoWidth) return;
      const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
      const dx = (width - video.videoWidth * scale) / 2;
      const dy = (height - video.videoHeight * scale) / 2;
      ctx.font = '700 11px system-ui, sans-serif';
      for (const [id, , , observed, box] of frame.e) {
        if (!box) continue;
        const player = byId.get(id);
        /* referees are tracked but not players: no box, no label, nowhere */
        if (player && (player.team === 'REFEREE' || player.role === 'referee')) continue;
        const team = player?.team;
        const color = team === 'TEAM_A' ? '#FFD200' : team === 'TEAM_B' ? '#FF4D5E' : '#DDE4F2';
        const chosen = id === state.track;
        const [x0, y0, x1, y1] = [dx + box[0] * scale, dy + box[1] * scale, dx + box[2] * scale, dy + box[3] * scale];
        ctx.strokeStyle = chosen ? '#FFFFFF' : color;
        ctx.lineWidth = chosen ? 3 : 1.5;
        ctx.setLineDash(observed ? [] : [4, 3]);
        ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        ctx.setLineDash([]);
        if (state.overlays.names || chosen) {
          const text = byId.get(id)?.label || String(id);
          const w = ctx.measureText(text).width + 6;
          ctx.fillStyle = 'rgba(5,10,24,.8)'; ctx.fillRect(x0, y0 - 15, w, 14);
          ctx.fillStyle = chosen ? '#FFFFFF' : color; ctx.fillText(text, x0 + 3, y0 - 4);
        }
      }
    }

    function paint() {
      const frame = frameAt(state.ms);
      scrub.value = state.ms;
      scrub.setAttribute('aria-valuetext', seconds(state.ms));
      $('.rv-clock').textContent = `${seconds(state.ms)} / ${seconds(duration)}`;
      notes.time(state.ms);
      drawBoxes(frame);
      if (pitch) {
        const event = decision.event;
        const near = event?.decision?.actor_position && video.paused && Math.abs(event.decision.timestamp_ms - state.ms) < step;
        pitch.set(frame, {
          selected: state.track, names: state.overlays.names,
          trail: state.overlays.trail && state.track !== null ? trailOf(state.track) : null,
          heat: state.overlays.heat && state.track !== null ? byId.get(state.track)?.heat : null,
          decision: near ? event.decision : null,
        });
        const link = $('[data-open-3d]');
        if (link) {
          const query = new URLSearchParams({ scenario: 'full-30s', t: (state.ms / 1000).toFixed(3), camera: state.camera });
          if (state.track !== null) query.set('player', `track:${state.track}`);
          link.href = `/viewer-3d/?${query}`;
        }
      }
    }

    function save(now) {
      if (session.current?.match_id !== matchId) return;
      lastSave = performance.now();
      session.saveState({ timestamp_ms: Math.round(state.ms), camera: state.camera || 'tactical', selected_track_id: state.track, selected_event_id: state.event, overlays: state.overlays }, now);
    }

    function follow(force) {
      if (!camera || camera.hidden || camera.readyState < 1) return;
      const drift = Math.abs(camera.currentTime - video.currentTime);
      if (drift > (force ? 0.005 : 0.1)) camera.currentTime = Math.min(camera.duration || 0, video.currentTime);
      if (video.paused && !camera.paused) camera.pause();
      if (!video.paused && camera.paused) camera.play().catch(() => {});
    }

    function seek(ms) {
      state.ms = Math.max(0, Math.min(ms, Math.max(0, duration - step)));
      if (video.readyState >= 1) video.currentTime = state.ms / 1000 + 0.001;
      paint();
      save();
    }

    function tick() {
      if (dead) return;
      if (!video.paused && !video.seeking) {
        state.ms = video.currentTime * 1000;
        follow(false);
        paint();
        if (performance.now() - lastSave > 2000) save();
      }
      requestAnimationFrame(tick);
    }

    function setView(id) {
      state.camera = id;
      root.querySelectorAll('[data-view]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.view === id)));
      if (!analysed) return;
      const recorded = id !== 'tactical';
      $('[data-view-title]').textContent = recorded ? `${VIEWS[id]} recording, follows P019` : VIEWS.tactical;
      $('.rv-legend').hidden = recorded;
      $('[data-pitch]').hidden = recorded;
      camera.hidden = !recorded;
      if (recorded) {
        const source = match.media[id];
        if (camera.getAttribute('src') !== source) camera.src = source; else follow(true);
      } else camera.pause();
    }

    function renderMoments() {
      const list = $('.rv-moments');
      list.innerHTML = events.length ? events.map(event => {
        const status = eventState(event);
        return `<li><button type="button" data-event="${event.event_id}" aria-pressed="${event.event_id === state.event}"><i class="${status.tone}"></i><span>${esc(sentence(eventTitle(event)))}<small>${esc(status.text)}</small></span><time>${seconds(event.timestamp_ms)}</time></button></li>`;
      }).join('') : '<li class="rv-empty">Action spotting has not been run for this match.</li>';
      $('.rv-marks').innerHTML = events.map(event => `<button type="button" class="${eventState(event).tone}" data-event="${event.event_id}" style="left:${event.timestamp_ms / duration * 100}%" title="${esc(sentence(eventTitle(event)))} at ${seconds(event.timestamp_ms)}" aria-label="${esc(eventTitle(event))} at ${seconds(event.timestamp_ms)}"></button>`).join('');
    }

    function renderPlayers() {
      const player = byId.get(state.track);
      $('[data-player]').innerHTML = player ? `<div class="rv-player"><b>${esc(player.label)}</b><span>${esc(sentence(player.role))}, ${esc(sentence(player.team))}</span>
        <dl><div><dt>On the pitch</dt><dd>${Math.round(player.coverage * 100)}%</dd></div><div><dt>Seen</dt><dd>${player.observed_frames}</dd></div><div><dt>Estimated</dt><dd>${player.inferred_frames}</dd></div></dl></div>` : '';
      $('.rv-players').innerHTML = players.filter(p => p.team !== 'REFEREE' && p.role !== 'referee').map(p => `<li><button type="button" data-track="${p.track_id}" aria-pressed="${p.track_id === state.track}"><i class="${esc(p.team)}"></i>${esc(p.label)}<small>${Math.round(p.coverage * 100)}%</small></button></li>`).join('');
    }

    function selectTrack(id) {
      state.track = id === state.track ? null : id;
      renderPlayers(); paint(); save(true);
    }

    function selectEvent(id, move = true) {
      const event = events.find(item => item.event_id === id);
      state.event = event ? id : null;
      decision?.show(event || null);
      if (event) {
        if (event.actor_track_id !== null && byId.has(event.actor_track_id)) state.track = event.actor_track_id;
        if (move) { video.pause(); seek(event.decision?.timestamp_ms ?? event.timestamp_ms); }
      }
      if (analysed) { renderMoments(); renderPlayers(); }
      paint(); save(true);
    }

    const decision = analysed ? decisionPanel($('[data-decision]'), { matchId, author, onSeek: ms => { video.pause(); seek(ms); }, onChange: renderMoments }) : null;
    const notes = notesPanel($('[data-notes]'), {
      session, author, onSeek: ms => { video.pause(); seek(ms); },
      context: () => ({ timestamp_ms: Math.round(state.ms), track_id: state.track, event_id: state.event }),
    });

    if (!analysed) {
      const job = match.job;
      $('[data-job]').innerHTML = `${job ? `<ol class="rv-steps">${job.steps.map(s => `<li class="${s.status}"><b>${esc(s.title)}</b> <span>${esc(sentence(s.status))}</span>${s.detail ? `<p>${esc(s.detail)}</p>` : ''}</li>`).join('')}</ol>` : ''}
        ${['contact_sheet', 'calibration_sheet'].filter(key => match.media[key]).map(key => `<a href="${match.media[key]}" target="_blank" rel="noopener"><img src="${match.media[key]}" alt="${key === 'contact_sheet' ? 'Five frames from the video' : 'Pitch lines placed on sampled frames'}" loading="lazy"></a>`).join('')}`;
    }

    video.addEventListener('loadedmetadata', () => { video.currentTime = state.ms / 1000 + 0.001; if (autoplay) video.play().catch(() => {}); });
    video.addEventListener('seeked', () => { follow(true); paint(); });
    video.addEventListener('play', () => { $('[data-play]').textContent = 'Pause'; $('[data-play]').setAttribute('aria-label', 'Pause'); follow(true); });
    video.addEventListener('pause', () => { $('[data-play]').textContent = 'Play'; $('[data-play]').setAttribute('aria-label', 'Play'); follow(true); paint(); save(true); });
    video.addEventListener('error', () => { const box = video.closest('.rv-media').querySelector('.rv-media-error'); box.hidden = false; box.textContent = 'This browser cannot play the video file. The analysis below still works.'; });
    camera?.addEventListener('loadedmetadata', () => follow(true));
    camera?.addEventListener('error', () => { if (!camera.hidden) { const box = camera.closest('.rv-media').querySelector('.rv-media-error'); box.hidden = false; box.textContent = 'This recording could not be opened.'; } });
    scrub.addEventListener('input', () => seek(Number(scrub.value)));
    $('.rv-speed select').addEventListener('change', event => { video.playbackRate = Number(event.target.value); if (camera) camera.playbackRate = video.playbackRate; });
    root.addEventListener('change', event => {
      const box = event.target.closest('[data-overlay]');
      if (box) { state.overlays = { ...state.overlays, [box.dataset.overlay]: box.checked }; paint(); save(true); }
    });
    root.addEventListener('click', event => {
      const target = event.target.closest('button');
      if (!target) return;
      if (target.dataset.view) { setView(target.dataset.view); paint(); save(true); }
      else if (target.dataset.event) selectEvent(target.dataset.event);
      else if (target.dataset.track) selectTrack(Number(target.dataset.track));
      else if (target.dataset.step) { video.pause(); seek(Math.floor((state.ms + 1) / step) * step + Number(target.dataset.step) * step); }
      else if ('play' in target.dataset) { if (video.paused) video.play().catch(() => {}); else video.pause(); }
      else if ('fullscreen' in target.dataset) { if (document.fullscreenElement) document.exitFullscreen(); else root.requestFullscreen?.().catch(() => {}); }
    });
    const keys = event => {
      if (!root.isConnected || !root.offsetParent || event.ctrlKey || event.metaKey || event.altKey || event.target.closest('input, textarea, select, button, a, dialog')) return;
      if (event.key === ' ') { event.preventDefault(); $('[data-play]').click(); }
      else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.preventDefault(); root.querySelector(`[data-step="${event.key === 'ArrowLeft' ? -1 : 1}"]`).click(); }
    };
    document.addEventListener('keydown', keys);
    const resize = new ResizeObserver(paint);
    resize.observe(root);

    /* another tab or the other interface moved this session */
    off.push(session.on('change', ({ session: next, source }) => {
      if (source !== 'remote' || !next || next.match_id !== matchId || !video.paused) return;
      const s = next.state;
      state.track = s.selected_track_id; state.overlays = { ...state.overlays, ...s.overlays };
      if (views.includes(s.camera) && s.camera !== state.camera) setView(s.camera);
      if (s.selected_event_id !== state.event) { state.event = s.selected_event_id; decision?.show(events.find(e => e.event_id === state.event) || null); if (analysed) renderMoments(); }
      state.ms = s.timestamp_ms;
      if (video.readyState >= 1) video.currentTime = state.ms / 1000 + 0.001;
      if (analysed) renderPlayers();
      syncChecks(); paint();
    }));
    function syncChecks() { root.querySelectorAll('[data-overlay]').forEach(box => { box.checked = Boolean(state.overlays[box.dataset.overlay]); }); }

    syncChecks();
    setView(state.camera);
    if (analysed) {
      const chosen = events.find(event => event.event_id === state.event);
      decision.show(chosen || null);
      renderMoments();
      renderPlayers();
    }
    if (match.media.broadcast) video.src = match.media.broadcast;
    paint();
    requestAnimationFrame(tick);
    return {
      match, seek, selectEvent, get time() { return state.ms; },
      destroy() {
        if (dead) return;
        dead = true;
        save(true);
        off.forEach(fn => fn()); notes.destroy(); resize.disconnect();
        document.removeEventListener('keydown', keys);
        for (const media of [video, camera]) if (media) { media.pause(); media.removeAttribute('src'); media.load(); }
      },
    };
  }

  window.ReplayReview = { mount, decisionPanel, notesPanel, eventState, eventTitle, VERDICTS };
})();
