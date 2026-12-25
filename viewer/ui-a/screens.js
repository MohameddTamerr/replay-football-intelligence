/* The UI A screens. Each one renders into its page and returns, when it needs to,
   { update, destroy }. Every number comes from the API or the teams document. */
import { area, bars, spark } from './charts.js';

const { escape: esc, seconds, sentence, words, when, STATUS, statusDetail } = window.ReplayApi;
const T = window.replayTeamData;
const $ = (selector, scope) => scope.querySelector(selector);
const SAMPLE = 'sample_match';
const CONTEXT = {
  ATTACKING_SPACE_OCCUPATION: 'Space', ATTACKING_SUPPORT: 'Support', LANE_OBSTRUCTION: 'Lane', PRESSURE_ACCESS: 'Press',
  DEFENSIVE_COMPACTNESS: 'Compact', DEFENSIVE_COVER: 'Cover',
};

/* -- pieces ---------------------------------------------------------------- */
const head = (eyebrow, plain, accent, action = '') => `<header class="head"><div><p class="eyebrow">${esc(eyebrow)}</p><h1>${esc(plain)} <em>${esc(accent)}</em></h1></div>${action}</header>`;
const stat = (value, label, tone, href) => `<${href ? `a href="${href}"` : 'div'} class="card stat ${tone}"><b>${esc(value)}</b><span>${esc(label)}</span></${href ? 'a' : 'div'}>`;
const pill = (text, tone = '') => `<span class="pill ${tone}">${esc(text)}</span>`;
const empty = (title, text, action = '') => `<div class="empty"><h2>${esc(title)}</h2><p>${esc(text)}</p>${action}</div>`;
const list = rows => `<ul class="rows">${rows.join('')}</ul>`;
const demoNote = '<span class="tag-note">Demo activity</span>';

async function sampleData(app) {
  const match = app.matches.find(item => item.id === SAMPLE);
  if (!match?.analysis_available) return null;
  const [summary, events] = await Promise.all([app.api.get(`/matches/${SAMPLE}/summary`), app.api.get(`/matches/${SAMPLE}/events`)]);
  return { match, summary, events: events.events };
}

async function openMoment(app, matchId, event) {
  await ensureSession(app, matchId);
  app.session.saveState({ timestamp_ms: event.decision?.timestamp_ms ?? event.timestamp_ms, selected_event_id: event.event_id, selected_track_id: event.actor_track_id }, true);
  app.go(`review/${matchId}`);
}

/* a review always belongs to a session, so there is something to come back to */
async function ensureSession(app, matchId) {
  if (app.session.current?.match_id === matchId) return app.session.current;
  const { sessions } = await app.api.get(`/sessions?status=active&match_id=${encodeURIComponent(matchId)}`);
  return sessions.length ? app.session.open(sessions[0].id) : app.session.start(matchId);
}

/* -- home ------------------------------------------------------------------ */
const home = {
  title: 'Home',
  async render(page, app) {
    const [data, { sessions }] = await Promise.all([sampleData(app), app.api.get('/sessions?status=active')]);
    const flagged = data?.events.filter(event => event.flagged) || [];
    const event = flagged[0];
    const decision = event?.decision;
    const chosen = decision?.options.find(option => option.chosen);
    const best = decision?.options[0];
    const waiting = flagged.filter(item => item.review_state === 'candidate').length;
    const count = status => app.matches.filter(match => match.status === status).length;
    const busy = count('processing') + count('queued');
    const timeline = data?.summary.positioning.timeline || [];
    const verdict = event && window.ReplayReview.eventState(event);
    page.innerHTML = `${head('Admin · Control room', 'Every mistake is a', 'lesson')}
      <div class="stats four">
        ${stat(app.matches.length, 'Matches', 'yellow', '#matches')}
        ${stat(flagged.length, 'Flagged decisions', 'red', '#analysis')}
        ${stat(sessions.length, 'Review sessions', 'blue', '#sessions')}
        ${stat(app.teams.clubs.length, 'Teams', 'green', '#teams')}
      </div>
      <div class="home-grid">
        <section class="card pitch-card" aria-label="Flagged moment">
          ${event ? `<canvas role="img" aria-label="Pitch at ${seconds(decision.timestamp_ms)}. ${esc(event.actor)} carried the ball, the best scored option was a pass to ${esc(best.target || '')}."></canvas>
          <span class="over left"><i></i>${esc(data.match.title)}</span>
          <span class="over right">${esc(verdict.text)} · ${seconds(event.timestamp_ms)}</span>
          <div class="cells">
            <div><b>${esc(event.actor)}</b><span>${esc(chosen ? `${words(chosen.family)} chosen` : words(event.action))}</span></div>
            <div><b>${chosen ? chosen.score.toFixed(2) : '?'} → ${best.score.toFixed(2)}</b><span>best option: pass to ${esc(best.target)}</span></div>
            <button type="button" data-open><b>Review</b><span>open this moment</span></button>
          </div>` : empty('No analysed match', 'The bundled reconstruction is missing from viewer/tactical-3d/public/data.')}
        </section>
        <section class="card today"><h2>To do</h2>
          <div class="mini">
            <a href="#alerts" class="stat yellow"><b>${waiting}</b><span>To review</span></a>
            <a href="#matches" class="stat red"><b>${busy}</b><span>Processing</span></a>
            <a href="#matches" class="stat green"><b>${count('ready') + count('video_only')}</b><span>Ready</span></a>
          </div></section>
        <section class="card trend"><h2>Positioning candidates <small>by 5 s of the clip</small></h2>
          ${timeline.length ? `${area(timeline.map(item => item.count), { labels: timeline.map(item => `${item.start_ms / 1000}s`), tone: 'red', name: 'Positioning candidates per five seconds' })}<p class="fine">Off-ball positions the model scored as clear mistakes. Not yet validated by a person.</p>` : empty('No positioning run', 'Stage 11 has not been run.')}
        </section>
      </div>
      <div class="split" data-fixtures aria-live="polite"></div>`;
    const offFixtures = window.ReplayUiAFixtures
      ? window.ReplayUiAFixtures.paint(app, $('[data-fixtures]', page), 'home').catch(() => () => {})
      : Promise.resolve(() => {});
    if (!event) { await offFixtures; return null; }
    const [{ players }, { frames }] = await Promise.all([
      app.api.get(`/matches/${SAMPLE}/players`), app.api.get(`/matches/${SAMPLE}/frames?start_ms=${decision.timestamp_ms}&end_ms=${decision.timestamp_ms}`)]);
    const pitch = new window.ReplayPitch.PitchView($('canvas', page), { players });
    pitch.set(frames[0], { selected: best.target_track_id, decision });
    $('[data-open]', page).addEventListener('click', () => openMoment(app, SAMPLE, event).catch(error => app.toast(error.message, true)));
    const off = await offFixtures;
    return { destroy: () => off() };
  },
};

/* -- teams ----------------------------------------------------------------- */
const TONE = { g: 'green', y: 'yellow', r: 'red' };
const activeTone = club => { const day = T.latest(club); return day >= 28 ? 'green' : day >= 25 ? 'yellow' : 'red'; };

const teams = {
  title: 'Teams',
  render(page, app) {
    const paint = () => {
      const clubs = [...app.teams.clubs].sort((a, b) => T.total(b) - T.total(a));
      const peak = Math.max(1, ...clubs.map(T.total));
      const quiet = [...clubs].sort((a, b) => T.latest(a) - T.latest(b))[0];
      const lead = clubs.find(club => club !== quiet);
      const attention = quiet && T.latest(quiet) < 25;
      page.innerHTML = `${head('Admin · Teams', 'My', 'teams', '<a class="btn" href="#add-club">+ Add club</a>')}
        <div class="stats three">
          ${stat(clubs.length, 'Teams', 'yellow')}${stat(clubs.reduce((sum, club) => sum + club.players, 0), 'Players', 'green')}${stat(T.hours(clubs.reduce((sum, club) => sum + T.total(club), 0)), 'Logged in 30 days', 'blue')}
        </div>
        <div class="split wide-left">
          <section class="card"><h2>All teams <small>by time logged</small></h2>
            <div class="scroll"><table class="table"><thead><tr><th>Team</th><th>Level</th><th>Players</th><th>Hours, 30 days</th><th>Last active</th><th>Activity</th></tr></thead><tbody>
            ${clubs.map(club => `<tr><th scope="row"><a href="#team/${esc(club.id)}">${esc(club.name)}</a>${club.demo ? demoNote : ''}</th>
              <td>${pill(club.level, club.level === 'Senior' ? 'yellow' : 'green')}</td><td>${club.players}</td>
              <td><span class="meter"><b>${T.hours(T.total(club))}</b><i><u class="${activeTone(club)}" style="width:${T.total(club) / peak * 100}%"></u></i></span></td>
              <td class="${activeTone(club)}">${esc(T.activityStatus(club))}</td><td>${spark(T.daily(club), activeTone(club))}</td></tr>`).join('')}
            </tbody></table></div></section>
          <section class="card side-red"><h2>Needs attention</h2>
            ${attention ? `<h3>${esc(quiet.name)} has gone quiet</h3><p>${T.hours(T.total(quiet))} in 30 days${lead ? `, against ${T.hours(T.total(lead))} for ${esc(lead.name)}` : ''}. ${esc(T.activityStatus(quiet))}.</p><a class="btn" href="#team/${esc(quiet.id)}">Open ${esc(quiet.name)}</a>` : '<p>Every team was active in the last five days.</p>'}
          </section>
        </div>`;
    };
    paint();
    return { update: paint };
  },
};

const team = {
  title: 'Team',
  render(page, app, id) {
    let day = 29;
    const paint = () => {
      const club = app.teams.clubs.find(item => item.id === id);
      if (!club) { page.innerHTML = `${head('Teams', 'Team not', 'found')}<section class="card">${empty('This team does not exist', 'It may have been removed in another window.', '<a class="btn" href="#teams">All teams</a>')}</section>`; return; }
      const daily = T.daily(club);
      const weeks = [0, 1, 2, 3].map(week => daily.slice(2 + week * 7, 9 + week * 7).reduce((sum, value) => sum + value, 0));
      const linked = app.matches.filter(match => match.team === club.name);
      page.innerHTML = `${head(`Teams · ${club.name}`, 'Time and', 'progress', '<button class="btn ghost" type="button" data-remove>Remove team</button>')}
        <div class="stats three">
          ${stat(T.hours(T.total(club)), 'Logged in 30 days', 'green')}${stat(club.players, 'Players', 'yellow')}${stat(linked.length, 'Matches uploaded', 'blue')}
        </div>
        <div class="split">
          <section class="card"><h2>Hours per week <small>last 4 weeks</small>${club.demo ? demoNote : ''}</h2>
            ${bars(weeks.map((value, index) => ({ label: index === 3 ? 'This week' : `${3 - index} wk ago`, value, tone: index === 3 ? 'green' : 'yellow' })), { name: 'Hours per week', format: T.hours })}</section>
          <section class="card"><h2>Minutes per day <small>choose a day to edit it</small></h2>
            <div class="days" role="group" aria-label="Daily minutes">${daily.map((value, index) => `<button type="button" data-day="${index}" aria-pressed="${index === day}" aria-label="${esc(T.dates[index].label)}: ${value} minutes" title="${esc(T.dates[index].label)}, ${value} min"><i style="height:${Math.max(3, value / Math.max(1, ...daily) * 100)}%"></i></button>`).join('')}</div>
            <form class="row log"><label>${esc(T.dates[day].label)}<input type="number" name="minutes" min="0" max="1440" required value="${daily[day]}"></label><button class="btn">Save minutes</button></form></section>
        </div>
        <section class="card"><h2>Matches</h2>${linked.length ? list(linked.map(match => matchRow(match))) : empty('No matches for this team yet', 'Pick this team when you upload a video and it will show here.', '<a class="btn ghost" href="#matches">Upload a match</a>')}</section>`;
    };
    paint();
    page.addEventListener('click', async event => {
      const button = event.target.closest('[data-day]');
      if (button) { day = Number(button.dataset.day); paint(); $(`[data-day="${day}"]`, page).focus(); return; }
      if (event.target.closest('[data-remove]')) {
        if (app.teams.clubs.length === 1) { app.toast('Keep at least one team.', true); return; }
        const club = app.teams.clubs.find(item => item.id === id);
        if (!await app.confirm({ title: `Remove ${club.name}?`, text: 'Its logged activity is deleted from both interfaces. Uploaded matches stay.', action: 'Remove team', danger: true })) return;
        try {
          await app.saveTeams(next => { next.clubs = next.clubs.filter(item => item.id !== id); if (next.selectedId === id) next.selectedId = next.clubs[0].id; });
          app.toast(`${club.name} removed`); app.go('teams');
        } catch (error) { app.toast(`Not removed. ${error.message}`, true); }
      }
    });
    page.addEventListener('submit', async event => {
      event.preventDefault();
      const minutes = Number(new FormData(event.target).get('minutes'));
      const key = T.dates[day].key;
      try {
        await app.saveTeams(next => { const club = next.clubs.find(item => item.id === id); if (club) club.activity[key] = minutes; });
        paint(); app.toast('Minutes saved');
      } catch (error) { app.toast(`Not saved. ${error.message}`, true); }
    });
    return { update: () => { if (!page.contains(document.activeElement) || !document.activeElement.matches('input')) paint(); } };
  },
};

/* Figma's picker: continent, country, league, club. The catalogue is the sample
   list from the design; any club can be typed in instead. */
const CATALOGUE = {
  Africa: { Egypt: { 'Premier League': ['Nile FC', 'Delta Academy', 'Giza United', 'Cairo FC', 'Suez SC'], 'Second Division': [], 'Youth League': [] }, Morocco: {}, Tunisia: {}, Algeria: {} },
  Europe: {}, Asia: {}, 'South America': {},
};
const addClub = {
  title: 'Add a club',
  render(page, app) {
    const choice = { continent: 'Africa', country: 'Egypt', league: 'Premier League', club: 'Nile FC' };
    const squads = { 'First team': true, U18: true, U15: false, Women: false };
    const taken = () => new Set(app.teams.clubs.map(club => club.name.toLowerCase()));
    const paint = () => {
      const countries = Object.keys(CATALOGUE[choice.continent] || {});
      const leagues = Object.keys(CATALOGUE[choice.continent]?.[choice.country] || {});
      const clubs = CATALOGUE[choice.continent]?.[choice.country]?.[choice.league] || [];
      const column = (step, title, key, items) => `<section class="card pick"><h2>${step} · ${title}</h2>${items.length ? items.map(item => `<button type="button" data-pick="${key}" data-value="${esc(item)}" aria-pressed="${choice[key] === item}">${esc(item)}<span aria-hidden="true">${choice[key] === item ? '✓' : ''}</span></button>`).join('') : '<p class="fine">Nothing in the sample list. Type the club name instead.</p>'}</section>`;
      const chosen = Object.keys(squads).filter(name => squads[name]);
      const names = chosen.map(squad => `${choice.club} ${squad}`);
      const fresh = names.filter(name => !taken().has(name.toLowerCase()));
      page.innerHTML = `${head('Admin · Teams', 'Add a', 'club')}
        <div class="picker">${column(1, 'Continent', 'continent', Object.keys(CATALOGUE))}${column(2, 'Country', 'country', countries)}${column(3, 'League', 'league', leagues)}${column(4, 'Club', 'club', clubs)}
          <form class="card summary"><h2>Summary</h2>
            <p class="fine">${esc([choice.continent, choice.country, choice.league].filter(Boolean).join(' › '))}</p>
            <label>Club name<input name="club" maxlength="28" required value="${esc(choice.club || '')}"></label>
            <fieldset><legend>Teams to follow</legend>${Object.entries(squads).map(([name, on]) => `<label class="check"><input type="checkbox" name="${esc(name)}" ${on ? 'checked' : ''}> ${esc(name)}</label>`).join('')}</fieldset>
            <p class="form-error" role="alert"></p>
            <button class="btn">${fresh.length ? `Add ${fresh.length} ${fresh.length === 1 ? 'team' : 'teams'}` : 'Add club'}</button></form></div>
        <section class="card"><h2>Already in your account <small>${app.teams.clubs.length} teams</small></h2><div class="chips">${app.teams.clubs.map(club => `<a class="chip ${TONE[club.color] || 'green'}" href="#team/${esc(club.id)}"><i></i><b>${esc(club.name)}</b><span>${club.players} players</span></a>`).join('')}</div></section>
        <p class="fine">The club list is the sample from the design. The repository has no clubs database, so type any other club by name.</p>`;
    };
    paint();
    page.addEventListener('click', event => {
      const button = event.target.closest('[data-pick]');
      if (!button) return;
      const { pick: key, value } = button.dataset;
      choice[key] = value;
      if (key === 'continent') Object.assign(choice, { country: null, league: null, club: null });
      if (key === 'country') Object.assign(choice, { league: null, club: null });
      if (key === 'league') choice.club = null;
      paint();
      [...page.querySelectorAll(`[data-pick="${key}"]`)].find(item => item.dataset.value === value)?.focus();
    });
    page.addEventListener('change', event => {
      if (event.target.type === 'checkbox') { squads[event.target.name] = event.target.checked; choice.club = page.querySelector('[name=club]').value.trim(); const { name } = event.target; paint(); page.querySelector(`[name="${name}"]`).focus(); }
    });
    page.addEventListener('submit', async event => {
      event.preventDefault();
      const club = page.querySelector('[name=club]').value.trim();
      const chosen = Object.keys(squads).filter(name => squads[name]);
      const say = text => { $('.form-error', page).textContent = text; };
      if (!club) return say('Enter a club name.');
      if (!chosen.length) return say('Choose at least one team to follow.');
      const wanted = chosen.map(squad => ({ name: `${club} ${squad}`, level: squad.startsWith('U') ? 'Youth' : 'Senior' })).filter(item => !taken().has(item.name.toLowerCase()));
      if (!wanted.length) return say('Those teams are already in your account.');
      try {
        await app.saveTeams(next => {
          for (const item of wanted) {
            if (next.clubs.some(existing => existing.name.toLowerCase() === item.name.toLowerCase())) continue;
            next.clubs.push({ id: `club-${Date.now().toString(36)}-${next.clubs.length}`, name: item.name, level: item.level, players: 0, color: 'g', activity: {} });
          }
        });
        app.toast(`${wanted.length} ${wanted.length === 1 ? 'team' : 'teams'} added`);
        app.go('teams');
      } catch (error) { say(`Not added. ${error.message}`); }
      return undefined;
    });
  },
};

/* -- matches --------------------------------------------------------------- */
function matchRow(match, { manage = false } = {}) {
  const status = STATUS[match.status];
  const progress = match.job?.progress;
  const openable = match.media.broadcast && match.status !== 'failed';
  const working = ['queued', 'processing'].includes(match.status);
  return `<li class="match" data-match="${esc(match.id)}">
    <span class="match-name">${openable ? `<a href="#review/${esc(match.id)}">${esc(match.title)}</a>` : esc(match.title)}<small>${esc([match.team, match.competition].filter(Boolean).join(' · ') || (match.origin === 'bundled' ? 'Included with RE:PLAY' : ''))}</small></span>
    <span class="match-detail">${esc(statusDetail(match) || `Uploaded ${when(match.created_at)}`)}</span>
    <span class="match-progress">${working && progress ? `<i role="progressbar" aria-valuemin="0" aria-valuemax="${progress.total_steps}" aria-valuenow="${progress.finished_steps}" aria-label="Steps finished"><u style="width:${progress.finished_steps / progress.total_steps * 100}%"></u></i>` : ''}</span>
    <span class="match-state ${status.tone}">${status.label}</span>
    <span class="match-actions">${working ? '<button type="button" class="btn small ghost" data-act="cancel">Cancel</button>' : ''}${['failed', 'cancelled'].includes(match.status) || (match.status === 'video_only' && manage) ? '<button type="button" class="btn small" data-act="retry">Retry</button>' : ''}${manage && match.origin === 'upload' && !working ? '<button type="button" class="btn small ghost" data-act="rename">Rename</button><button type="button" class="btn small ghost" data-act="delete">Delete</button>' : ''}</span></li>`;
}

async function matchAction(app, button, refresh) {
  const match = app.matches.find(item => item.id === button.closest('[data-match]').dataset.match);
  try {
    if (button.dataset.act === 'cancel') await app.api.post(`/jobs/${match.job.id}/cancel`);
    if (button.dataset.act === 'retry') await app.api.post(`/jobs/${match.job.id}/retry`);
    if (button.dataset.act === 'rename') {
      const title = await app.confirm({ title: 'Rename match', action: 'Save name', field: { label: 'Match name', value: match.title } });
      if (!title) return;
      await app.api.patch(`/matches/${match.id}`, { title });
    }
    if (button.dataset.act === 'delete') {
      if (!await app.confirm({ title: `Delete ${match.title}?`, text: 'The video, its sessions and its notes are deleted from this computer. This cannot be undone.', action: 'Delete match', danger: true })) return;
      await app.api.remove(`/matches/${match.id}`);
      if (app.session.current?.match_id === match.id) await app.session.refresh();
    }
    await app.loadMatches(); await app.loadAlerts(); refresh();
  } catch (error) { app.toast(error.message, true); }
}

const matches = {
  title: 'Matches',
  render(page, app) {
    let upload = null;
    let file = null;
    page.innerHTML = `${head('Admin · Matches', 'Upload and', 'review')}<div class="stats three"></div>
      <div class="split narrow-left">
        <form class="card drop" aria-label="Upload a match video">
          <input type="file" id="video" accept="video/*,.mkv,.avi" class="sr">
          <label for="video" class="drop-zone"><svg viewBox="0 0 24 22" aria-hidden="true"><path d="M12 1 23 21H1z"/></svg><b>Upload match video</b><span data-file>Drag a file here, or pick one</span></label>
          <div class="drop-fields"><label>Match name<input name="title" maxlength="120" placeholder="First team v Giza United"></label>
            <label>Team<select name="team"><option value="">No team</option>${app.teams.clubs.map(club => `<option>${esc(club.name)}</option>`).join('')}</select></label>
            <label>Competition<input name="competition" maxlength="80" placeholder="League"></label></div>
          <div class="upload-progress" hidden><i><u></u></i><span role="status"></span></div>
          <p class="form-error" role="alert"></p>
          <div class="row"><button class="btn" data-send disabled>Upload</button><button class="btn ghost" type="button" data-stop hidden>Cancel upload</button></div>
          <p class="fine">${app.api.mode === 'browser' ? 'Uploading needs the RE:PLAY server on a machine with the pipeline. This published copy can review the bundled match.' : 'Upload only video you have the right to use. It stays on this computer.'}</p>
        </form>
        <div data-fixtures aria-live="polite"></div>
        <section class="card"><h2>Recent <a href="#all-matches">All matches</a></h2><div data-list></div></section>
      </div>`;
    const input = $('#video', page);
    const form = $('form', page);
    const say = text => { $('.form-error', page).textContent = text; };
    const paint = () => {
      const month = new Date().toISOString().slice(0, 7);
      const count = (...states) => app.matches.filter(match => states.includes(match.status)).length;
      $('.stats', page).innerHTML = stat(app.matches.filter(match => match.created_at?.startsWith(month)).length, 'Uploaded this month', 'yellow') + stat(count('queued', 'processing'), 'Processing now', 'blue') + stat(count('failed'), 'Failed, needs retry', 'red');
      $('[data-list]', page).innerHTML = list(app.matches.slice(0, 6).map(match => matchRow(match)));
    };
    const choose = next => {
      if (upload) return;
      file = next || null;
      say('');
      if (file && !/\.(mp4|mov|mkv|avi|m4v|webm)$/i.test(file.name)) { say('Choose a video file: MP4, MOV, MKV, AVI or WebM.'); file = null; }
      $('[data-file]', page).textContent = file ? `${file.name}, ${(file.size / 1048576).toFixed(1)} MB` : 'Drag a file here, or pick one';
      $('[data-send]', page).disabled = !file;
      if (file && !form.title.value) form.elements.title.value = file.name.replace(/\.[^.]+$/, '').slice(0, 120);
    };
    input.addEventListener('change', () => choose(input.files[0]));
    for (const type of ['dragenter', 'dragover']) form.addEventListener(type, event => { event.preventDefault(); form.classList.add('over-drop'); });
    for (const type of ['dragleave', 'drop']) form.addEventListener(type, event => { event.preventDefault(); if (type === 'drop' || !form.contains(event.relatedTarget)) form.classList.remove('over-drop'); });
    form.addEventListener('drop', event => choose(event.dataTransfer.files[0]));
    form.addEventListener('submit', async event => {
      event.preventDefault();
      if (!file || upload) return;
      const fields = Object.fromEntries(new FormData(form));
      const bar = $('.upload-progress', page);
      bar.hidden = false;
      say('');
      $('[data-send]', page).disabled = true;
      $('[data-stop]', page).hidden = false;
      upload = app.api.upload(file, { title: fields.title.trim(), team: fields.team, competition: fields.competition.trim() }, part => {
        $('u', bar).style.width = `${part * 100}%`;
        $('span', bar).textContent = part < 1 ? `Uploading, ${Math.round(part * 100)}%` : 'Saving…';
      });
      try {
        const match = await upload.done;
        app.toast(`${match.title} uploaded. Processing has started.`);
        form.reset(); file = null;
        await app.loadMatches(); await app.loadAlerts();
      } catch (error) { if (error.code !== 'cancelled') say(error.message); }
      upload = null;
      if (!page.isConnected) return;
      bar.hidden = true;
      $('[data-stop]', page).hidden = true;
      choose(file); paint();
    });
    $('[data-stop]', page).addEventListener('click', () => upload?.cancel());
    page.addEventListener('click', event => { const button = event.target.closest('[data-act]'); if (button) matchAction(app, button, paint); });
    paint();
    /* the club's own schedule, from the same SportScore source UI B reads */
    const offFixtures = window.ReplayUiAFixtures
      ? window.ReplayUiAFixtures.paint(app, $('[data-fixtures]', page), 'matches').catch(() => () => {})
      : Promise.resolve(() => {});
    const guard = event => { if (upload) event.preventDefault(); };
    addEventListener('beforeunload', guard);
    return { update: paint, destroy: async () => { removeEventListener('beforeunload', guard); (await offFixtures)(); } };
  },
};

const allMatches = {
  title: 'All matches',
  render(page, app) {
    let filter = 'all';
    page.innerHTML = `${head('Admin · Matches', 'All', 'matches', '<a class="btn" href="#matches">Upload video</a>')}<div class="filters" role="group" aria-label="Filter"></div><section class="card"><div data-list></div></section>`;
    const groups = { all: () => true, ready: m => m.status === 'ready', video: m => m.status === 'video_only', busy: m => ['queued', 'processing'].includes(m.status), failed: m => ['failed', 'cancelled'].includes(m.status) };
    const names = { all: 'All', ready: 'Ready', video: 'Video only', busy: 'Processing', failed: 'Failed' };
    const paint = () => {
      $('.filters', page).innerHTML = Object.keys(groups).map(id => `<button type="button" data-filter="${id}" aria-pressed="${id === filter}">${names[id]} ${app.matches.filter(groups[id]).length}</button>`).join('');
      const shown = app.matches.filter(groups[filter]);
      $('[data-list]', page).innerHTML = shown.length ? list(shown.map(match => matchRow(match, { manage: true }))) : empty('No matches here', 'Nothing has this status right now.');
    };
    paint();
    page.addEventListener('click', event => {
      const choice = event.target.closest('[data-filter]');
      if (choice) { filter = choice.dataset.filter; paint(); $(`[data-filter=${filter}]`, page).focus(); }
      const button = event.target.closest('[data-act]');
      if (button) matchAction(app, button, paint);
    });
    return { update: paint };
  },
};

const review = {
  title: 'Review',
  async render(page, app, id = SAMPLE) {
    const match = app.matches.find(item => item.id === id) || await app.api.get(`/matches/${id}`);
    if (!match.media.broadcast) { page.innerHTML = `${head('Matches', 'Video', 'missing')}<section class="card">${empty('There is no video for this match', 'The file may have been moved or deleted.', '<a class="btn" href="#matches">All matches</a>')}</section>`; return null; }
    await ensureSession(app, id);
    page.innerHTML = `<header class="head compact"><div><p class="eyebrow">Matches · Review</p><h1>${esc(match.title)}</h1></div><div class="row"><button type="button" class="btn ghost" data-rename>Rename session</button><button type="button" class="btn ghost" data-new>New session</button><a class="btn ghost" href="#sessions">Sessions</a></div></header><div data-review></div>`;
    const options = { matchId: id, session: app.session, author: app.author, capabilities: app.health.capabilities, autoplay: Boolean(app.prefs.autoplay) };
    let view = await window.ReplayReview.mount($('[data-review]', page), options);
    const status = match.status;
    page.addEventListener('click', async event => {
      try {
        if (event.target.closest('[data-rename]')) {
          const title = await app.confirm({ title: 'Rename session', action: 'Save name', field: { label: 'Session name', value: app.session.current?.title } });
          if (title) app.session.rename(title);
        }
        if (event.target.closest('[data-new]')) {
          const title = await app.confirm({ title: 'Start a new session', text: 'Your current session stays saved.', action: 'Start session', field: { label: 'Session name', value: `${match.title} review` } });
          if (!title) return;
          view.destroy();
          await app.session.start(id, title);
          view = await window.ReplayReview.mount($('[data-review]', page), { ...options, autoplay: false });
        }
      } catch (error) { app.toast(error.message, true); }
    });
    return {
      destroy: () => view.destroy(),
      update: () => { const next = app.matches.find(item => item.id === id); if (next && next.status !== status && next.analysis_available !== match.analysis_available) app.toast('Analysis is ready. Reopen this match to see it.'); },
    };
  },
};

const sessions = {
  title: 'Sessions',
  async render(page, app) {
    let filter = 'active';
    const paint = async () => {
      const { sessions: rows } = await app.api.get(`/sessions?status=${filter}`);
      const name = id => app.matches.find(match => match.id === id)?.title || 'Deleted match';
      page.innerHTML = `${head('Matches · Review', 'Saved', 'sessions', '<a class="btn" href="#matches">Choose a match</a>')}
        <div class="filters" role="group" aria-label="Filter"><button type="button" data-filter="active" aria-pressed="${filter === 'active'}">Active</button><button type="button" data-filter="archived" aria-pressed="${filter === 'archived'}">Archived</button></div>
        <section class="card">${rows.length ? list(rows.map(s => `<li class="session" data-session="${s.id}"><span class="match-name">${esc(s.title)}${s.id === app.session.current?.id ? pill('Open', 'green') : ''}<small>${esc(name(s.match_id))}</small></span>
          <span class="match-detail">At ${seconds(s.state.timestamp_ms)}, ${s.note_count} ${s.note_count === 1 ? 'note' : 'notes'}. Last used ${esc(when(s.updated_at))} in ${s.interface === 'ui-a' ? 'UI A' : 'UI B'}</span>
          <span class="match-actions">${filter === 'active' ? '<button type="button" class="btn small" data-act="open">Continue</button>' : ''}<button type="button" class="btn small ghost" data-act="archive">${filter === 'active' ? 'Archive' : 'Reopen'}</button><button type="button" class="btn small ghost" data-act="delete">Delete</button></span></li>`)) : empty(filter === 'active' ? 'No sessions yet' : 'Nothing archived', filter === 'active' ? 'Open a match and a session starts by itself. Your place, view and notes are kept in it.' : 'Archived sessions keep their notes and can be reopened.')}</section>`;
    };
    await paint();
    page.addEventListener('click', async event => {
      const choice = event.target.closest('[data-filter]');
      const button = event.target.closest('[data-act]');
      try {
        if (choice) { filter = choice.dataset.filter; await paint(); }
        if (!button) return;
        const id = button.closest('[data-session]').dataset.session;
        if (button.dataset.act === 'open') { const session = await app.session.open(id); app.go(`review/${session.match_id}`); return; }
        if (button.dataset.act === 'archive') await app.session.archive(id);
        if (button.dataset.act === 'delete') {
          if (!await app.confirm({ title: 'Delete this session?', text: 'Its notes are deleted too. This cannot be undone.', action: 'Delete session', danger: true })) return;
          await app.session.remove(id);
        }
        await paint();
      } catch (error) { app.toast(error.message, true); }
    });
  },
};

/* -- analysis -------------------------------------------------------------- */
const analysis = {
  title: 'Analysis',
  async render(page, app) {
    const data = await sampleData(app);
    if (!data) { page.innerHTML = `${head('Admin · Analysis', 'What you', 'should know')}<section class="card">${empty('No analysed match', 'Run the pipeline or restore the bundled reconstruction.')}</section>`; return null; }
    const { summary, events } = data;
    /* the ball, track and decision numbers come from the same generated run the
       Analysis lab reads (tools/build_analysis.py over outputs/sample_match), so
       the two interfaces cannot quote different coverage for the same match */
    const run = window.replayAnalysis || null;
    const match = run && run.match;
    const mistakes = run && run.mistakes;
    const flagged = events.find(event => event.flagged);
    const p = summary.positioning;
    const clear = p.by_status.NO_CLEAR_MISTAKE || 0;
    const repeat = p.repeat_players;
    const clubs = [...app.teams.clubs].sort((a, b) => T.total(b) - T.total(a)).slice(0, 6);
    const contexts = Object.entries(p.by_context);
    const card = (tone, title, text, value) => `<div class="card insight ${tone}"><div><h2>${esc(title)}</h2><p>${esc(text)}</p></div><b>${esc(value)}</b></div>`;
    const coverage = match ? `${match.coverage}%` : `${Math.round(summary.ball.observed / summary.ball.frames * 100)}%`;
    const coverageText = match
      ? `${match.ballObserved} observed, ${match.ballPredicted} predicted, ${match.frames} frames.`
      : `${summary.ball.observed} seen, ${summary.ball.inferred} estimated, ${summary.ball.missing} missing.`;
    const decisionValue = mistakes ? `${mistakes.decisionMistakes}/${mistakes.assessed}` : summary.events.flagged;
    const runStats = match ? `<div class="stats four">
        ${stat(coverage, 'Ball coverage', 'yellow')}
        ${stat(match.tracks, 'Tracks, ' + match.playerTracks + ' player tracks', 'green')}
        ${stat(run.players.length, 'Players tracked', 'blue')}
        ${stat(mistakes.decisionMistakes, 'Decision mistakes of ' + mistakes.assessed + ' assessed', 'red')}
      </div>` : '';
    page.innerHTML = `${head('Admin · Analysis', 'What you', 'should know')}
      ${runStats}
      <div class="insights">
        <button type="button" class="card insight red" data-flag><div><h2>${flagged ? `${esc(flagged.actor)} carried when a pass was on` : 'No flagged decisions'}</h2><p>${flagged ? `${esc(flagged.decision.options[0].target)} scored ${flagged.decision.value_gap.toFixed(2)} higher. ${esc(window.ReplayReview.eventState(flagged).text)}.` : ''}</p></div><b>${decisionValue}</b></button>
        ${card('yellow', 'The ball was seen in most frames', coverageText, coverage)}
        ${card('green', 'Most positioning was fine', `${clear} of ${p.episodes} episodes had no clear mistake.`, `${Math.round(clear / p.episodes * 100)}%`)}
        ${card('blue', repeat.length ? `${repeat.length} players repeat a candidate` : 'No repeated candidates', repeat.length ? `${repeat.slice(0, 3).map(item => `${item.label} (${item.count})`).join(', ')}. Tracker IDs, not verified players.` : '', repeat.length)}
      </div>
      <div class="split">
        <section class="card"><h2>Hours by team ${demoNote}</h2>${bars(clubs.map(club => ({ label: club.name.slice(0, 11), value: T.total(club), tone: activeTone(club) })), { name: 'Hours by team', format: T.hours })}</section>
        <section class="card"><h2>Positioning candidates by type</h2>${contexts.length ? bars(contexts.map(([id, value], index) => ({ label: CONTEXT[id] || sentence(id), value, tone: ['red', 'red', 'yellow', 'blue'][index] || 'blue' })), { name: 'Positioning candidates by type' }) : empty('No positioning run', 'Stage 11 has not been run.')}</section>
      </div>
      <section class="card"><h2>Positioning episodes <small>${p.by_status.MISTAKE || 0} clear candidates, waiting for validation</small></h2>
        <div class="row"><label class="inline">Type<select data-context><option value="">All types</option>${contexts.map(([id]) => `<option value="${id}">${esc(sentence(id))}</option>`).join('')}</select></label>
        <label class="inline">Player<select data-player><option value="">All players</option>${repeat.map(item => `<option value="${item.track_id}">${item.label}</option>`).join('')}</select></label></div>
        <div class="scroll" data-episodes></div></section>
      <p class="fine">Ball coverage, tracks and decision counts come from the generated run in outputs/sample_match (tools/build_analysis.py), the same data the Analysis lab reads. Positioning counts come from the same regenerated stage 11 artifacts. These are model outputs, not measured accuracy.</p>`;
    const load = async () => {
      const query = new URLSearchParams({ status: 'MISTAKE', limit: '200' });
      const context = $('[data-context]', page).value;
      const player = $('[data-player]', page).value;
      if (context) query.set('context', context);
      if (player) query.set('track_id', player);
      const { episodes } = await app.api.get(`/matches/${SAMPLE}/positioning?${query}`);
      if (!page.isConnected) return;
      $('[data-episodes]', page).innerHTML = episodes.length ? `<table class="table"><thead><tr><th>Player</th><th>Team</th><th>Type</th><th>When</th><th>Lasted</th><th>Better spot scored</th><th><span class="sr">Open</span></th></tr></thead><tbody>${episodes.map(e => `<tr><th scope="row">${esc(e.label)}</th><td>${e.team === 'referee' ? `${pill('Referee, check this', 'yellow')}` : esc(sentence(e.team))}</td><td>${esc(sentence(e.context))}</td><td>${seconds(e.start_ms)}</td><td>${seconds(e.end_ms - e.start_ms)}</td><td>+${e.peak_delta.toFixed(2)}</td><td><button type="button" class="btn small ghost" data-open="${e.timestamp_ms}" data-track="${e.track_id}">Watch</button></td></tr>`).join('')}</tbody></table>` : empty('No episodes match', 'Try another type or player.');
    };
    await load();
    page.addEventListener('change', () => load().catch(error => app.toast(error.message, true)));
    page.addEventListener('click', async event => {
      try {
        if (event.target.closest('[data-flag]') && flagged) await openMoment(app, SAMPLE, flagged);
        const watch = event.target.closest('[data-open]');
        if (watch) {
          await ensureSession(app, SAMPLE);
          app.session.saveState({ timestamp_ms: Number(watch.dataset.open), selected_track_id: Number(watch.dataset.track), selected_event_id: null }, true);
          app.go(`review/${SAMPLE}`);
        }
      } catch (error) { app.toast(error.message, true); }
    });
    return null;
  },
};

/* -- more and its screens -------------------------------------------------- */
const more = {
  title: 'More',
  render(page, app) {
    const item = (href, tone, title, text, extra = '') => `<li><a class="card menu ${tone}" href="${href}" ${extra}><span><b>${title}</b><small>${text}</small></span><i aria-hidden="true">›</i></a></li>`;
    page.innerHTML = `${head('Admin', 'More', 'options')}<ul class="menu-list">
      ${item('#sessions', 'yellow', 'Review sessions', 'Your saved place, view and notes')}
      ${item('#users', 'blue', 'Users', 'Accounts and access requests')}
      ${item('#settings', 'green', 'Settings', 'Theme, playback and alerts')}
      ${item('#audit', 'red', 'Audit log', 'What changed and when')}
      ${item('#billing', 'yellow', 'Plans and billing', 'Not connected yet')}
      ${item('#help', 'grey', 'Help', 'Shortcuts and what the colours mean')}
      ${item('../ui-b/', 'blue', 'Switch to UI B', 'Same matches, same session, other design')}
      ${app.health.capabilities.viewer_3d ? item('/viewer-3d/?scenario=full-30s', 'green', '3D viewer', 'The full reconstruction', 'target="_blank" rel="noopener"') : ''}
    </ul><button type="button" class="btn ghost" data-out>${app.account ? 'Sign out' : 'Leave workspace'}</button>`;
    $('[data-out]', page).addEventListener('click', () => app.signOut().catch(error => app.toast(error.message, true)));
  },
};

const alerts = {
  title: 'Alerts',
  async render(page, app) {
    await app.loadAlerts();
    const TONES = { error: 'red', warning: 'yellow', review: 'red', info: 'blue' };
    const paint = () => {
      page.innerHTML = `${head('Admin · Alerts', 'All', 'alerts')}<section class="card">${app.alerts.length ? list(app.alerts.map((alert, index) => `<li class="alert"><i class="dot ${TONES[alert.level]}"></i><span class="match-name">${esc(alert.title)}<small>${esc(alert.detail || '')}</small></span><span class="match-detail">${esc(when(alert.at))}</span><button type="button" class="btn small" data-alert="${index}">${alert.level === 'review' ? 'Review' : 'Open'}</button></li>`)) : empty('Nothing waiting', 'Failed uploads and moments that need a coach show here.')}</section>`;
    };
    paint();
    page.addEventListener('click', async event => {
      const button = event.target.closest('[data-alert]');
      if (!button) return;
      const alert = app.alerts[button.dataset.alert];
      if (alert.level === 'review') {
        try { const { events } = await app.api.get(`/matches/${alert.match_id}/events`); await openMoment(app, alert.match_id, events.find(item => item.event_id === alert.event_id)); } catch (error) { app.toast(error.message, true); }
      } else app.go(alert.level === 'warning' ? `review/${alert.match_id}` : 'all-matches');
    });
    return { update: paint };
  },
};

const settings = {
  title: 'Settings',
  render(page, app) {
    const toggle = (key, title, text, on) => `<li><label class="switch"><span><b>${title}</b><small>${text}</small></span><input type="checkbox" role="switch" data-pref="${key}" ${on ? 'checked' : ''}><i></i></label></li>`;
    const paint = () => {
      const p = app.prefs;
      page.innerHTML = `${head('Admin · Settings', 'Security and', 'settings')}
        <div class="split">
          <section class="card"><h2>Preferences</h2><ul class="rows">
            <li class="theme"><span><b>Theme</b><small>Also with the T key</small></span><span class="segment" role="group" aria-label="Theme">${['dark', 'light'].map(id => `<button type="button" data-set-theme="${id}" aria-pressed="${(p.theme || 'dark') === id}">${sentence(id)}</button>`).join('')}</span></li>
            ${toggle('autoplay', 'Play when a match opens', 'Start from your saved place', p.autoplay)}
            ${toggle('motion', 'Animations', 'Turn off to keep the screen still', p.motion !== false)}
            ${toggle('alert_failed', 'Count failed uploads as alerts', 'Shown on the bell', p.alert_failed !== false)}
            <li><span><b>Language</b><small>UI A is in English. Arabic is available in UI B.</small></span><a class="btn small ghost" href="../ui-b/?lang=ar">Open Arabic</a></li></ul></section>
          <section class="card"><h2>Security</h2><ul class="rows">
            <li><span><b>Who can reach this server</b><small>Only this computer. It refuses requests from other sites.</small></span>${pill('On', 'green')}</li>
            <li><span><b>Match video</b><small>Stored in data/app on this computer, not encrypted.</small></span>${pill('Local', 'yellow')}</li>
            <li><span><b>Two-factor sign-in</b><small>In the design. Not built.</small></span>${pill('Not available')}</li>
            <li><span><b>Automatic sign-out</b><small>In the design. Not built.</small></span>${pill('Not available')}</li></ul></section>
        </div>`;
    };
    paint();
    page.addEventListener('change', event => { const box = event.target.closest('[data-pref]'); if (box) app.savePrefs({ [box.dataset.pref]: box.checked }); });
    page.addEventListener('click', event => { const button = event.target.closest('[data-set-theme]'); if (button) { app.savePrefs({ theme: button.dataset.setTheme }); paint(); $(`[data-set-theme=${button.dataset.setTheme}]`, page).focus(); } });
  },
};

const audit = {
  title: 'Audit log',
  async render(page, app) {
    const { entries } = await app.api.get('/audit?limit=200');
    const tone = kind => (/failed|deleted|rejected|cancelled/.test(kind) ? 'red' : /created|uploaded|added|confirmed|done/.test(kind) ? 'green' : 'yellow');
    page.innerHTML = `${head('Admin · Activity', 'Audit', 'log', '<a class="btn" href="/api/audit.csv" download>Export log</a>')}
      <section class="card">${entries.length ? list(entries.map(entry => `<li class="alert"><i class="dot ${tone(entry.kind)}"></i><span class="match-name">${esc(entry.summary)}</span><span class="match-detail">${esc(when(entry.at))}</span></li>`)) : empty('Nothing recorded yet', 'Uploads, sessions, notes and verdicts are recorded here.')}</section>`;
  },
};

const users = {
  title: 'Users',
  async render(page, app) {
    const signIn = text => { page.innerHTML = `${head('Admin · Users', 'Who can do', 'what')}<section class="card">${empty('Sign in as an admin to see accounts', text, '<a class="btn" href="#login">Sign in</a>')}</section>`; };
    if (!app.account) { signIn('Accounts live in the project’s Supabase database, not on this computer.'); return; }
    if (app.account.role !== 'admin') { signIn('Your account does not have access to other accounts.'); return; }
    const paint = async () => {
      const [{ data: people, error }] = await Promise.all([app.store.client.from('profiles').select('id, full_name, email, role, status').order('created_at'), app.store.refreshApplications()]);
      if (error) throw new Error(error.message);
      const waiting = app.store.listApplications('pending');
      const count = role => people.filter(person => person.role === role && person.status === 'approved').length;
      page.innerHTML = `${head('Admin · Users', 'Who can do', 'what')}
        <div class="stats three">${stat(count('admin'), 'Admins', 'yellow')}${stat(count('coach') + count('analyst'), 'Coaches and analysts', 'green')}${stat(waiting.length, 'Waiting for approval', 'blue')}</div>
        ${waiting.length ? `<section class="card"><h2>Requests</h2>${list(waiting.map(item => `<li class="alert" data-request="${esc(item.id)}"><span class="match-name">${esc(item.name)}<small>${esc(item.email)}</small></span><span class="match-detail">${esc(sentence(item.role))} at ${esc(item.club)}</span><span class="match-actions"><button type="button" class="btn small" data-decide="approve">Approve</button><button type="button" class="btn small ghost" data-decide="reject">Reject</button></span></li>`))}</section>` : ''}
        <section class="card"><h2>Accounts</h2>${list(people.map(person => `<li class="alert"><span class="match-name">${esc(person.full_name || person.email)}<small>${esc(person.email)}</small></span><span class="match-detail">${esc(sentence(person.status))}</span>${pill(sentence(person.role), person.role === 'admin' ? 'yellow' : 'green')}</li>`))}</section>`;
    };
    await paint();
    page.addEventListener('click', async event => {
      const button = event.target.closest('[data-decide]');
      if (!button) return;
      button.disabled = true;
      const id = button.closest('[data-request]').dataset.request;
      try {
        const result = await (button.dataset.decide === 'approve' ? app.store.approveApplication(id) : app.store.rejectApplication(id));
        app.toast(result.ok ? 'Request updated' : 'That request was already decided', !result.ok);
        await paint();
      } catch (error) { button.disabled = false; app.toast(error.message, true); }
    });
  },
};

const billing = {
  title: 'Plans',
  render(page) {
    const plan = (name, price, text, on) => `<section class="card plan${on ? ' on' : ''}"><h2>${name}</h2><p><b>${price}</b>/mo</p><p>${text}</p></section>`;
    page.innerHTML = `${head('Admin · Billing', 'Plans and', 'renewals')}
      <section class="card">${empty('Billing is not connected', 'RE:PLAY has no payment system yet, so there is no revenue, renewal or invoice to show.')}</section>
      <h2 class="section">Example plans from the design</h2>
      <div class="plans">${plan('Academy', '$299', '1 team, 10 matches')}${plan('Club', '$899', '5 teams, 40 matches', true)}${plan('Pro', '$2.4k', 'Unlimited teams')}</div>
      <p class="fine">Example prices only. Nothing here can be bought.</p>`;
  },
};

const profile = {
  title: 'Profile',
  render(page, app) {
    const paint = () => {
      page.innerHTML = `${head('Account', 'My', 'profile')}<div class="split">
        <section class="card"><h2>Your name</h2><p>Shown on your notes and verdicts.</p>
          ${app.account ? `<p><b>${esc(app.account.name)}</b></p><p class="fine">${esc(app.account.email)}, ${esc(sentence(app.account.role))}</p>` : `<form class="row"><label>Name<input name="name" maxlength="60" required value="${esc(app.prefs.display_name || '')}" placeholder="Coach"></label><button class="btn">Save name</button></form>`}</section>
        <section class="card"><h2>Account</h2>${app.account ? '<p>Signed in with your RE:PLAY account.</p><button type="button" class="btn ghost" data-out>Sign out</button>' : '<p>You are using this computer’s workspace without an account. Sign in to manage users.</p><a class="btn" href="#login">Sign in</a>'}</section></div>`;
    };
    paint();
    page.addEventListener('submit', async event => { event.preventDefault(); await app.savePrefs({ display_name: new FormData(event.target).get('name').trim() }); app.toast('Name saved'); });
    page.addEventListener('click', event => { if (event.target.closest('[data-out]')) app.signOut().catch(error => app.toast(error.message, true)); });
  },
};

const help = {
  title: 'Help',
  render(page, app) {
    const c = app.health.capabilities;
    page.innerHTML = `${head('Help', 'Need', 'help?')}<div class="split">
      <section class="card"><h2>Reading the pitch</h2><ul class="rows plain"><li><span><b>Solid circle</b><small>The player was seen in that frame.</small></span></li><li><span><b>Hollow circle</b><small>The position was estimated between two sightings.</small></span></li><li><span><b>No circle</b><small>There was no reliable position, so none is drawn.</small></span></li><li><span><b>Yellow and red</b><small>The two teams, as grouped by kit colour. P019 is a tracker ID, not a shirt number.</small></span></li><li><span><b>Candidate mistake</b><small>The model’s opinion. A coach confirms or rejects it.</small></span></li></ul></section>
      <section class="card"><h2>Keyboard</h2><ul class="rows plain"><li><span><b>Space</b><small>Play or pause</small></span></li><li><span><b>Left and right arrows</b><small>One frame back or forward</small></span></li><li><span><b>T</b><small>Dark or light theme</small></span></li></ul>
        <h2>This computer</h2><ul class="rows plain"><li><span><b>Server</b><small>Version ${esc(app.health.version)}</small></span>${pill('Running', 'green')}</li><li><span><b>3D viewer</b><small>${c.viewer_3d ? 'Built and ready' : 'Run npm ci and npm run build in viewer/tactical-3d'}</small></span>${pill(c.viewer_3d ? 'Ready' : 'Not built', c.viewer_3d ? 'green' : 'yellow')}</li><li><span><b>Player tracking</b><small>${c.tracking_weights ? 'Model weights found. Run it from the command line.' : 'Model weights are not on this computer'}</small></span>${pill(c.tracking_weights ? 'Available' : 'Not available', c.tracking_weights ? 'green' : 'yellow')}</li></ul></section></div>`;
  },
};

/* -- login ----------------------------------------------------------------- */
const REASONS = { bad_credentials: 'Email or password is wrong.', pending: 'Your request is still under review.', rejected: 'This request was not approved.' };
const login = {
  title: 'Sign in',
  render(page, app) {
    page.innerHTML = `<div class="login"><section><img src="${document.documentElement.dataset.theme === 'light' ? 'img/wordmark-light.svg' : 'img/wordmark-dark.png'}" alt="RE:PLAY"><h1>Welcome <em>back</em></h1>
        <p>Sign in to manage users, or continue with the matches on this computer.</p>
        <form><label>Email<input type="email" name="email" autocomplete="username" required></label><label>Password<input type="password" name="password" autocomplete="current-password" required></label>
          <p class="form-error" role="alert"></p><button class="btn">Sign in</button></form>
        <button type="button" class="btn ghost" data-local>Continue without an account</button></section>
      <div class="login-art" aria-hidden="true"><canvas></canvas></div></div>`;
    $('[data-local]', page).addEventListener('click', () => app.enter('local'));
    /* the sign-in service loads while the person types, not when they press the
       button: the round trip then happens in parallel with the form, not after it */
    app.loadAccounts().catch(() => {});
    $('form', page).addEventListener('submit', async event => {
      event.preventDefault();
      const fields = new FormData(event.target);
      const button = $('form .btn', page);
      const say = text => { $('.form-error', page).textContent = text; };
      button.disabled = true; say('');
      try {
        const store = await app.loadAccounts();
        const result = await store.signIn(fields.get('email'), fields.get('password'));
        if (!result.ok) { say(REASONS[result.reason] || 'Could not sign in.'); return; }
        app.account = result.user;
        app.enter('account');
      } catch (error) { say(error.message || 'Could not reach the sign-in service.'); }
      finally { button.disabled = false; }
    });
    const pitch = new window.ReplayPitch.PitchView($('canvas', page), {});
    if (app.matches.some(match => match.id === SAMPLE && match.analysis_available)) {
      Promise.all([app.api.get(`/matches/${SAMPLE}/players`), app.api.get(`/matches/${SAMPLE}/frames?start_ms=880&end_ms=880`)]).then(([{ players }, { frames }]) => {
        pitch.players = new Map(players.map(player => [player.track_id, player])); pitch.set(frames[0], { names: false });
      }).catch(() => {});
    }
  },
};

export const screens = {
  home, teams, team, 'add-club': addClub, matches, 'all-matches': allMatches, review, sessions, analysis, more, alerts, settings, audit, users, billing, profile, help, login,
};
