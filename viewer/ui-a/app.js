import { screens } from './screens.js';

const api = window.ReplayApi;
const { escape: esc } = api;
const $ = (selector, scope = document) => scope.querySelector(selector);

const ICONS = {
  home: '<path d="M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z"/>',
  teams: '<path d="M9 11a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7zM2.5 20c0-3.6 2.9-6 6.5-6s6.5 2.4 6.5 6M16 4.5a3.5 3.5 0 0 1 0 6.5M18 14.5c2.2.8 3.5 2.8 3.5 5.5"/>',
  matches: '<path d="M4 5h16a1 1 0 0 1 1 1v12a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zM10 9l5 3-5 3z"/>',
  analysis: '<path d="M3 21h18M6 18v-5M11 18V6M16 18V10M20 18v-3"/>',
  more: '<path d="M5 12h.01M12 12h.01M19 12h.01" stroke-width="3.4" stroke-linecap="round"/>',
};
const TABS = [['home', 'Home'], ['teams', 'Teams'], ['matches', 'Matches'], ['analysis', 'Analysis'], ['more', 'More']];
/* which tab lights up for the screens that sit under it */
const PARENT = { 'add-club': 'teams', team: 'teams', review: 'matches', 'all-matches': 'matches', sessions: 'matches', alerts: 'more', profile: 'more', settings: 'more', audit: 'more', users: 'more', billing: 'more', help: 'more' };

export const app = {
  api, health: null, matches: [], alerts: [], account: null, prefs: { theme: document.documentElement.dataset.theme },
  session: window.ReplaySession.create('ui-a'),
  dataReady: null,
  teams: null,
  store: null,
  author: () => app.account?.name || app.prefs.display_name || 'Coach',
  go: hash => { location.hash = hash; },
  toast, confirm: ask, loadMatches, loadAlerts, loadAccounts, savePrefs, saveTeams, enter, signOut,
};

/* -- shell ----------------------------------------------------------------- */
let toastTimer;
function toast(text, bad = false) {
  const box = $('.toast');
  box.textContent = text;
  box.classList.toggle('bad', bad);
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, 5000);
}

function ask({ title, text, action, danger = false, field }) {
  return new Promise(resolve => {
    const dialog = document.createElement('dialog');
    dialog.className = 'ask';
    dialog.setAttribute('aria-labelledby', 'ask-title');
    dialog.innerHTML = `<form method="dialog"><h2 id="ask-title">${esc(title)}</h2>${text ? `<p>${esc(text)}</p>` : ''}
      ${field ? `<label>${esc(field.label)}<input name="value" value="${esc(field.value || '')}" maxlength="120" required></label>` : ''}
      <div class="row end"><button type="submit" value="" formnovalidate class="btn ghost">Cancel</button><button type="submit" value="ok" class="btn${danger ? ' danger' : ''}">${esc(action)}</button></div></form>`;
    document.body.append(dialog);
    dialog.addEventListener('close', () => {
      const value = dialog.returnValue === 'ok' ? (field ? $('input', dialog).value.trim() || null : true) : null;
      dialog.remove();
      resolve(value);
    });
    dialog.showModal();
    const input = $('input', dialog);
    if (input) input.select();
    /* Enter in the field must confirm, not press the first button */
    input?.addEventListener('keydown', event => { if (event.key === 'Enter') { event.preventDefault(); if (input.value.trim()) dialog.close('ok'); } });
  });
}

function paintTabs(route) {
  const active = PARENT[route] || route;
  $('.tabs').innerHTML = TABS.map(([id, text]) => `<a href="#${id}" ${id === active ? 'class="on" aria-current="page"' : ''}><span><svg viewBox="0 0 24 24" aria-hidden="true">${ICONS[id]}</svg><b>${id === active ? '<small>NOW</small>' : ''}${text}</b></span></a>`).join('');
}

function paintStatus() {
  const online = Boolean(app.health) && app.api.mode !== 'browser';
  const chip = $('.server');
  /* a published copy has no server: say what it is instead of calling it offline */
  chip.textContent = online ? 'Connected' : app.api.mode === 'browser' ? 'Bundled match' : 'Offline';
  chip.title = online ? `Serving from ${app.api.serverBase || 'this machine'}` : app.api.mode === 'browser' ? 'No server: teams, sessions, notes and verdicts are kept in this browser.' : '';
  chip.classList.toggle('off', !online);
  const session = app.session.current;
  const words = { saved: 'saved', saving: 'saving…', offline: 'not saved, retrying', error: 'not saved' };
  $('.status-session span').textContent = session ? `${session.title}, ${words[app.session.status]}` : 'No review session open';
  $('.status-session i').className = !session ? '' : app.session.status === 'saved' ? 'good' : app.session.status === 'saving' ? 'busy' : 'bad';
  $('.avatar').textContent = app.author().split(/\s+/).map(part => part[0]).join('').slice(0, 2).toUpperCase();
}

/* A signed-in club brings its own name, crest and colours, exactly as it does in
   UI B: the same row from the same Supabase table, painted as UI A's variables.
   With no club signed in nothing changes and the RE:PLAY palette stays. */
function applyClub(club) {
  const body = document.body;
  const style = document.getElementById('club-theme');
  if (!club) {
    delete body.dataset.club;
    if (style) style.remove();
    const crest = $('.brand img');
    if (crest) crest.src = document.documentElement.dataset.theme === 'light' ? 'img/wordmark-light.svg' : 'img/wordmark-dark.png';
    return;
  }
  body.dataset.club = club.slug || club.id || 'club';
  const ink = hex => {
    const channel = at => { const c = parseInt(String(hex).slice(at, at + 2), 16) / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
    const light = 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
    return light > 0.18 ? '#0B1226' : '#FFFFFF';
  };
  const primary = club.primaryDark || club.primary;
  const accent = club.accentDark || club.accent;
  const sheet = style || document.createElement('style');
  sheet.id = 'club-theme';
  sheet.textContent = [
    `body[data-club]{--fill-red:${primary || 'var(--fill-red)'};--club-ink:${ink(primary || '#0B1226')};`,
    accent ? `--accent-text:${accent};--club-accent:${accent};` : '',
    `}`,
  ].join('');
  if (!style) document.head.append(sheet);
  const brand = $('.brand');
  if (brand) {
    brand.setAttribute('aria-label', `${club.name || 'Club'} on RE:PLAY`);
    brand.title = club.name || '';
    /* the club's own crest beside the RE:PLAY wordmark, when the row carries one */
    let crest = brand.querySelector('.club-crest');
    if (club.crest) {
      if (!crest) {
        crest = document.createElement('img');
        crest.className = 'club-crest';
        crest.alt = '';
        brand.prepend(crest);
      }
      crest.src = club.crest;
    } else if (crest) { crest.remove(); }
  }
}

function applyTheme() {
  const theme = app.prefs.theme === 'light' ? 'light' : 'dark';
  document.documentElement.dataset.theme = theme;
  document.documentElement.classList.toggle('still', app.prefs.motion === false);
  $('[data-wordmark]').src = theme === 'light' ? 'img/wordmark-light.svg' : 'img/wordmark-dark.png';
  try { localStorage.setItem('replay.theme', theme); } catch { /* this tab only */ }
}

/* -- shared data ----------------------------------------------------------- */
const prefsDoc = window.ReplaySession.workspace('preferences');
const teamsDoc = window.ReplaySession.workspace('teams');

async function savePrefs(change) {
  app.prefs = { ...app.prefs, ...change };
  applyTheme();
  paintStatus();
  try { await prefsDoc.save(app.prefs); }
  catch (error) {
    if (!error.latest) { toast(`Preference not saved. ${error.message}`, true); return; }
    app.prefs = { ...error.latest, ...change };
    await prefsDoc.save(app.prefs).catch(() => {});
  }
}

async function loadTeams() {
  const value = await teamsDoc.load();
  if (value?.clubs?.length) { app.teams = value; return; }
  app.teams = { clubs: window.replayTeamData.seed(), selectedId: 'u13' };
  await teamsDoc.save(app.teams).catch(error => { if (error.latest) app.teams = error.latest; });
}

/* change(teams) edits the document. On a clash it runs again on the newer copy. */
async function saveTeams(change) {
  const next = structuredClone(app.teams);
  change(next);
  try { await teamsDoc.save(next); app.teams = next; }
  catch (error) {
    if (!error.latest) throw error;
    app.teams = error.latest;
    const again = structuredClone(app.teams);
    change(again);
    await teamsDoc.save(again);
    app.teams = again;
  }
}

async function loadClub() {
  try {
    if (!app.store) return null;
    window.replayClub = await app.store.currentClub();
  } catch { window.replayClub = null; }
  applyClub(window.replayClub);
  return window.replayClub;
}

async function loadMatches() { app.matches = (await api.get('/matches')).matches; return app.matches; }
async function loadAlerts() {
  app.alerts = (await api.get('/alerts')).alerts;
  const urgent = app.alerts.filter(alert => alert.level !== 'info' && !(alert.level === 'error' && app.prefs.alert_failed === false)).length;
  const dot = $('.bell i');
  dot.hidden = !urgent;
  dot.textContent = urgent;
  $('.bell').setAttribute('aria-label', urgent ? `Alerts, ${urgent} waiting` : 'Alerts');
  return app.alerts;
}

/* -- account: the same Supabase sign-in UI B uses. Optional on a local server. */
function script(src) {
  return new Promise((resolve, reject) => {
    const tag = document.createElement('script');
    tag.src = src;
    tag.onload = resolve;
    tag.onerror = () => { tag.remove(); reject(new Error('The sign-in service could not be loaded. Check the internet connection.')); };
    document.head.append(tag);
  });
}
let accounts;
function loadAccounts() {
  accounts ??= (async () => {
    if (!window.supabase) await script('https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2');
    if (!window.ReplayStore) await script('../ui-b/assets/store.js');
    app.store = window.ReplayStore;
    await app.store.ready;
    app.account = app.store.currentUser();
    await loadClub();
    paintStatus();
    return app.store;
  })().catch(error => { accounts = undefined; throw error; });
  return accounts;
}
async function enter(mode) {
  try { localStorage.setItem('replay.entry', mode); } catch { /* ask again next time */ }
  document.body.classList.remove('signed-out');
  /* the shell painted before the data landed; a screen that needs the match
     waits for it rather than showing an empty state it will have to undo */
  await app.dataReady?.catch(() => {});
  paintStatus();
  app.go('home');
}
/* five minutes with no interaction returns to the sign-in screen */
function startIdle() {
  if (!window.ReplayIdle) return;
  window.ReplayIdle.start(() => {
    if (app.account) { signOut().catch(() => {}); return; }
    try { localStorage.removeItem('replay.entry'); } catch { /* nothing stored */ }
    app.account = null;
    window.replayClub = null;
    applyClub(null);
    app.go('login');
  });
}

async function signOut() {
  if (app.account) await app.store.signOut();
  app.account = null;
  window.replayClub = null;
  applyClub(null);
  try { localStorage.removeItem('replay.entry'); } catch { /* nothing stored */ }
  app.go('login');
}

/* -- routing --------------------------------------------------------------- */
let mounted = null;
let turn = 0;
let currentRoute = null;

async function route() {
  const [name, argument] = decodeURIComponent(location.hash.slice(1) || 'home').split('/');
  let entry = null;
  try { entry = localStorage.getItem('replay.entry'); } catch { entry = 'local'; }
  const id = !entry && name !== 'login' ? 'login' : screens[name] ? name : 'home';
  const screen = screens[id];
  /* the sign-in screen paints at once; a screen built from the match waits for
     the data it draws, so it never renders an empty state and then undo it */
  if (app.dataReady && !['login', 'apply'].includes(id)) await app.dataReady.catch(() => {});
  const mine = ++turn;
  mounted?.destroy?.();
  mounted = null;
  const main = $('#main');
  const moved = currentRoute !== `${id}/${argument}`;
  currentRoute = `${id}/${argument}`;
  document.body.classList.toggle('signed-out', id === 'login');
  document.body.dataset.route = id;
  paintTabs(id);
  document.title = `${screen.title}: RE:PLAY`;
  const page = document.createElement('div');
  page.className = `page page-${id}`;
  page.innerHTML = '<p class="loading" role="status">Loading…</p>';
  main.replaceChildren(page);
  if (moved) { scrollTo(0, 0); }
  try {
    const result = await screen.render(page, app, argument);
    if (mine !== turn) { result?.destroy?.(); return; }
    mounted = result || null;
  } catch (error) {
    if (mine !== turn) return;
    console.error(error);
    page.innerHTML = `<section class="card empty"><h1>This screen could not load</h1><p>${esc(error.message)}</p><button class="btn" type="button">Try again</button></section>`;
    $('button', page).addEventListener('click', () => { start(); });
  }
  paintStatus();
  if (window.ReplayI18n) {
    window.ReplayI18n.watch();
    window.ReplayI18n.apply(document.body);
    const toggle = $('[data-lang-toggle]');
    if (toggle) toggle.textContent = window.ReplayI18n.lang === 'ar' ? 'EN' : 'ع';
  }
  if (moved && document.activeElement === document.body) main.focus({ preventScroll: true });
}

if (window.ReplayI18n) {
  document.addEventListener('click', event => {
    const toggle = event.target.closest('[data-lang-toggle]');
    if (toggle) window.ReplayI18n.toggle();
  });
  window.addEventListener('replay-lang', () => {
    const toggle = $('[data-lang-toggle]');
    if (toggle) toggle.textContent = window.ReplayI18n.lang === 'ar' ? 'EN' : 'ع';
  });
}

/* live job progress without a page reload */
let poll;
async function watch() {
  clearTimeout(poll);
  const active = app.matches.some(match => ['queued', 'processing'].includes(match.status));
  poll = setTimeout(async () => {
    if (document.visibilityState === 'visible') {
      try {
        const before = JSON.stringify(app.matches);
        await loadMatches();
        if (!app.health) { app.health = await api.get('/health'); paintStatus(); }
        if (before !== JSON.stringify(app.matches)) { await loadAlerts(); mounted?.update?.(); }
      } catch (error) {
        if (error.code === 'offline' && app.health) { app.health = null; paintStatus(); }
      }
    }
    watch();
  }, active ? 1000 : 10000);
}

let ready = false;
async function start() {
  /* The shell paints first. Sign-in used to wait for the health check, the
     preferences, the teams, the matches, the alerts and the session before it
     drew anything, so a slow Supabase round trip was a blank loading screen.
     Now the screen the visitor came for is on screen at once and the data fills
     in behind it. */
  app.teams = app.teams || { clubs: [], selectedId: null };
  app.matches = app.matches || [];
  applyTheme();
  paintStatus();
  paintTabs('home');
  const first = !ready;
  if (first) route();
  let failed = null;
  app.dataReady = (async () => {
    app.health = await api.get('/health');
    const [prefs] = await Promise.all([prefsDoc.load(), loadTeams(), loadMatches()]);
    app.prefs = { ...app.prefs, ...prefs };
    await Promise.all([loadAlerts(), app.session.current ? null : app.session.resume()]);
  })();
  try { await app.dataReady; } catch (error) { failed = error; app.health = null; }
  applyTheme();
  paintStatus();
  if (failed) {
    $('#main').innerHTML = `<div class="page"><section class="card empty"><h1>RE:PLAY is not answering</h1><p>${esc(failed.message)}</p><button class="btn" type="button">Try again</button></section></div>`;
    $('#main button').addEventListener('click', () => { start(); });
    return;
  }
  /* the data landed: repaint the screen that is already open */
  if (first) route();
  let entry = null;
  try { entry = localStorage.getItem('replay.entry'); } catch { /* local */ }
  if (entry === 'account') loadAccounts().then(() => { if (!app.account) { try { localStorage.removeItem('replay.entry'); } catch { /* none */ } route(); } }).catch(error => toast(error.message, true));
  if (!ready) {
    ready = true;
    addEventListener('hashchange', route);
    for (const type of ['open', 'change', 'status']) app.session.on(type, paintStatus);
    app.session.on('error', error => toast(`Session not saved. ${error.message}`, true));
    addEventListener('focus', () => teamsDoc.load().then(value => { if (value?.clubs && JSON.stringify(value) !== JSON.stringify(app.teams)) { app.teams = value; mounted?.update?.(); } }).catch(() => {}));
    document.addEventListener('keydown', event => {
      if (event.key.toLowerCase() === 't' && !event.ctrlKey && !event.metaKey && !event.altKey && !event.target.closest('input, textarea, select, dialog')) savePrefs({ theme: app.prefs.theme === 'light' ? 'dark' : 'light' });
    });
    watch();
  }
  startIdle();
  route();
}
start();
