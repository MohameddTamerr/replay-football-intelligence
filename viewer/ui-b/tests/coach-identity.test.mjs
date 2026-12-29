/* The coach the header greets.

   The rule the user asked for: after a coach signs in, the header says
   "Hello Mr <name>" beside his photo, per club, and it never breaks when the
   answer is missing - no mapping, no function, no coach on file all leave the
   initials in the club's colours. These tests hold that rule. */

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import vm from 'node:vm';

const HERE = dirname(fileURLToPath(import.meta.url));
const ASSETS = join(HERE, '..', 'assets');
const SOURCE = readFileSync(join(ASSETS, 'coach-identity.js'), 'utf8');
const TEAMS = JSON.parse(readFileSync(join(ASSETS, 'coach-teams.json'), 'utf8'));
const COACHS_47 = JSON.parse(readFileSync(join(HERE, 'fixtures', 'coachs-team-47.json'), 'utf8'));

/* just enough element for the header sync: querySelector, classList, style,
   append and the textContent it writes */
function element(tag = 'div') {
  const node = {
    tagName: tag.toUpperCase(),
    children: [],
    classes: new Set(),
    textContent: '',
    hidden: false,
    attrs: {},
    style: {
      props: {},
      setProperty(name, value) { this.props[name] = value; },
      removeProperty(name) { delete this.props[name]; },
      set background(value) { this.props.background = value; },
      get background() { return this.props.background || ''; },
      set color(value) { this.props.color = value; },
      get color() { return this.props.color || ''; },
    },
    classList: {
      add(name) { node.classes.add(name); },
      remove(name) { node.classes.delete(name); },
      contains(name) { return node.classes.has(name); },
    },
    append(child) { node.children.push(child); },
    addEventListener() {},
    setAttribute(name, value) { node.attrs[name] = value; },
    querySelector() { return node.children.find(child => child.tagName === 'IMG') || null; },
    insertBefore(child) { node.children.push(child); return child; },
  };
  return node;
}

function load({ fetchImpl, club } = {}) {
  const header = element();
  const right = element();
  const avatar = element();
  right.children.push(avatar);
  header.querySelector = selector => {
    if (selector === '.right') return right;
    if (selector === '.avatar') return avatar;
    if (selector === '[data-coach-hello]') return right.children.find(child => child.attrs['data-coach-hello'] !== undefined) || null;
    return null;
  };
  const document = {
    currentScript: { src: 'https://mohameddtamerr.github.io/replay-football-intelligence/viewer/ui-b/assets/coach-identity.js' },
    baseURI: 'https://mohameddtamerr.github.io/replay-football-intelligence/viewer/ui-b/web.html',
    querySelector: selector => (selector === '.site-header' ? header : null),
    createElement: tag => element(tag),
  };
  const store = new Map();
  const calls = [];
  const window = {
    replayClub: club || null,
    ReplaySupabase: { url: 'https://project.supabase.co', anonKey: 'public-anon-key' },
  };
  /* the map file always answers; only the coach function is what a test stubs */
  const fetch = async (url, init) => {
    calls.push(String(url));
    if (String(url).endsWith('coach-teams.json')) return { ok: true, json: async () => TEAMS };
    return fetchImpl ? fetchImpl(String(url), init || {}) : { ok: false, json: async () => null };
  };
  const localStorage = {
    getItem: key => (store.has(key) ? store.get(key) : null),
    setItem: (key, value) => store.set(key, String(value)),
    removeItem: key => store.delete(key),
    get length() { return store.size; },
    key: index => [...store.keys()][index],
  };
  const context = vm.createContext({ window, document, fetch, localStorage, console, URL });
  vm.runInContext(SOURCE, context, { filename: 'coach-identity.js' });
  return { api: window.ReplayCoachIdentity, header, right, avatar, calls, store };
}

const ok = body => ({ ok: true, json: async () => body });

/* the two answers this file gets: the club -> team map, then the coach function */
function endpoint(fetchImpl) {
  return (url, init) => {
    if (url.endsWith('coach-teams.json')) return ok(TEAMS);
    return fetchImpl(url, init);
  };
}

test('the open-ended career entry is the current coach, not the first on file', () => {
  const { api } = load();
  const coach = api.currentCoach(COACHS_47.response, 47);
  assert.equal(coach.name, 'Victor Hale');
});

test('with nobody recorded open-ended, the latest start date wins', () => {
  const { api } = load();
  const closed = COACHS_47.response.map(coach => ({
    ...coach,
    career: coach.career.map(entry => ({ ...entry, end: entry.end || '2026-06-30' })),
  }));
  const coach = api.currentCoach(closed, 47);
  assert.equal(coach.name, 'Victor Hale');
});

test('no career entry for this team means no coach, not a guess', () => {
  const { api } = load();
  assert.equal(api.currentCoach(COACHS_47.response, 1029), null);
  assert.equal(api.currentCoach([], 47), null);
});

test('the club maps to its team id by slug, and by an alias spelling', async () => {
  const { api } = load();
  const bySlug = await api.teamIdFor({ slug: 'tottenham-hotspur', name: 'Tottenham Hotspur' });
  assert.equal(bySlug.teamId, 47);
  const byName = await api.teamIdFor({ name: 'Al Ahly SC' });
  assert.equal(byName.teamId, 1029);
  assert.equal(await api.teamIdFor({ slug: 'not-a-club', name: 'Not A Club' }), null);
  assert.equal(await api.teamIdFor(null), null);
});

test('the map file carries a team id for every club it names', () => {
  assert.ok(Array.isArray(TEAMS.clubs) && TEAMS.clubs.length >= 6);
  for (const entry of TEAMS.clubs) {
    assert.equal(typeof entry.teamId, 'number');
    assert.ok(entry.slug);
  }
  const ahly = TEAMS.clubs.find(entry => entry.slug === 'al-ahly');
  assert.equal(ahly.teamId, 1029);
});

test('the coach is fetched once per club, then served from the week cache', async () => {
  let hits = 0;
  const { api } = load({
    fetchImpl: endpoint(url => {
      assert.match(url, /\/functions\/v1\/coach\?team=47$/);
      hits += 1;
      return ok({ team: 47, coach: { id: 2424, name: 'R. De Zerbi', photo: 'https://media.test/2424.png' } });
    }),
  });
  const club = { slug: 'tottenham-hotspur', name: 'Tottenham Hotspur', primary: '#4C5B8C' };
  const first = await api.forClub(club);
  const second = await api.forClub(club);
  assert.equal(first.name, 'R. De Zerbi');
  assert.equal(second.name, 'R. De Zerbi');
  assert.equal(hits, 1);
});

test('a coach the API does not have leaves the club with nothing to show', async () => {
  const { api } = load({ fetchImpl: endpoint(() => ok({ team: 1029, coach: null })) });
  const coach = await api.forClub({ slug: 'al-ahly', name: 'Al Ahly' });
  assert.equal(coach, null);
});

test('a failing function is swallowed, never thrown at the header', async () => {
  const { api } = load({ fetchImpl: endpoint(() => ({ ok: false, json: async () => null })) });
  assert.equal(await api.forClub({ slug: 'tottenham-hotspur', name: 'Tottenham Hotspur' }), null);
});

test('the page never sends the API-Football key - only the project anon key', async () => {
  const seen = [];
  const { api } = load({
    fetchImpl: endpoint((url, init) => {
      seen.push(init.headers || {});
      return ok({ team: 47, coach: { id: 2424, name: 'R. De Zerbi', photo: 'https://media.test/2424.png' } });
    }),
  });
  await api.forClub({ slug: 'tottenham-hotspur', name: 'Tottenham Hotspur' });
  assert.equal(seen.length, 1);
  assert.equal(seen[0].apikey, 'public-anon-key');
  assert.equal(seen[0].authorization, 'Bearer public-anon-key');
});

test('a signed-in coach gets the greeting and the photo', async () => {
  const { api, right, avatar } = load({
    club: { slug: 'tottenham-hotspur', name: 'Tottenham Hotspur', primary: '#4C5B8C' },
    fetchImpl: endpoint(() => ok({ team: 47, coach: { id: 2424, name: 'R. De Zerbi', photo: 'https://media.test/2424.png' } })),
  });
  await api.syncHeader({ role: 'coach' });
  const hello = right.children.find(child => child.attrs['data-coach-hello'] !== undefined);
  assert.equal(hello.textContent, 'Hello Mr R. De Zerbi');
  assert.equal(hello.hidden, false);
  assert.equal(avatar.classList.contains('has-photo'), true);
});

test('without a photo the initials sit in the club colours', async () => {
  const { api, avatar } = load({
    club: { slug: 'al-ahly', name: 'Al Ahly', primary: '#D2122E' },
    fetchImpl: endpoint(() => ok({ team: 1029, coach: null })),
  });
  await api.syncHeader({ role: 'coach' });
  assert.equal(avatar.classList.contains('has-photo'), false);
  assert.equal(avatar.textContent, 'AA');
  assert.equal(avatar.style.props.background, '#D2122E');
  assert.equal(avatar.style.props.color, '#FFFFFF');
});

test('a non-coach account keeps the plain badge', async () => {
  const { api, right, avatar } = load({
    club: { slug: 'tottenham-hotspur', name: 'Tottenham Hotspur' },
    fetchImpl: endpoint(() => ok({ team: 47, coach: { id: 2424, name: 'R. De Zerbi', photo: 'https://media.test/2424.png' } })),
  });
  await api.syncHeader({ role: 'admin' });
  const hello = right.children.find(child => child.attrs['data-coach-hello'] !== undefined);
  assert.equal(hello.hidden, true);
  assert.equal(hello.textContent, '');
  assert.equal(avatar.classList.contains('has-photo'), false);
});
