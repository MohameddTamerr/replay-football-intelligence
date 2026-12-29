/* The league table on UI A.

   The empty table came from reading one shape: the old code looked for
   standings || table || rows on the competition answer, and SportScore sends
   tables[] instead - one entry per group, each with rows[]. These tests pin the
   shape down so a change on either side fails here rather than in the page. */

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import vm from 'node:vm';

const HERE = dirname(fileURLToPath(import.meta.url));
const SOURCE = readFileSync(join(HERE, '..', 'fixtures.js'), 'utf8');

const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));

function load(club) {
  /* the page's own helpers: fixtures.js draws with the shared escape and time
     helpers from the data API rather than carrying its own copies */
  const window = { replayClub: club || null, ReplayApi: { escape, seconds: 1 } };
  const context = vm.createContext({ window, document: {}, fetch: async () => ({ ok: false }), console });
  vm.runInContext(SOURCE, context, { filename: 'fixtures.js' });
  return window.ReplayUiAFixtures;
}

const ROW = (pos, team, slug, pts, gd) => ({
  pos, team, team_slug: slug, team_logo: `https://img.test/${slug}.png`,
  p: 10, w: 6, d: 2, l: 2, gd, pts,
});

test('tables[] with two groups gives two groups', () => {
  const fixtures = load();
  const groups = fixtures.standingsGroups({
    competition: 'Cup',
    tables: [
      { group: 'Group A', rows: [ROW(1, 'AFC', 'afc', 18, 7)] },
      { group: 'Group B', rows: [ROW(1, 'BFC', 'bfc', 15, 4)] },
    ],
  });
  assert.equal(groups.length, 2);
  assert.deepEqual(groups.map(g => g.group), ['Group A', 'Group B']);
});

test('a group with no rows is dropped instead of rendering empty', () => {
  const fixtures = load();
  const groups = fixtures.standingsGroups({
    tables: [{ group: 'Group A', rows: [ROW(1, 'AFC', 'afc', 18, 7)] }, { group: 'Group B', rows: [] }, { group: 'Group C' }],
  });
  assert.equal(groups.length, 1);
});

test('the older spellings still read, so a cached table cannot come back blank', () => {
  const fixtures = load();
  assert.equal(fixtures.standingsGroups({ standings: [ROW(1, 'AFC', 'afc', 18, 7)] }).length, 1);
  assert.equal(fixtures.standingsGroups({ rows: [ROW(1, 'AFC', 'afc', 18, 7)] }).length, 1);
  assert.equal(fixtures.standingsGroups({ table: [] }).length, 0);
});

test('a table renders one row per club with GD and points', () => {
  const fixtures = load();
  const html = fixtures.standingsTable({
    competition: 'English Premier League',
    tables: [{ rows: [ROW(1, 'Arsenal', 'arsenal', 24, 12), ROW(2, 'Chelsea', 'chelsea', 21, 8)] }],
  });
  assert.equal((html.match(/<tr/g) || []).length, 3, 'header row plus two clubs');
  assert.match(html, /<th>GD<\/th>/);
  assert.match(html, /<td>12<\/td>/);
  assert.match(html, /<b>24<\/b>/);
  assert.match(html, /English Premier League/);
});

test('the club on screen is marked, by slug and by name', () => {
  const bySlug = load({ slug: 'arsenal', name: 'Arsenal' }).standingsTable({
    tables: [{ rows: [ROW(1, 'Arsenal', 'arsenal', 24, 12), ROW(2, 'Chelsea', 'chelsea', 21, 8)] }],
  });
  assert.equal((bySlug.match(/class="is-club"/g) || []).length, 1);
  const byName = load({ name: 'Chelsea' }).standingsTable({ rows: [ROW(1, 'Arsenal', 'arsenal', 24, 12), ROW(2, 'Chelsea', 'chelsea', 21, 8)] });
  assert.equal((byName.match(/class="is-club"/g) || []).length, 1);
  const none = load().standingsTable({ rows: [ROW(1, 'Arsenal', 'arsenal', 24, 12)] });
  assert.doesNotMatch(none, /is-club/);
});

test('a competition with no table says so instead of showing an empty shell', () => {
  const fixtures = load();
  const html = fixtures.standingsTable({ tables: [] });
  assert.match(html, /no table for this competition/i);
  assert.doesNotMatch(html, /<table/);
});

test('each group keeps its own caption and crest', () => {
  const fixtures = load();
  const html = fixtures.standingsTable({
    tables: [
      { group: 'Group A', rows: [ROW(1, 'AFC', 'afc', 18, 7)] },
      { group: 'Group B', rows: [ROW(1, 'BFC', 'bfc', 15, 4)] },
    ],
  });
  assert.equal((html.match(/class="fx-group"/g) || []).length, 2);
  assert.match(html, /img\.test\/afc\.png/);
});
