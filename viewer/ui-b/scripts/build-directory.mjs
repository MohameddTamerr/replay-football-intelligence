#!/usr/bin/env node
/* Rebuild assets/directory.json - the country -> league -> club list the
   account request picks from.

   Run: node viewer/ui-b/scripts/build-directory.mjs

   It reads standings from SportScore's public JSON (no key, no quota) so the
   list is real clubs with real crests rather than a hand-typed guess. Add a
   country or a competition by adding a line to COMPETITIONS below; nothing in
   the site code needs to change, the picker is driven entirely by this file. */

import { writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const OUT = join(dirname(fileURLToPath(import.meta.url)), '..', 'assets', 'directory.json');
const API = 'https://sportscore.com/api/v1/standings/?sport=football&slug=';

/* country name, ISO-ish code used for the flag image, competitions to pull */
const COMPETITIONS = [
  ['England', 'gb-eng', ['english-premier-league', 'english-championship']],
  ['Spain', 'es', ['spanish-la-liga']],
  ['Italy', 'it', ['italian-serie-a']],
  ['Germany', 'de', ['german-bundesliga']],
  ['France', 'fr', ['french-ligue-1']],
  ['Egypt', 'eg', ['egyptian-premier-league']],
];

const HEADERS = { 'user-agent': 'replay-directory/1.0' };

async function getJson(url) {
  const res = await fetch(url, { headers: HEADERS });
  if (!res.ok) throw new Error(`${url} -> ${res.status}`);
  return res.json();
}

async function flagFor(code) {
  const url = `https://media.api-sports.io/flags/${code}.svg`;
  try {
    const res = await fetch(url, { method: 'HEAD', headers: HEADERS });
    return res.ok ? url : '';
  } catch {
    return '';
  }
}

const directory = {
  generatedAt: new Date().toISOString().slice(0, 10),
  source: 'SportScore standings (sportscore.com/api/v1) - no key, no quota',
  countries: [],
};

for (const [name, code, slugs] of COMPETITIONS) {
  const country = { name, code: code.toUpperCase(), flag: await flagFor(code), leagues: [] };
  for (const slug of slugs) {
    let payload;
    try {
      payload = await getJson(API + slug);
    } catch (error) {
      console.warn(`skip ${slug}: ${error.message}`);
      continue;
    }
    const rows = (payload.tables?.[0]?.rows || []).filter((row) => row.team);
    if (!rows.length) {
      console.warn(`skip ${slug}: no table`);
      continue;
    }
    country.leagues.push({
      id: slug,
      name: payload.competition || slug,
      logo: payload.competition_logo || '',
      clubs: rows.map((row) => ({
        id: row.team_slug || row.team,
        name: row.team,
        crest: row.team_logo || '',
      })),
    });
  }
  if (country.leagues.length) directory.countries.push(country);
}

await writeFile(OUT, JSON.stringify(directory, null, 1) + '\n');
const clubs = directory.countries.reduce(
  (total, country) => total + country.leagues.reduce((n, league) => n + league.clubs.length, 0), 0);
console.log(`${directory.countries.length} countries, ${clubs} clubs -> ${OUT}`);
