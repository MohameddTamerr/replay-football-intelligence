/* The second door between the site and API-Football: the statistics of one match.

   The coach function answers "who coaches this team". This one answers "what
   happened in this match, in numbers": the team statistics, the event timeline
   and each player's line. The key stays here as a project secret
   (API_FOOTBALL_KEY); the page only ever sends the public anon key.

     GET /functions/v1/stats?fixture=1234567
     GET /functions/v1/stats?team=47&season=2022&date=2022-10-15

   The second form is what the site uses: SportScore gives it a match, not an
   API-Football fixture id, so this function resolves the id itself - team name
   to team id, then team id plus season plus date to the fixture - and remembers
   both answers. Two extra calls per match would eat a hundred-a-day plan, so the
   resolution is cached for a week and the statistics for six hours.

   Nothing is tied to a particular season here. The free plan only answers for
   seasons Year-4 to Year-2 (2022-2024 as this is written); when the plan cannot
   answer for a season this returns available:false with the provider's own
   reason instead of an error, so the page can say so in the same words it uses
   for a match with no statistics at all.

   Run locally with `supabase functions serve stats --env-file supabase/.env.local`. */

const API = 'https://v3.football.api-sports.io';

/* the site, and the addresses a local copy is served from */
const ALLOWED = [
  'https://mohameddtamerr.github.io',
  'http://127.0.0.1:8123',
  'http://localhost:8123',
  'http://127.0.0.1:4173',
  'http://localhost:4173',
];

const STATS_TTL_MS = 6 * 60 * 60 * 1000;
const MAP_TTL_MS = 7 * 24 * 60 * 60 * 1000;

function corsHeaders(origin: string | null) {
  const allowed = origin && ALLOWED.includes(origin) ? origin : ALLOWED[0];
  return {
    'access-control-allow-origin': allowed,
    'access-control-allow-headers': 'authorization, apikey, content-type',
    'access-control-allow-methods': 'GET, OPTIONS',
    'vary': 'Origin',
  };
}

function json(body: unknown, status: number, origin: string | null, maxAge = STATS_TTL_MS / 1000) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'content-type': 'application/json',
      'cache-control': `public, max-age=${Math.round(maxAge)}`,
      ...corsHeaders(origin),
    },
  });
}

/* a warm function answers from here; a cold one asks the provider once */
const memo = new Map<string, { at: number; value: unknown }>();
function cached<T>(key: string, ttl: number, load: () => Promise<T>): Promise<T> {
  const hit = memo.get(key);
  if (hit && Date.now() - hit.at < ttl) return Promise.resolve(hit.value as T);
  return load().then((value) => {
    memo.set(key, { at: Date.now(), value });
    return value;
  });
}

type ApiErrors = Record<string, string> | string[] | null;
type ApiBody = { response?: unknown[]; errors?: ApiErrors };

function planReason(errors: ApiErrors): string | null {
  if (!errors) return null;
  const text = Array.isArray(errors)
    ? errors.join(' ')
    : Object.values(errors).join(' ');
  if (!text) return null;
  return /plan|subscription|season/i.test(text) ? text : null;
}

async function ask(path: string, key: string): Promise<ApiBody> {
  const res = await fetch(`${API}${path}`, { headers: { 'x-apisports-key': key } });
  if (!res.ok) throw new Error(`upstream ${res.status}`);
  const body = (await res.json()) as ApiBody;
  return body || { response: [] };
}

type StatLine = { type?: string; value?: string | number | null };
type TeamStats = { team?: { id?: number; name?: string; logo?: string }; statistics?: StatLine[] };
type Event = {
  time?: { elapsed?: number; extra?: number | null };
  team?: { id?: number; name?: string };
  player?: { id?: number; name?: string };
  assist?: { id?: number; name?: string | null };
  type?: string;
  detail?: string;
  comments?: string | null;
};
type PlayerRow = {
  team?: { id?: number; name?: string };
  players?: Array<{
    player?: { id?: number; name?: string; photo?: string };
    statistics?: Array<Record<string, unknown>>;
  }>;
};

function teamIdFrom(teams: unknown[], wanted: string): number | null {
  const needle = wanted.trim().toLowerCase();
  const rows = teams as Array<{ team?: { id?: number; name?: string } }>;
  const exact = rows.find((row) => String(row.team?.name || '').trim().toLowerCase() === needle);
  const partial = rows.find((row) => String(row.team?.name || '').toLowerCase().includes(needle));
  const found = exact || partial;
  return found && found.team && found.team.id ? Number(found.team.id) : null;
}

Deno.serve(async (req: Request) => {
  const origin = req.headers.get('origin');
  if (req.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: corsHeaders(origin) });
  }
  if (req.method !== 'GET') return json({ error: 'method_not_allowed' }, 405, origin);

  const params = new URL(req.url).searchParams;
  const fixtureParam = params.get('fixture') || '';
  const teamParam = params.get('team') || '';
  const seasonParam = params.get('season') || '';
  const dateParam = params.get('date') || '';

  const key = Deno.env.get('API_FOOTBALL_KEY');
  if (!key) return json({ error: 'not_configured' }, 503, origin);

  let fixtureId = /^\d{1,8}$/.test(fixtureParam) ? Number(fixtureParam) : 0;
  let resolved = 'given';

  try {
    if (!fixtureId) {
      /* the site has a team and a date, not an API-Football id: resolve it, and
         remember the answer so the next look at this match costs nothing */
      if (!teamParam || !/^\d{4}$/.test(seasonParam) || !/^\d{4}-\d{2}-\d{2}$/.test(dateParam)) {
        return json({ error: 'bad_request', need: 'fixture, or team + season + date' }, 400, origin);
      }

      const teamKey = /^\d{1,6}$/.test(teamParam) ? '' : `team-name:${teamParam.toLowerCase()}`;
      const teamId = /^\d{1,6}$/.test(teamParam)
        ? Number(teamParam)
        : await cached(teamKey, MAP_TTL_MS, async () => {
          const body = await ask(`/teams?search=${encodeURIComponent(teamParam)}`, key);
          return teamIdFrom(body.response || [], teamParam);
        });

      if (!teamId) return json({ available: false, reason: 'team_not_found' }, 200, origin);

      /* One call per team and season, not per match. A free plan refuses a date
         outside the current day ("try from 2026-12-29 to 2026-12-31") but does
         answer for a whole season, so the season comes down once and every date
         in it is matched here, on this side. */
      const found = await cached(`season:${teamId}:${seasonParam}`, MAP_TTL_MS, async () => {
        const body = await ask(`/fixtures?team=${teamId}&season=${seasonParam}`, key);
        const reason = planReason(body.errors);
        if (reason) return { reason };
        const rows = (body.response || []) as Array<{ fixture?: { id?: number; date?: string } }>;
        const byDate: Record<string, number> = {};
        rows.forEach((row) => {
          const iso = row.fixture?.date || '';
          const day = iso.slice(0, 10);
          const id = row.fixture?.id;
          if (day && id) byDate[day] = Number(id);
        });
        return { byDate };
      });

      if ('reason' in found && found.reason) {
        return json({ available: false, reason: 'season_not_in_plan', detail: found.reason }, 200, origin);
      }
      const byDate = (found as { byDate?: Record<string, number> }).byDate || {};
      fixtureId = byDate[dateParam] || 0;
      if (!fixtureId) return json({ available: false, reason: 'fixture_not_found' }, 200, origin);
      resolved = 'mapped';
    }

    const statsBody = await ask(`/fixtures/statistics?fixture=${fixtureId}`, key);
    const reason = planReason(statsBody.errors);
    if (reason) return json({ available: false, reason: 'season_not_in_plan', detail: reason }, 200, origin);

    const teams = (statsBody.response || []) as TeamStats[];
    if (!teams.length) return json({ available: false, reason: 'no_statistics', fixture: fixtureId }, 200, origin);

    const [eventsBody, playersBody] = await Promise.all([
      ask(`/fixtures/events?fixture=${fixtureId}`, key),
      ask(`/fixtures/players?fixture=${fixtureId}`, key),
    ]);

    const events = ((eventsBody.response || []) as Event[]).map((e) => ({
      minute: e.time?.elapsed ?? null,
      extra: e.time?.extra ?? null,
      team: e.team?.name || '',
      teamId: e.team?.id ?? null,
      player: e.player?.name || '',
      assist: e.assist?.name || '',
      type: e.type || '',
      detail: e.detail || '',
    }));

    const players = ((playersBody.response || []) as PlayerRow[]).map((row) => ({
      team: row.team?.name || '',
      teamId: row.team?.id ?? null,
      players: (row.players || []).map((p) => {
        const stat = (p.statistics && p.statistics[0]) || {};
        const games = (stat.games || {}) as Record<string, unknown>;
        const shots = (stat.shots || {}) as Record<string, unknown>;
        const goals = (stat.goals || {}) as Record<string, unknown>;
        const passes = (stat.passes || {}) as Record<string, unknown>;
        const tackles = (stat.tackles || {}) as Record<string, unknown>;
        const duels = (stat.duels || {}) as Record<string, unknown>;
        const dribbles = (stat.dribbles || {}) as Record<string, unknown>;
        const fouls = (stat.fouls || {}) as Record<string, unknown>;
        const cards = (stat.cards || {}) as Record<string, unknown>;
        return {
          id: p.player?.id ?? null,
          name: p.player?.name || '',
          photo: p.player?.photo || '',
          minutes: games.minutes ?? null,
          position: games.position || '',
          rating: games.rating ?? null,
          shots: shots.total ?? null,
          shotsOn: shots.on ?? null,
          goals: goals.total ?? null,
          assists: goals.assists ?? null,
          passes: passes.total ?? null,
          keyPasses: passes.key ?? null,
          passAccuracy: passes.accuracy ?? null,
          tackles: tackles.total ?? null,
          interceptions: tackles.interceptions ?? null,
          duelsWon: duels.won ?? null,
          dribbles: dribbles.success ?? null,
          fouls: fouls.committed ?? null,
          yellow: cards.yellow ?? null,
          red: cards.red ?? null,
        };
      }),
    }));

    return json({
      available: true,
      fixture: fixtureId,
      resolved,
      statistics: teams.map((row) => ({
        team: row.team?.name || '',
        teamId: row.team?.id ?? null,
        logo: row.team?.logo || '',
        stats: (row.statistics || []).map((s) => ({ type: s.type || '', value: s.value ?? null })),
      })),
      events,
      players,
    }, 200, origin);
  } catch (error) {
    const message = error instanceof Error ? error.message : 'upstream_failed';
    return json({ error: 'upstream', detail: message }, 502, origin, 0);
  }
});
