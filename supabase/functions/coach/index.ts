/* The only door between the site and API-Football.

   The site needs one thing from API-Football - which coach a team has, and his
   photo - and the key must not sit in a page anyone can read. So the key lives
   here as a project secret (API_FOOTBALL_KEY), and this function answers one
   narrow question: given a team id, who coaches it.

     GET /functions/v1/coach?team=1029
     200 { "team": 1029, "coach": { "id": 1, "name": "…", "photo": "https://…" } }
     200 { "team": 1029, "coach": null }        no coach on file for that team
     400 bad team id · 502 API-Football did not answer · 503 secret not set

   Nothing else is proxied: no fixtures, no squads, no key in any response.
   Run locally with `supabase functions serve coach --env-file supabase/.env.local`. */

const API = 'https://v3.football.api-sports.io';
const CACHE_SECONDS = 6 * 60 * 60;

/* the site, and the two addresses a local copy is served from */
const ALLOWED = [
  'https://mohameddtamerr.github.io',
  'http://127.0.0.1:8123',
  'http://localhost:8123',
  'http://127.0.0.1:4173',
  'http://localhost:4173',
];

function corsHeaders(origin: string | null) {
  const allowed = origin && ALLOWED.includes(origin) ? origin : ALLOWED[0];
  return {
    'access-control-allow-origin': allowed,
    'access-control-allow-headers': 'authorization, apikey, content-type',
    'access-control-allow-methods': 'GET, OPTIONS',
    'vary': 'Origin',
  };
}

function json(body: unknown, status: number, origin: string | null) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'content-type': 'application/json',
      'cache-control': `public, max-age=${CACHE_SECONDS}`,
      ...corsHeaders(origin),
    },
  });
}

type CareerEntry = { team?: { id?: number }; start?: string; end?: string | null };
type ApiCoach = {
  id?: number;
  name?: string;
  firstname?: string;
  lastname?: string;
  photo?: string;
  career?: CareerEntry[];
};

/* /coachs?team= answers every coach who ever worked there. The current one is
   the career entry with no end date; when nobody is recorded open-ended, the
   latest start date wins. */
export function currentCoach(list: ApiCoach[], teamId: number): ApiCoach | null {
  const entryFor = (coach: ApiCoach) =>
    (coach.career || []).find((entry) => Number(entry.team?.id) === Number(teamId));
  const open = list.find((coach) => {
    const entry = entryFor(coach);
    return entry && !entry.end;
  });
  if (open) return open;
  const dated = list
    .map((coach) => ({ coach, entry: entryFor(coach) }))
    .filter((item) => item.entry && item.entry.start)
    .sort((a, b) => String(b.entry!.start).localeCompare(String(a.entry!.start)));
  return dated.length ? dated[0].coach : null;
}

Deno.serve(async (req: Request) => {
  const origin = req.headers.get('origin');
  if (req.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: corsHeaders(origin) });
  }
  if (req.method !== 'GET') return json({ error: 'method_not_allowed' }, 405, origin);

  const team = new URL(req.url).searchParams.get('team') || '';
  if (!/^\d{1,6}$/.test(team)) return json({ error: 'bad_team' }, 400, origin);

  const key = Deno.env.get('API_FOOTBALL_KEY');
  if (!key) return json({ error: 'not_configured' }, 503, origin);

  let upstream: Response;
  try {
    upstream = await fetch(`${API}/coachs?team=${team}`, { headers: { 'x-apisports-key': key } });
  } catch (_error) {
    return json({ error: 'upstream_unreachable' }, 502, origin);
  }
  if (!upstream.ok) return json({ error: 'upstream', status: upstream.status }, 502, origin);

  const body = await upstream.json().catch(() => null);
  const coach = currentCoach((body?.response ?? []) as ApiCoach[], Number(team));
  if (!coach) return json({ team: Number(team), coach: null }, 200, origin);

  const name = coach.name || [coach.firstname, coach.lastname].filter(Boolean).join(' ');
  if (!name) return json({ team: Number(team), coach: null }, 200, origin);

  return json({
    team: Number(team),
    coach: {
      id: coach.id ?? null,
      name,
      photo: coach.photo || (coach.id ? `https://media.api-sports.io/football/coachs/${coach.id}.png` : ''),
    },
  }, 200, origin);
});
