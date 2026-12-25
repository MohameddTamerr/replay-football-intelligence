/* Where the API lives.
   Empty means "this origin", which is how the local server runs (python -m replay serve).
   A published copy has no server, and can point at one later without editing code:
   ?api=https://host.example (kept for the next visit) or
   <meta name="replay-api" content="https://host.example">.
   The path is always relative to the API base, so nothing is hardcoded to a host. */
(function () {
  const asked = new URLSearchParams(location.search).get('api');
  let saved = null;
  try { saved = localStorage.getItem('replay.api'); } catch { /* first visit */ }
  const meta = document.querySelector('meta[name="replay-api"]')?.content || '';
  const value = String(asked ?? saved ?? meta ?? '').trim().replace(/\/+$/, '');
  if (asked !== null && asked !== undefined) {
    try { localStorage.setItem('replay.api', value); } catch { /* this visit only */ }
  }
  window.ReplayConfig = {
    apiBase: value,
    set(next) {
      const clean = String(next ?? '').trim().replace(/\/+$/, '');
      try { localStorage.setItem('replay.api', clean); } catch { /* this visit only */ }
      this.apiBase = clean;
    },
  };
})();
