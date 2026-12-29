/* RE:PLAY accounts + application requests, backed by Supabase.
   Same function names and return shapes as the localStorage demo store, so the
   screens did not change. Everything that touches the network is async and the
   callers await it. No screen touches the client or localStorage directly.

   Only the anon (public) key lives here: every table has row level security on,
   so the key can read nothing a signed-in user is not allowed to read. */
(function () {
  const SUPABASE_URL = 'https://aeionnfxlppyalbcfbtz.supabase.co';
  const SUPABASE_ANON_KEY = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImFlaW9ubmZ4bHBweWFsYmNmYnR6Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTgxMjQwNDMsImV4cCI6MjExMzcwMDA0M30.aadLo9NzbFE7_CQ4maFZlZ-5zGSwKvaGIQuaIWt_gOU';

  const DEMO = {
    admin: { email: 'admin@nilefc.com', password: 'replay123' },
    club: { email: 'club@nilefc.com', password: 'replay123' },
  };

  /* the public half of the project, for the other modules that talk to it: the
     coach greeting calls the project's own coach function, which holds the
     API-Football key as a secret. Both values here are public already. */
  window.ReplaySupabase = { url: SUPABASE_URL, anonKey: SUPABASE_ANON_KEY };

  const client = window.supabase.createClient(SUPABASE_URL, SUPABASE_ANON_KEY, {
    auth: { persistSession: true, autoRefreshToken: true, detectSessionInUrl: false },
  });

  let profile = null;
  let activeClub = null;
  let applications = [];
  let applicationsAt = 0;

  const toProfile = row => row && {
    id: row.id,
    name: row.full_name || row.email,
    email: row.email,
    role: row.role,
    status: row.status,
    clubId: row.club_id,
    language: row.language || 'en',
  };

  const toClub = row => row && {
    id: row.id,
    name: row.name,
    nameAr: row.name_ar || '',
    slug: row.slug || row.id,
    crest: row.crest || '',
    primary: row.color_primary || '',
    primaryDark: row.color_primary_dark || row.color_primary || '',
    accent: row.color_accent || '',
    accentDark: row.color_accent_dark || row.color_accent || '',
    support: row.color_support || '',
    supportDark: row.color_support_dark || row.color_support || '',
    motifLight: row.motif_light || '',
    motifDark: row.motif_dark || row.motif_light || '',
    /* false only when the club row says it has no imported matches yet */
    hasMatchData: row.has_match_data !== false,
  };

  const CLUB_FIELDS = 'id, name, name_ar, slug, crest, color_primary, color_primary_dark, color_accent, color_accent_dark, color_support, color_support_dark, motif_light, motif_dark, has_match_data';

  /* the theme is data: the club row is read once with the profile */
  async function loadClub(profileRow) {
    if (!profileRow) { activeClub = null; return null; }
    if (profileRow.clubId) {
      const { data } = await client.from('clubs').select(CLUB_FIELDS).eq('id', profileRow.clubId).maybeSingle();
      activeClub = toClub(data);
      return activeClub;
    }
    /* an admin is not a club: the neutral theme. For the club-role preview it
       shows the first club it can read, so even the preview is never hardcoded */
    if (profileRow.role === 'admin') {
      const { data } = await client.from('clubs').select(CLUB_FIELDS).order('name', { ascending: true }).limit(1);
      activeClub = toClub((data && data[0]) || null);
    } else {
      activeClub = null;
    }
    return activeClub;
  }

  const toApplication = row => ({
    id: row.id,
    name: row.full_name,
    club: row.club_name,
    role: row.role_requested,
    email: row.email,
    reason: row.reason || '',
    status: row.status,
    createdAt: row.created_at,
  });

  async function loadProfile() {
    const { data: sessionData } = await client.auth.getSession();
    const user = sessionData && sessionData.session && sessionData.session.user;
    if (!user) { profile = null; return null; }
    const { data, error } = await client.from('profiles').select('*').eq('id', user.id).maybeSingle();
    if (error) { profile = null; return null; }
    profile = toProfile(data);
    await loadClub(profile);
    return profile;
  }

  /* the whole app boots off this: one session check, then the profile */
  const ready = loadProfile().catch(() => null);

  function currentUser() {
    if (!profile || profile.status !== 'approved') return null;
    return profile;
  }

  /* per-account preferences on this device. The profiles row has no column for
     these, so they are keyed by the account id and read back before the first
     paint; a column would be needed to carry them across devices */
  function prefsKey() { return 'replay.prefs.' + ((profile && profile.id) || 'anon'); }
  function getPrefs() {
    try { return JSON.parse(localStorage.getItem(prefsKey()) || '{}') || {}; } catch (err) { return {}; }
  }
  function setPrefs(next) {
    const merged = Object.assign({}, getPrefs(), next || {});
    try { localStorage.setItem(prefsKey(), JSON.stringify(merged)); } catch (err) { /* private mode */ }
    return merged;
  }

  /* the interface language is per account, so it follows the person across devices */
  function language() {
    return (profile && profile.language) || localStorage.getItem('replay.lang') || 'en';
  }

  async function setLanguage(next) {
    const lang = next === 'ar' ? 'ar' : 'en';
    localStorage.setItem('replay.lang', lang);
    if (profile) {
      profile.language = lang;
      await client.from('profiles').update({ language: lang }).eq('id', profile.id);
    }
    return lang;
  }

  function currentClub() {
    return currentUser() ? activeClub : null;
  }

  async function signIn(email, password) {
    const { data, error } = await client.auth.signInWithPassword({
      email: String(email || '').trim().toLowerCase(),
      password: String(password || ''),
    });
    if (error || !data.user) return { ok: false, reason: 'bad_credentials' };
    const row = await loadProfile();
    if (!row) { await client.auth.signOut(); return { ok: false, reason: 'bad_credentials' }; }
    if (row.status === 'pending') { await client.auth.signOut(); profile = null; return { ok: false, reason: 'pending' }; }
    if (row.status === 'rejected') { await client.auth.signOut(); profile = null; return { ok: false, reason: 'rejected' }; }
    return { ok: true, user: row };
  }

  async function signOut() {
    await client.auth.signOut();
    profile = null;
    activeClub = null;
    applications = [];
    applicationsAt = 0;
  }

  /* an application is a real request row and a real, still-locked account:
     the person can sign in, but every table stays shut until it is approved */
  async function submitApplication(fields) {
    const email = String(fields.email || '').trim().toLowerCase();
    const name = String(fields.name || '').trim();
    const club = String(fields.club || '').trim();
    const role = String(fields.role || '').trim();
    const password = String(fields.password || '');
    if (!name || !club || !role || !email || !password) return { ok: false, reason: 'missing_fields' };
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) return { ok: false, reason: 'bad_email' };
    if (password.length < 6) return { ok: false, reason: 'short_password' };

    const { data: signUpData, error: signUpError } = await client.auth.signUp({
      email,
      password,
      options: { data: { full_name: name } },
    });
    if (signUpError) {
      const taken = /registered|already/i.test(signUpError.message || '');
      return { ok: false, reason: taken ? 'email_taken' : 'server' };
    }
    if (!signUpData.user) return { ok: false, reason: 'email_taken' };
    /* an address that already has an account comes back with no identities */
    if (Array.isArray(signUpData.user.identities) && signUpData.user.identities.length === 0) {
      return { ok: false, reason: 'email_taken' };
    }
    if (!signUpData.session) {
      /* the account exists but signup handed back no session: sign in with the
         password just chosen. No mail is involved on either call. */
      const { data: signInData, error: signInError } = await client.auth.signInWithPassword({ email, password });
      if (signInError || !signInData || !signInData.session) return { ok: false, reason: 'email_taken' };
    }

    const { error: requestError } = await client.from('application_requests').insert({
      user_id: signUpData.user.id,
      email,
      full_name: name,
      club_name: club,
      role_requested: role,
      reason: String(fields.reason || '').trim(),
    });
    if (requestError) return { ok: false, reason: 'server' };

    await client.auth.signOut();
    activeClub = null;
    return { ok: true };
  }

  async function refreshApplications() {
    const { data, error } = await client
      .from('application_requests')
      .select('id, full_name, club_name, role_requested, email, reason, status, created_at')
      .order('created_at', { ascending: false });
    applications = error ? [] : (data || []).map(toApplication);
    applicationsAt = Date.now();
    return applications;
  }

  function isFresh(ms = 5000) { return Date.now() - applicationsAt < ms; }

  function listApplications(status) {
    const wanted = status || 'pending';
    return wanted === 'all' ? applications.slice() : applications.filter(app => app.status === wanted);
  }

  function pendingCount() { return listApplications('pending').length; }

  async function clubIdFor(name) {
    const { data } = await client.from('clubs').select('id, name').eq('name', name).maybeSingle();
    if (data) return data.id;
    const { data: created } = await client.from('clubs').insert({ name }).select('id').maybeSingle();
    return created ? created.id : null;
  }

  /* approving is what opens the account: request decided, profile approved,
     role and club written. All three rows are admin-only under RLS. */
  async function approveApplication(applicationId) {
    const { data: row, error } = await client
      .from('application_requests')
      .select('*')
      .eq('id', applicationId)
      .maybeSingle();
    if (error || !row) return { ok: false, reason: 'not_pending' };
    if (row.status !== 'pending') return { ok: false, reason: 'not_pending' };

    const clubId = await clubIdFor(row.club_name);
    const { error: profileError } = await client
      .from('profiles')
      .update({ role: row.role_requested, status: 'approved', club_id: clubId })
      .eq('id', row.user_id);
    if (profileError) return { ok: false, reason: 'server' };

    const { error: requestError } = await client
      .from('application_requests')
      .update({ status: 'approved', reviewed_by: profile ? profile.id : null, reviewed_at: new Date().toISOString() })
      .eq('id', applicationId);
    if (requestError) return { ok: false, reason: 'server' };

    await refreshApplications();
    return { ok: true, user: { id: row.user_id, name: row.full_name, email: row.email, role: row.role_requested, club: row.club_name } };
  }

  async function rejectApplication(applicationId) {
    const { data: row, error } = await client
      .from('application_requests')
      .select('*')
      .eq('id', applicationId)
      .maybeSingle();
    if (error || !row || row.status !== 'pending') return { ok: false, reason: 'not_pending' };

    const { error: requestError } = await client
      .from('application_requests')
      .update({ status: 'rejected', reviewed_by: profile ? profile.id : null, reviewed_at: new Date().toISOString() })
      .eq('id', applicationId);
    if (requestError) return { ok: false, reason: 'server' };

    await client.from('profiles').update({ status: 'rejected' }).eq('id', row.user_id);
    await refreshApplications();
    return { ok: true };
  }

  /* changing the password of the signed-in account, from inside the app */
  async function changePassword(next) {
    if (!next || String(next).length < 6) throw new Error('weak');
    const { error } = await client.auth.updateUser({ password: String(next) });
    if (error) throw error;
    return true;
  }

  window.ReplayStore = {
    DEMO,
    client,
    ready,
    currentUser, currentClub, language, setLanguage, signIn, signOut, getPrefs, setPrefs, changePassword,
    submitApplication, refreshApplications, isFresh,
    listApplications, pendingCount,
    approveApplication, rejectApplication,
  };
})();
