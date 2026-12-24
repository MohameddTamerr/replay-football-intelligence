/* RE:PLAY accounts + application requests.
   Everything lives in localStorage behind this file. Every read and write the
   screens need is a named function here, so swapping the demo store for a real
   API means rewriting this file only: same names, same return shapes, fetch
   inside. No screen may touch localStorage directly. */
(function () {
  const KEY = 'replay.accounts.v1';

  const DEMO = {
    admin: { email: 'admin@nilefc.com', password: 'replay123' },
    club: { email: 'club@nilefc.com', password: 'replay123' },
  };

  const SEED = {
    users: [
      { id: 'u-admin', name: 'Nour Adel', email: DEMO.admin.email, password: DEMO.admin.password, role: 'admin', club: 'RE:PLAY', status: 'approved', createdAt: '2026-12-01T09:00:00.000Z' },
      { id: 'u-club', name: 'Karim Fathy', email: DEMO.club.email, password: DEMO.club.password, role: 'club', club: 'Nile FC', status: 'approved', createdAt: '2026-12-03T09:00:00.000Z' },
    ],
    applications: [
      {
        id: 'a-1', name: 'Hazem Sabry', email: 'hazem@zohour-sc.com', password: 'zohour2026',
        club: 'El Zohour SC', role: 'analyst',
        reason: 'We film every U18 match from one angle and need the mistake clips cut for the Monday review.',
        status: 'pending', createdAt: '2026-12-22T16:20:00.000Z',
      },
    ],
    session: null,
  };

  function read() {
    try {
      const raw = localStorage.getItem(KEY);
      if (!raw) return write(JSON.parse(JSON.stringify(SEED)));
      const data = JSON.parse(raw);
      if (!Array.isArray(data.users) || !Array.isArray(data.applications)) throw new Error('shape');
      return data;
    } catch (err) {
      return write(JSON.parse(JSON.stringify(SEED)));
    }
  }

  function write(data) {
    try { localStorage.setItem(KEY, JSON.stringify(data)); } catch (err) { /* private mode: stay in memory */ }
    return data;
  }

  let lastRequest = null;

  const norm = value => String(value || '').trim().toLowerCase();
  const id = prefix => `${prefix}-${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;

  function listUsers() { return read().users.slice(); }

  function findUserByEmail(email) {
    const target = norm(email);
    return read().users.find(user => norm(user.email) === target) || null;
  }

  /* signIn answers with a reason the login screen can print:
     bad_credentials, pending, rejected, or ok + the user */
  function signIn(email, password) {
    const data = read();
    const user = data.users.find(candidate => norm(candidate.email) === norm(email));
    if (!user) {
      /* a request that is still waiting (or was turned down) is not an account:
         say so, instead of pretending the password is wrong */
      const request = data.applications.find(app => norm(app.email) === norm(email));
      if (request && request.status === 'pending') return { ok: false, reason: 'pending' };
      if (request && request.status === 'rejected') return { ok: false, reason: 'rejected' };
      return { ok: false, reason: 'bad_credentials' };
    }
    if (user.password !== password) return { ok: false, reason: 'bad_credentials' };
    if (user.status === 'pending') return { ok: false, reason: 'pending' };
    if (user.status === 'rejected') return { ok: false, reason: 'rejected' };
    data.session = { userId: user.id, startedAt: new Date().toISOString() };
    write(data);
    return { ok: true, user };
  }

  function currentUser() {
    const data = read();
    if (!data.session) return null;
    const user = data.users.find(candidate => candidate.id === data.session.userId);
    if (!user || user.status !== 'approved') return null;
    return user;
  }

  function signOut() {
    const data = read();
    data.session = null;
    write(data);
  }

  /* an application never creates an account: it lands in the admin queue */
  function submitApplication(fields) {
    const data = read();
    const email = norm(fields.email);
    if (!fields.name || !fields.club || !fields.role || !email || !fields.password) return { ok: false, reason: 'missing_fields' };
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) return { ok: false, reason: 'bad_email' };
    if (String(fields.password).length < 6) return { ok: false, reason: 'short_password' };
    if (data.users.some(user => norm(user.email) === email)) return { ok: false, reason: 'email_taken' };
    if (data.applications.some(app => norm(app.email) === email && app.status === 'pending')) return { ok: false, reason: 'already_pending' };
    data.applications.push({
      id: id('a'), name: fields.name.trim(), club: fields.club.trim(), role: fields.role,
      email, password: String(fields.password), reason: String(fields.reason || '').trim(),
      status: 'pending', createdAt: new Date().toISOString(),
    });
    write(data);
    lastRequest = { email, name: fields.name.trim(), club: fields.club.trim() };
    return { ok: true };
  }

  function listApplications(status) {
    const rows = read().applications.slice();
    const wanted = status || 'pending';
    return wanted === 'all' ? rows : rows.filter(app => app.status === wanted);
  }

  function pendingCount() { return listApplications('pending').length; }

  /* approving is what creates the account the person then signs in with */
  function approveApplication(applicationId) {
    const data = read();
    const app = data.applications.find(candidate => candidate.id === applicationId);
    if (!app || app.status !== 'pending') return { ok: false, reason: 'not_pending' };
    if (data.users.some(user => norm(user.email) === norm(app.email))) return { ok: false, reason: 'email_taken' };
    const user = {
      id: id('u'), name: app.name, email: norm(app.email), password: app.password,
      role: app.role, club: app.club, status: 'approved', createdAt: new Date().toISOString(),
    };
    data.users.push(user);
    app.status = 'approved';
    app.decidedAt = new Date().toISOString();
    write(data);
    return { ok: true, user };
  }

  function rejectApplication(applicationId) {
    const data = read();
    const app = data.applications.find(candidate => candidate.id === applicationId);
    if (!app || app.status !== 'pending') return { ok: false, reason: 'not_pending' };
    app.status = 'rejected';
    app.decidedAt = new Date().toISOString();
    write(data);
    return { ok: true };
  }

  window.ReplayStore = {
    DEMO, SEED,
    listUsers, findUserByEmail, signIn, currentUser, signOut,
    submitApplication, listApplications, pendingCount,
    approveApplication, rejectApplication,
    lastRequest: () => lastRequest,
  };
})();
