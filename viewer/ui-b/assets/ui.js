(function () {
  const query = new URLSearchParams(location.search);
  let theme = query.get('theme') === 'dark' ? 'dark' : 'light';
  const rolesApi = window.replayRoles;
  let role = rolesApi?.ROLES[query.get('role')] ? query.get('role') : (query.get('role') === 'login' ? 'login' : 'admin');
  let clubTheme = rolesApi?.CLUB_THEMES[query.get('clubTheme')] ? query.get('clubTheme') : 'default';
  /* 'club' paints the club's own palette, 'replay' keeps the RE:PLAY one. Read
     from the account's saved preferences before the first paint */
  let palette = 'club';
  let textScale = 'default';
  let tzPref = 'cairo';
  let landingPref = 'home';
  let motionPref = 'on';
  let authScreen = 'login';
  /* nothing in the workspace opens without a session: a signed-out visitor
     lands on the sign-in screen whatever the URL asks for */
  const store = window.ReplayStore;
  /* the session check is a network call, so the app opens locked: the sign-in
     screen renders first and the workspace appears only once Supabase answers */
  let sessionUser = null;
  const bootHash = location.hash.slice(1);
  if (store) {
    role = 'login';
    authScreen = ['apply', 'login', 'splash1', 'splash2', 'splash3'].includes(bootHash) ? bootHash : 'login';
  }
  const mobile = Boolean(document.querySelector('.mstage'));
  /* the web shell is drawn on a 1441px artboard. On a phone it takes the same
     mobile layout the mobile shell uses instead of a squeezed artboard, so the
     content reflows rather than scaling. */
  if (!mobile && window.innerWidth <= 760) document.body.dataset.layout = 'mobile';
  const prefix = mobile ? 'm-' : 'web-';
  /* A phone in "Request Desktop Site" mode ignores the viewport meta and lays the
     page out at about 980px, which crops it on a 390px screen. The screen still
     reports its real width, so a layout viewport far wider than the screen means
     exactly that, and the shell switches itself to the phone layout instead of
     letting the page be cropped. */
  (function narrowGuard() {
    try {
      const screenW = window.screen && window.screen.width ? window.screen.width : 0;
      if (screenW && screenW <= 480 && window.innerWidth > screenW * 1.3) {
        document.body.dataset.layout = 'mobile';
        document.documentElement.classList.add('is-desktop-mode');
        document.addEventListener('DOMContentLoaded', () => { document.body.dataset.layout = 'mobile'; });
        window.addEventListener('load', () => { document.body.dataset.layout = 'mobile'; });
      }
    } catch (err) { /* nothing to guard */ }
  })();

  const routes = ['home', 'teams', 'matches', 'analysis', 'coach', 'clips', 'more'];
  const subRoutes = { 'coach-analysis': 'coach', 'coach-player': 'coach' };
  const match = window.replaySampleMatch;
  const teams = window.replayTeams;
  const root = route => document.getElementById(prefix + route);
  /* the coverage numbers come from the generated run data when it is present,
     so Home, Analysis and the lab all print the same figure */
  const genMatch = (window.replayAnalysis && window.replayAnalysis.match) || null;
  /* the per-window bars come from the run's own ball track when it is present */
  const genSegments = (window.replayAnalysis && window.replayAnalysis.ballSegments) || null;
  const segments = genSegments
    ? genSegments.map(b => ({ start: b.from, end: b.to, frames: b.observed + b.predicted + b.missing, observed: b.observed, inferred: b.predicted }))
    : match.segments;
  const observed = genMatch ? genMatch.ballObserved : match.segments.reduce((sum, section) => sum + section.observed, 0);
  const inferred = genMatch ? genMatch.ballPredicted : match.segments.reduce((sum, section) => sum + section.inferred, 0);
  const frameTotal = genMatch ? genMatch.frames : match.frameCount;
  const missing = frameTotal - observed - inferred;
  const moment = match.moments[0];
  const recordings = {
    tactical: { title: 'Tactical', file: 'match-tactical.mp4' },
    third: { title: 'Third person', file: 'match-third-person.mp4' },
    first: { title: 'First person', file: 'match-first-person.mp4' },
  };
  const requestedTime = Number(query.get('t'));
  let reviewMs = query.has('t') && Number.isFinite(requestedTime)
    ? Math.max(0, Math.min(match.duration, requestedTime * 1000)) : 0;
  let selectedBucket = 0;

  function time(ms) {
    return `${(ms / 1000).toFixed(ms % 1000 ? 3 : 0)} s`;
  }

  function addRoute(route, title, emphasis, panels) {
    const section = document.createElement('section');
    section.id = prefix + route;
    section.className = `stage screen${mobile ? ' mstage' : ''}`;
    section.dataset.screen = section.id;
    section.hidden = true;
    const heading = `<div class="eyebrow"><i class="sq"></i>ADMIN · ${route.toUpperCase()}</div><h1>${title} <em>${emphasis}</em></h1>`;
    if (mobile) {
      section.insertAdjacentHTML('beforeend', `<div class="mbody">${heading}<div class="workspace-page">${panels}</div></div>`);
    } else {
      section.insertAdjacentHTML('beforeend', `<div class="pagehead">${heading}</div><div class="workspace-page">${panels}</div>`);
    }
    document.querySelector('.site-pages').append(section);
  }

  addRoute('matches', 'MATCH', 'REVIEW', `
    <section class="match-comparison" aria-label="Compare the broadcast and 3D recordings">
      <div class="comparison-toolbar">
        <div class="camera-buttons" role="group" aria-label="Recorded camera views">
          ${Object.entries(recordings).map(([camera, recording]) => `<button type="button" data-camera="${camera}" aria-pressed="${camera === 'tactical'}">${recording.title}</button>`).join('')}
        </div>
        <button type="button" class="full-comparison" aria-pressed="false">Full screen</button>
      </div>
      <div class="comparison-panels">
        <div class="workspace-card replay-panel">
          <header><h2>Original broadcast</h2><span data-match-time></span></header>
          <div class="replay-figure"><video data-match-video aria-label="Sample match broadcast" controls playsinline preload="metadata"></video></div>
          <p data-video-error hidden>Source video unavailable. Add sample_match_source.mp4 to this site's media folder.</p>
        </div>
        <div class="workspace-card replay-panel">
          <header><h2 data-recording-title>Tactical reconstruction</h2><span>Source frame timing · ${time(match.duration)}</span></header>
          <div class="replay-figure"><video data-camera-video aria-label="Recorded tactical reconstruction" muted playsinline preload="auto"></video></div>
          <p data-camera-error hidden>This recording is unavailable. Check this site's media folder or choose another camera.</p>
        </div>
      </div>
      <div class="comparison-footer comparison-transport">
        <button class="app-cta" type="button" data-play-both>Play both</button>
        <label class="comparison-scrub">Match timeline <input type="range" data-comparison-scrub min="0" max="${match.duration}" step="40" value="0"></label>
        <output data-comparison-time></output>
        <div class="review-actions"><button type="button" data-review-time="${moment.time}">Jump to flagged carry</button></div>
      </div>
    </section>`);
  root('matches').classList.add('match-stage');
  addRoute('more', 'WORKSPACE', 'SETTINGS', `
    <div class="workspace-card"><h2>Appearance</h2><p>Choose a theme for the current workspace.</p><div class="review-actions"><button data-theme="light" type="button">Light</button><button data-theme="dark" type="button">Dark</button></div><p>Style</p><div class="review-actions"><button data-skin="figma" type="button">Figma</button><button data-skin="editorial" type="button">Editorial</button></div></div>
    <div class="workspace-card"><h2>Views and data</h2><p>Club activity is demo data. <span data-storage-note>Added clubs and activity stay in this browser.</span> Match review uses the bundled reconstruction.</p>
    <div class="review-actions"><a href="${mobile ? 'web.html' : 'mobile.html'}" data-other-layout>${mobile ? 'Desktop layout' : 'Mobile layout'}</a><a href="design-frames.html">Design gallery</a></div></div>
    <div class="workspace-card"><h2>Admin extra</h2><p>Open the additional Admin screens from the Figma file.</p>
    <div class="review-actions"><button type="button" data-admin-extra="applications">Requests</button><button type="button" data-admin-extra="help">Help</button><button type="button" data-admin-extra="profile">Profile</button><button type="button" data-admin-extra="alerts">Alerts</button><button type="button" data-admin-extra="admin-matches">All Matches</button></div></div>
    <div class="workspace-card"><h2>Session</h2><p data-session-line>Signed out</p>
    <div class="review-actions"><button type="button" data-signout>Sign out</button></div></div>
    <div class="workspace-card"><h2>Roles & Club Themes</h2><p>Switch between all Figma role workspaces, club branding, and Login & Onboarding.</p>
    <div class="review-actions" data-role-buttons></div><div class="review-actions" data-club-theme-buttons></div></div>`);

  const comparison = root('matches').querySelector('.match-comparison');
  const video = comparison.querySelector('[data-match-video]');
  const cameraVideo = comparison.querySelector('[data-camera-video]');
  const videoError = comparison.querySelector('[data-video-error]');
  const cameraError = comparison.querySelector('[data-camera-error]');
  const fullscreenButton = comparison.querySelector('.full-comparison');
  const playBoth = comparison.querySelector('[data-play-both]');
  const comparisonScrub = comparison.querySelector('[data-comparison-scrub]');
  let videoInitialized = false;
  let pendingSeek = false;
  function updateMatchTime() {
    comparison.querySelector('[data-match-time]').textContent = time(reviewMs);
    comparison.querySelector('[data-comparison-time]').textContent = `${time(reviewMs)} / ${time(match.duration)}`;
    comparisonScrub.value = reviewMs;
  }

  function syncRecording(force = false) {
    if (cameraVideo.readyState < 1) return;
    const target = Math.min(cameraVideo.duration, reviewMs / 1000);
    if ((force || !cameraVideo.seeking) && Math.abs(cameraVideo.currentTime - target) > (force ? .005 : .1)) cameraVideo.currentTime = target;
  }

  function playRecording() {
    if (video.paused || video.ended || video.seeking || video.readyState < 3 || cameraVideo.readyState < 2) return;
    syncRecording();
    void cameraVideo.play().catch(() => {});
  }
  function seekMatch(ms) {
    reviewMs = Math.max(0, Math.min(match.duration, ms));
    pendingSeek = video.readyState < 1 || Math.abs(video.currentTime * 1000 - reviewMs) >= 1;
    if (pendingSeek && video.readyState >= 1) video.currentTime = reviewMs / 1000;
    syncRecording(true);
    updateMatchTime();
  }
  video.addEventListener('loadedmetadata', () => seekMatch(reviewMs));
  video.addEventListener('seeked', () => {
    pendingSeek = false;
    syncRecording(true);
    playRecording();
  });
  video.addEventListener('seeking', () => {
    if (!pendingSeek) { reviewMs = Math.round(video.currentTime * 1000); updateMatchTime(); }
    cameraVideo.pause();
    syncRecording(true);
  });
  video.addEventListener('timeupdate', () => {
    if (!pendingSeek) { reviewMs = Math.round(video.currentTime * 1000); updateMatchTime(); }
    syncRecording();
  });
  video.addEventListener('play', () => { playBoth.textContent = 'Pause both'; });
  video.addEventListener('playing', playRecording);
  video.addEventListener('waiting', () => cameraVideo.pause());
  function pauseRecording() {
    cameraVideo.pause();
    playBoth.textContent = 'Play both';
  }
  video.addEventListener('pause', pauseRecording);
  video.addEventListener('ended', pauseRecording);
  video.addEventListener('ratechange', () => { cameraVideo.playbackRate = video.playbackRate; });
  video.addEventListener('error', () => { videoError.hidden = false; });
  cameraVideo.addEventListener('error', () => { cameraError.hidden = false; });
  cameraVideo.addEventListener('loadedmetadata', () => {
    cameraVideo.playbackRate = video.playbackRate;
    syncRecording(true);
  });
  cameraVideo.addEventListener('canplay', playRecording);
  comparisonScrub.addEventListener('input', () => seekMatch(Number(comparisonScrub.value)));
  playBoth.addEventListener('click', () => {
    if (!video.paused) { video.pause(); return; }
    if (video.ended) seekMatch(0);
    void video.play().catch(() => {});
  });

  function setRecording(camera) {
    const recording = recordings[camera];
    comparison.querySelector('[data-recording-title]').textContent = `${recording.title} reconstruction`;
    cameraVideo.setAttribute('aria-label', `Recorded ${recording.title.toLowerCase()} reconstruction`);
    for (const button of comparison.querySelectorAll('[data-camera]')) {
      button.setAttribute('aria-pressed', String(button.dataset.camera === camera));
    }
    const source = new URL(`media/${recording.file}`, location.href).href;
    if (cameraVideo.src !== source) {
      cameraError.hidden = true;
      cameraVideo.src = source;
    }
    syncRecording(true);
    updateMatchTime();
    window.dispatchEvent(new CustomEvent('replay-ui-camera', { detail: camera }));
  }

  function updateFullscreen() {
    const fullscreen = document.fullscreenElement === comparison || comparison.classList.contains('screen-expanded');
    fullscreenButton.setAttribute('aria-pressed', String(fullscreen));
    fullscreenButton.textContent = fullscreen ? 'Exit full screen' : 'Full screen';
  }

  fullscreenButton.addEventListener('click', async () => {
    if (document.fullscreenElement === comparison) await document.exitFullscreen();
    else if (comparison.classList.contains('screen-expanded')) comparison.classList.remove('screen-expanded');
    else {
      try { await comparison.requestFullscreen(); }
      catch { comparison.classList.add('screen-expanded'); }
    }
    updateFullscreen();
  });
  document.addEventListener('fullscreenchange', updateFullscreen);
  comparison.addEventListener('click', event => {
    const button = event.target.closest('button[data-camera]');
    if (button) setRecording(button.dataset.camera);
  });

  function setupHome() {
    const home = root('home');
    if (mobile) {
      home.querySelector('.mhero').innerHTML = `<span class="pill">SAMPLE</span><b>${frameTotal}</b><span>RECONSTRUCTED FRAMES</span>`;
      home.querySelector('.mtiles').innerHTML = `<div class="mtile"><b>${match.tracks}</b><span>TRACKS</span></div><div class="mtile b"><b>${observed}</b><span>BALL OBSERVED</span></div><div class="mtile g"><b data-club-count></b><span>DEMO CLUBS</span></div>`;
      home.querySelector('.mlabel span').textContent = 'MATCH REVIEW';
      home.querySelectorAll('.mrow').forEach(row => row.remove());
      home.querySelector('.mbody').insertAdjacentHTML('beforeend', `<button type="button" class="mrow" data-review-time="${moment.time}"><div class="t">Flagged carry</div><div class="s">Open the source clip</div><span class="mtag">${time(moment.time)}</span></button><button type="button" class="mrow y" data-page="analysis"><div class="t">Reconstruction coverage</div><div class="s">Explore ball samples by interval</div></button>`);
      return;
    }
    home.querySelector('.statcard').innerHTML = `<div class="r"><i class="bar"></i><b>1</b><span>SAMPLE MATCH</span></div><div class="r"><i class="bar red"></i><b>${match.moments.length}</b><span>FLAGGED EVENT</span></div><div class="r"><i class="bar blue"></i><b>${match.tracks}</b><span>PLAYER TRACKS</span></div><div class="r"><i class="bar green"></i><b data-club-count></b><span>DEMO CLUBS</span></div>`;
    home.querySelector('.ribbon').outerHTML = `<button type="button" class="ribbon" data-review-time="${moment.time}">REVIEW FLAGGED CARRY · ${time(moment.time)}</button>`;
    home.querySelector('.actionbar').innerHTML = `<div class="c"><i class="bar"></i><div><b>P${String(moment.actor).padStart(3, '0')}</b><span>Flagged track</span></div></div><div class="c"><i class="bar green"></i><div><b>P${String(moment.reference).padStart(3, '0')}</b><span>Reference passing option</span></div></div>`;
    const dots = home.querySelector('.dots');
    dots.replaceChildren(...match.positions.map(point => {
      const marker = document.createElement('i');
      marker.className = `${point.team === 'TEAM_A' ? 'y' : 'r'}${point.id === moment.reference ? ' sel' : ''}`;
      marker.style.left = `${point.x}%`;
      /* y grows towards the far touchline, which the broadcast shows at the top */
      marker.style.top = `${100 - point.y}%`;
      marker.textContent = point.id;
      marker.title = point.name;
      return marker;
    }));
    const rail = home.querySelector('.rail');
    rail.innerHTML = `<div class="sec">SAMPLE MATCH</div><div class="big home-action"><b>${time(match.duration)}</b></div><div class="hr"></div><div class="sec">BALL OBSERVATIONS</div><div class="big home-action"><b>${observed}</b></div><p class="coverage-detail">${genMatch ? `${observed} observed and ${inferred} predicted across ${frameTotal} source frames` : `Observed across ${frameTotal} source frames`}</p><button class="app-cta home-action" type="button" data-page="analysis">Inspect coverage</button><div class="hr"></div><div class="sec">REVIEW QUEUE</div><div class="feed"><button type="button" class="row" data-review-time="${moment.time}"><i class="bar red"></i><div><div class="m">Flagged carry</div><div class="s">Stage 11 decision analysis</div></div><span class="tc red">${time(moment.time)}</span></button></div>`;
  }

  function setupAnalysis() {
    const analysis = root('analysis');
    const chart = `<h3>${genSegments ? 'BALL TRACK BY CLIP TIME · TRACKER FLAGS' : 'BALL OBSERVATIONS BY CLIP TIME'}</h3><div class="minchart" role="group" aria-label="Ball observations by clip interval"></div><p class="coverage-detail" aria-live="polite"></p><button type="button" class="app-cta review-bucket">Review interval</button>`;
    const coverage = genMatch ? genMatch.coverage : Math.round(observed / frameTotal * 100);
    if (mobile) {
      analysis.querySelector('.mhero').outerHTML = `<div class="workspace-card home-action"><h2>${coverage}% observed</h2>${chart}</div>`;
      analysis.querySelector('.mtiles').innerHTML = `<div class="mtile g"><b>${observed}</b><span>OBSERVED</span></div><div class="mtile b"><b>${inferred}</b><span>INFERRED</span></div><div class="mtile"><b>${missing}</b><span>MISSING</span></div>`;
      analysis.querySelectorAll('.mrow').forEach(row => row.remove());
      analysis.querySelector('.mlabel span').textContent = 'TEAM ACTIVITY · DEMO';
      analysis.querySelector('.mbody').insertAdjacentHTML('beforeend', '<div class="panel mobile-hours"><div data-team-hours></div></div>');
    } else {
      const arCov = (window.ReplayI18n && window.ReplayI18n.lang) === 'ar';
      analysis.querySelector('.topfind').innerHTML = `<span class="tag red">${arCov ? 'تغطية المصدر' : 'SOURCE COVERAGE'}</span><div class="big">${coverage}%</div><p>${arCov ? `${observed} من ${frameTotal} إطار فيها موضع كرة مرصود، و${inferred} متوقعة.` : `${observed} of ${frameTotal} frames have an observed ball position, ${inferred} more predicted.`}</p>${chart}`;
      analysis.querySelector('.findings').innerHTML = `<div class="finding"><span class="n g">01</span><div><h4>Observed ball positions</h4><p>Linked to the source frame.</p></div><b class="g">${observed}</b></div><div class="finding"><span class="n b">02</span><div><h4>Inferred ball positions</h4><p>Estimated by reconstruction.</p></div><b class="b">${inferred}</b></div><div class="finding"><span class="n">03</span><div><h4>Missing ball positions</h4><p>No ball position in the reconstruction.</p></div><b>${missing}</b></div>`;
      analysis.querySelector('.panels').innerHTML = `<div class="panel cut"><h4>TEAM ACTIVITY · DEMO WORKSPACE</h4><div data-team-hours></div></div><div class="panel cut"><h4>FLAGGED EVENT</h4><p class="coverage-detail">Review the carry at ${time(moment.time)} and open the same moment in 3D.</p><button type="button" class="app-cta" data-review-time="${moment.time}">Review carry</button></div>`;
    }
    const graph = analysis.querySelector('.minchart');
    graph.replaceChildren(...segments.map((section, index) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'bucket';
      button.dataset.bucket = index;
      button.style.setProperty('--height', `${section.observed / section.frames * 80}%`);
      button.innerHTML = `<i></i><span>${section.start / 1000}–${section.end / 1000}</span>`;
      button.setAttribute('aria-label', `${section.start / 1000} to ${section.end / 1000} seconds: ${section.observed} observed frames`);
      return button;
    }));
    selectBucket(0);
  }

  function selectBucket(index) {
    selectedBucket = index;
    const section = segments[index];
    root('analysis').querySelector('.minchart').setAttribute('data-has-selection', '');
    root('analysis').querySelectorAll('[data-bucket]').forEach((button, position) => button.setAttribute('aria-pressed', String(position === index)));
    root('analysis').querySelector('.coverage-detail').textContent = genSegments
      ? `${time(section.start)}–${time(section.end)} · ${section.observed} tracker-flagged · ${section.inferred} predicted · ${section.frames - section.observed - section.inferred} missing`
      : `${time(section.start)}–${time(section.end)} · ${section.observed} observed · ${section.inferred} inferred · ${section.frames - section.observed - section.inferred} missing`;
  }

  function updateTeamTotals() {
    document.querySelectorAll('[data-club-count]').forEach(node => { node.textContent = teams.clubs.length; });
    const peak = Math.max(1, ...teams.clubs.map(teams.total));
    root('analysis').querySelector('[data-team-hours]').replaceChildren(...teams.clubs.map(club => {
      const row = document.createElement('button');
      row.type = 'button';
      row.className = 'row';
      row.dataset.showClub = club.id;
      row.innerHTML = '<span></span><i></i><b></b>';
      row.querySelector('span').textContent = club.name;
      row.querySelector('i').style.width = `${teams.total(club) / peak * 55}%`;
      row.querySelector('i').className = club.color;
      row.querySelector('b').textContent = teams.hours(teams.total(club));
      return row;
    }));
  }

  const roleStage = document.createElement('section');
  roleStage.id = 'role-stage';
  roleStage.className = `stage screen role-stage${mobile ? ' mstage' : ''}`;
  roleStage.hidden = true;
  document.querySelector('.site-pages').append(roleStage);

  const headerRight = document.querySelector('.site-header .right');
  const roleSelect = document.createElement('select');
  roleSelect.className = 'role-select';
  roleSelect.setAttribute('aria-label', 'Workspace role');
  if (rolesApi) {
    roleSelect.innerHTML = `${Object.entries(rolesApi.ROLES).map(([id, r]) => `<option value="${id}">${r.label}</option>`).join('')}<option value="login">Login & Onboarding</option>`;
    headerRight.prepend(roleSelect);
  }

  /* the role dashboards are a fixed 1441px artboard: fit them to the viewport
     so the rail carrying the numbers stays on screen at every width */
  function fitRoleStage() {
    const pitch = roleStage.querySelector(':scope > .pitch');
    if (!pitch) {
      roleStage.removeAttribute('data-fixed');
      roleStage.style.removeProperty('--fit');
      return;
    }
    roleStage.setAttribute('data-fixed', '');
    const available = document.documentElement.clientWidth || window.innerWidth;
    roleStage.style.setProperty('--fit', String(Math.min(1, available / 1441)));
  }
  window.addEventListener('resize', fitRoleStage);

  let toastTimer;
  function showToast(msg) {
    let el = document.querySelector('.ui-toast');
    if (!el) {
      el = document.createElement('div');
      el.className = 'ui-toast';
      el.setAttribute('role', 'status');
      document.body.append(el);
    }
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, 2400);
  }

  /* readable text on a club colour that comes from the database */
  function inkOn(hex) {
    const channel = at => { const c = parseInt(String(hex).slice(at, at + 2), 16) / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
    const light = 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
    return light > 0.18 ? '#0B1226' : '#FFFFFF';
  }

  /* the signed-in club's colours are painted over the skin as variables, so a
     second club gets a second theme without a line of CSS changing */
  function applyClubTheme(club) {
    const body = document.body;
    const old = document.getElementById('club-theme');
    if (!club || !club.primary) {
      delete body.dataset.club;
      delete body.dataset.clubAr;
      if (old) old.remove();
      return;
    }
    body.dataset.club = club.slug || club.id;
    const arabicView = Boolean(window.ReplayI18n && window.ReplayI18n.lang === 'ar');
    if (arabicView && club.nameAr) body.dataset.clubAr = '1'; else delete body.dataset.clubAr;
    /* the club's own pattern, drawn from the kit: a club should read as itself
       before a single number is read. Kept as gradients so it costs no request. */
    const CLUB_PATTERNS = {
      tottenham: 'repeating-linear-gradient(135deg, rgba(19,34,87,.055) 0 22px, rgba(0,0,0,0) 22px 96px)',
      'real-madrid': 'repeating-linear-gradient(90deg, rgba(168,135,76,.10) 0 1px, rgba(0,0,0,0) 1px 30px)',
      barcelona: 'repeating-linear-gradient(90deg, rgba(165,0,68,.045) 0 26px, rgba(0,77,152,.045) 26px 52px)',
    };
    const pattern = CLUB_PATTERNS[club.slug] || 'none';
    const el = old || document.createElement('style');
    el.id = 'club-theme';
    el.textContent = [
      `body[data-club].light{--nav-club-ink:${inkOn(club.primary)};--red:${club.primary};--accent:${club.primary};--yellow:${club.accent};--green:${club.support};--club-ar:${JSON.stringify((window.ReplayI18n && window.ReplayI18n.lang === 'ar') ? (club.nameAr || '') : '')};--club-motif:${club.motifLight ? `url('${new URL(club.motifLight, document.baseURI).href}')` : 'none'};--club-pattern:${pattern};--club-crest:${club.motifLight ? '""' : `'${(club.crest || '').replace(/'/g, '')}'`}}`,
      `body[data-club].dark{--nav-club-ink:${inkOn(club.primaryDark)};--red:${club.primaryDark};--accent:${club.primaryDark};--yellow:${club.accentDark};--green:${club.supportDark};--club-ar:${JSON.stringify((window.ReplayI18n && window.ReplayI18n.lang === 'ar') ? (club.nameAr || '') : '')};--club-motif:${club.motifDark ? `url('${new URL(club.motifDark, document.baseURI).href}')` : 'none'};--club-pattern:${pattern};--club-crest:${club.motifDark ? '""' : `'${(club.crest || '').replace(/'/g, '')}'`}}`,
    ].join('\n');
    if (!old) document.head.appendChild(el);
  }

  /* the club's Arabic name and crest are painted as CSS variables at render
     time, so switching language mid-session has to repaint them: without this
     the Arabic name stayed on a German or Turkish screen */
  window.addEventListener('replay-lang', () => {
    if (window.replayClub) { try { syncClubTheme(); } catch (err) { /* keep the page */ } }
    /* most of a screen's text is put together once, when it is built: the hero,
       the stat labels, the clip strip. Changing the language has to rebuild the
       screen, otherwise those lines stay in the language they were built in and
       one page ends up in two languages */
    try { go(activeRoute || 'home', 'replace'); } catch (err) { /* keep the page */ }
    refreshChromeText();
  });

  /* the header chrome is built once and its labels are translated where they
     stand, so a language change has to put the source words back: the demo chip
     and the role list otherwise keep whatever language they were built in */
  function refreshChromeText() {
    const chip = document.querySelector('.site-header .live');
    if (chip) chip.innerHTML = '<i></i>DEMO';
    /* "HOME" is two words in most languages: the page, and the venue of a match.
       The word list can only hold one, so the page word is set here and the
       venue keeps the word list's own */
    const NAV_HOME = { en: 'HOME', ar: '\u0627\u0644\u0631\u0626\u064a\u0633\u064a\u0629', fr: 'ACCUEIL', es: 'INICIO', pt: 'IN\u00cdCIO', de: 'START', it: 'HOME', tr: 'ANA SAYFA' };
    const lang = (window.ReplayI18n && window.ReplayI18n.lang) || 'en';
    document.querySelectorAll('.wnav nav [data-page="home"], .mtabs [data-page="home"]').forEach(homeLink => {
      const span = homeLink.querySelector('span');
      if (span) span.textContent = NAV_HOME[lang] || NAV_HOME.en;
      else homeLink.textContent = NAV_HOME[lang] || NAV_HOME.en;
    });
    if (rolesApi) {
      roleSelect.innerHTML = `${Object.entries(rolesApi.ROLES).map(([id, r]) => `<option value="${id}">${r.label}</option>`).join('')}<option value="login">Login & Onboarding</option>`;
      roleSelect.value = role;
    }
    window.ReplayI18n && window.ReplayI18n.apply && window.ReplayI18n.apply(document.body);
  }

  function syncClubTheme() {
    /* the club belongs to the session, not to the demo role preview: a signed-in
       club account keeps its colours through a refresh, a shared link and a
       switch to another role, instead of dropping to the default palette */
    const club = window.replayClub || null;
    const sessionClub = Boolean(club && sessionUser && sessionUser.role === 'club');
    const wantClub = palette !== 'replay';
    applyClubTheme(wantClub && (sessionClub || role === 'club') ? club : null);
    if (rolesApi && rolesApi.ROLES.club) {
      rolesApi.ROLES.club.badge = (club && club.crest) ? club.crest : 'CL';
    }
  }

  /* the phone header carries one control instead of a row of links: it opens
     the same destinations as a drawer, in the same type as the rest of the app */
  function ensureNavToggle() {
    const header = document.querySelector('.site-header.wnav');
    if (!header || header.querySelector('[data-nav-toggle]')) return;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'nav-toggle';
    btn.setAttribute('data-nav-toggle', '');
    btn.setAttribute('aria-label', 'Menu');
    btn.setAttribute('aria-expanded', 'false');
    btn.innerHTML = '<i></i><i></i><i></i>';
    header.insertBefore(btn, header.querySelector('.right') || null);
    btn.addEventListener('click', () => {
      const open = document.body.classList.toggle('nav-open');
      btn.setAttribute('aria-expanded', String(open));
    });
    document.addEventListener('keydown', (ev) => {
      if (ev.key === 'Escape' && document.body.classList.contains('nav-open')) {
        document.body.classList.remove('nav-open');
        btn.setAttribute('aria-expanded', 'false');
      }
    });
    document.addEventListener('click', (ev) => {
      if (!document.body.classList.contains('nav-open')) return;
      const link = ev.target.closest && ev.target.closest('.site-header.wnav nav a');
      if (link || (ev.target.closest && ev.target.closest('.nav-backdrop'))) {
        document.body.classList.remove('nav-open');
        btn.setAttribute('aria-expanded', 'false');
      }
    });
  }

  function renderNavForRole() {
    if (!rolesApi) return;
    syncClubTheme();
    ensureNavToggle();
    const isAuth = role === 'login';
    const navEl = document.querySelector('.wnav nav, .mtabs');
    if (navEl) navEl.hidden = isAuth;
    roleSelect.hidden = isAuth;
    /* the demo chip and the workspace avatar belong to a signed-in session:
       the chip is a header child, not part of .right, so hide by body flag */
    document.body.dataset.auth = isAuth ? '1' : '';
    headerRight.hidden = isAuth;
    roleSelect.value = role;
    const sessionLine = root('more') && root('more').querySelector('[data-session-line]');
    if (sessionLine) {
      sessionLine.textContent = sessionUser
        ? `Signed in as ${sessionUser.name} · ${sessionUser.email} · ${sessionUser.role}`
        : 'Signed out';
    }
    if (isAuth) {
      /* signing out drops the coach's name and face with the session */
      if (window.ReplayCoachIdentity) window.ReplayCoachIdentity.syncHeader({ role: 'login' });
      return;
    }
    const cfg = rolesApi.ROLES[role];
    const avatarEl = document.querySelector('.site-header .avatar');
    if (avatarEl) avatarEl.textContent = cfg.badge;
    if (navEl) {
      navEl.dataset.count = String(cfg.nav.length);
      navEl.innerHTML = cfg.nav.map(item =>
        mobile
          ? `<a href="#${item.id}" data-page="${item.id}"><span>${item.label}</span></a>`
          : `<a href="#${item.id}" data-page="${item.id}">${item.label}</a>`
      ).join('');
      if (role === 'admin' && store) {
        const requests = navEl.querySelector('[data-page="applications"]');
        if (requests) requests.insertAdjacentHTML('beforeend', `<i class="nav-badge">${store.pendingCount()}</i>`);
      }
    }
    /* the coach workspace greets its coach by name, with his photo where
       API-Football has one: painted from cache first, refreshed in the background */
    if (window.ReplayCoachIdentity) {
      window.ReplayCoachIdentity.syncHeader({ role, club: window.replayClub || null });
    }
  }

  function syncRoleButtons() {
    if (!rolesApi) return;
    const roleBox = root('more').querySelector('[data-role-buttons]');
    const ctBox = root('more').querySelector('[data-club-theme-buttons]');
    if (roleBox) {
      roleBox.innerHTML = `${Object.entries(rolesApi.ROLES).map(([id, r]) => `<button type="button" data-switch-role="${id}" aria-pressed="${role === id}">${r.label}</button>`).join('')}<button type="button" data-open-auth="login">Login & Onboarding</button>`;
    }
    if (ctBox) {
      if (window.replayClub) { ctBox.innerHTML = ''; ctBox.hidden = true; return; }
      ctBox.innerHTML = Object.entries(rolesApi.CLUB_THEMES).map(([id, ct]) => `<button type="button" data-club-theme="${id}" aria-pressed="${clubTheme === id}">${ct.label}</button>`).join('');
    }
  }

  function buildQuery() {
    /* read the address bar as it is now: a cache-buster and the match the
       viewer has open belong to that visit, not to every screen after it */
    const params = new URLSearchParams(location.search);
    params.delete('match');
    params.delete('cb');
    if (theme === 'dark') params.set('theme', 'dark');
    else params.delete('theme');
    if (role !== 'admin') params.set('role', role);
    else params.delete('role');
    if (clubTheme !== 'default') params.set('clubTheme', clubTheme);
    else params.delete('clubTheme');
    const str = params.toString();
    return str ? `?${str}` : '';
  }

  const screens = [...document.querySelectorAll('.screen')];
  let activeRoute;
  function applyTheme() {
    document.body.className = theme;
    document.body.dataset.clubTheme = clubTheme;
    const wordmark = theme === 'dark' ? 'replay-wordmark-white.png' : 'replay-wordmark-navy.svg';
    document.querySelectorAll('.logo').forEach(logo => { logo.src = `img/${wordmark}`; });
    document.querySelectorAll('[data-theme]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.theme === theme)));
    if (rolesApi && !mobile && !window.replayClub) {
      const ct = rolesApi.CLUB_THEMES[clubTheme] || rolesApi.CLUB_THEMES.default;
      const h1 = root('home').querySelector('.hero-title h1');
      if (h1) h1.innerHTML = `${ct.headline} <br/><em>${ct.em}</em>`;
    }
    root('more').querySelector('[data-other-layout]').search = buildQuery();
    syncRoleButtons();
  }

  /* the route the page was opened on: a link that names a screen must land on
     that screen once the session has told us the role */
  const BOOT_ROUTE = location.hash.slice(1);
  let authInit = BOOT_ROUTE;
  if (['login', 'apply', 'splash1', 'splash2', 'splash3'].includes(authInit)) authScreen = authInit;

  function go(route, update = 'push') {
    /* the match page is opened over a screen; moving to another screen ends it,
       so a stale overlay never sits on top of a page it does not belong to */
    if (activeRoute && activeRoute !== route && window.ReplayFixtures && window.ReplayFixtures.closeMatchView) {
      window.ReplayFixtures.closeMatchView({ silent: true });
    }
    /* the access queue is the one screen backed by live rows: refetch it when
       it is opened, then re-render once so the list is never stale */
    if (store && role === 'admin' && route === 'applications' && !store.isFresh()) {
      store.refreshApplications().then(() => {
        if (role === 'admin') go('applications', 'replace');
      }).catch(() => {});
    }
    if (rolesApi && role === 'login') {
      renderNavForRole();
      for (const screen of screens) screen.hidden = screen !== roleStage;
      roleStage.innerHTML = rolesApi.renderAuthScreen(authScreen);
      /* the account request's country -> league -> club list is data, mounted
         here so the desktop and the phone shell both get it */
      if (window.ReplayClubDirectory) window.ReplayClubDirectory.mount(roleStage);
      /* the pitch beside the request form plays a short loop of the idea itself */
      if (window.ReplayAuthPitch) window.ReplayAuthPitch.mount(roleStage);
      const wanted = `${buildQuery()}#${authScreen}`;
      if (location.search + location.hash !== wanted) history[`${update}State`](null, '', location.pathname + wanted);
      window.dispatchEvent(new CustomEvent('replay-ui-route', { detail: 'login' }));
      return;
    }

    const activeCfg = rolesApi ? rolesApi.ROLES[role] : null;
    const validRoutes = activeCfg ? activeCfg.nav.map(n => n.id) : routes;
    const isAdminExtra = role === 'admin' && rolesApi && Boolean(rolesApi.ADMIN_EXTRA[route]);
    const asked = route;
    if (!isAdminExtra && !validRoutes.includes(route) && !subRoutes[route]) route = validRoutes[0];
    /* an unknown or foreign deep link shows home and the address bar is
       rewritten to match, so a copied URL never lies about the screen */
    if (asked !== route) {
      const wanted = `${buildQuery()}#${route}`;
      if (location.search + location.hash !== wanted) history.replaceState(null, '', location.pathname + wanted);
    }

    renderNavForRole();
    for (const link of document.querySelectorAll('.wnav nav [data-page], .mtabs [data-page]')) {
      const targetPage = isAdminExtra ? (route === 'applications' ? 'applications' : 'more') : (subRoutes[route] || route);
      const active = link.dataset.page === targetPage;
      link.classList.toggle('on', active);
      if (active) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }

    if (isAdminExtra) {
      for (const screen of screens) screen.hidden = screen !== roleStage;
      roleStage.innerHTML = rolesApi.ADMIN_EXTRA[route]();
      fitRoleStage();
    } else if (role !== 'admin' && rolesApi) {
      for (const screen of screens) screen.hidden = screen !== roleStage;
      const rendered = rolesApi.ROLE_SCREENS[role](clubTheme)[route];
      roleStage.innerHTML = typeof rendered === 'function' ? rendered(theme) : rendered;
      /* the analysis screen is the lab: it reads the generated run data and
         paints from it, so it is mounted rather than printed */
      if (route === 'analysis' && window.ReplayAnalysisLab) {
        roleStage.innerHTML = window.ReplayAnalysisLab.render();
        window.ReplayAnalysisLab.paint(roleStage);
      }
      fitRoleStage();
      /* the fixture strip fills itself in the background; the screen is already usable */
      if (window.ReplayFixtures) window.ReplayFixtures.hydrate(roleStage);
      /* the coach opens on his next match and his league table, above the rest */
      if (window.ReplayCoachHome) window.ReplayCoachHome.mount(roleStage, role, route);
      /* every screen change lands on the shared spring, so a route or tab switch
         feels like the sheets and the cards rather than a hard cut */
      if (window.ReplayMotion) window.ReplayMotion.screen(roleStage);
    } else {
      for (const screen of screens) screen.hidden = screen !== root(route);
    }

    if (role === 'admin' && route === 'matches') {
      if (!videoInitialized) {
        videoInitialized = true;
        video.src = 'media/sample_match_source.mp4';
        setRecording('tactical');
      }
      updateMatchTime();
    } else {
      video.pause();
      cameraVideo.pause();
      comparison.classList.remove('screen-expanded');
      updateFullscreen();
    }
    const wanted = `${buildQuery()}#${route}`;
    if (location.search + location.hash !== wanted) history[`${update}State`](null, '', location.pathname + wanted);
    if (activeRoute !== route) window.scrollTo(0, 0);
    activeRoute = route;
    if (document.body.classList.contains('nav-open')) {
      document.body.classList.remove('nav-open');
      const t = document.querySelector('[data-nav-toggle]');
      if (t) t.setAttribute('aria-expanded', 'false');
    }
    paintLanguage();
    paintSettings();
    window.dispatchEvent(new CustomEvent('replay-ui-route', { detail: route }));
  }

  function langIsAr() { return (window.ReplayI18n && window.ReplayI18n.lang) === 'ar'; }

  /* the rail marks the section on screen the way the app marks an active tab */
  function goToSection(id) {
    const panel = document.getElementById('fx-sec-' + id);
    if (panel && panel.scrollIntoView) panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    document.querySelectorAll('[data-set-section]').forEach((b) => {
      const on = b.dataset.setSection === id;
      b.classList.toggle('is-on', on);
      b.setAttribute('aria-current', on ? 'true' : 'false');
    });
  }

  function dataNote(text, bad) {
    const el = document.querySelector('[data-data-note]');
    if (!el) return;
    el.textContent = text;
    el.classList.toggle('is-bad', Boolean(bad));
  }

  async function runDataRefresh() {
    const ar = langIsAr();
    if (!navigator.onLine) { dataNote(ar ? 'لا يوجد اتصال. البيانات المحفوظة زي ما هي.' : 'No connection. The stored fixtures are unchanged.', true); return; }
    dataNote(ar ? 'جارٍ التحديث…' : 'Refreshing…', false);
    try {
      if (window.ReplayData && window.ReplayData.refresh) await window.ReplayData.refresh();
      dataNote(ar ? 'تم التحديث.' : 'Updated.', false);
    } catch (err) {
      dataNote(ar ? 'تعذّر التحديث. البيانات المحفوظة زي ما هي.' : 'Could not refresh. The stored fixtures are unchanged.', true);
    }
    paintSettings();
  }

  function runDataClear() {
    const ar = langIsAr();
    if (window.ReplayData && window.ReplayData.clear) window.ReplayData.clear();
    dataNote(ar ? 'تم مسح المباريات المحفوظة على هذا الجهاز.' : 'The fixtures stored on this device are cleared.', false);
    paintSettings();
  }

  function paintSettings() {
    /* the settings screen lives inside the role stage, not in a root screen of
       its own, so it is found by its own element */
    const box = document.querySelector('.fx-set');
    if (!box) return;
    const club = window.replayClub || null;
    const clubEl = box.querySelector('[data-set-club]');
    const accountEl = box.querySelector('[data-set-account]');
    if (clubEl && club && club.name) clubEl.textContent = club.name;
    if (accountEl) {
      const arNow = (window.ReplayI18n && window.ReplayI18n.lang) === 'ar';
      const roleWord = sessionUser && arNow
        ? ({ club: '\u0646\u0627\u062f\u064d', admin: '\u0623\u062f\u0645\u0646', coach: '\u0645\u062f\u0631\u0628', player: '\u0644\u0627\u0639\u0628', support: '\u062f\u0639\u0645', maint: '\u0635\u064a\u0627\u0646\u0629' }[sessionUser.role] || sessionUser.role)
        : (sessionUser ? sessionUser.role : '');
      accountEl.textContent = sessionUser ? `${sessionUser.email} \u00b7 ${roleWord}` : '';
    }
    box.querySelectorAll('[data-pref-palette]').forEach((b) => {
      const on = b.dataset.prefPalette === palette;
      b.classList.toggle('is-on', on);
      b.setAttribute('aria-pressed', String(on));
    });
    box.querySelectorAll('[data-pref-scale]').forEach((b) => {
      const on = b.dataset.prefScale === textScale;
      b.classList.toggle('is-on', on);
      b.setAttribute('aria-pressed', String(on));
    });
    [['[data-pref-tz]', 'prefTz', tzPref], ['[data-pref-landing]', 'prefLanding', landingPref], ['[data-pref-motion]', 'prefMotion', motionPref]]
      .forEach(([sel, key, val]) => box.querySelectorAll(sel).forEach((b) => {
        const on = b.dataset[key] === val;
        b.classList.toggle('is-on', on);
        b.setAttribute('aria-pressed', String(on));
      }));
    const tzNote = box.querySelector('[data-tz-note]');
    if (tzNote) {
      const zone = (window.ReplayFixtures && window.ReplayFixtures.zoneLabel) ? window.ReplayFixtures.zoneLabel() : '';
      const arTz = langIsAr();
      tzNote.textContent = zone
        ? (tzPref === 'club'
          ? (arTz ? `المباريات معروضة بتوقيت ${zone}، وهو توقيت النادي` : `Fixtures are shown in ${zone}, the club's own time zone`)
          : (arTz ? `المباريات معروضة بتوقيت ${zone}` : `Fixtures are shown in ${zone}`))
        : '';
    }
    const updated = box.querySelector('[data-data-updated]');
    if (updated) {
      const stamp = window.ReplayData && window.ReplayData.lastUpdated ? window.ReplayData.lastUpdated() : null;
      updated.textContent = stamp
        ? new Date(stamp).toLocaleString(langIsAr() ? 'ar-EG' : 'en-GB', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })
        : (langIsAr() ? 'لم يُقرأ بعد على هذا الجهاز' : 'Not read yet on this device');
    }
    const lang = (window.ReplayI18n && window.ReplayI18n.lang) || 'en';
    box.querySelectorAll('[data-set-lang]').forEach((b) => {
      const on = b.dataset.setLang === lang;
      b.classList.toggle('is-on', on);
      b.setAttribute('aria-pressed', String(on));
    });
  }

  function setPalette(next) {
    palette = next === 'replay' ? 'replay' : 'club';
    if (store && store.setPrefs) store.setPrefs({ palette });
    syncClubTheme();
    paintSettings();
  }

  /* the workspace is drawn in px, so the size step scales the root itself and
     every heading, table, pitch label and the nav follow it together */
  function applyTextScale() {
    const root = document.documentElement;
    if (textScale === 'small' || textScale === 'large') root.setAttribute('data-uitext', textScale);
    else root.removeAttribute('data-uitext');
  }
  function setTextScale(next) {
    textScale = (next === 'small' || next === 'large') ? next : 'default';
    if (store && store.setPrefs) store.setPrefs({ textScale });
    applyTextScale();
    paintSettings();
  }

  /* the other three preferences: the zone kick-offs are shown in, the screen
     the workspace opens on, and whether motion runs at all */
  function applyMotion() {
    const root = document.documentElement;
    if (motionPref === 'off') root.setAttribute('data-motion', 'off');
    else root.removeAttribute('data-motion');
  }
  function setTz(next) {
    tzPref = next === 'club' ? 'club' : 'cairo';
    if (store && store.setPrefs) store.setPrefs({ timezone: tzPref });
    paintSettings();
    if (window.ReplayFixtures && window.ReplayFixtures.repaint) window.ReplayFixtures.repaint();
  }
  function setLanding(next) {
    landingPref = next === 'matches' ? 'matches' : 'home';
    if (store && store.setPrefs) store.setPrefs({ landing: landingPref });
    paintSettings();
  }
  function setMotion(next) {
    motionPref = next === 'off' ? 'off' : 'on';
    if (store && store.setPrefs) store.setPrefs({ reduceMotion: motionPref === 'off' });
    applyMotion();
    paintSettings();
  }

  /* what the fixture layer reads: the zone and the rest of the saved prefs */
  window.ReplayPrefs = () => ({ palette, textScale, timezone: tzPref, landing: landingPref, reduceMotion: motionPref === 'off' });

  function readPrefs() {
    try {
      const saved = store.getPrefs ? store.getPrefs() : {};
      palette = saved.palette === 'replay' ? 'replay' : 'club';
      textScale = (saved.textScale === 'small' || saved.textScale === 'large') ? saved.textScale : 'default';
      tzPref = saved.timezone === 'club' ? 'club' : 'cairo';
      landingPref = saved.landing === 'matches' ? 'matches' : 'home';
      motionPref = saved.reduceMotion ? 'off' : 'on';
    } catch (err) { palette = 'club'; }
    applyTextScale();
    applyMotion();
  }

  /* ---------- interface language ---------- */
  function paintLanguage() {
    const i18n = window.ReplayI18n;
    if (!i18n) return;
    i18n.apply(document.body);
    syncLangButton();
  }

  function syncLangButton() {
    const i18n = window.ReplayI18n;
    const btn = document.getElementById('lang-toggle');
    if (!btn || !i18n) return;
    const arabic = i18n.lang === 'ar';
    btn.textContent = arabic ? 'EN' : '\u0627\u0644\u0639\u0631\u0628\u064a\u0629';
    btn.setAttribute('lang', arabic ? 'en' : 'ar');
    btn.setAttribute('data-no-i18n', '1');
  }

  function setLanguage(next) {
    const i18n = window.ReplayI18n;
    if (!i18n) return;
    i18n.setLang(next);
    if (store && store.setLanguage) store.setLanguage(next).catch(() => {});
    syncLangButton();
    go(activeRoute || 'home', 'replace');
  }

  /* Settings replaces the language button in the bar; the old button is kept
     hidden by the panel itself so the route that used it still works */
  function mountSettings() {
    if (window.ReplaySettings) window.ReplaySettings.mount();
  }

  function mountLangToggle() {
    if (document.getElementById('lang-toggle')) return;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.id = 'lang-toggle';
    btn.className = 'lang-toggle';
    btn.addEventListener('click', () => {
      const i18n = window.ReplayI18n;
      setLanguage(i18n && i18n.lang === 'ar' ? 'en' : 'ar');
    });
    const host = document.querySelector('.site-header .right') || document.querySelector('.mtop');
    if (host) host.insertBefore(btn, host.firstChild);
    syncLangButton();
  }

  function openReview(ms) {
    role = 'admin';
    seekMatch(ms);
    go('matches');
    window.dispatchEvent(new CustomEvent('replay-ui-review', { detail: ms }));
  }

  roleSelect.addEventListener('change', () => {
    role = roleSelect.value;
    if (role === 'login') authScreen = 'login';
    renderNavForRole();
    go(role === 'login' ? 'login' : 'home');
  });

  const ROLE_FOR = { admin: 'admin', club: 'club', coach: 'coach', analyst: 'coach' };
  const AUTH_ERRORS = {
    bad_credentials: 'Email or password is wrong.',
    pending: 'Your request is still under review.',
    rejected: 'This request was not approved.',
    missing_fields: 'Fill in every field.',
    bad_email: 'That email does not look right.',
    short_password: 'Use at least 6 characters.',
    email_taken: 'That email already has an account. Sign in instead.',
    already_pending: 'That email already has a request waiting.',
  };

  function authError(message) {
    const box = document.querySelector('.auth-stage [data-auth-error]');
    if (!box) return;
    box.textContent = message || '';
    box.hidden = !message;
  }

  async function enterWorkspace(user) {
    sessionUser = user;
    /* signing in on the page must load the club row too, exactly like a
       restored session does, or the shell falls back to the neutral theme */
    try { window.replayClub = await store.currentClub(); } catch (err) { window.replayClub = null; }
    try { if (window.ReplayI18n && store.language) window.ReplayI18n.setLang(store.language()); } catch (err) {}
    role = ROLE_FOR[user.role] || 'club';
    readPrefs();
    authScreen = 'login';
    renderNavForRole();
    go(landingPref);
    showToast(`Signed in as ${user.name}`);
  }

  /* five minutes with no interaction, then the sign-in screen */
  function startIdle() {
    if (!window.ReplayIdle) return;
    window.ReplayIdle.start(() => {
      const signOut = async () => {
        try { if (store && sessionUser) await store.signOut(); } catch { /* still leave */ }
        try { localStorage.removeItem('replay.entry'); } catch { /* nothing stored */ }
        leaveWorkspace();
      };
      signOut();
    });
  }

  function leaveWorkspace(message) {
    if (window.ReplayFixtures && window.ReplayFixtures.closeMatchView) window.ReplayFixtures.closeMatchView({ silent: true });
    sessionUser = null;
    window.replayClub = null;
    role = 'login';
    authScreen = 'login';
    renderNavForRole();
    go('login');
    if (message) showToast(message);
  }

  document.addEventListener('submit', async event => {
    if (!store) return;
    /* change password, from inside Settings: it stays on the screen and says
       what happened, in the reader's own language */
    if (event.target.matches('[data-change-password]')) {
      event.preventDefault();
      const form = event.target;
      const note = document.querySelector('[data-pass-note]');
      const ar = langIsAr();
      const say = (text, bad) => { if (note) { note.hidden = false; note.textContent = text; note.classList.toggle('is-bad', Boolean(bad)); } };
      if (form.dataset.busy) return;
      const next = (form.querySelector('input[name=newpass]') || {}).value || '';
      if (next.length < 6) { say(ar ? 'كلمة المرور لازم ٦ أحرف على الأقل.' : 'The new password needs at least 6 characters.', true); return; }
      form.dataset.busy = '1';
      try {
        if (!store.changePassword) throw new Error('unsupported');
        await store.changePassword(next);
        form.reset();
        say(ar ? 'تم تغيير كلمة المرور.' : 'Password changed.', false);
      } catch (err) {
        say(ar ? 'تعذّر تغيير كلمة المرور.' : 'Could not change the password.', true);
      }
      delete form.dataset.busy;
      return;
    }
    if (event.target.matches('[data-auth-login]')) {
      event.preventDefault();
      const form = event.target;
      if (form.dataset.busy) return;
      form.dataset.busy = '1';
      authError('');
      try {
        const data = new FormData(form);
        const result = await store.signIn(data.get('email'), data.get('password'));
        if (!result.ok) { authError(AUTH_ERRORS[result.reason] || 'Could not sign in.'); return; }
        await store.refreshApplications();
        enterWorkspace(result.user);
      } catch (err) {
        authError('Could not reach the server. Try again.');
      } finally {
        delete form.dataset.busy;
      }
      return;
    }
    if (event.target.matches('[data-auth-apply]')) {
      event.preventDefault();
      const form = event.target;
      if (form.dataset.busy) return;
      form.dataset.busy = '1';
      authError('');
      try {
        const data = new FormData(form);
        const result = await store.submitApplication({
          name: data.get('name'),
          club: data.get('club'),
          role: data.get('role'),
          email: data.get('email'),
          password: data.get('password'),
          reason: data.get('reason'),
        });
        if (!result.ok) { authError(AUTH_ERRORS[result.reason] || 'Could not send the request.'); return; }
        authScreen = 'apply-done';
        go('login');
      } catch (err) {
        authError('Could not reach the server. Try again.');
      } finally {
        delete form.dataset.busy;
      }
      return;
    }
  });

  document.addEventListener('click', async event => {
    const approveBtn = event.target.closest('[data-app-approve]');
    const rejectBtn = event.target.closest('[data-app-reject]');
    const signOutBtn = event.target.closest('[data-signout]');
    const prefBtn = event.target.closest('[data-pref-palette]');
    const scaleBtn = event.target.closest('[data-pref-scale]');
    const tzBtn = event.target.closest('[data-pref-tz]');
    const landingBtn = event.target.closest('[data-pref-landing]');
    const motionBtn = event.target.closest('[data-pref-motion]');
    const refreshBtn = event.target.closest('[data-data-refresh]');
    const clearBtn = event.target.closest('[data-data-clear]');
    const setSection = event.target.closest('[data-set-section]');
    const langBtn = event.target.closest('[data-set-lang]');
    const page = event.target.closest('[data-page]');
    const themeButton = event.target.closest('button[data-theme]');
    const skinButton = event.target.closest('button[data-skin]');
    const review = event.target.closest('[data-review-time]');
    const bucket = event.target.closest('[data-bucket]');
    const club = event.target.closest('[data-show-club]');
    const switchRole = event.target.closest('[data-switch-role]');
    /* the body carries data-club-theme, so an unscoped selector matched every
       click in the app and swallowed it before the real handler ran */
    const ctBtn = event.target.closest('button[data-club-theme]');
    const adminExtraBtn = event.target.closest('[data-admin-extra]');
    const roleRouteBtn = event.target.closest('[data-role-route]');
    const openAuthBtn = event.target.closest('[data-open-auth]');
    const exitAuthBtn = event.target.closest('[data-exit-auth]');
    const splitItem = event.target.closest('[data-split-item]');
    const toggleSent = event.target.closest('[data-toggle-sent]');
    const toggleRead = event.target.closest('[data-toggle-read]');
    const toastBtn = event.target.closest('[data-role-toast]');

    if (approveBtn) {
      approveBtn.disabled = true;
      let result;
      try { result = await store.approveApplication(approveBtn.dataset.appApprove); }
      catch (err) { result = { ok: false }; }
      approveBtn.disabled = false;
      go('applications');
      showToast(result.ok ? `Account opened for ${result.user.name}` : 'That request was already decided');
    }
    else if (rejectBtn) {
      rejectBtn.disabled = true;
      let result;
      try { result = await store.rejectApplication(rejectBtn.dataset.appReject); }
      catch (err) { result = { ok: false }; }
      rejectBtn.disabled = false;
      go('applications');
      showToast(result.ok ? 'Request rejected' : 'That request was already decided');
    }
    else if (prefBtn) { setPalette(prefBtn.dataset.prefPalette); }
    else if (scaleBtn) { setTextScale(scaleBtn.dataset.prefScale); }
    else if (tzBtn) { setTz(tzBtn.dataset.prefTz); }
    else if (landingBtn) { setLanding(landingBtn.dataset.prefLanding); }
    else if (motionBtn) { setMotion(motionBtn.dataset.prefMotion); }
    else if (refreshBtn) { runDataRefresh(); }
    else if (clearBtn) { runDataClear(); }
    else if (setSection) { goToSection(setSection.dataset.setSection); }
    else if (langBtn) { setLanguage(langBtn.dataset.setLang); }
    else if (signOutBtn) { await store.signOut(); leaveWorkspace('Signed out'); }
    else if (page) { event.preventDefault(); go(page.dataset.page); }
    else if (skinButton) { window.replaySkin.set(skinButton.dataset.skin); }
    else if (themeButton) { theme = themeButton.dataset.theme; applyTheme(); go(location.hash.slice(1), 'replace'); }
    else if (switchRole) { role = switchRole.dataset.switchRole; renderNavForRole(); go('home'); }
    else if (ctBtn) { clubTheme = ctBtn.dataset.clubTheme; applyTheme(); go(location.hash.slice(1), 'replace'); }
    else if (adminExtraBtn) { role = 'admin'; go(adminExtraBtn.dataset.adminExtra); }
    else if (roleRouteBtn) { role = 'admin'; go(roleRouteBtn.dataset.roleRoute); }
    else if (openAuthBtn) { role = 'login'; authScreen = openAuthBtn.dataset.openAuth; renderNavForRole(); go(authScreen); }
    else if (exitAuthBtn) { role = 'admin'; renderNavForRole(); go('home'); }
    else if (splitItem) {
      const list = splitItem.closest('[data-split-list]');
      const detail = list.closest('.role-split').querySelector('[data-split-detail]');
      list.querySelectorAll('[data-split-item]').forEach(btn => btn.classList.toggle('on', btn === splitItem));
      detail.querySelector('[data-d-name]').textContent = splitItem.querySelector('strong').textContent.toUpperCase();
      detail.querySelector('[data-d-metric]').textContent = splitItem.querySelector('b').textContent;
      detail.querySelector('[data-d-note]').textContent = splitItem.querySelector('small').textContent;
    }
    else if (toggleSent) {
      const sent = toggleSent.textContent.trim() === 'SENT';
      toggleSent.textContent = sent ? 'SEND' : 'SENT';
      showToast(sent ? 'Clip returned to queue' : 'Marked as sent. No headset is connected in this demo.');
    }
    else if (toggleRead) {
      const isRead = toggleRead.textContent.trim() === 'READ';
      toggleRead.textContent = isRead ? 'UNREAD' : 'READ';
    }
    else if (toastBtn) { event.preventDefault(); showToast(langIsAr() ? 'هذا الزر جزء من التصميم ولم يُربط بعد.' : 'This button is part of the design and is not connected yet.'); }
    else if (review) openReview(Number(review.dataset.reviewTime));
    else if (bucket) selectBucket(Number(bucket.dataset.bucket));
    else if (event.target.closest('.review-bucket')) openReview(match.segments[selectedBucket].start);
    else if (club) { teams.select(club.dataset.showClub); go('teams'); }
  });

  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && comparison.classList.contains('screen-expanded')) {
      comparison.classList.remove('screen-expanded');
      updateFullscreen();
    }
    if (event.key.toLowerCase() !== 't' || event.ctrlKey || event.metaKey || event.altKey || event.target.closest('input, textarea, select, dialog, [contenteditable]')) return;
    theme = theme === 'dark' ? 'light' : 'dark';
    applyTheme();
    go(location.hash.slice(1), 'replace');
    paintLanguage();
  });
  window.addEventListener('hashchange', () => go(location.hash.slice(1), 'replace'));
  window.addEventListener('replay-teams-change', updateTeamTotals);
  function boot() {
    const queryLang = new URLSearchParams(location.search).get('lang');
    if (queryLang && window.ReplayI18n) window.ReplayI18n.setLang(queryLang);
    mountLangToggle();
    mountSettings();
    setupHome();
    setupAnalysis();
    updateTeamTotals();
    document.querySelectorAll('.live').forEach(label => { label.textContent = 'DEMO'; });
    document.querySelectorAll('.statusbar').forEach(bar => { bar.innerHTML = '<span class="match">RE:PLAY · DEMO WORKSPACE</span><span class="right">Supabase</span>'; });
    applyTheme();
    go(BOOT_ROUTE || 'home', 'replace');
    if (BOOT_ROUTE && location.hash.slice(1) !== BOOT_ROUTE) go(BOOT_ROUTE, 'replace');
    /* ?match=<id> without a hash used to land on home and open nothing: the
       shared link has to land on the match itself */
    if (window.ReplayFixtures && window.ReplayFixtures.hasMatchParam && window.ReplayFixtures.hasMatchParam() && role !== 'login' && role !== 'admin' && location.hash.slice(1) !== 'matches') {
      go('matches');
    }
    startIdle();
  }

  /* what assets/backend.js and assets/skin.js need when the local server runs */
  window.ReplayUIB = {
    mobile, root, go, seekMatch, setRecording, showToast, video, comparison,
    bootRoute: BOOT_ROUTE,
    get route() { return activeRoute; },
    get role() { return role; },
    get user() { return sessionUser; },
    get timeMs() { return reviewMs; },
    enterLocal() { role = 'admin'; renderNavForRole(); go('home'); },
  };

  if (store && store.ready) {
    store.ready.then(async () => {
      const user = store.currentUser();
      let clubErr = null;
      if (user) {
        sessionUser = user;
        try { window.replayClub = await store.currentClub(); } catch (err) { clubErr = 'club:' + err.message; window.replayClub = null; }
        try { if (window.ReplayI18n && store.language) window.ReplayI18n.setLang(store.language()); } catch (err) { clubErr = (clubErr || '') + ' lang:' + err.message; }
        readPrefs();
        role = ROLE_FOR[user.role] || 'club';
        if (role === 'admin') { try { await store.refreshApplications(); } catch (err) { /* queue stays empty */ } }
      }
      boot();
    }).catch(() => boot());
  } else {
    boot();
  }
})();
