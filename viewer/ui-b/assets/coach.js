// Coach workspace: Coach Home, Coach Analysis, Coach Player, and the player app home.
// Plain markup and vanilla JS in the same shape as the rest of UI B. Every screen
// reads from window.replayCoach in match-data.js so the numbers tie across them.
(function () {
  const C = window.replayCoach;
  if (!C) return;
  const mobile = Boolean(document.querySelector('.mstage'));
  const prefix = mobile ? 'm-' : 'web-';
  const stages = document.querySelector('.site-pages');
  const match15 = C.mistakes.filter(m => m.match === C.match.number);
  const sorted = [...C.mistakes].sort((a, b) => a.xg - b.xg);
  const openClips = match15.filter(m => m.state !== 'fixed');
  const hisClips = C.mistakes.filter(m => m.number === C.playerFocus.number && m.state !== 'fixed');
  const view = { type: 'all', player: 'all', state: 'all', selected: null };
  const focused = { clip: sorted.find(m => m.match === C.match.number) || sorted[0], match: 15 };

  const xg = value => `${value.toFixed(2).replace('-', '\u2212')} xG`;
  const pad = value => String(value).padStart(2, '0');
  const usd = value => `${value} of ${C.season.mistakes}`;

  function addSection(route, html, layout) {
    if ((layout === 'mobile') !== mobile) return null;
    const section = document.createElement('section');
    section.id = prefix + route;
    section.className = `stage screen coach-stage${mobile ? ' mstage' : ''}`;
    section.dataset.screen = section.id;
    section.hidden = true;
    section.innerHTML = html;
    stages.append(section);
    return section;
  }

  const tabs = active => `<nav class="coach-tabs" aria-label="Coach workspace">
    <a href="#coach" data-page="coach" class="${active === 'coach' ? 'on' : ''}">Coach home</a>
    <a href="#coach-analysis" data-page="coach-analysis" class="${active === 'coach-analysis' ? 'on' : ''}">Analysis</a>
    <a href="#coach-player" data-page="coach-player" class="${active === 'coach-player' ? 'on' : ''}">Player</a>
    <a href="#clips" data-page="clips" class="${active === 'clips' ? 'on' : ''}">Player app</a>
  </nav>`;

  const status = '<div class="statusbar"><span class="match">RE:PLAY \u00b7 DEMO WORKSPACE</span><span class="right">Sample data</span></div>';

  const stat = (value, label, tone) => `<div class="coach-stat${tone ? ' ' + tone : ''}"><b>${value}</b><span>${label}</span></div>`;

  function queueRow(m) {
    const fixed = m.state === 'fixed';
    return `<div class="crow" data-clip="${m.id}" tabindex="0" role="button" aria-pressed="${focused.clip.id === m.id}">
      <b class="t">${m.clock}</b>
      <span class="ty">${m.label}</span>
      <span class="pl">#${m.number} ${m.player}</span>
      <span class="xg">${xg(m.xg)}</span>
      <span class="st${fixed ? ' fixed' : ''}">${fixed ? 'Fixed' : 'Open'}</span>
      <button type="button" class="rep" data-review-time="${Math.round(m.at * 1000)}" title="Replay this clip" aria-label="Replay the clip at ${m.clock}">&#9654;</button>
    </div>`;
  }

  function focusMarkup(m) {
    const fixed = m.state === 'fixed';
    return `<div class="eyebrow"><i class="sq"></i>Clip in focus</div>
      <div class="clock">${m.clock}<em>${xg(m.xg)}</em><small>xG lost</small></div>
      <div class="who">${m.label} \u00b7 #${m.number} ${m.player}</div>
      <p class="note">${m.note}</p>
      <div class="facts">
        <div><span>Better option</span><b>${m.better}</b></div>
        <div><span>Match</span><b>M${m.match} vs ${m.opponent}</b></div>
        <div><span>State</span><b>${fixed ? 'Fixed 22 Dec' : 'Not replayed'}</b></div>
      </div>
      <div class="acts">
        <button class="app-cta" type="button" data-review-time="${Math.round(m.at * 1000)}">Replay the clip</button>
        <button class="app-cta ghost" type="button" data-send-mr>${fixed ? 'Send again' : 'Send to MR'}</button>
        <span class="state" data-focus-state>${fixed ? 'FIXED' : 'OPEN'}</span>
      </div>`;
  }

  /* ---------------- Coach Home ---------------- */
  const home = addSection('coach', `
    <div class="pagehead">
      <div class="eyebrow"><i class="sq"></i>Coach \u00b7 ${C.club} \u00b7 Match ${C.match.number}</div>
      <h1>Fix these <em>six mistakes</em></h1>
      <p>${C.match.mistakes} flagged in M${C.match.number} vs ${C.match.opponent} \u00b7 ${C.match.clips} clips scanned \u00b7 ${C.match.fixed} already fixed</p>
    </div>
    ${tabs('coach')}
    <div class="coach-stats">
      ${stat(C.match.mistakes, 'Mistakes to fix', 'r')}
      ${stat(C.match.clips, 'Clips scanned', '')}
      ${stat(C.match.fixed, 'Already replayed', 'g')}
      ${stat(C.season.mrSessions, 'MR sessions this week', 'b')}
    </div>
    <div class="coach-panel coach-focus" data-focus>${focusMarkup(focused.clip)}</div>
    <div class="coach-panel coach-queue">
      <div style="display:flex;align-items:baseline;gap:12px;margin-bottom:6px">
        <h2>Replay queue</h2>
        <span class="sub" style="margin:0">M${C.match.number} \u00b7 sorted by what it cost</span>
        <span class="coach-count" style="margin-left:auto">${openClips.length} open \u00b7 ${match15.length} total</span>
      </div>
      ${match15.slice().sort((a, b) => a.xg - b.xg).map(queueRow).join('')}
    </div>
    <div class="coach-band">
      <div>
        <div class="k">Do this now</div>
        <h3>Send the ${openClips.length} open clips to mental rep, then replay 32:36 with #10 on Thursday</h3>
      </div>
      <button class="btn" type="button" data-send-mr>Send ${openClips.length} clips to MR</button>
    </div>
    ${status}`, 'desktop');

  /* ---------------- Coach Analysis ---------------- */
  const typeBars = C.types.map((t, i) => `<div class="tbar" data-bar-type="${t.id}" role="button" tabindex="0"
      title="${t.count} ${t.label.toLowerCase()} mistakes this season \u00b7 click to filter the table">
      <span>${t.label}</span>
      <i class="${i === 0 ? 'r' : i < 3 ? '' : i < 5 ? 'b' : 'g'}" style="width:${Math.round(t.count / 24 * 100)}%"></i>
      <b>${t.count}</b></div>`).join('');

  const analysis = addSection('coach-analysis', `
    <div class="pagehead">
      <div class="eyebrow"><i class="sq"></i>Coach \u00b7 Analysis \u00b7 Season 2026/27</div>
      <h1>What to fix <em>next</em></h1>
      <p>${C.season.mistakes} mistakes with a clip across ${C.season.matches} matches \u00b7 ${C.season.xgLost} xG lost \u00b7 ${C.season.fixedRate}% fixed after replay</p>
    </div>
    ${tabs('coach-analysis')}
    <div class="coach-panel coach-summary">
      <div class="eyebrow"><i class="sq"></i>Clips in focus</div>
      <div class="big">${C.season.mistakes}<small>mistakes with a clip</small></div>
      <p class="lede">Out of ${C.season.clips.toLocaleString('en-GB')} clips scanned this season. ${C.season.repeatPlayers} players repeat the same mistakes.</p>
      <div class="tbars">${typeBars}</div>
      <div class="foot">${C.season.xgLost} xG lost this season \u00b7 ${C.season.fixedRate}% fixed after the player replayed the clip.</div>
    </div>
    <div class="coach-filters">
      <button class="chipf" type="button" data-filter-type="all" aria-pressed="true">All types</button>
      ${C.types.map(t => `<button class="chipf" type="button" data-filter-type="${t.id}" aria-pressed="false">${t.label}</button>`).join('')}
      <select data-filter-player aria-label="Filter by player">
        <option value="all">All players</option>
        ${C.players.map(p => `<option value="${p.number}">#${p.number} ${p.name}</option>`).join('')}
      </select>
      <button class="chipf" type="button" data-filter-state="open" aria-pressed="false">Open</button>
      <button class="chipf" type="button" data-filter-state="fixed" aria-pressed="false">Fixed</button>
      <span class="coach-count" data-analysis-count>${C.mistakes.length} of ${C.season.mistakes}</span>
    </div>
    <div class="coach-panel coach-table">
      <div class="head"><span>Minute</span><span>Mistake</span><span>Player</span><span>Cost</span><span>State</span><span></span></div>
      <div class="rows" data-analysis-rows></div>
      <div class="coach-selected" data-analysis-detail></div>
    </div>
    <div class="coach-band">
      <div>
        <div class="k">Do this now</div>
        <h3>Send the top 8 clips to mental rep and run the 4\u00d74 press drill on Thursday</h3>
      </div>
      <button class="btn" type="button" data-send-mr>Send 8 clips to MR</button>
    </div>
    ${status}`, 'desktop');

  /* ---------------- Coach Player ---------------- */
  const hisTypes = C.playerFocus.types.map((t, i) => `<div class="tbar" title="${t.count} ${t.label.toLowerCase()} this season for #${C.playerFocus.number}">
      <span>${t.label}</span>
      <i class="${i === 0 ? 'r' : ''}" style="width:${Math.round(t.count / 7 * 100)}%"></i>
      <b>${t.count}</b></div>`).join('');

  const matchRows = C.series.map(s => `<div class="mrow2" data-match="${s.match}" tabindex="0" role="button" aria-pressed="${s.match === 15}">
      <b class="m">M${s.match}</b>
      <span class="o">${s.opponent}</span>
      <span class="s">${s.score}</span>
      <div class="track"><i class="${s.wrongPasses === 1 ? 'g' : s.wrongPasses >= 4 ? 'r' : ''}" style="width:${s.wrongPasses / 4 * 100}%"></i></div>
      <span class="n">${s.wrongPasses}</span>
    </div>`).join('');

  const player = addSection('coach-player', `
    <div class="pagehead">
      <div class="eyebrow"><i class="sq"></i>Coach \u00b7 Player \u00b7 Last 5 matches</div>
      <h1>Who is getting <em>better</em></h1>
      <p>#${C.playerFocus.number} ${C.playerFocus.name} \u00b7 ${C.playerFocus.perMatch} wrong pass in M15, down from ${C.playerFocus.previous} in M11</p>
    </div>
    ${tabs('coach-player')}
    <div class="coach-panel coach-player-hero">
      <div class="num">#${C.playerFocus.number}</div>
      <div class="who">${C.playerFocus.name}</div>
      <div class="meta">${C.playerFocus.position} \u00b7 ${C.playerFocus.age} \u00b7 ${C.playerFocus.minutes.toLocaleString('en-GB')} minutes</div>
      <div class="per"><b data-per-match>${C.playerFocus.perMatch}</b><span data-per-label>wrong ${C.playerFocus.perMatch === 1 ? 'pass' : 'passes'} \u00b7 match 15</span></div>
      <div class="coach-tags">
        <span class="t">Down from ${C.playerFocus.previous} in M11</span>
        <span class="t n">Squad average ${C.playerFocus.squadAverage}</span>
        <span class="t y">${C.players[0].count} season mistakes, most in squad</span>
      </div>
      <div class="tbars" style="margin-top:18px">${hisTypes}</div>
      <div class="coach-kpis">
        <div><span>Clips replayed</span><b>${C.playerFocus.replayed}<em>/${C.playerFocus.assigned}</em></b></div>
        <div><span>Fixed this match</span><b>${C.playerFocus.fixed}<em>/${C.playerFocus.fixedOf}</em></b></div>
        <div><span>Right choice, M11</span><b>${C.playerFocus.rightChoice}<em>%</em></b></div>
      </div>
    </div>
    <div class="coach-panel coach-matches">
      <div style="display:flex;align-items:baseline;gap:12px">
        <h2>Wrong passes per match</h2>
        <span class="sub" style="margin:0">Select a match to focus it</span>
        <span class="coach-count" style="margin-left:auto">Squad average ${C.playerFocus.squadAverage}</span>
      </div>
      <div data-match-rows>${matchRows}</div>
      <div class="coach-selected" data-match-detail>M15 \u00b7 ${C.match.opponent} ${C.match.score} \u00b7 ${C.playerFocus.perMatch} wrong pass \u00b7 his best of the five</div>
    </div>
    <div class="coach-panel coach-clips">
      <div style="display:flex;align-items:baseline;gap:12px;margin-bottom:2px">
        <h2>The 3 clips in his app</h2>
        <span class="sub" style="margin:0">Same three he sees on his phone</span>
        <span class="coach-count" style="margin-left:auto">${C.app.waiting} waiting</span>
      </div>
      ${hisClips.map(m => `<div class="crow2">
        <b class="t">${m.clock}</b>
        <span class="ty">${m.label}</span>
        <span class="pl">${m.better}</span>
        <span class="st new">New</span>
        <button class="rep" type="button" data-review-time="${Math.round(m.at * 1000)}">Replay</button>
      </div>`).join('')}
    </div>
    <div class="coach-band">
      <div>
        <div class="k">Do this now</div>
        <h3>Send his ${C.app.waiting} clips, then replay 32:36 with him on Thursday at 17:00</h3>
      </div>
      <button class="btn" type="button" data-send-mr>Send to his app</button>
    </div>
    ${status}`, 'desktop');

  /* ---------------- Player app home ---------------- */
  const appRows = hisClips.map((m, i) => `<div class="app-clip${i === 1 ? ' y' : ''}">
      <div class="top">
        <span class="t">${m.clock}</span>
        <span class="ty">${m.label}</span>
        <button class="rep" type="button" data-review-time="${Math.round(m.at * 1000)}">Replay</button>
      </div>
      <div class="fix">${m.better}</div>
      <div class="cost">Cost ${xg(m.xg)} \u00b7 note from ${C.coach}</div>
    </div>`).join('');

  const trendValues = [62, 68, 71, 76, C.playerFocus.rightChoiceNow];
  const trendBars = trendValues.map((value, i) => `<i${i === trendValues.length - 1 ? ' class="g"' : ''}
      style="height:${Math.round(value / 100 * 64)}px"
      title="M${11 + i} \u00b7 ${value}% right choice"></i>`).join('');

  const appMarkup = `
    <div class="ah"><span>${C.club}</span><span>YH</span></div>
    <h1>Three clips<br><em>waiting</em></h1>
    <p class="note">From ${C.coach}. Watch each one, then answer one question.</p>
    <div class="mlabel" style="margin:14px 0 4px"><span>Clips</span><div class="slashes"><i></i><i></i><i></i></div></div>
    ${appRows}
    <div class="app-progress">
      <div class="lbl"><span>Right choice under pressure</span><span>Last 5</span></div>
      <div class="bars">${trendBars}</div>
      <div class="lbl" style="margin-top:8px"><span>M11 ${C.playerFocus.rightChoice}%</span><span>M15 ${C.playerFocus.rightChoiceNow}%</span></div>
    </div>`;

  const clips = addSection('clips', `
    <div class="pagehead">
      <div class="eyebrow"><i class="sq"></i>Player app \u00b7 Home \u00b7 #${C.playerFocus.number}</div>
      <h1>Three clips <em>waiting</em></h1>
      <p>${C.app.waiting} clips in his app \u00b7 ${C.app.replayed} of ${C.app.assigned} replayed this season \u00b7 ${C.app.fixedRate}% fixed</p>
    </div>
    ${tabs('clips')}
    <div class="app-frame">${appMarkup}</div>
    <div class="coach-note">
      <div class="coach-stats" style="position:static;width:100%;margin-top:0">
        ${stat(C.app.waiting, 'Clips waiting', 'r')}
        ${stat(`${C.playerFocus.rightChoice}% \u2192 ${C.playerFocus.rightChoiceNow}%`, 'Right choice, M11 \u2192 M15', 'g')}
        ${stat(`${C.app.replayed}/${C.app.assigned}`, 'Clips replayed', 'b')}
      </div>
      <div class="coach-panel" style="position:static;margin-top:14px;width:100%">
        <h2>What the player sees</h2>
        <p class="lede" style="margin-top:10px">Each clip opens the replay, shows the pass he should have played, and asks one question before it closes. The three clips are the three open clips from his own list, so the coach queue and his phone never disagree.</p>
        <div class="coach-kpis">
          <div><span>Season mistakes</span><b>${C.app.seasonMistakes}</b></div>
          <div><span>Last opened</span><b style="font-size:16px">${C.app.lastOpened}</b></div>
          <div><span>MR sessions</span><b>${C.app.sessions}</b></div>
        </div>
        <div class="acts" style="display:flex;gap:8px;margin-top:16px">
          <a class="app-cta" href="mobile.html#clips">Open in mobile layout</a>
          <button class="app-cta ghost" type="button" data-send-mr>Send to his app</button>
        </div>
      </div>
      <div class="coach-panel" style="position:static;margin-top:14px;width:100%">
        <h2>How it reaches him</h2>
        <div class="coach-steps">
          <div class="step"><span class="n">1</span><div><b>You send the clip</b><span>It leaves your queue with the better option and your note attached.</span></div></div>
          <div class="step"><span class="n">2</span><div><b>He replays it and answers</b><span>The clip opens on the moment, then on the pass he should have played, then one question.</span></div></div>
          <div class="step"><span class="n">3</span><div><b>It comes back marked</b><span>The clip flips from open to fixed on your queue, and the season count moves with it.</span></div></div>
        </div>
      </div>
    </div>
    ${status}`, 'desktop');

  /* ---------------- mobile screens ---------------- */
  if (mobile) {
    const mRow = m => `<button type="button" class="mrow${m.state === 'fixed' ? ' g' : m.label === 'Late press' ? ' y' : ''}" data-review-time="${Math.round(m.at * 1000)}">
        <div class="t">${m.clock}</div>
        <div class="s">${m.label} \u00b7 <b>#${m.number}</b> ${m.player}</div>
        <span class="mtag${m.state === 'fixed' ? ' g' : ''}">${m.state === 'fixed' ? 'FIXED' : xg(m.xg).replace(' xG', '')}</span>
      </button>`;

    addSection('coach', `
      <div class="mbody">
        <div class="eyebrow"><i class="sq"></i>Coach \u00b7 M${C.match.number} vs ${C.match.opponent}</div>
        <h1>Fix these <em>six</em></h1>
        <div class="mhero">
          <span class="pill">OPEN</span><b>${C.match.mistakes}</b><span>MISTAKES TO FIX \u00b7 ${C.match.clips} CLIPS</span>
        </div>
        <div class="mtiles">
          <div class="mtile g"><b>${C.match.fixed}</b><span>FIXED</span></div>
          <div class="mtile b"><b>${C.season.mrSessions}</b><span>MR SESSIONS</span></div>
          <div class="mtile"><b>${C.season.xgLost}</b><span>SEASON xG</span></div>
        </div>
        <div class="mlabel"><span>Replay queue</span><div class="slashes"><i></i><i></i><i></i></div></div>
        ${match15.slice().sort((a, b) => a.xg - b.xg).map(mRow).join('')}
      </div>`, 'mobile');

    addSection('coach-analysis', `
      <div class="mbody">
        <div class="eyebrow"><i class="sq"></i>Coach \u00b7 Analysis \u00b7 Season</div>
        <h1>What to fix <em>next</em></h1>
        <div class="mhero">
          <span class="pill">OPEN</span><b>${C.season.mistakes}</b><span>MISTAKES WITH A CLIP \u00b7 ${C.season.matches} MATCHES</span>
        </div>
        <div class="mtiles">
          <div class="mtile"><b>${C.season.xgLost}</b><span>xG LOST</span></div>
          <div class="mtile g"><b>${C.season.fixedRate}%</b><span>FIXED</span></div>
          <div class="mtile b"><b>${C.season.repeatPlayers}</b><span>REPEAT</span></div>
        </div>
        <div class="mlabel"><span>By type</span><div class="slashes"><i></i><i></i><i></i></div></div>
        ${C.types.map(t => `<div class="mrow${t.count >= 14 ? '' : t.count >= 9 ? ' y' : ' b'}" style="height:64px">
          <div class="t">${t.count}</div><div class="s">${t.label}</div><span class="mtag${t.count >= 14 ? '' : t.count >= 9 ? ' y' : ' b'}">${Math.round(t.count / C.season.mistakes * 100)}%</span></div>`).join('')}
      </div>`, 'mobile');

    addSection('coach-player', `
      <div class="mbody">
        <div class="eyebrow"><i class="sq"></i>Coach \u00b7 Player \u00b7 Last 5</div>
        <h1>Who is getting <em>better</em></h1>
        <div class="mhero">
          <span class="pill">#${C.playerFocus.number}</span><b>${C.playerFocus.perMatch}</b><span>WRONG ${C.playerFocus.perMatch === 1 ? 'PASS' : 'PASSES'} \u00b7 MATCH 15</span>
        </div>
        <div class="mtiles">
          <div class="mtile g"><b>${C.playerFocus.replayed}/${C.playerFocus.assigned}</b><span>REPLAYED</span></div>
          <div class="mtile"><b>${C.playerFocus.rightChoice}%</b><span>RIGHT CHOICE</span></div>
          <div class="mtile b"><b>${C.players[0].count}</b><span>SEASON</span></div>
        </div>
        <div class="mlabel"><span>Wrong passes per match</span><div class="slashes"><i></i><i></i><i></i></div></div>
        ${C.series.slice().reverse().map(s => `<div class="mrow${s.wrongPasses === 1 ? ' g' : s.wrongPasses >= 4 ? '' : ' y'}" style="height:64px">
          <div class="t">M${s.match}</div><div class="s">${s.opponent} \u00b7 ${s.score}</div><span class="mtag${s.wrongPasses === 1 ? ' g' : s.wrongPasses >= 4 ? '' : ' y'}">${s.wrongPasses}</span></div>`).join('')}
        <div class="mlabel"><span>The 3 clips in his app</span><div class="slashes"><i></i><i></i><i></i></div></div>
        ${hisClips.map(mRow).join('')}
      </div>`, 'mobile');

    addSection('clips', `
      <div class="mbody">
        <div class="eyebrow"><i class="sq"></i>Player app \u00b7 #${C.playerFocus.number} ${C.playerFocus.name}</div>
        <h1>Three clips <em>waiting</em></h1>
        <div class="mhero">
          <span class="pill">NEW</span><b>${C.app.waiting}</b><span>CLIPS FROM ${C.coach.toUpperCase()} \u00b7 1 QUESTION EACH</span>
        </div>
        <div class="mtiles">
          <div class="mtile g"><b>${C.playerFocus.rightChoice}%</b><span>RIGHT CHOICE</span></div>
          <div class="mtile"><b>${C.playerFocus.rightChoiceNow}%</b><span>NOW</span></div>
          <div class="mtile b"><b>${C.app.replayed}/${C.app.assigned}</b><span>REPLAYED</span></div>
        </div>
        <div class="mlabel"><span>Clips</span><div class="slashes"><i></i><i></i><i></i></div></div>
        ${hisClips.map(m => `<button type="button" class="mrow" data-review-time="${Math.round(m.at * 1000)}">
          <div class="t">${m.clock}</div>
          <div class="s">${m.label} \u00b7 <b>${m.better}</b></div>
          <span class="mtag y">REPLAY</span>
        </button>`).join('')}
        <div class="mlabel"><span>Your season</span><div class="slashes"><i></i><i></i><i></i></div></div>
        <div class="mtiles">
          <div class="mtile"><b>${C.app.seasonMistakes}</b><span>MISTAKES</span></div>
          <div class="mtile g"><b>${C.app.fixedRate}%</b><span>FIXED</span></div>
          <div class="mtile b"><b>${C.app.sessions}</b><span>SESSIONS</span></div>
        </div>
      </div>`, 'mobile');
  }

  /* ---------------- interactions ---------------- */
  let toastTimer;
  function toast(message) {
    let el = document.querySelector('.ui-toast');
    if (!el) {
      el = document.createElement('div');
      el.className = 'ui-toast';
      el.setAttribute('role', 'status');
      document.body.append(el);
    }
    el.textContent = message;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, 2400);
  }

  function selectClip(id) {
    const mistake = C.mistakes.find(m => m.id === id);
    if (!mistake) return;
    focused.clip = mistake;
    const host = document.querySelector(`#${prefix}coach [data-focus]`);
    if (host) host.innerHTML = focusMarkup(mistake);
    document.querySelectorAll(`#${prefix}coach [data-clip]`).forEach(row => {
      row.setAttribute('aria-pressed', String(row.dataset.clip === id));
    });
    if (prefix === 'm-') toast(`${mistake.clock} \u00b7 ${mistake.label} selected`);
  }

  function matches(row) {
    if (view.type !== 'all' && row.type !== view.type) return false;
    if (view.player !== 'all' && String(row.number) !== view.player) return false;
    if (view.state !== 'all' && row.state !== view.state) return false;
    return true;
  }

  function renderAnalysisTable() {
    const host = document.querySelector(`#${prefix}coach-analysis [data-analysis-rows]`);
    const count = document.querySelector(`#${prefix}coach-analysis [data-analysis-count]`);
    if (!host) return;
    const rows = sorted.filter(matches);
    host.innerHTML = rows.length ? rows.map(m => `<div class="crow" data-clip="${m.id}" data-analysis-row="${m.id}" tabindex="0" role="button" aria-pressed="${view.selected === m.id}">
        <b class="t">${m.clock}</b>
        <span class="ty">${m.label}</span>
        <span class="pl">#${m.number} ${m.player}</span>
        <span class="xg">${xg(m.xg)}</span>
        <span class="st${m.state === 'fixed' ? ' fixed' : ''}">${m.state === 'fixed' ? 'Fixed' : 'Open'}</span>
        <button type="button" class="rep" data-review-time="${Math.round(m.at * 1000)}" title="Replay this clip" aria-label="Replay the clip at ${m.clock}">&#9654;</button>
      </div>`).join('') : '<p class="coach-empty">No clips match these filters.</p>';
    if (count) count.textContent = `${rows.length} of ${C.season.mistakes}`;
    const detail = document.querySelector(`#${prefix}coach-analysis [data-analysis-detail]`);
    const pick = rows.find(m => m.id === view.selected) || rows[0];
    if (detail) {
      detail.innerHTML = pick
        ? `<b>${pick.clock}</b> \u00b7 ${pick.label} \u00b7 #${pick.number} ${pick.player} \u00b7 ${xg(pick.xg)} \u00b7 better option: ${pick.better}
           <button class="rep" type="button" data-review-time="${Math.round(pick.at * 1000)}" style="margin-left:auto">Replay</button>`
        : 'Nothing selected.';
    }
  }

  function selectMatch(match) {
    focused.match = match;
    const row = C.series.find(s => s.match === match);
    document.querySelectorAll(`#${prefix}coach-player [data-match]`).forEach(node => {
      node.setAttribute('aria-pressed', String(Number(node.dataset.match) === match));
    });
    const value = document.querySelector(`#${prefix}coach-player [data-per-match]`);
    const label = document.querySelector(`#${prefix}coach-player [data-per-label]`);
    if (value) value.textContent = row.wrongPasses;
    if (label) label.textContent = `wrong ${row.wrongPasses === 1 ? 'pass' : 'passes'} \u00b7 match ${row.match}`;
    const detail = document.querySelector(`#${prefix}coach-player [data-match-detail]`);
    if (detail) {
      detail.innerHTML = `M${row.match} \u00b7 ${row.opponent} ${row.score} \u00b7 ${row.wrongPasses} wrong pass${row.wrongPasses === 1 ? '' : 'es'} \u00b7 squad average ${C.playerFocus.squadAverage}`;
    }
  }

  document.addEventListener('click', event => {
    const filterType = event.target.closest('[data-filter-type]');
    const filterState = event.target.closest('[data-filter-state]');
    const send = event.target.closest('[data-send-mr]');
    const matchRow = event.target.closest('[data-match]');
    const analysisRow = event.target.closest('[data-analysis-row]');
    const queue = event.target.closest('[data-clip]');

    const barType = event.target.closest('[data-bar-type]');

    if (barType) {
      const chip = document.querySelector(`#${prefix}coach-analysis [data-filter-type="${barType.dataset.barType}"]`);
      if (chip) chip.click();
    } else if (filterType) {
      view.type = filterType.dataset.filterType;
      view.selected = null;
      document.querySelectorAll(`#${prefix}coach-analysis [data-filter-type]`).forEach(b => b.setAttribute('aria-pressed', String(b === filterType)));
      renderAnalysisTable();
    } else if (filterState) {
      const next = filterState.dataset.filterState;
      view.state = view.state === next ? 'all' : next;
      view.selected = null;
      document.querySelectorAll(`#${prefix}coach-analysis [data-filter-state]`).forEach(b => b.setAttribute('aria-pressed', String(b.dataset.filterState === view.state)));
      renderAnalysisTable();
    } else if (send) {
      const label = send.textContent.trim();
      send.textContent = /sent/i.test(label) ? 'Sent' : 'Sent to MR';
      toast(`${label.replace(/^send/i, 'Sent')} \u00b7 sample data`);
    } else if (matchRow) {
      selectMatch(Number(matchRow.dataset.match));
    } else if (analysisRow) {
      view.selected = analysisRow.dataset.analysisRow;
      renderAnalysisTable();
    } else if (queue) {
      selectClip(queue.dataset.clip);
    }
  });

  document.addEventListener('change', event => {
    if (event.target.matches('[data-filter-player]')) {
      view.player = event.target.value;
      view.selected = null;
      renderAnalysisTable();
    }
  });

  document.addEventListener('keydown', event => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const row = event.target.closest('[data-clip][role="button"], [data-match][role="button"]');
    if (!row) return;
    event.preventDefault();
    if (row.dataset.clip) selectClip(row.dataset.clip);
    if (row.dataset.match) selectMatch(Number(row.dataset.match));
  });

  renderAnalysisTable();

  // Entry points from the More screen, so the coach workspace and the player app
  // are reachable on the mobile layout where the tab bar keeps its five items.
  window.addEventListener('load', () => {
    const more = document.getElementById(prefix + 'more');
    const host = more && more.querySelector('.workspace-page');
    if (!host || host.querySelector('[data-coach-entry]')) return;
    const card = document.createElement('div');
    card.className = 'workspace-card';
    card.dataset.coachEntry = '';
    card.innerHTML = `<h2>Coach workspace</h2><p>Coach Home, Analysis and Player, plus the player app home. Same sample data as the rest of the workspace.</p>
      <div class="review-actions"><a href="#coach" data-page="coach">Coach home</a><a href="#coach-analysis" data-page="coach-analysis">Analysis</a><a href="#coach-player" data-page="coach-player">Player</a><a href="#clips" data-page="clips">Player app</a></div>`;
    host.prepend(card);
  });

  /* Plotly draws the three charts that are really charts. If it does not load,
     the plain CSS bars stay where they are, so the screens never break. */
  const plotly = document.createElement('script');
  plotly.src = 'assets/plotly-basic.min.js';
  plotly.onload = () => {
    const charts = document.createElement('script');
    charts.src = 'assets/plotly-charts.js';
    document.head.append(charts);
  };
  document.head.append(plotly);
})();
