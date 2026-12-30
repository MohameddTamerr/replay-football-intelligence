(function () {
  const ROLES = {
    admin: {
      label: 'Admin',
      badge: '01',
      nav: [
        { id: 'home', label: 'HOME' },
        { id: 'teams', label: 'TEAMS' },
        { id: 'matches', label: 'MATCHES' },
        { id: 'analysis', label: 'ANALYSIS' },
        { id: 'coach', label: 'COACH' },
        { id: 'clips', label: 'APP' },
        { id: 'applications', label: 'REQUESTS' },
        { id: 'more', label: 'MORE' },
      ],
    },
    club: {
      label: 'Club',
      badge: 'AS',
      nav: [
        { id: 'home', label: 'HOME' },
        { id: 'teams', label: 'TEAMS' },
        { id: 'matches', label: 'MATCHES' },
        { id: 'analysis', label: 'ANALYSIS' },
        { id: 'settings', label: 'SETTINGS' },
        { id: 'more', label: 'MORE' },
      ],
    },
    coach: {
      label: 'Coach',
      badge: 'MH',
      nav: [
        { id: 'home', label: 'HOME' },
        { id: 'players', label: 'PLAYERS' },
        { id: 'train', label: 'TRAIN' },
        { id: 'matches', label: 'MATCHES' },
        { id: 'more', label: 'MORE' },
      ],
    },
    player: {
      label: 'Player',
      badge: 'OK',
      nav: [
        { id: 'home', label: 'HOME' },
        { id: 'clips', label: 'CLIPS' },
        { id: 'progress', label: 'PROGRESS' },
        { id: 'me', label: 'ME' },
        { id: 'more', label: 'MORE' },
      ],
    },
    support: {
      label: 'Support',
      badge: 'SD',
      nav: [
        { id: 'home', label: 'HOME' },
        { id: 'chat', label: 'CHAT' },
        { id: 'reports', label: 'REPORTS' },
        { id: 'inbox', label: 'INBOX' },
        { id: 'more', label: 'MORE' },
      ],
    },
    maint: {
      label: 'Maint',
      badge: 'MT',
      nav: [
        { id: 'home', label: 'HOME' },
        { id: 'jobs', label: 'JOBS' },
        { id: 'devices', label: 'DEVICES' },
        { id: 'pulse', label: 'PULSE' },
        { id: 'more', label: 'MORE' },
      ],
    },
  };

  const CLUB_THEMES = {
    default: { label: 'RE:PLAY Default', headline: 'EVERY MISTAKE', em: 'IS A LESSON' },
    nile: { label: 'Nile FC (Emerald)', headline: 'AL AHLY SC IS', em: 'IMPROVING' },
    zohour: { label: 'El Zohour (Crimson)', headline: 'EL ZOHOUR IS', em: 'IMPROVING' },
  };

  /* the signed-in club is a database row, not code: name, Arabic name and crest
     all come from window.replayClub, which the shell fills from Supabase */
  function CLUB() {
    const c = window.replayClub;
    return (c && c.name)
      ? c
      : { name: 'Club', nameAr: '', crest: 'CL', slug: 'default' };
  }
  const clubProper = () => {
    const c = CLUB();
    const i18n = window.ReplayI18n;
    return (i18n && i18n.lang === 'ar' && c.nameAr) ? c.nameAr : c.name;
  };
  const clubName = () => clubProper().toUpperCase();
  /* the hero reads "<club> IS / IMPROVING" in English, and each language puts
     that sentence together its own way: German and Turkish have no verb there,
     French and Spanish do. So the verb is per language, not one shared "IS". */
  const HERO_VERB = { en: 'IS', fr: 'EST EN', es: 'ESTÁ', pt: 'ESTÁ A', it: 'STA', de: '', tr: '', ar: '' };
  const heroTitle = () => {
    const lang = (window.ReplayI18n && window.ReplayI18n.lang) || 'en';
    const verb = HERO_VERB[lang];
    return verb ? `${clubName()} ${verb}` : clubName();
  };
  const isArabic = () => Boolean(window.ReplayI18n && window.ReplayI18n.lang === 'ar');
  const pick = (en, ar) => (isArabic() ? ar : en);
  /* a trend line is a number plus a phrase, so it cannot live in a word list:
     the phrase is per language and the number stays as written */
  const VS_LAST_WEEK = {
    en: 'vs last week', ar: 'مقارنة بالأسبوع الماضي', fr: 'vs la semaine dernière',
    es: 'vs la semana pasada', pt: 'vs a semana passada', de: 'ggü. Vorwoche',
    it: 'vs settimana scorsa', tr: 'geçen haftaya göre',
  };
  const trend = (delta) => {
    const lang = (window.ReplayI18n && window.ReplayI18n.lang) || 'en';
    return `${delta} ${VS_LAST_WEEK[lang] || VS_LAST_WEEK.en}`;
  };

  function sparkBars(values, cls = '') {
    /* the bar carries its own value so a pointer, a finger or the keyboard can
       read it: the chart is not a picture of a number, it holds the number */
    return values.map(v => `<i class="${cls}" style="height:${v}%" data-value="${v}" tabindex="0" role="img" aria-label="${v}"></i>`).join('');
  }

  /* the same dashboard numbers, laid out for a phone instead of a cropped artboard */
  function renderMobileHome(cfg) {
    const tileClass = color => color === 'blue' ? ' b' : color === 'green' ? ' g' : '';
    const rowClass = color => color === 'green' ? ' g' : color === 'blue' ? ' b' : color === 'yellow' ? ' y' : '';
    const tagClass = color => color === 'yellow' ? ' y' : color === 'blue' ? ' b' : color === 'green' ? ' g' : '';
    const bars = [42, 58, 36, 64, 48, 72, 54, 66, 44, 60, 38, 56, 70, 50, 62, 46, 68, 52, 58, 40, 64, 48];
    return `<div class="mbody">
      <div class="eyebrow"><i class="sq"></i>${cfg.eyebrow}</div>
      <h1>${cfg.title} <em>${cfg.em}</em></h1>
      <div class="mhero">
        <span class="pill">LIVE</span>
        <b>${cfg.trendValue}</b>
        <span class="lbl">${cfg.trendLabel}</span>
        <em class="delta">${cfg.trendDelta}</em>
        ${cfg.empty ? '' : `<div class="spark">${bars.map(h => `<i style="height:${h}%" data-value="${h}" tabindex="0" role="img" aria-label="${h}"></i>`).join('')}</div>`}
      </div>
      <div class="mtiles">
        ${cfg.stats.slice(0, 3).map(s => `<div class="mtile${tileClass(s.color)}"><b>${s.value}</b><span>${s.label}</span></div>`).join('')}
      </div>
      <div class="mlabel"><span>${cfg.ribbon}</span><div class="slashes"><i></i><i></i><i></i></div></div>
      ${cfg.actions.map(a => `<div class="mrow${rowClass(a.color)}"><div class="t">${a.value}</div><div class="s">${a.label}</div></div>`).join('')}
      <div class="mlabel"><span>TODAY</span><div class="slashes"><i></i><i></i><i></i></div></div>
      ${cfg.today.map(t => `<div class="mrow${rowClass(t.color)}"><div class="t">${t.value}</div><div class="s">${t.label}</div></div>`).join('')}
      <div class="mlabel"><span>LIVE FEED</span><div class="slashes"><i></i><i></i><i></i></div></div>
      ${cfg.feed.map(f => `<div class="mrow${rowClass(f.color)}"><div class="t">${f.title}</div><div class="s">${f.sub}</div>${(f.tag === 'SEND' || f.tag === 'SENT')
          ? `<button type="button" class="mtag${tagClass(f.tc === 'yellow' ? 'yellow' : f.tc)}" data-toggle-sent>${f.tag}</button>`
          : `<span class="mtag${tagClass(f.tc === 'yellow' ? 'yellow' : f.tc)}">${f.tag}</span>`}</div>`).join('')}
    </div>`;
  }

  function renderPitchHome(cfg) {
    if (document.body.dataset.layout === 'mobile') return renderMobileHome(cfg);
    const pitchClass = cfg.maintCanvas ? 'pitch maint-canvas' : 'pitch';
    const pitchBg = cfg.maintCanvas
      ? `<svg class="maint-wave" viewBox="0 0 1441 803" preserveAspectRatio="none" aria-hidden="true">
          <defs><linearGradient id="mw" x1="0" y1="0" x2="0" y2="1"><stop offset="0" style="stop-color:var(--red)" stop-opacity=".38"/><stop offset="1" style="stop-color:var(--red)" stop-opacity=".02"/></linearGradient></defs>
          <path d="M0 520 L160 470 L320 510 L480 390 L640 430 L800 310 L960 350 L1120 260 L1280 290 L1441 220 L1441 803 L0 803 Z" fill="url(#mw)"/>
          <path d="M0 520 L160 470 L320 510 L480 390 L640 430 L800 310 L960 350 L1120 260 L1280 290 L1441 220" style="stroke:var(--red)" stroke-width="3" fill="none"/>
        </svg>`
      : `<div class="stripes"></div>
        <div class="lines"><i class="half"></i><i class="circle"></i><i class="box-l"></i><i class="box-r"></i></div>
        <div class="dots">
          <svg preserveAspectRatio="none" width="1441" height="803" viewBox="0 0 1441 803" fill="none">
            <line x1="332" y1="327" x2="556" y2="449" style="stroke:var(--yellow)" stroke-width="4"/>
            <line x1="556" y1="449" x2="821" y2="260" style="stroke:var(--green)" stroke-width="3" stroke-dasharray="7 6"/>
          </svg>
          <i class="y" style="left:16%;top:57%">1</i><i class="y" style="left:28%;top:68%">5</i>
          <i class="y" style="left:22%;top:39%">8</i><i class="r" style="left:34%;top:42%">6</i>
          <i class="r" style="left:44%;top:58%">3</i><i class="y" style="left:56%;top:31%">9</i>
          <i class="r" style="left:65%;top:42%">9</i><i class="y sel" style="left:37%;top:54%">10</i>
        </div>`;

    return `
      <div class="${pitchClass}">
        ${pitchBg}
        <div class="hero-title cut">
          <span class="tag${cfg.tagClass ? ' ' + cfg.tagClass : ''}">${cfg.eyebrow}</span>
          <h1>${cfg.title ? `${cfg.title}<br/>` : ''}<em>${cfg.em}</em></h1>
        </div>
        <div class="statcard cut">
          ${cfg.stats.map(s => `<div class="r"><i class="bar ${s.color || ''}"></i><b>${s.value}</b><span>${s.label}</span></div>`).join('')}
        </div>
        <div class="ribbon">${cfg.ribbon}</div>
        <div class="actionbar cut">
          ${cfg.actions.map(a => `<div class="c"><i class="bar ${a.color || ''}"></i><div><b>${a.value}</b><span>${a.label}</span></div></div>`).join('')}
        </div>
        <aside class="rail">
          <div class="sec">TODAY</div>
          <div class="today">
            ${cfg.today.map(t => `<div><i class="bar ${t.color || ''}"></i><div><b>${t.value}</b><span>${t.label}</span></div></div>`).join('')}
          </div>
          <div class="hr"></div>
          <div class="sec" style="display:flex;justify-content:space-between"><span>${cfg.trendLabel}</span><span style="letter-spacing:0;text-transform:none;font-weight:600">${cfg.trendSub || 'last 7 days'}</span></div>
          <div class="big" style="margin-top:10px"><b>${cfg.trendValue}</b><em>${cfg.trendDelta}</em></div>
          ${cfg.empty ? '' : `<div class="spark">
            <svg width="322" height="72" viewBox="0 0 322 86" fill="none">
              <defs><linearGradient id="g-${cfg.id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" style="stop-color:var(--red)" stop-opacity=".28"/><stop offset="1" style="stop-color:var(--red)" stop-opacity="0"/></linearGradient></defs>
              <path d="M0 70 L26 52 L52 60 L78 40 L104 52 L130 30 L156 44 L182 26 L208 36 L234 18 L260 30 L286 10 L312 18 L322 12 L322 86 L0 86 Z" fill="url(#g-${cfg.id})"/>
              <path d="M0 70 L26 52 L52 60 L78 40 L104 52 L130 30 L156 44 L182 26 L208 36 L234 18 L260 30 L286 10 L312 18 L322 12" style="stroke:var(--red)" stroke-width="2.5" fill="none"/>
            </svg>
          </div>`}
          <div class="hr" style="margin:14px 0 0"></div>
          <div class="sec" style="margin-top:14px">LIVE FEED</div>
          <div class="feed">
            ${cfg.feed.map(f => `<div class="row"><i class="bar ${f.color || ''}" style="height:34px"></i><div><div class="m">${f.title}</div><div class="s">${f.sub}</div></div>${(f.tag === 'SEND' || f.tag === 'SENT')
              ? `<button type="button" class="tc ${f.tc || ''}" data-toggle-sent>${f.tag}</button>`
              : `<span class="tc ${f.tc || ''}">${f.tag}</span>`}</div>`).join('')}
          </div>
        </aside>
      </div>
      <div class="statusbar"><span class="match">RE:PLAY · ${cfg.statusLeft || 'DEMO WORKSPACE'}</span><span class="right">Sample data</span></div>`;
  }

  function renderSplitDetail(cfg) {
    const first = cfg.items[0];
    return `
      <div class="role-split">
        <div class="role-split-left">
          <div class="pagehead">
            <div class="eyebrow"><i class="sq"></i>${cfg.eyebrow}</div>
            <h1>${cfg.title} <em>${cfg.em}</em></h1>
            ${cfg.subtitle ? `<p>${cfg.subtitle}</p>` : ''}
          </div>
          <div class="club-list" data-split-list="${cfg.id}">
            ${cfg.items.map((item, i) => `
              <button type="button" class="club ${item.color || ''} ${i === 0 ? 'on' : ''}" data-split-item="${i}">
                <span><strong>${item.name}</strong><small>${item.meta}</small></span>
                <b>${item.metric}</b>
              </button>`).join('')}
            ${cfg.addLabel ? `<button type="button" class="addclub" data-role-toast="${cfg.addLabel} opened in demo mode">${cfg.addLabel}</button>` : ''}
          </div>
        </div>
        <div class="detail cut" data-split-detail="${cfg.id}">
          <div class="top">
            <div>
              <span class="tag ${first.tagClass || 'red'}" data-d-tag>${first.badge || 'NEEDS ATTENTION'}</span>
              <h2 data-d-name>${first.detailTitle || first.name}</h2>
            </div>
            <div class="hours"><b data-d-metric>${first.metric}</b><span data-d-metric-sub>${first.metricSub || 'LAST 30 DAYS'}</span></div>
          </div>
          <div class="lede" data-d-lede>${first.lede}</div>
          <p class="note" data-d-note>${first.note}</p>
          <div class="sub">${cfg.chartTitle}</div>
          <div class="chart">${sparkBars(first.bars, first.barColor || 'y')}</div>
          <div class="axis"><span>${cfg.axisLeft || '30 DAYS AGO'}</span><span>${cfg.axisRight || 'TODAY'}</span></div>
          <div class="detail-actions">
            <div class="team-comparison">
              ${cfg.items.map(it => `<div class="teamrow"><span>${it.short || it.name}</span><div class="track"><i class="${it.color || ''}" style="width:${it.pct}%"></i></div><b>${it.metric}</b></div>`).join('')}
            </div>
            <button class="open" type="button" ${cfg.ctaReview ? `data-review-time="${cfg.ctaReview}"` : `data-role-toast="${cfg.ctaLabel} triggered"`}>${cfg.ctaLabel}</button>
          </div>
        </div>
      </div>
      <div class="statusbar"><span class="match">RE:PLAY · ${cfg.eyebrow}</span><span class="right">Sample data</span></div>`;
  }

  function renderReport(cfg) {
    return `
      <div class="role-report">
        <div class="pagehead">
          <div class="eyebrow"><i class="sq"></i>${cfg.eyebrow}</div>
          <h1>${cfg.title} <em>${cfg.em}</em></h1>
        </div>
        <div class="role-report-grid">
          <div class="topfind cut">
            <span class="tag ${cfg.heroTagClass || 'red'}">${cfg.heroTag}</span>
            <div class="big" style="${cfg.heroGreen ? 'color:var(--green)' : ''}">${cfg.heroValue}</div>
            <h3>${cfg.heroTitle}</h3>
            <p>${cfg.heroNote}</p>
            <div class="sub" style="margin-top:30px">${cfg.chartTitle}</div>
            <div class="minchart">
              ${cfg.buckets.map(b => `<div class="${b.hot || ''}"><i style="height:${b.h}%"></i><span>${b.label}</span></div>`).join('')}
            </div>
            ${cfg.heroCta ? `<button type="button" class="app-cta" style="margin-top:18px" data-role-toast="${cfg.heroCta} complete">${cfg.heroCta}</button>` : ''}
          </div>
          <div class="role-report-right">
            <div class="findings">
              ${cfg.rows.map(r => `
                <div class="finding">
                  <span class="n ${r.color || ''}">${r.num}</span>
                  <div><h4>${r.title}</h4><p>${r.sub}</p></div>
                  ${r.action ? `<button type="button" class="app-cta" data-toggle-sent>${r.action}</button>` : `<b class="${r.color || ''}">${r.value}</b>`}
                </div>`).join('')}
            </div>
            <div class="panels">
              ${cfg.panels.map(p => `
                <div class="panel cut">
                  <h4>${p.title}</h4>
                  ${p.bars.map(b => `<div class="row"><span>${b.label}</span><i class="${b.color || ''}" style="width:${b.w}px"></i><b>${b.val || ''}</b></div>`).join('')}
                </div>`).join('')}
            </div>
          </div>
        </div>
      </div>
      <div class="statusbar"><span class="match">RE:PLAY · ${cfg.eyebrow}</span><span class="right">Sample data</span></div>`;
  }

  function renderListScreen(cfg) {
    return `
      <div class="role-list-page">
        <div class="pagehead">
          <div class="eyebrow"><i class="sq"></i>${cfg.eyebrow}</div>
          <h1>${cfg.title} <em>${cfg.em}</em></h1>
        </div>
        <div class="role-list-grid">
          <div class="role-list-left">
          <div class="workspace-card cut${cfg.heroAwaiting ? ' is-awaiting' : ''}">
            ${cfg.heroAwaiting ? `<p class="fx-hero-awaiting">${pick('Reading the fixture list\u2026', '\u062c\u0627\u0631\u064d \u0642\u0631\u0627\u0621\u0629 \u062c\u062f\u0648\u0644 \u0627\u0644\u0645\u0628\u0627\u0631\u064a\u0627\u062a\u2026')}</p>` : ''}
            <span class="tag ${cfg.heroTagClass || ''}" data-fx-hero-tag>${cfg.heroTag}</span>
            <div class="fx-hero-crests" data-fx-hero-crests hidden></div>
            <h2 class="fx-hero-title" style="margin-top:14px;line-height:1" data-fx-hero-value${cfg.heroPending ? ' hidden' : ''}>${cfg.heroValue}</h2>
            <p style="font-weight:800;color:var(--navy);margin-top:10px" data-fx-hero-title${cfg.heroPending ? ' hidden' : ''}>${cfg.heroTitle}</p>
            <p data-fx-hero-note>${cfg.heroNote}</p>
            <button type="button" class="app-cta" ${cfg.ctaReview ? `data-review-time="${cfg.ctaReview}"` : `data-role-toast="${cfg.ctaLabel} opened"`}>${cfg.ctaLabel}</button>
          </div>
          ${cfg.fixtures ? '<div class="workspace-card cut fx-summary" data-fx-summary hidden></div>' : ''}
          </div>
          <div class="findings" style="position:static;width:auto"${cfg.results ? ' data-fx-results' : ''}>
            ${cfg.results
              ? `<div class="fx-results-pending">${pick('Loading results\u2026', '\u062c\u0627\u0631\u064d \u062a\u062d\u0645\u064a\u0644 \u0627\u0644\u0646\u062a\u0627\u0626\u062c\u2026')}</div>`
              : (cfg.emptyList ? `<div class="finding-empty"><h4>${cfg.emptyList.title}</h4><p>${cfg.emptyList.sub}</p></div>` : cfg.items.map(it => `
              <div class="finding">
                <span class="n ${it.color || ''}">${it.left}</span>
                <div><h4>${it.title}</h4><p>${it.sub}</p></div>
                <b class="${it.color || ''}" ${it.toggleRead ? 'data-toggle-read style="cursor:pointer"' : ''}>${it.right}</b>
              </div>`).join(''))}
          </div>
          ${cfg.fixtures ? matchCalendar() + fixtureStrip() : ''}
        </div>
      </div>
      <div class="statusbar"><span class="match">RE:PLAY · ${cfg.eyebrow}</span><span class="right">${cfg.fixtures || cfg.results ? 'Live fixtures' : 'Sample data'}</span></div>`;
  }

  /* the upcoming strip: played matches stay where they are, this sits under
     them, quiet, and fills itself from SportScore once the page is up */
  /* the month calendar: every month is reachable, and a month with no match
     says so instead of disappearing - an empty month is information */
  function matchCalendar() {
    return `<section class="fx-cal" data-fixture-cal hidden>
      <div class="fx-cal-head">
        <span class="eyebrow" data-fx-cal-eyebrow><i class="sq"></i>CALENDAR</span>
        <div class="fx-cal-nav">
          <button type="button" class="fx-cal-step" data-fx-cal-prev aria-label="${pick('Previous month', 'الشهر السابق')}">&#8249;</button>
          <b class="fx-cal-month" data-fx-cal-month aria-live="polite"></b>
          <button type="button" class="fx-cal-step" data-fx-cal-next aria-label="${pick('Next month', 'الشهر التالي')}">&#8250;</button>
        </div>
        <span class="fx-note" data-fx-cal-note></span>
      </div>
      <div class="fx-cal-week" data-fx-cal-week></div>
      <div class="fx-cal-grid" data-fx-cal-grid></div>
    </section>`;
  }

  function fixtureStrip() {
    return `<section class="fixture-strip" data-fixture-strip hidden>
      <div class="fx-head">
        <span class="eyebrow"><i class="sq"></i>${pick('UPCOMING', 'المباريات القادمة')}</span>
        <span class="fx-note" data-fx-note>${pick('Next 14 days · SportScore', '١٤ يوم · SportScore')}</span>
      </div>
      <div class="fx-body" data-fx-body>
        <span class="fx-loading">${pick('Loading the fixture list…', 'جارٍ تحميل جدول المباريات…')}</span>
      </div>
      <div class="fx-foot"><a href="https://sportscore.com/" target="_blank" rel="dofollow">Powered by SportScore</a></div>
    </section>`;
  }

  function renderProfileCards(cfg) {
    return `
      <div class="role-list-page">
        <div class="pagehead">
          <div class="eyebrow"><i class="sq"></i>${cfg.eyebrow}</div>
          <h1>${cfg.title} <em>${cfg.em}</em></h1>
        </div>
        <div class="workspace-card cut" style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:16px;margin-top:18px">
          <div style="display:flex;align-items:center;gap:16px">
            <span class="avatar" style="width:56px;height:56px;font-size:18px">${cfg.avatar}</span>
            <div><h2 style="margin:0">${cfg.name}</h2><p style="margin:4px 0 0">${cfg.roleLine}</p></div>
          </div>
          <div class="review-actions" style="margin:0">
            <button type="button" class="app-cta" data-role-toast="Profile editor opened">EDIT PROFILE</button>
            <button type="button" data-open-auth="login">LOG OUT</button>
          </div>
        </div>
        <div class="role-tiles-grid">
          ${cfg.cards.map(c => `<div class="workspace-card cut"><span class="eyebrow">${c.num} · ${c.label}</span><h2 style="margin-top:8px">${c.value}</h2><p style="margin:4px 0 0">${c.sub}</p></div>`).join('')}
        </div>
      </div>
      <div class="statusbar"><span class="match">RE:PLAY · ${cfg.eyebrow}</span><span class="right">Sample data</span></div>`;
  }

  function renderMoreMenu(cfg, currentRole, currentClubTheme, currentTheme) {
    return `
      <div class="role-list-page">
        <div class="pagehead">
          <div class="eyebrow"><i class="sq"></i>${cfg.eyebrow}</div>
          <h1>MORE <em>OPTIONS</em></h1>
        </div>
        <div class="workspace-card cut" style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:14px;margin-top:18px">
          <div style="display:flex;align-items:center;gap:14px">
            <span class="avatar" style="width:48px;height:48px;font-size:15px">${cfg.avatar}</span>
            <div><h2 style="margin:0">${cfg.name}</h2><p style="margin:4px 0 0">${cfg.sub}</p></div>
          </div>
          <div class="review-actions" style="margin:0">
            <button type="button" data-theme="light" aria-pressed="${currentTheme === 'light'}">Light</button>
            <button type="button" data-theme="dark" aria-pressed="${currentTheme === 'dark'}">Dark</button>
            <button type="button" data-signout>Sign out</button>
          </div>
        </div>
        <div class="role-tiles-grid">
          ${cfg.tiles.map(t => `<button type="button" class="workspace-card cut role-tile-btn" ${t.route ? `data-role-route="${t.route}"` : `data-role-toast="${t.label} opened"`}><span class="eyebrow">${t.tag}</span><h2 style="margin-top:8px">${t.label}</h2><p style="margin:4px 0 0">${t.sub}</p></button>`).join('')}
        </div>
        <div class="workspace-card" style="margin-top:16px">
          <h2>Switch Role & Club Theme</h2>
          <p>Preview any Figma role workspace, club branding, or Login & Onboarding screen.</p>
          <div class="review-actions">
            ${Object.entries(ROLES).map(([id, r]) => `<button type="button" data-switch-role="${id}" aria-pressed="${currentRole === id}">${r.label}</button>`).join('')}
            <button type="button" data-open-auth="login">Login & Onboarding</button>
          </div>
          <div class="review-actions">
            ${Object.entries(CLUB_THEMES).map(([id, ct]) => `<button type="button" data-club-theme="${id}" aria-pressed="${currentClubTheme === id}">${ct.label}</button>`).join('')}
            <a href="design-frames.html">Design gallery</a>
          </div>
        </div>
      </div>`;
  }

  const APPLY_ROLES = [
    { id: 'club', label: 'Club manager' },
    { id: 'coach', label: 'Coach' },
    { id: 'analyst', label: 'Analyst' },
  ];

  const esc = value => String(value == null ? '' : value).replace(/[&<>"']/g, ch => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]
  ));

  function lastApplyEmail() {
    const store = window.ReplayStore;
    const last = store && typeof store.lastRequest === 'function' ? store.lastRequest() : null;
    return last ? last.email : 'your email';
  }

  /* Sign in, or ask for an account. There is no open sign-up: a request waits
     in the admin queue until someone approves it, and only then is there a
     login that works. */
  function renderAuthScreen(screen) {
    const isApply = screen === 'apply';
    const isDone = screen === 'apply-done';
    const field = `
      <div class="auth-field">
        <div class="stripes"></div>
        <div class="lines"><i class="half"></i><i class="circle"></i><i class="box-l"></i><i class="box-r"></i></div>
        <div class="dots">
          <i class="y" style="left:24%;top:34%">8</i>
          <i class="y sel" style="left:47%;top:52%">10</i>
          <i class="r" style="left:63%;top:29%">6</i>
          <i class="r" style="left:38%;top:70%">3</i>
          <i class="y" style="left:12%;top:63%">1</i>
        </div>
        <div class="auth-flag">
          <div class="auth-flag-ribbon">AI FLAGGED A MISTAKE <span>32:36</span></div>
          <div class="auth-flag-body">
            <div class="c"><i class="bar red"></i><div><b>#10</b><span>pass chosen</span></div></div>
            <div class="c"><i class="bar green"></i><div><b>21 \u2192 92</b><span>best option</span></div></div>
            <div class="c"><i class="bar"></i><div><b>MR</b><span>ready to send</span></div></div>
          </div>
        </div>
      </div>`;
    const ticker = `
      <div class="auth-ticker">
        <span class="auth-live"><i></i>LIVE \u00b7 MATCH 15</span>
        <span class="auth-fixture">NILE FC <b>2\u20131</b> PYRAMIDS</span>
        <span class="auth-clock">32:40</span>
      </div>`;
    /* the demo accounts still work, but they are not printed on the sign-in screen */

    const loginForm = `
      <form class="auth-form" data-auth-login>
        <label>Email<input type="email" name="email" autocomplete="username" required/></label>
        <label>Password<input type="password" name="password" autocomplete="current-password" required/></label>
        <p class="auth-error" data-auth-error hidden></p>
        <div class="auth-row"><a href="#login" data-role-toast="Password reset link sent">Forgot Password?</a></div>
        <button type="submit" class="app-cta auth-submit">LOG IN</button>
        <p class="auth-switch">New to RE:PLAY? <button type="button" data-open-auth="apply">REQUEST AN ACCOUNT</button></p>
      </form>`;

    const applyForm = `
      <form class="auth-form auth-apply" data-auth-apply>
        <div class="auth-apply-grid">
          <label>Full name<input name="name" autocomplete="name" required/></label>
          <div class="auth-apply-wide dir-field">
            <div class="dir-pickers">
              <label>Country<span data-dir-country></span></label>
              <label>League<span data-dir-league></span></label>
            </div>
            <label class="dir-club">Club
              <span data-dir-club></span>
              <input type="text" name="club" data-dir-value readonly required placeholder="Pick a club above"/>
            </label>
            <label class="dir-notlisted"><input type="checkbox" data-dir-notlisted/> My club is not listed — type its name</label>
          </div>
          <label>Your role<span data-role-field data-role-items='${JSON.stringify(APPLY_ROLES.map(r => ({ value: r.id, label: r.label })))}'></span><input type="hidden" name="role" value="${APPLY_ROLES[0].id}"/></label>
          <label>Work email<input type="email" name="email" autocomplete="email" required/></label>
          <label>Password<input type="password" name="password" autocomplete="new-password" minlength="6" required/></label>
          <label class="auth-apply-wide">Why do you need access?<textarea name="reason" rows="3" required></textarea></label>
        </div>
        <p class="auth-error" data-auth-error hidden></p>
        <button type="submit" class="app-cta auth-submit">SEND REQUEST</button>
        <p class="auth-switch">Already have an account? <button type="button" data-open-auth="login">SIGN IN</button></p>
      </form>`;

    const sent = `
      <div class="auth-done">
        <h1>REQUEST <em>SENT</em></h1>
        <p class="auth-copy">Your request is with the RE:PLAY admin. You can sign in as soon as it is approved.</p>
        <p class="auth-note">Saved for <b>${esc(lastApplyEmail())}</b>. No account exists yet.</p>
        <button type="button" class="app-cta" data-open-auth="login">BACK TO SIGN IN</button>
      </div>`;

    const slab = isApply ? 'RE:PLAY \u00b7 ACCESS REQUEST'
      : isDone ? 'RE:PLAY \u00b7 REQUEST SENT'
      : 'RE:PLAY \u00b7 SIGN IN';

    const body = isApply
      ? `<h1>REQUEST <em>ACCESS</em></h1>
         <p class="auth-copy">RE:PLAY is invite only. Tell us who you are and an admin approves the account.</p>
         ${applyForm}`
      : isDone
      ? sent
      : `<h1>WELCOME <em>BACK</em></h1>
         <p class="auth-copy">Your club's mistakes, cut and ready to review. Sign in to the control room.</p>
         ${loginForm}
         `;

    return `
      <div class="auth-stage${isApply ? ' auth-stage-apply' : ''}">
        <div class="auth-left">
          <div class="auth-card">
            <span class="auth-slab"><i class="sq"></i>${slab}</span>
            ${body}
          </div>
        </div>
        <div class="auth-right">
          ${ticker}
          ${field}
          <div class="auth-stats">
            <div><b>61</b><span>mistakes \u00b7 season</span></div>
            <div><b>6</b><span>flagged \u00b7 match 15</span></div>
            <div><b>3</b><span>clips ready to review</span></div>
          </div>
        </div>
      </div>`;
  }

  /* Settings: sections with their own rail, each one a real preference that
     persists with the session. Icons are inline thin-line SVG in the same
     language as the timeline icons - single colour, no fills, no emoji. */
  const SET_ICON = {
    appearance: '<circle cx="8" cy="8" r="5.4"/><path d="M8 2.6a5.4 5.4 0 0 1 0 10.8"/>',
    text: '<path d="M3.2 12.6 6.3 3.4h1.4l3.1 9.2"/><path d="M4.5 9.3h5.9"/>',
    language: '<circle cx="8" cy="8" r="5.4"/><path d="M2.6 8h10.8"/><path d="M8 2.6c2.3 1.7 2.3 9.1 0 10.8M8 2.6c-2.3 1.7-2.3 9.1 0 10.8"/>',
    timezone: '<circle cx="8" cy="8" r="5.4"/><path d="M8 4.7V8l2.5 1.6"/>',
    data: '<ellipse cx="8" cy="4.6" rx="4.5" ry="1.8"/><path d="M3.5 4.6v6.9c0 1 2 1.8 4.5 1.8s4.5-.8 4.5-1.8V4.6"/><path d="M3.5 8c0 1 2 1.8 4.5 1.8S12.5 9 12.5 8"/>',
    refresh: '<path d="M12.9 8a4.9 4.9 0 1 1-1.6-3.6"/><path d="M13 2.9v2.7h-2.7"/>',
    account: '<circle cx="8" cy="6" r="2.6"/><path d="M3.4 13.2c.6-2.3 2.4-3.4 4.6-3.4s4 1.1 4.6 3.4"/>',
    password: '<rect x="3.6" y="7" width="8.8" height="6.2" rx="1"/><path d="M5.8 7V5.6a2.2 2.2 0 0 1 4.4 0V7"/>',
    signout: '<path d="M6.6 3.4H3.6v9.2h3"/><path d="M9.4 5.6 12.4 8l-3 2.4"/><path d="M12.4 8H6.8"/>',
    landing: '<path d="M3 7.4 8 3.4l5 4v5.2H3z"/>',
    motion: '<rect x="5" y="3.4" width="2" height="9.2" rx=".6"/><rect x="9" y="3.4" width="2" height="9.2" rx=".6"/>',
  };
  const setIco = (name) => `<svg class="fx-ico" viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">${SET_ICON[name] || ''}</svg>`;

  function renderSettings(theme) {
    const club = (typeof window !== 'undefined' && window.replayClub) || null;
    const row = (icon, label, note, opts) => `
          <div class="fx-set-row">
            <div class="fx-set-copy">
              <b>${setIco(icon)}${label}</b>
              <span>${note}</span>
            </div>
            <div class="fx-set-opts">${opts}</div>
          </div>`;
    const section = (id, icon, title, body) => `
        <section class="fx-set-group" id="fx-sec-${id}" data-set-panel="${id}">
          <h2>${setIco(icon)}${title}</h2>
          ${body}
        </section>`;
    const railItem = (id, icon, label) => `<button type="button" data-set-section="${id}">${setIco(icon)}<span>${label}</span></button>`;

    return `<div class="role-list-page">
      <div class="fx-set">
        <header class="fx-set-head">
          <span class="fx-set-eyebrow">${pick('CLUB · SETTINGS', 'النادي · الإعدادات')}</span>
          <h1 class="fx-set-title">${pick('SETTINGS', 'الإعدادات')}</h1>
        </header>
        <div class="fx-set-wrap">
          <nav class="fx-set-rail" aria-label="${pick('Settings sections', 'أقسام الإعدادات')}">
            ${railItem('appearance', 'appearance', pick('Appearance', 'المظهر'))}
            ${railItem('language', 'language', pick('Language', 'اللغة'))}
            ${railItem('timezone', 'timezone', pick('Time zone', 'المنطقة الزمنية'))}
            ${railItem('data', 'data', pick('Data', 'البيانات'))}
            ${railItem('account', 'account', pick('Account', 'الحساب'))}
          </nav>
          <div class="fx-set-body">
          ${section('appearance', 'appearance', pick('APPEARANCE', 'المظهر'),
            row('appearance', pick('Palette', 'الألوان'), pick("Your club's colours, or the default RE:PLAY palette", 'ألوان ناديك، أو ألوان RE:PLAY الافتراضية'),
              `<button type="button" data-pref-palette="club">${pick('Club colours', 'ألوان النادي')}</button>
              <button type="button" data-pref-palette="replay">${pick('RE:PLAY default', 'ألوان RE:PLAY')}</button>`)
            + row('text', pick('Text size', 'حجم الخط'), pick('Scales the whole workspace, headings and tables included', 'يكبّر المساحة كلها، بما فيها العناوين والجداول'),
              `<button type="button" data-pref-scale="small">${pick('Small', 'صغير')}</button>
              <button type="button" data-pref-scale="default">${pick('Default', 'افتراضي')}</button>
              <button type="button" data-pref-scale="large">${pick('Large', 'كبير')}</button>`)
            + row('motion', pick('Reduce motion', 'تقليل الحركة'), pick('Stops the animations and transitions', 'يوقف الحركات والانتقالات'),
              `<button type="button" data-pref-motion="on">${pick('Animate', 'تحريك')}</button>
              <button type="button" data-pref-motion="off">${pick('Still', 'بلا حركة')}</button>`))}
          ${section('language', 'language', pick('LANGUAGE', 'اللغة'),
            row('language', pick('Interface language', 'لغة الواجهة'), pick('Applies to every screen, right to left in Arabic', 'تُطبَّق على كل الشاشات، ومن اليمين لليسار بالعربية'),
              `<button type="button" data-set-lang="en">${pick('English', 'الإنجليزية')}</button>
              <button type="button" data-set-lang="ar" lang="ar">العربية</button>`)
            + row('landing', pick('After sign-in', 'بعد تسجيل الدخول'), pick('The screen the workspace opens on', 'الشاشة التي تفتح عليها المساحة'),
              `<button type="button" data-pref-landing="home">${pick('Home', 'الرئيسية')}</button>
              <button type="button" data-pref-landing="matches">${pick('Matches', 'المباريات')}</button>`))}
          ${section('timezone', 'timezone', pick('TIME ZONE', 'المنطقة الزمنية'),
            row('timezone', pick('Kick-off times', 'مواعيد المباريات'), pick('Show fixtures in Cairo time or in the club\'s own time zone', 'اعرض المباريات بتوقيت القاهرة أو بتوقيت النادي'),
              `<button type="button" data-pref-tz="cairo">${pick('Cairo', 'القاهرة')}</button>
              <button type="button" data-pref-tz="club">${pick('Club time zone', 'توقيت النادي')}</button>`)
            + `<p class="fx-set-note" data-tz-note></p>`)}
          ${section('data', 'data', pick('DATA', 'البيانات'),
            row('data', pick('Last updated', 'آخر تحديث'), `<span data-data-updated>—</span>`, '')
            + row('refresh', pick('Refresh now', 'تحديث الآن'), pick('Re-reads fixtures and tables from the source', 'يعيد قراءة المباريات والجداول من المصدر'),
              `<button type="button" data-data-refresh>${pick('Refresh', 'تحديث')}</button>`)
            + row('data', pick('Clear cache', 'مسح الذاكرة المؤقتة'), pick('Drops the stored fixtures on this device, so the next load starts clean', 'يمسح المباريات المحفوظة على هذا الجهاز'),
              `<button type="button" data-data-clear>${pick('Clear', 'مسح')}</button>`)
            + `<p class="fx-set-note" data-data-note></p>`)}
          ${section('account', 'account', pick('ACCOUNT', 'الحساب'),
            `<div class="fx-set-row">
            <div class="fx-set-copy">
              <b>${setIco('account')}<span data-set-club>${club && club.name ? club.name : pick('Club workspace', 'مساحة النادي')}</span></b>
              <span data-set-account></span>
            </div>
            <div class="fx-set-opts"><button type="button" class="fx-set-signout" data-signout>${pick('Sign out', 'تسجيل الخروج')}</button></div>
          </div>
          <form class="fx-set-pass" data-change-password>
            <label><span>${setIco('password')}${pick('Change password', 'تغيير كلمة المرور')}</span>
              <input type="password" name="newpass" minlength="6" autocomplete="new-password" required placeholder="${pick('New password, 6 characters or more', 'كلمة مرور جديدة، ٦ أحرف أو أكثر')}"/>
            </label>
            <button type="submit" class="app-cta">${pick('Update', 'تحديث')}</button>
          </form>
          <p class="fx-set-note" data-pass-note hidden></p>`)}
          </div>
        </div>
      </div>
    </div>`;
  }

  const ROLE_SCREENS = {
    club: (clubTheme) => {
      const ct = CLUB_THEMES[clubTheme] || CLUB_THEMES.nile;
      /* a club with no imported matches has no numbers of its own: the mistake
         panels say so instead of borrowing another club's sample. A club row
         without the flag keeps the sample, so Al Ahly and El Zohour are unchanged. */
      const signedInClub = (typeof window !== 'undefined' && window.replayClub) || null;
      const noMatchData = !!(signedInClub && signedInClub.hasMatchData === false);
      const emptyPanels = noMatchData ? {
        ribbon: pick('NO MATCHES IMPORTED YET', 'لا توجد مباريات مستوردة بعد'),
        action: {
          value: pick('IMPORT A MATCH', 'استورد مباراة'),
          label: pick('to see mistakes, clips and the live feed', 'لعرض الأخطاء والكليبات والبث المباشر'),
          color: '',
        },
        feed: {
          title: pick('No matches imported yet', 'لا توجد مباريات مستوردة بعد'),
          sub: pick('Flagged mistakes appear here after the first match', 'الأخطاء المرصودة تظهر هنا بعد أول مباراة'),
          tag: '', tc: '',
        },
        delta: pick('no data yet', 'لا توجد بيانات بعد'),
      } : null;
      return {
        home: renderPitchHome({
          id: 'club-home',
          eyebrow: 'CLUB · DASHBOARD',
          title: pick(heroTitle(), ''),
          em: pick('IMPROVING', 'في تحسّن'),
          empty: noMatchData,
          stats: [
            { value: noMatchData ? '—' : '128', label: 'MATCHES' },
            { value: noMatchData ? '—' : '342', label: 'MISTAKES', color: 'red' },
            { value: noMatchData ? '—' : '57', label: 'VR SESSIONS', color: 'blue' },
            { value: noMatchData ? '—' : '4', label: 'TEAMS', color: 'green' },
          ],
          ribbon: noMatchData ? emptyPanels.ribbon : 'AI FLAGGED A MISTAKE · 32:36',
          actions: noMatchData ? [emptyPanels.action] : [
            { value: '#10', label: 'pass chosen' },
            { value: '21 → 92', label: 'best option', color: 'green' },
            { value: 'MR', label: 'ready to send', color: 'red' },
          ],
          today: [
            { value: noMatchData ? '—' : '3', label: 'Renewals due' },
            { value: noMatchData ? '—' : '2', label: 'Idle teams', color: 'red' },
            { value: noMatchData ? '—' : '11', label: 'Processed', color: 'green' },
          ],
          trendLabel: 'MISTAKES FOUND',
          trendValue: noMatchData ? '' : '342',
          trendDelta: noMatchData ? emptyPanels.delta : trend('+18%'),
          trendSub: noMatchData ? '' : undefined,
          feed: noMatchData ? [emptyPanels.feed] : [
            { title: 'Wrong pass chosen', sub: '#10 · First team', tag: '32:36', tc: 'red', color: 'red' },
            { title: 'Late press', sub: '#6 · U18', tag: '28:12', tc: 'yellow' },
            { title: 'Lost his mark', sub: '#4 · First team', tag: '19:40', tc: 'red', color: 'red' },
            { title: 'Shape broke', sub: '#8 · U15', tag: '11:05', tc: 'blue', color: 'blue' },
          ],
        }),
        teams: renderSplitDetail({
          id: 'club-teams',
          eyebrow: 'CLUB · SQUADS',
          title: 'ALL MY',
          em: 'TEAMS',
          subtitle: '4 teams · 86 players · 112h worked this month',
          addLabel: '+ ADD TEAM',
          chartTitle: 'DAILY ACTIVITY · LAST 30 DAYS',
          ctaLabel: 'OPEN U13',
          items: [
            { name: 'First team', short: 'FIRST', meta: 'SENIOR · Active today', metric: '48h', pct: 88, color: '', badge: 'ON TRACK', tagClass: '', lede: 'HIGHEST ACTIVITY IN THE CLUB', note: '48h logged across 26 players.', bars: [55, 70, 62, 80, 90, 72, 65, 84, 78, 92, 68, 74] },
            { name: 'U18', short: 'U18', meta: 'YOUTH · Active yesterday', metric: '31h', pct: 58, color: '', badge: 'ACTIVE', tagClass: '', lede: 'STEADY WEEKLY SESSIONS', note: '31h logged with 9 MR clips reviewed.', bars: [45, 58, 52, 66, 70, 40, 50, 62, 54, 48, 60, 52] },
            { name: 'U15', short: 'U15', meta: 'YOUTH · Active 3 days ago', metric: '24h', pct: 44, color: 'y', badge: 'WATCH', tagClass: '', lede: 'SLIGHT DIP THIS WEEK', note: '24h logged. 3 days since last MR review.', bars: [60, 48, 40, 55, 38, 30, 44, 36, 28, 22, 18, 12] },
            { name: 'U13', short: 'U13', meta: 'YOUTH · Idle 6 days', metric: '9h', pct: 18, color: 'r', badge: 'NEEDS ATTENTION', tagClass: 'red', lede: 'BARELY USED THE APP THIS MONTH', note: '9h worked vs 31h for U18. Idle for 6 days.', bars: [62, 80, 44, 70, 30, 14, 10, 8, 6, 4, 2, 2], barColor: 'r' },
          ],
        }),
        analysis: renderReport({
          eyebrow: 'CLUB · REPORTS',
          title: 'WHAT YOU',
          em: 'SHOULD KNOW',
          heroTag: 'TOP FINDING',
          heroValue: '38%',
          heroTitle: 'LATE PRESSING IS THE TOP MISTAKE',
          heroNote: 'Across all teams. Most happen after minute 60.',
          chartTitle: 'MISTAKES BY MINUTE',
          buckets: [
            { label: '0-15', h: 35 }, { label: '15-30', h: 46 }, { label: '30-45', h: 58 },
            { label: '45-60', h: 66 }, { label: '60-75', h: 96, hot: 'hot' }, { label: '75-90', h: 88, hot: 'hot2' },
          ],
          rows: [
            { num: '02', title: 'U13 barely used the app', sub: '9h this month vs 31h for U18.', value: '9h' },
            { num: '03', color: 'g', title: 'Fixed in MR is going up', sub: 'Players who replay their mistake repeat it less.', value: '+12%' },
            { num: '04', color: 'b', title: '3 players repeat the same mistake', sub: '#4, #6 and #8 across two teams, 4+ times each.', value: '3' },
          ],
          panels: [
            { title: 'HOURS BY TEAM', bars: [{ label: 'FIRST', w: 190 }, { label: 'U18', w: 130 }, { label: 'U15', w: 100, color: 'y' }, { label: 'U13', w: 42, color: 'r' }] },
            { title: 'TOP MISTAKE TYPES', bars: [{ label: 'PASS', w: 180, color: 'r' }, { label: 'MARK', w: 150, color: 'r' }, { label: 'PRESS', w: 104, color: 'y' }, { label: 'SHAPE', w: 80, color: 'y' }] },
          ],
        }),
        matches: renderListScreen({
          eyebrow: 'CLUB · MATCHES',
          title: 'ALL',
          em: 'MATCHES',
          heroTag: noMatchData ? pick('MATCH PREP', '\u062a\u062d\u0636\u064a\u0631 \u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629') : 'NEXT MATCH',
          heroValue: noMatchData ? '' : '5 DAYS',
          heroTitle: noMatchData ? '' : `${clubName()} vs EL SHAMS`,
          heroNote: noMatchData
            ? pick('No fixture in the next 14 days. Prep session and 3D match review ready.',
                   '\u0644\u0627 \u0645\u0628\u0627\u0631\u064a\u0627\u062a \u0642\u0627\u062f\u0645\u0629 \u062e\u0644\u0627\u0644 \u0627\u0644\u0623\u064a\u0627\u0645 \u0627\u0644\u0640\u0661\u0664 \u0627\u0644\u0642\u0627\u062f\u0645\u0629. \u062c\u0644\u0633\u0629 \u0627\u0644\u062a\u062d\u0636\u064a\u0631 \u0648\u0645\u0631\u0627\u062c\u0639\u0629 \u0627\u0644\u0645\u0628\u0627\u0631\u0627\u0629 \u0628\u0627\u0644\u0640\u0663D \u062c\u0627\u0647\u0632\u0629.')
            : '5 days to kick off. Prep session and 3D match review ready.',
          heroPending: noMatchData,
          emptyList: noMatchData ? {
            title: pick('No matches imported yet', '\u0644\u0627 \u062a\u0648\u062c\u062f \u0645\u0628\u0627\u0631\u064a\u0627\u062a \u0645\u0633\u062a\u0648\u0631\u062f\u0629 \u0628\u0639\u062f'),
            sub: pick('Results appear here after the first imported match', '\u0627\u0644\u0646\u062a\u0627\u0626\u062c \u062a\u0638\u0647\u0631 \u0647\u0646\u0627 \u0628\u0639\u062f \u0627\u0633\u062a\u064a\u0631\u0627\u062f \u0623\u0648\u0644 \u0645\u0628\u0627\u0631\u0627\u0629'),
          } : null,
          ctaLabel: 'PREP SESSION',
          ctaReview: 32600,
          heroAwaiting: !noMatchData,
          fixtures: true,
          results: true,
          items: [],
        }),
        settings: (theme) => renderSettings(theme),
        more: (theme) => renderMoreMenu({
          eyebrow: 'CLUB · SETTINGS',
          avatar: `${CLUB().crest}`,
          name: `${clubName()}`,
          sub: 'Club workspace · Pro plan',
          tiles: [
            { tag: '01', label: 'SETTINGS', sub: 'Club preferences & branding', route: 'settings' },
            { tag: '02', label: 'BILLING', sub: '4 teams · 86 active players' },
            { tag: '03', label: 'HELP', sub: '24/7 support desk', route: 'help' },
            { tag: '04', label: 'PRIVACY', sub: 'Data & video permissions' },
          ],
        }, 'club', clubTheme, theme),
      };
    },

    coach: (clubTheme) => ({
      home: renderPitchHome({
        id: 'coach-home',
        eyebrow: 'COACH · MATCH PREP',
        title: 'READY FOR',
        em: 'SATURDAY',
        stats: [
          { value: '24', label: 'PLAYERS' },
          { value: '6', label: 'MISTAKES', color: 'red' },
          { value: '9', label: 'VR SESSIONS', color: 'blue' },
          { value: '3', label: 'CLIPS', color: 'green' },
        ],
        ribbon: 'CLIP READY FOR #10 · 32:36',
        actions: [
          { value: '#10', label: 'pass chosen' },
          { value: '21 → 92', label: 'best option', color: 'green' },
          { value: 'SEND', label: 'to MR headset', color: 'red' },
        ],
        today: [
          { value: '3', label: 'Clips queued' },
          { value: '2', label: 'Unwatched', color: 'red' },
          { value: '9', label: 'Completed', color: 'green' },
        ],
        trendLabel: 'MISTAKES THIS WEEK',
        trendValue: '27',
        trendDelta: trend('-14%'),
        feed: [
          { title: 'Wrong pass chosen', sub: 'Omar #10 · 32:36', tag: 'SEND', tc: 'red', color: 'red' },
          { title: 'Late press', sub: 'Karim #6 · 28:12', tag: 'SEND', tc: 'yellow' },
          { title: 'Lost his mark', sub: 'Adam #4 · 19:40', tag: 'SENT', tc: 'blue', color: 'blue' },
        ],
      }),
      players: renderSplitDetail({
        id: 'coach-players',
        eyebrow: 'COACH · SQUAD',
        title: 'MY',
        em: 'PLAYERS',
        subtitle: '24 active players · First team',
        addLabel: '+ ADD PLAYER',
        chartTitle: 'MISTAKES & MR REPLAYS · LAST 30 DAYS',
        ctaLabel: 'SEND TO MR',
        ctaReview: 32600,
        items: [
          { name: 'Omar #10', short: '#10 OMAR', meta: 'MIDFIELDER · 5 mistakes', metric: '5', pct: 88, color: 'r', badge: 'NEEDS ATTENTION', tagClass: 'red', detailTitle: '#10 OMAR', lede: 'REPEATS THE SAME MISTAKE', note: 'Missed the weak-side switch 5 times in the last 3 matches.', bars: [40, 62, 55, 78, 84, 64, 70, 88, 92, 74, 80, 90], barColor: 'r' },
          { name: 'Karim #6', short: '#6 KARIM', meta: 'DEFENSIVE MID · 3 mistakes', metric: '3', pct: 56, color: 'y', badge: 'REVIEWING', tagClass: '', detailTitle: '#6 KARIM', lede: 'LATE PRESSING AFTER 60 MIN', note: '3 late-press clips queued for MR.', bars: [30, 44, 52, 48, 60, 40, 35, 50, 46, 38, 42, 30] },
          { name: 'Adam #4', short: '#4 ADAM', meta: 'CENTER BACK · 1 mistake', metric: '1', pct: 24, color: '', badge: 'IMPROVING', tagClass: '', detailTitle: '#4 ADAM', lede: 'MARKING FIXED IN MR', note: 'Completed 4 MR sessions this week.', bars: [60, 50, 44, 32, 28, 22, 18, 16, 12, 10, 8, 6] },
          { name: 'Ziad #8', short: '#8 ZIAD', meta: 'MIDFIELDER · 0 mistakes', metric: '0', pct: 10, color: '', badge: 'ON FORM', tagClass: '', detailTitle: '#8 ZIAD', lede: 'ZERO REPEATED MISTAKES', note: '100% pass-option accuracy in drills.', bars: [20, 18, 15, 12, 10, 8, 8, 6, 4, 4, 2, 2] },
        ],
      }),
      train: renderReport({
        eyebrow: 'COACH · TRAIN',
        title: 'SEND IT',
        em: 'TO MR',
        heroTag: 'QUEUE',
        heroValue: '3',
        heroTitle: 'THREE CLIPS READY TO SEND',
        heroNote: 'Assign clips directly to player headsets before Saturday training.',
        chartTitle: 'MISTAKES BY MINUTE',
        buckets: [
          { label: '0-15', h: 30 }, { label: '15-30', h: 42 }, { label: '30-45', h: 64 },
          { label: '45-60', h: 52 }, { label: '60-75', h: 92, hot: 'hot' }, { label: '75-90', h: 78, hot: 'hot2' },
        ],
        rows: [
          { num: '01', title: 'Wrong pass chosen · #10 Omar', sub: '32:36 · Carry decision', action: 'SEND' },
          { num: '02', color: 'g', title: 'Late press · #6 Karim', sub: '28:12 · Midfield trigger', action: 'SEND' },
          { num: '03', color: 'b', title: 'Lost his mark · #4 Adam', sub: '19:40 · Corner setup', action: 'SENT' },
        ],
        panels: [
          { title: 'MISTAKES BY PLAYER', bars: [{ label: '#10', w: 180, color: 'r', val: '5' }, { label: '#6', w: 118, color: 'y', val: '3' }, { label: '#4', w: 56, val: '1' }] },
          { title: 'MISTAKE TYPES', bars: [{ label: 'PASS', w: 170, color: 'r' }, { label: 'PRESS', w: 130, color: 'y' }, { label: 'MARK', w: 80 }] },
        ],
      }),
      matches: renderListScreen({
        eyebrow: 'COACH · MATCHES',
        title: 'MY TEAM',
        em: 'MATCHES',
        heroTag: 'NEXT MATCH',
        heroValue: '5 DAYS',
        heroTitle: 'NILE FC vs EL SHAMS',
        heroNote: 'Lineup & 3D tactical review ready for squad walkthrough.',
        ctaLabel: 'OPEN LINEUP',
        ctaReview: 32600,
        items: [
          { left: 'W', color: 'g', title: 'Nile FC vs El Shams', sub: 'First team · 4 – 1', right: '4-1' },
          { left: 'D', color: '', title: 'Nile FC vs Nasr', sub: 'First team · 1 – 1', right: '1-1' },
          { left: 'W', color: 'g', title: 'Nile FC vs Maadi', sub: 'First team · 3 – 0', right: '3-0' },
          { left: 'L', color: 'b', title: 'Heliopolis vs Nile FC', sub: 'First team · 0 – 1', right: '0-1' },
        ],
      }),
      more: (theme) => renderMoreMenu({
        eyebrow: 'COACH · SETTINGS',
        avatar: 'MH',
        name: 'MAHMOUD HASSAN',
        sub: 'Head Coach · First team',
        tiles: [
          { tag: '01', label: 'SETTINGS', sub: 'Coach notifications & MR defaults' },
          { tag: '02', label: 'LINEUPS', sub: 'Starting XI & formations' },
          { tag: '03', label: 'HELP', sub: 'Support & guides', route: 'help' },
          { tag: '04', label: 'PRIVACY', sub: 'Squad sharing rules' },
        ],
      }, 'coach', clubTheme, theme),
    }),

    player: (clubTheme) => ({
      home: renderPitchHome({
        id: 'player-home',
        eyebrow: 'PLAYER · OMAR #10',
        title: 'FIX IT. THEN',
        em: 'REPLAY IT',
        stats: [
          { value: '5', label: 'OPEN CLIPS', color: 'red' },
          { value: '12', label: 'FIXED', color: 'green' },
          { value: '6.5h', label: 'TRAINED', color: 'blue' },
          { value: '5', label: 'STREAK' },
        ],
        ribbon: 'YOUR COACH SENT YOU A CLIP · 32:36',
        actions: [
          { value: '#10', label: 'pass chosen' },
          { value: '21 → 92', label: 'best option', color: 'green' },
          { value: 'PLAY', label: 'open in 3D', color: 'red' },
        ],
        today: [
          { value: '3', label: 'New clips' },
          { value: '1', label: 'Due today', color: 'red' },
          { value: '2', label: 'Replayed', color: 'green' },
        ],
        trendLabel: 'MY MISTAKES',
        trendValue: '5',
        trendDelta: '-22% this month',
        feed: [
          { title: 'Wrong pass chosen', sub: 'Coach Mahmoud · 32:36', tag: 'PLAY', tc: 'red', color: 'red' },
          { title: 'Late press', sub: 'Coach Mahmoud · 28:12', tag: 'NEW', tc: 'yellow' },
          { title: 'Shape broke', sub: 'Fixed in MR', tag: 'FIXED', tc: 'blue', color: 'blue' },
        ],
      }),
      clips: renderSplitDetail({
        id: 'player-clips',
        eyebrow: 'PLAYER · MY CLIPS',
        title: 'MY',
        em: 'CLIPS',
        subtitle: '5 open clips from Coach Mahmoud',
        addLabel: '+ ASK MY COACH',
        chartTitle: 'ATTEMPTS · LAST 30 DAYS',
        ctaLabel: 'REPLAY IT',
        ctaReview: 32600,
        items: [
          { name: 'Wrong pass', short: 'PASS 32:36', meta: 'NEW · From Coach', metric: '32:36', pct: 90, color: 'r', badge: 'FROM YOUR COACH', tagClass: 'red', detailTitle: 'WRONG PASS CHOSEN', lede: 'OPEN OPTION ON THE WEAK SIDE', note: 'You carried into traffic instead of switching to #9.', bars: [20, 35, 50, 44, 70, 82, 68, 90, 84, 76, 88, 92], barColor: 'r' },
          { name: 'Late press', short: 'PRESS 28:12', meta: 'NEW · From Coach', metric: '28:12', pct: 65, color: 'y', badge: 'NEW CLIP', tagClass: '', detailTitle: 'LATE PRESS', lede: 'TRIGGER 1.2S EARLIER', note: 'Close the passing lane before the pivot turns.', bars: [30, 40, 45, 55, 48, 60, 52, 64, 58, 70, 62, 66] },
          { name: 'Lost his mark', short: 'MARK 19:40', meta: 'OPEN · 2 attempts', metric: '19:40', pct: 45, color: 'y', badge: 'IN PROGRESS', tagClass: '', detailTitle: 'LOST HIS MARK', lede: 'CHECK SHOULDER ON CROSS', note: '2 MR attempts completed.', bars: [40, 50, 42, 38, 30, 34, 28, 24, 20, 18, 14, 12] },
          { name: 'Shape broke', short: 'SHAPE 11:05', meta: 'FIXED · 4 attempts', metric: 'FIXED', pct: 100, color: '', badge: 'FIXED IN MR', tagClass: '', detailTitle: 'SHAPE BROKE', lede: 'CLEARED BY COACH', note: 'Great recovery spacing in your last 3 replays.', bars: [15, 25, 35, 45, 60, 72, 80, 86, 90, 94, 96, 100] },
        ],
      }),
      progress: renderReport({
        eyebrow: 'PLAYER · PROGRESS',
        title: 'MY',
        em: 'PROGRESS',
        heroTag: 'THIS MONTH',
        heroTagClass: '',
        heroGreen: true,
        heroValue: '12',
        heroTitle: 'MISTAKES FIXED THIS MONTH',
        heroNote: 'Your decision speed improved by 18% after MR replays.',
        chartTitle: 'WEEKLY REPLAYS',
        buckets: [
          { label: 'W1', h: 42 }, { label: 'W2', h: 58 }, { label: 'W3', h: 74 }, { label: 'W4', h: 94, hot: 'hot' },
        ],
        rows: [
          { num: '02', color: 'g', title: 'Pass choice', sub: 'Weak-side vision & timing', value: '+52%' },
          { num: '03', color: '', title: 'Press timing', sub: 'Needs 1s faster trigger after min 60', value: '-8%' },
          { num: '04', color: 'b', title: 'Marking', sub: 'Shoulder checks in the box', value: '+12%' },
        ],
        panels: [
          { title: 'HOURS TRAINED', bars: [{ label: 'MR', w: 170 }, { label: 'VIDEO', w: 120, color: 'y' }, { label: 'PITCH', w: 195 }] },
          { title: 'MISTAKES BY TYPE', bars: [{ label: 'PASS', w: 140, color: 'r' }, { label: 'PRESS', w: 110, color: 'y' }, { label: 'MARK', w: 60 }] },
        ],
      }),
      me: renderProfileCards({
        eyebrow: 'PLAYER · PROFILE',
        avatar: 'OK',
        name: 'Omar Khaled',
        roleLine: '#10 Midfielder · Nile FC · First team',
        cards: [
          { num: '01', label: 'POSITION', value: 'CAM / #10', sub: 'Right-footed playmaker' },
          { num: '02', label: 'MATCHES', value: '22', sub: '1,840 minutes played' },
          { num: '03', label: 'STREAK', value: '5 DAYS', sub: 'Active MR training streak' },
          { num: '04', label: 'BADGES', value: '8 EARNED', sub: 'Vision Pro · Quick Switch' },
          { num: '05', label: 'COACH', value: 'MAHMOUD H.', sub: 'First team head coach' },
          { num: '06', label: 'TEAM', value: 'NILE FC', sub: 'Senior squad' },
        ],
      }),
      more: (theme) => renderMoreMenu({
        eyebrow: 'PLAYER · SETTINGS',
        avatar: 'OK',
        name: 'OMAR KHALED',
        sub: '#10 Midfielder · Nile FC',
        tiles: [
          { tag: '01', label: 'SETTINGS', sub: 'Headset & audio preferences' },
          { tag: '02', label: 'HELP', sub: 'Ask your coach or support', route: 'help' },
          { tag: '03', label: 'PRIVACY', sub: 'Clip visibility settings' },
          { tag: '04', label: 'SHARE', sub: 'Export highlight card' },
        ],
      }, 'player', clubTheme, theme),
    }),

    support: (clubTheme) => ({
      home: renderPitchHome({
        id: 'support-home',
        eyebrow: 'SUPPORT · DESK',
        title: 'HELP THEM',
        em: 'FAST',
        stats: [
          { value: '14', label: 'OPEN', color: 'red' },
          { value: '3', label: 'URGENT', color: 'red' },
          { value: '52m', label: 'AVG REPLY', color: 'blue' },
          { value: '96%', label: 'SOLVED', color: 'green' },
        ],
        ribbon: 'NEW TICKET · NILE FC · 3 MIN AGO',
        actions: [
          { value: '#4821', label: 'ticket id' },
          { value: '52m', label: 'avg reply', color: 'green' },
          { value: '3', label: 'urgent queue', color: 'red' },
        ],
        today: [
          { value: '14', label: 'Open' },
          { value: '3', label: 'Urgent', color: 'red' },
          { value: '41', label: 'Closed', color: 'green' },
        ],
        trendLabel: 'TICKETS TODAY',
        trendValue: '58',
        trendDelta: '96% first-day solve',
        feed: [
          { title: 'Nile FC: login problem', sub: 'Coach cannot sign in · 2m', tag: 'URGENT', tc: 'red', color: 'red' },
          { title: 'El Shams: add a coach', sub: 'Seat invite pending · 14m', tag: 'OPEN', tc: 'yellow' },
          { title: 'Nasr: invoice copy', sub: 'Billing PDF request · 31m', tag: 'OPEN', tc: 'blue', color: 'blue' },
        ],
      }),
      chat: renderSplitDetail({
        id: 'support-chat',
        eyebrow: 'SUPPORT · LIVE CHAT',
        title: 'TALK TO',
        em: 'NILE FC',
        subtitle: '14 open conversations · 52m average reply',
        addLabel: '+ NEW CHAT',
        chartTitle: 'MESSAGES · LAST 30 DAYS',
        ctaLabel: 'REPLY NOW',
        items: [
          { name: 'Nile FC', short: 'NILE FC', meta: 'NEW · Ticket #4821', metric: '2m', pct: 95, color: 'r', badge: 'URGENT · #4821', tagClass: 'red', detailTitle: 'COACH CANNOT SIGN IN', lede: 'SSO TOKEN EXPIRED ON HEADSET', note: 'Coach Mahmoud requested a fresh pairing code 2 minutes ago.', bars: [30, 45, 60, 75, 80, 90, 88, 95, 72, 84, 91, 96], barColor: 'r' },
          { name: 'El Shams', short: 'EL SHAMS', meta: 'OPEN · Ticket #4819', metric: '14m', pct: 65, color: 'y', badge: 'OPEN', tagClass: '', detailTitle: 'ADD A NEW COACH SEAT', lede: 'PRO PLAN SEAT LIMIT CHECK', note: 'Admin asked to upgrade from 4 to 5 coach accounts.', bars: [25, 32, 48, 52, 44, 60, 56, 48, 42, 50, 46, 40] },
          { name: 'Nasr', short: 'NASR', meta: 'OPEN · Ticket #4814', metric: '31m', pct: 45, color: 'y', badge: 'BILLING', tagClass: '', detailTitle: 'INVOICE PDF COPY', lede: 'MONTHLY RECEIPT RESEND', note: 'Requested November VAT invoice copy.', bars: [20, 22, 28, 34, 30, 26, 24, 28, 32, 26, 22, 20] },
          { name: 'Maadi', short: 'MAADI', meta: 'SOLVED · Ticket #4802', metric: 'OK', pct: 20, color: '', badge: 'SOLVED', tagClass: '', detailTitle: 'VIDEO NOT LOADING', lede: 'RESOLVED VIA CACHE CLEAR', note: 'Confirmed playback working on desktop & mobile.', bars: [40, 35, 30, 25, 20, 15, 12, 10, 8, 6, 4, 4] },
        ],
      }),
      reports: renderReport({
        eyebrow: 'SUPPORT · REPORTS',
        title: 'DESK',
        em: 'NUMBERS',
        heroTag: 'SLA',
        heroTagClass: '',
        heroGreen: true,
        heroValue: '96%',
        heroTitle: 'TICKETS SOLVED ON THE FIRST DAY',
        heroNote: 'Average response time is 52 minutes across all 48 clubs.',
        chartTitle: 'TICKETS BY DAY',
        buckets: [
          { label: 'MON', h: 68 }, { label: 'TUE', h: 82 }, { label: 'WED', h: 74 },
          { label: 'THU', h: 90, hot: 'hot' }, { label: 'FRI', h: 55 }, { label: 'SAT', h: 64 },
        ],
        rows: [
          { num: '02', color: '', title: 'Login problems', sub: 'Headset pairing & SSO resets', value: '31%' },
          { num: '03', color: 'b', title: 'Billing questions', sub: 'Invoices & seat upgrades', value: '22%' },
          { num: '04', color: 'g', title: 'Video not loading', sub: 'Range-request & codec checks', value: '14%' },
        ],
        panels: [
          { title: 'REPLY TIME BY CLUB', bars: [{ label: 'NILE', w: 96 }, { label: 'SHAMS', w: 120, color: 'y' }, { label: 'NASR', w: 145, color: 'y' }] },
          { title: 'TOP REASONS', bars: [{ label: 'LOGIN', w: 185, color: 'r' }, { label: 'BILLING', w: 132, color: 'y' }, { label: 'VIDEO', w: 84 }] },
        ],
      }),
      inbox: renderListScreen({
        eyebrow: 'SUPPORT · INBOX',
        title: 'ALL',
        em: 'TICKETS',
        heroTag: 'QUEUE',
        heroTagClass: 'red',
        heroValue: '14 OPEN',
        heroTitle: 'NEXT UP: NILE FC · LOGIN PROBLEM',
        heroNote: '3 urgent tickets waiting for first response.',
        ctaLabel: 'OPEN TICKET',
        items: [
          { left: '#4821', color: '', title: 'Nile FC · Login problem', sub: 'Coach cannot sign in · 2m ago', right: 'URGENT' },
          { left: '#4819', color: 'b', title: 'El Shams · Add a coach', sub: 'Seat upgrade · 14m ago', right: 'OPEN' },
          { left: '#4814', color: 'b', title: 'Nasr · Invoice copy', sub: 'Billing PDF · 31m ago', right: 'OPEN' },
          { left: '#4802', color: 'g', title: 'Maadi · Video not loading', sub: 'Resolved · 2h ago', right: 'SOLVED' },
        ],
      }),
      more: (theme) => renderMoreMenu({
        eyebrow: 'SUPPORT · DESK',
        avatar: 'SD',
        name: 'SUPPORT DESK',
        sub: '14 open · 41 closed · 52m avg',
        tiles: [
          { tag: '01', label: 'SETTINGS', sub: 'Routing & SLA alerts' },
          { tag: '02', label: 'MACROS', sub: 'Saved reply templates' },
          { tag: '03', label: 'HELP', sub: 'Internal runbooks', route: 'help' },
          { tag: '04', label: 'PRIVACY', sub: 'Customer data access logs' },
        ],
      }, 'support', clubTheme, theme),
    }),

    maint: (clubTheme) => ({
      home: renderPitchHome({
        id: 'maint-home',
        maintCanvas: true,
        eyebrow: 'MAINT · OPERATIONS',
        title: 'EVERYTHING',
        em: 'RUNNING',
        tagClass: 'red',
        stats: [
          { value: '99.9%', label: 'UPTIME', color: 'green' },
          { value: '1', label: 'FAILED JOB', color: 'red' },
          { value: '4', label: 'QUEUED' },
          { value: '38', label: 'DEVICES', color: 'blue' },
        ],
        ribbon: '1 JOB FAILED · DAILY BACKUP · 01:40',
        actions: [
          { value: '99.9%', label: 'uptime', color: 'green' },
          { value: '1', label: 'failed job', color: 'red' },
          { value: '4', label: 'queued' },
        ],
        today: [
          { value: '1', label: 'Failed', color: 'red' },
          { value: '4', label: 'Queued' },
          { value: '213', label: 'Completed', color: 'green' },
        ],
        trendLabel: 'JOBS TODAY',
        trendValue: '218',
        trendDelta: '1 retry pending',
        feed: [
          { title: 'Daily backup', sub: 'Storage timeout · 01:40', tag: 'FAIL', tc: 'red', color: 'red' },
          { title: 'AI analysis', sub: 'Match 15 · Stage 11', tag: 'RUN', tc: 'yellow' },
          { title: 'Video upload', sub: 'Nile FC · 750 frames', tag: 'WAIT', tc: 'blue', color: 'blue' },
          { title: 'Report email', sub: 'Weekly digest', tag: 'OK', tc: '', color: 'green' },
        ],
      }),
      jobs: renderSplitDetail({
        id: 'maint-jobs',
        eyebrow: 'MAINT · JOBS',
        title: 'JOB',
        em: 'QUEUE',
        subtitle: '218 jobs today · 1 failed · 4 queued',
        addLabel: '+ NEW JOB',
        chartTitle: 'JOBS PER HOUR · LAST 30 HOURS',
        axisLeft: '30 HOURS AGO',
        axisRight: 'NOW',
        ctaLabel: 'RETRY NOW',
        items: [
          { name: 'Daily backup', short: 'BACKUP', meta: 'FAIL · 2x retries', metric: 'FAIL', pct: 95, color: 'r', badge: 'JOB #01 · FAILED', tagClass: 'red', detailTitle: '#01 DAILY BACKUP', lede: 'STORAGE TIMEOUT AT 01:40', note: 'Snapshot upload stalled after 2 retries. Ready for manual retry.', bars: [80, 75, 82, 90, 88, 70, 60, 50, 45, 85, 92, 96], barColor: 'r' },
          { name: 'AI analysis', short: 'AI JOB', meta: 'RUN · 62% complete', metric: 'RUN', pct: 62, color: 'y', badge: 'RUNNING', tagClass: '', detailTitle: 'AI RECONSTRUCTION', lede: 'STAGE 11 TRACKING', note: 'Processing 750 frames at 25 fps.', bars: [40, 50, 60, 70, 65, 72, 68, 74, 62, 66, 70, 64] },
          { name: 'Video upload', short: 'UPLOAD', meta: 'WAIT · Queued', metric: 'WAIT', pct: 40, color: 'y', badge: 'QUEUED', tagClass: '', detailTitle: 'BROADCAST INGEST', lede: 'WAITING FOR WORKER SLOT', note: 'sample_match.mp4 queued behind AI analysis.', bars: [20, 30, 28, 35, 40, 32, 38, 44, 36, 40, 42, 38] },
          { name: 'Report email', short: 'EMAIL', meta: 'OK · Finished', metric: 'OK', pct: 18, color: '', badge: 'HEALTHY', tagClass: '', detailTitle: 'WEEKLY CLUB DIGEST', lede: 'DELIVERED TO 48 CLUBS', note: '0 bounces in the last 24h.', bars: [22, 24, 20, 18, 22, 20, 18, 16, 18, 20, 16, 14] },
        ],
      }),
      devices: renderReport({
        eyebrow: 'MAINT · DEVICES',
        title: 'HEADSETS',
        em: 'FLEET',
        heroTag: 'FLEET',
        heroTagClass: '',
        heroGreen: true,
        heroValue: '38',
        heroTitle: 'HEADSETS ONLINE',
        heroNote: '1 offline, 1 update pending, 1 low battery across 4 clubs.',
        chartTitle: 'ISSUES BY HOUR',
        buckets: [
          { label: '00h', h: 18 }, { label: '04h', h: 14 }, { label: '08h', h: 32 },
          { label: '12h', h: 54 }, { label: '16h', h: 78, hot: 'hot' }, { label: '20h', h: 40 },
        ],
        rows: [
          { num: '02', color: '', title: 'Headset 17 offline', sub: 'U13 locker · last seen 2h ago', value: 'OFF' },
          { num: '03', color: 'b', title: 'Headset 24 needs update', sub: 'Firmware v2.4.1 ready', value: 'UPD' },
          { num: '04', color: '', title: 'Headset 31 low battery', sub: 'First team · plug in charger', value: '12%' },
        ],
        panels: [
          { title: 'BATTERY LEVELS', bars: [{ label: '80-100%', w: 190 }, { label: '40-79%', w: 120, color: 'y' }, { label: '< 20%', w: 42, color: 'r' }] },
          { title: 'STATUS', bars: [{ label: 'ONLINE', w: 195 }, { label: 'UPDATE', w: 50, color: 'y' }, { label: 'OFF', w: 30, color: 'r' }] },
        ],
      }),
      pulse: renderListScreen({
        eyebrow: 'MAINT · PULSE',
        title: 'SYSTEM',
        em: 'PULSE',
        heroTag: 'UPTIME',
        heroTagClass: '',
        heroValue: '99.9%',
        heroTitle: 'API · STORAGE · LATENCY 120 MS',
        heroNote: '6 of 7 core services healthy. Storage experiencing elevated latency.',
        ctaLabel: 'RUN CHECK',
        items: [
          { left: 'OK', color: 'g', title: 'Core API', sub: '120 ms average latency', right: 'OK' },
          { left: 'OK', color: 'g', title: 'Database', sub: '40 ms query p95', right: 'OK' },
          { left: 'SLOW', color: '', title: 'Storage', sub: 'Backup bucket timeout warning', right: 'SLOW' },
          { left: 'BUSY', color: 'b', title: 'AI analysis', sub: '62% GPU utilization', right: 'BUSY' },
          { left: 'OK', color: 'g', title: 'Video encoder & CDN', sub: 'All edge nodes healthy', right: 'OK' },
        ],
      }),
      more: (theme) => renderMoreMenu({
        eyebrow: 'MAINT · SETTINGS',
        avatar: 'MT',
        name: 'MAINTENANCE',
        sub: '1 failed · 4 queued · 38 devices',
        tiles: [
          { tag: '01', label: 'SETTINGS', sub: 'Worker concurrency & retries' },
          { tag: '02', label: 'ALERTS', sub: 'Pager & threshold rules', route: 'alerts' },
          { tag: '03', label: 'LOGS', sub: 'System & job audit stream' },
          { tag: '04', label: 'HELP', sub: 'Infrastructure runbooks', route: 'help' },
        ],
      }, 'maint', clubTheme, theme),
    }),
  };

  /* the admin queue: a request becomes an account only when it is approved */
  function renderApplications() {
    const store = window.ReplayStore;
    const pending = store ? store.listApplications('pending') : [];
    const decided = store ? store.listApplications('all').filter(app => app.status !== 'pending') : [];
    const when = iso => {
      const date = new Date(iso);
      return `${date.toLocaleDateString('en-GB', { day: '2-digit', month: 'short' }).toUpperCase()} \u00b7 ${date.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}`;
    };
    const row = app => `
      <div class="app-row">
        <div class="app-main">
          <h4>${esc(app.name)}</h4>
          <p>${esc(app.club)} \u00b7 ${esc(app.role)} \u00b7 ${esc(app.email)}</p>
          ${app.reason ? `<p class="app-reason">${esc(app.reason)}</p>` : ''}
          <span class="app-when">ASKED ${when(app.createdAt)}</span>
        </div>
        <div class="app-actions">
          <button type="button" class="app-approve" data-app-approve="${esc(app.id)}">APPROVE</button>
          <button type="button" class="app-reject" data-app-reject="${esc(app.id)}">REJECT</button>
        </div>
      </div>`;
    const decidedRow = app => `
      <div class="app-row app-row-decided">
        <div class="app-main">
          <h4>${esc(app.name)}</h4>
          <p>${esc(app.club)} \u00b7 ${esc(app.email)}</p>
        </div>
        <span class="app-status ${app.status}">${app.status === 'approved' ? 'APPROVED' : 'REJECTED'}</span>
      </div>`;
    return `
      <div class="role-list-page">
        <div class="pagehead">
          <div class="eyebrow"><i class="sq"></i>ADMIN \u00b7 ACCESS REQUESTS</div>
          <h1>WHO GETS <em>IN</em></h1>
        </div>
        <div class="apps-grid">
          <div class="apps-hero cut">
            <span class="tag red">QUEUE</span>
            <h2>${pending.length}</h2>
            <p>waiting for a decision</p>
            <p class="apps-note">Approving a request lets the account in with the role it asked for. Rejecting keeps them out.</p>
          </div>
          <div class="apps-col">
            <div class="sec">PENDING \u00b7 ${pending.length}</div>
            ${pending.length ? pending.map(row).join('') : '<p class="apps-empty">No requests waiting. A new one appears here the moment a club asks for access.</p>'}
            ${decided.length ? `<div class="sec" style="margin-top:22px">DECIDED</div>${decided.map(decidedRow).join('')}` : ''}
          </div>
        </div>
      </div>
      <div class="statusbar"><span class="match">RE:PLAY \u00b7 ACCESS REQUESTS</span><span class="right">Supabase</span></div>`;
  }

  const ADMIN_EXTRA = {
    applications: () => renderApplications(),
    help: () => renderSplitDetail({
      id: 'admin-help',
      eyebrow: 'ADMIN · HELP',
      title: 'NEED',
      em: 'HELP?',
      subtitle: 'Quick guides & 24/7 support desk',
      addLabel: '+ SEND FEEDBACK',
      chartTitle: 'REPLY TIME · LAST 30 DAYS',
      ctaLabel: 'START CHAT',
      items: [
        { name: 'Add a coach', short: 'ADD COACH', meta: 'GUIDE · 4 min read', metric: '4m', pct: 80, color: '', badge: 'TALK TO US', tagClass: '', detailTitle: '24/7 SUPPORT IS ONLINE', lede: 'AVERAGE REPLY TIME: 52 MIN', note: 'Invite coaches from Teams → Open → Manage accounts, or start a live chat with support.', bars: [45, 50, 48, 52, 40, 38, 42, 46, 50, 44, 48, 52] },
        { name: 'Renew a plan', short: 'RENEW', meta: 'BILLING · 3 min read', metric: '3m', pct: 60, color: 'y', badge: 'BILLING', tagClass: '', detailTitle: 'RENEW CLUB PLAN', lede: '3 RENEWALS DUE THIS MONTH', note: 'Review active seats and export VAT invoices from Billing.', bars: [30, 35, 40, 38, 42, 36, 32, 34, 38, 30, 28, 32] },
        { name: 'Export a report', short: 'EXPORT', meta: 'REPORTS · 2 min read', metric: '2m', pct: 45, color: '', badge: 'REPORTS', tagClass: '', detailTitle: 'EXPORT MATCH PDF', lede: 'SHARE WITH COACHES & BOARD', note: 'Download coverage and mistake summaries from Analysis.', bars: [25, 28, 30, 26, 24, 22, 26, 28, 30, 24, 22, 20] },
        { name: 'Contact support', short: 'LIVE CHAT', meta: 'ONLINE NOW · 52m avg', metric: 'NOW', pct: 95, color: 'r', badge: 'LIVE DESK', tagClass: 'red', detailTitle: 'LIVE SUPPORT DESK', lede: 'CONNECT WITH AN ENGINEER', note: 'Include your match ID or club name for fastest triage.', bars: [55, 60, 58, 62, 64, 52, 48, 54, 58, 52, 50, 52] },
      ],
    }),
    profile: () => renderProfileCards({
      eyebrow: 'ADMIN · PROFILE',
      avatar: '01',
      name: 'Admin · Nile FC',
      roleLine: 'Pro Plan · 4 Teams · 86 Players',
      cards: [
        { num: '01', label: 'CLUB', value: 'NILE FC', sub: 'Primary organization' },
        { num: '02', label: 'PLAN', value: 'PRO', sub: '3 renewals due this month' },
        { num: '03', label: 'TEAMS', value: '4 SQUADS', sub: 'First team, U18, U15, U13' },
        { num: '04', label: 'PLAYERS', value: '86', sub: 'Active player accounts' },
        { num: '05', label: 'LANGUAGE', value: 'ENGLISH', sub: 'Workspace locale' },
        { num: '06', label: 'SECURITY', value: '2FA ON', sub: 'Last audit passed' },
      ],
    }),
    alerts: () => renderListScreen({
      eyebrow: 'ADMIN · ALERTS',
      title: 'ALL',
      em: 'ALERTS',
      heroTag: 'TODAY',
      heroTagClass: 'red',
      heroValue: '3 NEW',
      heroTitle: 'U13 IDLE FOR 6 DAYS',
      heroNote: '9h logged this month vs 31h for U18. Click any badge below to mark read/unread.',
      ctaLabel: 'OPEN U13',
      items: [
        { left: '01', color: '', title: 'U13 has been idle for 6 days', sub: 'Activity alert · Today', right: 'UNREAD', toggleRead: true },
        { left: '02', color: '', title: '3 renewals due this month', sub: 'Billing reminder · Today', right: 'UNREAD', toggleRead: true },
        { left: '03', color: 'b', title: 'Match 15 processed (750 frames)', sub: 'Reconstruction ready · Today', right: 'UNREAD', toggleRead: true },
        { left: '04', color: 'g', title: 'New coach added to U13', sub: 'Account audit · Yesterday', right: 'READ', toggleRead: true },
        { left: '05', color: 'g', title: 'Weekly report exported', sub: 'Analysis PDF · 2 days ago', right: 'READ', toggleRead: true },
      ],
    }),
    'admin-matches': () => renderListScreen({
      eyebrow: 'ADMIN · MATCHES',
      title: 'ALL',
      em: 'MATCHES',
      heroTag: 'NEXT MATCH',
      heroTagClass: '',
      heroValue: '5 DAYS',
      heroTitle: 'NILE FC vs EL SHAMS',
      heroNote: 'Open the 3D match comparison to inspect the flagged carry at 32.6 s.',
      ctaLabel: 'OPEN MATCH',
      ctaReview: 32600,
      items: [
        { left: 'W', color: 'g', title: 'Nile FC vs El Shams', sub: 'First team · League', right: '2-1 W' },
        { left: 'D', color: '', title: 'Nile FC vs Nasr', sub: 'First team · League', right: '1-1 D' },
        { left: 'W', color: 'g', title: 'Nile FC vs Maadi', sub: 'U18 · Cup', right: '3-0 W' },
        { left: 'L', color: 'b', title: 'Heliopolis vs Nile FC', sub: 'U15 · League', right: '0-1 L' },
        { left: 'W', color: 'g', title: 'Nile FC vs El Entag', sub: 'First team · League', right: '2-0 W' },
      ],
    }),
  };

  window.replayRoles = {
    ROLES,
    CLUB_THEMES,
    ROLE_SCREENS,
    ADMIN_EXTRA,
    renderAuthScreen,
  };
})();
