/* Settings, where the language switch used to be.

   The top bar used to carry a language button that only knew English and Arabic.
   It now carries Settings, and everything about how the workspace looks and
   speaks lives in one sheet: the theme (light, dark, the club's own theme) and
   the language.

   The language list is the RE:PLAY picker from assets/picker-sheet.js, so it
   opens from the bottom with a search field and a flag on every row, and the
   chosen language shows its flag on the field itself. Eight languages, the
   choice remembered per browser by the i18n engine, and Arabic flips the
   document to RTL.

   The old #lang-toggle button stays in the DOM, hidden: anything that still
   looks it up keeps working, it just is not what the user presses any more. */
(function () {
  const T = (en, ar) => (window.ReplayI18n && window.ReplayI18n.lang === 'ar' ? ar : en);
  const FLAGS = {
    en: 'gb-eng', ar: 'eg', fr: 'fr', es: 'es', pt: 'pt', de: 'de', it: 'it', tr: 'tr',
  };
  const LABELS = {
    en: { name: 'English', english: 'English' },
    ar: { name: '\u0627\u0644\u0639\u0631\u0628\u064a\u0629', english: 'Arabic' },
  };
  const flagUrl = code => `https://media.api-sports.io/flags/${FLAGS[code] || code}.svg`;

  function languages() {
    const i18n = window.ReplayI18n;
    const codes = (i18n && i18n.langs) || ['en', 'ar'];
    const meta = (i18n && i18n.meta) || {};
    return codes.map(code => {
      const own = meta[code] || LABELS[code] || { name: code.toUpperCase(), english: code.toUpperCase() };
      return {
        value: code,
        label: own.name,
        hint: own.english && own.english !== own.name ? own.english : '',
        image: flagUrl(own.flag || FLAGS[code] || code),
      };
    }).sort((a, b) => (a.value === 'en' ? -1 : b.value === 'en' ? 1 : a.label.localeCompare(b.label)));
  }

  let sheet = null;

  function build() {
    const scrim = document.createElement('div');
    scrim.className = 'st-scrim';
    const panel = document.createElement('div');
    panel.className = 'st-sheet';
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-modal', 'true');
    panel.innerHTML = `
      <div class="st-head">
        <div class="st-grip" aria-hidden="true"></div>
        <h2 class="st-title">${T('SETTINGS', '\u0627\u0644\u0625\u0639\u062f\u0627\u062f\u0627\u062a')}</h2>
        <button type="button" class="st-close">${T('CLOSE', '\u0625\u063a\u0644\u0627\u0642')}</button>
      </div>
      <div class="st-body">
        <section class="st-block">
          <h3 class="st-label">${T('THEME', '\u0627\u0644\u062a\u0647\u064a\u0626\u0629')}</h3>
          <div class="st-themes" data-st-themes>
            <button type="button" data-theme="light">${T('Light', '\u0641\u0627\u062a\u062d')}</button>
            <button type="button" data-theme="dark">${T('Dark', '\u062f\u0627\u0643\u0646')}</button>
            <button type="button" data-st-club-theme>${T('Club theme', '\u062a\u0647\u064a\u0626\u0629 \u0627\u0644\u0646\u0627\u062f\u064a')}</button>
          </div>
        </section>
        <section class="st-block">
          <h3 class="st-label">${T('LANGUAGE', '\u0627\u0644\u0644\u063a\u0629')}</h3>
          <div data-st-lang></div>
        </section>
      </div>`;
    document.body.append(scrim, panel);
    return { scrim, panel };
  }

  function close() {
    if (!sheet) return;
    const { scrim, panel, lastFocus } = sheet;
    sheet = null;
    const done = () => { scrim.remove(); panel.remove(); if (lastFocus && lastFocus.focus) lastFocus.focus(); };
    const motion = window.ReplayMotion;
    if (motion) motion.sheetOut(panel).addEventListener('finish', done, { once: true });
    else done();
    scrim.classList.remove('is-open');
    document.removeEventListener('keydown', onKey, true);
  }

  function onKey(event) {
    if (!sheet) return;
    if (event.key === 'Escape') { event.preventDefault(); close(); }
  }

  function applyLanguage(code) {
    const i18n = window.ReplayI18n;
    if (!i18n) return;
    i18n.setLang(code);
    /* the store only knows the two languages it was written for, and normalises
       anything else back to English, so the browser's own copy is written here
       and the store is only told about the two it understands */
    try { localStorage.setItem('replay.lang', code); } catch (err) { /* private mode */ }
    if (code === 'ar' || code === 'en') {
      try { if (window.ReplayStore && window.ReplayStore.setLanguage) window.ReplayStore.setLanguage(code); } catch (err) { /* this browser only */ }
    }
    window.dispatchEvent(new CustomEvent('replay-lang', { detail: code }));
    /* the header, the sheet and the screen all read the new language */
    if (sheet) paint();
  }

  function open() {
    if (sheet) return;
    const parts = build();
    sheet = Object.assign(parts, { lastFocus: document.activeElement });
    parts.scrim.addEventListener('click', close);
    parts.panel.querySelector('.st-close').addEventListener('click', close);
    document.addEventListener('keydown', onKey, true);
    paint();
    parts.scrim.classList.add('is-open');
    const motion = window.ReplayMotion;
    if (motion) motion.sheetIn(parts.panel);
    setTimeout(() => { const b = parts.panel.querySelector('.st-close'); if (b) b.focus(); }, 60);
  }

  /* the sheet paints itself from the live state, so reopening it always shows
     the theme and the language that are actually on */
  function paint() {
    if (!sheet) return;
    const i18n = window.ReplayI18n;
    const current = i18n ? i18n.lang : 'en';
    const theme = document.documentElement.dataset.theme || document.body.dataset.theme || 'light';

    sheet.panel.querySelectorAll('[data-theme]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.theme === theme));
    });

    const host = sheet.panel.querySelector('[data-st-lang]');
    if (!host || !window.ReplayPicker) return;
    if (!host.dataset.ready) {
      host.dataset.ready = '1';
      const field = window.ReplayPicker.field({
        name: 'language',
        label: T('Language', '\u0627\u0644\u0644\u063a\u0629'),
        title: T('Choose a language', '\u0627\u062e\u062a\u0631 \u0644\u063a\u0629'),
        placeholder: T('Choose a language', '\u0627\u062e\u062a\u0631 \u0644\u063a\u0629'),
        searchable: true,
        items: languages(),
        value: current,
        onChange: code => applyLanguage(code),
      });
      host.append(field.element);
      host._field = field;
    } else if (host._field) {
      host._field.setItems(languages());
      host._field.setValue(current, true);
    }
  }

  /* the top bar: Settings where the language button was, and the old button
     kept but hidden so nothing that looks it up breaks */
  function mount() {
    if (document.getElementById('settings-open')) return;
    const old = document.getElementById('lang-toggle');
    if (old) old.hidden = true;
    /* the bar's own nav is the row that actually lays out on every shell, so
       Settings sits in it like the other items instead of in a zero-width slot */
    /* the header's right cluster is where the language button lived and the only
       slot that is laid out once a workspace is open; the nav and the mobile top
       bar are the fallbacks for the shells that hide that cluster */
    const host = document.querySelector('.site-header .right')
      || document.querySelector('.mtop')
      || document.querySelector('.site-header');
    if (!host) return;
    const button = document.createElement('button');
    button.type = 'button';
    button.id = 'settings-open';
    button.className = 'settings-open';
    /* the label is the English source word, so the translator can reach it in
       every language: pinning it with data-no-i18n left it reading SETTINGS on
       a German or Turkish screen */
    button.textContent = 'SETTINGS';
    button.addEventListener('click', open);
    if (old && old.parentElement === host) host.insertBefore(button, old);
    else host.prepend(button);
    window.addEventListener('replay-lang', () => {
      button.textContent = 'SETTINGS';
    });
  }

  window.ReplaySettings = { mount, open, close };
})();
