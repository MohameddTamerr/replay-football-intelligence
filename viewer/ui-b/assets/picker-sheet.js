/* The RE:PLAY picker: a bottom sheet instead of a native select.

   A native <select> on a phone opens the OS picker, which looks nothing like
   RE:PLAY, and a long list of clubs cannot live inside the form without pushing
   it around. So every choice on the request form (country, league, club, role)
   is a field that looks like an input and opens a sheet that slides up from the
   bottom of the screen:

     - rows carry the flag, the league badge or the club crest;
     - the club sheet has its own search field;
     - a tap fills the field and closes the sheet;
     - a swipe down, a tap outside or Escape closes it;
     - the list scrolls inside the sheet, so the form never moves;
     - focus is trapped while it is open and returns to the field after.

   The motion comes from assets/motion.js, so the sheet uses the same spring as
   the rest of the site. With prefers-reduced-motion it fades instead.

   One field is one hidden input with the field's name, so the form still posts
   the same values it did with a select. */
(function () {
  const motion = () => window.ReplayMotion || null;
  let openSheet = null;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function rowImage(item) {
    if (!item.image) return null;
    const img = el('img', 'pk-row-img');
    img.src = item.image;
    img.alt = '';
    img.loading = 'lazy';
    /* a badge that does not load leaves the row clean rather than broken */
    img.addEventListener('error', () => img.remove());
    return img;
  }

  /* one sheet, built on demand and reused: the DOM stays small and the same
     spring runs every time it opens */
  function sheet() {
    let scrim = null;
    let panel = null;
    let list = null;
    let titleEl = null;
    let searchWrap = null;
    let searchInput = null;
    let items = [];
    let onPick = null;
    let lastFocus = null;
    let parkedBelow = [];

    function build() {
      scrim = el('div', 'pk-scrim');
      panel = el('div', 'pk-sheet');
      panel.setAttribute('role', 'dialog');
      panel.setAttribute('aria-modal', 'true');
      const grip = el('div', 'pk-grip');
      grip.setAttribute('aria-hidden', 'true');
      titleEl = el('h2', 'pk-title');
      titleEl.id = 'pk-title';
      panel.setAttribute('aria-labelledby', 'pk-title');
      const close = el('button', 'pk-close', 'Close');
      close.type = 'button';
      close.addEventListener('click', () => dismiss());
      searchWrap = el('div', 'pk-search');
      searchInput = el('input');
      searchInput.type = 'search';
      searchInput.placeholder = 'Search';
      searchInput.autocomplete = 'off';
      searchInput.setAttribute('aria-label', 'Search this list');
      searchInput.addEventListener('input', paint);
      searchWrap.append(searchInput);
      list = el('ul', 'pk-list');
      list.setAttribute('role', 'listbox');
      const head = el('div', 'pk-head');
      head.append(grip, titleEl, close);
      panel.append(head, searchWrap, list);
      scrim.addEventListener('click', () => dismiss());
      document.body.append(scrim, panel);
      document.addEventListener('keydown', onKey, true);
      grip.addEventListener('pointerdown', startSwipe);
    }

    function onKey(event) {
      if (!openSheet) return;
      if (event.key === 'Escape') { event.preventDefault(); dismiss(); return; }
      if (event.key !== 'Tab') return;
      const focusables = panel.querySelectorAll('button, input, [tabindex]:not([tabindex="-1"])');
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    }

    /* the swipe: the sheet follows the finger, and only a real downward drag
       closes it, so a small wobble does not dismiss the list */
    function startSwipe(event) {
      if (!panel) return;
      const startY = event.clientY;
      let travel = 0;
      const move = moveEvent => {
        travel = Math.max(0, moveEvent.clientY - startY);
        panel.style.transform = `translate3d(0, ${travel}px, 0)`;
      };
      const end = () => {
        window.removeEventListener('pointermove', move);
        window.removeEventListener('pointerup', end);
        panel.style.transform = '';
        if (travel > 90) dismiss();
      };
      window.addEventListener('pointermove', move);
      window.addEventListener('pointerup', end, { once: true });
    }

    function paint() {
      const term = (searchInput.value || '').trim().toLowerCase();
      list.innerHTML = '';
      const shown = items.filter(item => !term || String(item.label).toLowerCase().includes(term));
      if (!shown.length) {
        const empty = el('li', 'pk-empty', term ? 'Nothing matches that name.' : 'Nothing to pick yet.');
        list.append(empty);
        return;
      }
      shown.forEach(item => {
        const row = el('li', 'pk-row');
        row.setAttribute('role', 'option');
        row.tabIndex = 0;
        if (item.selected) row.setAttribute('aria-selected', 'true');
        const image = rowImage(item);
        if (image) row.append(image);
        row.append(el('span', 'pk-row-label', item.label));
        if (item.hint) row.append(el('span', 'pk-row-hint', item.hint));
        const pick = () => { const cb = onPick; dismiss(); if (cb) cb(item.value, item); };
        row.addEventListener('click', pick);
        row.addEventListener('keydown', key => {
          if (key.key === 'Enter' || key.key === ' ') { key.preventDefault(); pick(); }
        });
        list.append(row);
      });
    }

    function dismiss() {
      if (!openSheet) return;
      openSheet = null;
      const panelNow = panel;
      const scrimNow = scrim;
      const finish = () => {
        panelNow.remove();
        scrimNow.remove();
        panelNow.style.transform = '';
        unpark(parkedBelow);
        parkedBelow = [];
        if (lastFocus && lastFocus.focus) lastFocus.focus();
      };
      const m = motion();
      if (m) m.sheetOut(panelNow).addEventListener('finish', finish, { once: true });
      else finish();
      scrimNow.classList.remove('is-open');
    }

    /* only one sheet may be on screen: a picker opened from inside another sheet
       (the language list inside Settings, a club list inside a form) parks the
       one below it and brings it back when it closes, so the stack reads as one
       level deeper and one level back instead of two sheets and two scrims */
    function parkBelow() {
      const parked = [];
      document.querySelectorAll('.st-sheet, .ch-modal, .st-scrim, .ch-scrim').forEach(node => {
        if (node.hidden) return;
        node.dataset.parked = '1';
        node.hidden = true;
        parked.push(node);
      });
      return parked;
    }

    function unpark(parked) {
      (parked || []).forEach(node => {
        if (!node.isConnected) return;
        node.hidden = false;
        delete node.dataset.parked;
      });
    }

    return function open(options) {
      if (openSheet) return;
      if (!panel) build();
      items = options.items || [];
      onPick = options.onPick || null;
      titleEl.textContent = options.title || 'Choose';
      searchWrap.hidden = !options.searchable;
      searchInput.value = '';
      lastFocus = options.field || document.activeElement;
      parkedBelow = parkBelow();
      paint();
      document.body.append(scrim, panel);
      scrim.classList.add('is-open');
      openSheet = open;
      const m = motion();
      if (m) m.sheetIn(panel); else panel.style.transform = 'translate3d(0,0,0)';
      if (options.searchable) setTimeout(() => searchInput.focus(), 60);
      else setTimeout(() => { const first = list.querySelector('.pk-row'); if (first) first.focus(); }, 60);
    };
  }

  const open = sheet();

  /* a field looks like an input, opens the sheet, and keeps its own value in a
     hidden input so the form still submits a plain string */
  function field(options) {
    const opts = options || {};
    const wrap = el('div', 'pk-field-wrap');
    const button = el('button', 'pk-field');
    button.type = 'button';
    button.setAttribute('aria-haspopup', 'dialog');
    const image = el('img', 'pk-field-img');
    image.alt = '';
    image.hidden = true;
    const text = el('span', 'pk-field-text');
    const caret = el('span', 'pk-field-caret');
    caret.setAttribute('aria-hidden', 'true');
    button.append(image, text, caret);
    const input = el('input');
    input.type = 'hidden';
    if (opts.name) input.name = opts.name;
    wrap.append(button, input);

    let items = opts.items || [];
    let value = opts.value === undefined ? '' : opts.value;

    function render() {
      const chosen = items.find(item => String(item.value) === String(value));
      text.textContent = chosen ? chosen.label : (opts.placeholder || 'Choose');
      text.classList.toggle('is-placeholder', !chosen);
      if (chosen && chosen.image) {
        image.src = chosen.image;
        image.hidden = false;
      } else {
        image.hidden = true;
        image.removeAttribute('src');
      }
      input.value = chosen ? String(chosen.value) : '';
      button.setAttribute('aria-label', `${opts.label || 'Choose'}: ${chosen ? chosen.label : 'not chosen'}`);
      button.disabled = Boolean(opts.disabled);
      button.classList.toggle('is-disabled', Boolean(opts.disabled));
    }

    function openList() {
      if (button.disabled) return;
      open({
        title: opts.title || opts.label || 'Choose',
        items: items.map(item => Object.assign({}, item, { selected: String(item.value) === String(value) })),
        searchable: Boolean(opts.searchable) || items.length > 8,
        field: button,
        onPick: picked => {
          value = picked;
          render();
          if (typeof opts.onChange === 'function') opts.onChange(picked);
        },
      });
    }

    button.addEventListener('click', openList);
    render();

    return {
      element: wrap,
      button,
      get value() { return value; },
      setValue(next, silent) {
        value = next;
        render();
        if (!silent && typeof opts.onChange === 'function') opts.onChange(next);
      },
      setItems(next) {
        items = next || [];
        if (!items.some(item => String(item.value) === String(value))) value = '';
        render();
      },
      setDisabled(disabled) {
        opts.disabled = disabled;
        render();
      },
      setPlaceholder(next) {
        opts.placeholder = next;
        render();
      },
      focus() { button.focus(); },
    };
  }

  window.ReplayPicker = { field, open, get isOpen() { return Boolean(openSheet); } };
})();
