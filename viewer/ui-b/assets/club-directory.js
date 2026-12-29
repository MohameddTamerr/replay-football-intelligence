/* Country -> league -> club, for the account request form.

   The list is a file, not a call: assets/directory.json is built once (see
   scripts/build-directory.mjs) and every visitor reads the same copy, so the
   form costs no API requests. A club that is not in the file is never blocked:
   the "my club is not listed" box takes a typed name.

   The form still submits one field, `club`, exactly as before, so the request
   row and the admin queue did not change. */
(function () {
  /* the list sits beside this script, not beside the page */
  const HERE = (document.currentScript && document.currentScript.src)
    ? new URL('.', document.currentScript.src)
    : new URL('.', document.baseURI);
  const FILE = 'directory.json';
  let directoryPromise = null;

  function load() {
    if (!directoryPromise) {
      directoryPromise = fetch(new URL(FILE, HERE).href)
        .then(res => (res.ok ? res.json() : null))
        .catch(() => null);
    }
    return directoryPromise;
  }

  function option(value, label) {
    const el = document.createElement('option');
    el.value = value;
    el.textContent = label;
    return el;
  }

  function mount(root) {
    const host = (root || document).querySelector('[data-dir-country]');
    if (!host || host.dataset.mounted) return;
    host.dataset.mounted = '1';
    const country = host;
    const league = document.querySelector('[data-dir-league]');
    const flag = document.querySelector('[data-dir-flag]');
    const logo = document.querySelector('[data-dir-logo]');
    const search = document.querySelector('[data-dir-search]');
    const list = document.querySelector('[data-dir-clubs]');
    const value = document.querySelector('[data-dir-value]');
    const notListed = document.querySelector('[data-dir-notlisted]');
    const form = host.closest('form');
    if (!league || !list || !value) return;

    let data = null;
    let chosen = '';

    function paintClubs() {
      const entry = data && data.countries.find(c => c.name === country.value);
      const comp = entry && entry.leagues.find(l => String(l.id) === league.value);
      const term = search.value.trim().toLowerCase();
      list.innerHTML = '';
      if (!comp) return;
      const clubs = comp.clubs.filter(club => !term || club.name.toLowerCase().includes(term));
      if (!clubs.length) {
        const empty = document.createElement('li');
        empty.className = 'dir-empty';
        empty.textContent = 'No club matches that name. Tick “my club is not listed”.';
        list.append(empty);
        return;
      }
      clubs.forEach(club => {
        const item = document.createElement('li');
        item.setAttribute('role', 'option');
        item.dataset.club = club.name;
        item.setAttribute('aria-selected', String(club.name === chosen));
        const img = document.createElement('img');
        img.src = club.crest;
        img.alt = '';
        img.loading = 'lazy';
        const name = document.createElement('span');
        name.textContent = club.name;
        item.append(img, name);
        list.append(item);
      });
    }

    function paintLeagues() {
      const entry = data && data.countries.find(c => c.name === country.value);
      league.innerHTML = '';
      league.disabled = !entry;
      search.disabled = true;
      list.innerHTML = '';
      chosen = '';
      if (!entry) return;
      league.append(option('', 'Pick a league'));
      entry.leagues.forEach(l => league.append(option(String(l.id), l.name)));
      league.disabled = false;
    }

    function sync() {
      const entry = data && data.countries.find(c => c.name === country.value);
      /* the flag rides on the select itself: a separate image next to a native
         select never lines up with the control on every browser */
      if (flag) flag.hidden = true;
      if (entry && entry.flag) {
        country.style.backgroundImage = `url("${entry.flag}")`;
        country.classList.add('has-flag');
      } else {
        country.style.removeProperty('background-image');
        country.classList.remove('has-flag');
      }
      const comp = entry && entry.leagues.find(l => String(l.id) === league.value);
      if (logo) logo.hidden = true;
      if (comp && comp.logo) {
        league.style.backgroundImage = `url("${comp.logo}")`;
        league.classList.add('has-flag');
      } else {
        league.style.removeProperty('background-image');
        league.classList.remove('has-flag');
      }
      search.disabled = !comp;
      if (!comp) { search.value = ''; }
      paintClubs();
    }

    country.addEventListener('change', () => { paintLeagues(); sync(); });
    league.addEventListener('change', sync);
    search.addEventListener('input', paintClubs);
    list.addEventListener('click', event => {
      const item = event.target.closest('[data-club]');
      if (!item) return;
      chosen = item.dataset.club;
      value.value = chosen;
      list.querySelectorAll('[data-club]').forEach(el => el.setAttribute('aria-selected', String(el.dataset.club === chosen)));
      if (notListed) notListed.checked = false;
      value.readOnly = true;
    });

    if (notListed) {
      notListed.addEventListener('change', () => {
        const typed = notListed.checked;
        value.readOnly = !typed;
        value.classList.toggle('is-typing', typed);
        if (typed) {
          chosen = '';
          value.value = '';
          value.placeholder = 'Type your club name';
          value.focus();
        } else {
          value.placeholder = 'Pick a club above';
        }
      });
    }

    /* the request carries the club plus where it sits, so the admin reading the
       queue knows which league the club asked about */
    if (form) {
      form.addEventListener('submit', () => {
        const entry = data && data.countries.find(c => c.name === country.value);
        const comp = entry && entry.leagues.find(l => String(l.id) === league.value);
        const typed = notListed && notListed.checked;
        if (!typed && chosen && comp) value.value = `${chosen} — ${comp.name}, ${entry.name}`;
      }, true);
    }

    load().then(json => {
      data = json;
      country.innerHTML = '';
      if (!data || !data.countries || !data.countries.length) {
        country.append(option('', 'Club list unavailable'));
        country.disabled = true;
        if (notListed) { notListed.checked = true; notListed.dispatchEvent(new Event('change')); }
        return;
      }
      country.append(option('', 'Pick a country'));
      data.countries.forEach(c => country.append(option(c.name, c.name)));
      country.disabled = false;
      paintLeagues();
      sync();
    });
  }

  window.ReplayClubDirectory = { mount, load };
})();
