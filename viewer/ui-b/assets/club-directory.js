/* Country -> league -> club, for the account request form.

   The list is a file, not a call: assets/directory.json is built once (see
   scripts/build-directory.mjs) and every visitor reads the same copy, so the
   form costs no API requests. A club that is not in the file is never blocked:
   the "my club is not listed" box takes a typed name.

   Each of the three choices is a RE:PLAY picker field (assets/picker-sheet.js):
   it looks like the inputs around it and opens a bottom sheet with the flag, the
   league badge or the club crest on every row, and a search field inside the
   club sheet. No native select is used anywhere in the form, because on a phone
   the OS picker breaks the look and a long list inside the form pushes it
   around.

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

  /* the slot keeps its data-dir-* name, so the page and the tests can still
     find country, league and club where the markup put them */
  function host(selector) {
    const node = document.querySelector(selector);
    if (!node) return null;
    const box = document.createElement('div');
    box.className = 'dir-slot';
    for (const attr of Array.from(node.attributes)) {
      if (attr.name.indexOf('data-') === 0) box.setAttribute(attr.name, attr.value);
    }
    node.replaceWith(box);
    return box;
  }

  function mount(root) {
    const picker = window.ReplayPicker;
    const scope = root || document;
    const countrySlot = scope.querySelector('[data-dir-country]');
    if (!countrySlot || countrySlot.dataset.mounted || !picker) return;
    countrySlot.dataset.mounted = '1';

    const countryBox = host('[data-dir-country]');
    const leagueBox = host('[data-dir-league]');
    const clubBox = host('[data-dir-club]');
    const value = document.querySelector('[data-dir-value]');
    const notListed = document.querySelector('[data-dir-notlisted]');
    const form = countryBox && countryBox.closest('form');
    if (!countryBox || !leagueBox || !clubBox || !value) return;

    let data = null;

    const country = picker.field({
      name: 'country',
      label: 'Country',
      title: 'Choose a country',
      placeholder: 'Pick a country',
      disabled: true,
      items: [],
      onChange: () => { paintLeagues(); },
    });
    const league = picker.field({
      name: 'league',
      label: 'League',
      title: 'Choose a league',
      placeholder: 'Pick a country first',
      disabled: true,
      items: [],
      onChange: () => { paintClubs(); },
    });
    const club = picker.field({
      name: 'club-choice',
      label: 'Club',
      title: 'Choose a club',
      placeholder: 'Pick a league first',
      searchable: true,
      disabled: true,
      items: [],
      onChange: () => {
        value.value = club.value;
        if (notListed) notListed.checked = false;
        value.readOnly = true;
      },
    });
    countryBox.append(country.element);
    leagueBox.append(league.element);
    clubBox.append(club.element);

    /* the role is a picker too: same field, same sheet, so the form has no
       native select anywhere */
    const roleSlot = document.querySelector('[data-role-field]');
    if (roleSlot) {
      let roleItems = [];
      try { roleItems = JSON.parse(roleSlot.dataset.roleItems || '[]'); } catch (err) { roleItems = []; }
      const roleInput = roleSlot.parentElement && roleSlot.parentElement.querySelector('input[name="role"]');
      const roleField = picker.field({
        name: 'role-choice',
        label: 'Role',
        title: 'Choose your role',
        items: roleItems,
        value: roleInput ? roleInput.value : (roleItems[0] && roleItems[0].value),
        onChange: picked => { if (roleInput) roleInput.value = picked; },
      });
      roleField.element.setAttribute('data-role-field', '');
      roleSlot.replaceWith(roleField.element);
    }

    function entryFor(name) {
      return data && data.countries ? data.countries.find(c => c.name === name) : null;
    }

    function leagueFor(entry, id) {
      return entry && entry.leagues ? entry.leagues.find(l => String(l.id) === String(id)) : null;
    }

    function paintLeagues() {
      const entry = entryFor(country.value);
      league.setValue('', true);
      club.setItems([]);
      club.setValue('', true);
      club.setDisabled(true);
      club.setPlaceholder('Pick a league first');
      if (!entry) {
        league.setItems([]);
        league.setDisabled(true);
        league.setPlaceholder('Pick a country first');
        return;
      }
      league.setItems(entry.leagues.map(l => ({ value: String(l.id), label: l.name, image: l.logo })));
      league.setDisabled(false);
      league.setPlaceholder('Pick a league');
    }

    function paintClubs() {
      const entry = entryFor(country.value);
      const comp = leagueFor(entry, league.value);
      club.setValue('', true);
      if (!comp) {
        club.setItems([]);
        club.setDisabled(true);
        club.setPlaceholder('Pick a league first');
        return;
      }
      club.setItems(comp.clubs.map(c => ({ value: c.name, label: c.name, image: c.crest })));
      club.setDisabled(false);
      club.setPlaceholder('Pick a club');
    }

    if (notListed) {
      notListed.addEventListener('change', () => {
        const typed = notListed.checked;
        value.readOnly = !typed;
        value.classList.toggle('is-typing', typed);
        if (typed) {
          club.setValue('', true);
          value.value = '';
          value.placeholder = 'Type your club name';
          value.focus();
        } else {
          value.placeholder = 'Pick a club above';
          value.value = club.value;
        }
      });
    }

    /* the request carries the club plus where it sits, so the admin reading the
       queue knows which league the club asked about */
    if (form) {
      form.addEventListener('submit', () => {
        const entry = entryFor(country.value);
        const comp = leagueFor(entry, league.value);
        const typed = notListed && notListed.checked;
        if (!typed && club.value && comp) value.value = `${club.value} — ${comp.name}, ${entry.name}`;
      }, true);
    }

    load().then(json => {
      data = json;
      if (!data || !data.countries || !data.countries.length) {
        country.setItems([]);
        country.setDisabled(true);
        country.setPlaceholder('Club list unavailable');
        if (notListed) { notListed.checked = true; notListed.dispatchEvent(new Event('change')); }
        return;
      }
      country.setItems(data.countries.map(c => ({ value: c.name, label: c.name, image: c.flag })));
      country.setDisabled(false);
      country.setPlaceholder('Pick a country');
      paintLeagues();
    });
  }

  window.ReplayClubDirectory = { mount, load };
})();
