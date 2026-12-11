(function () {
  const storageKey = 'replay-ui-b-teams-v1';
  const dates = Array.from({ length: 30 }, (_, index) => {
    const date = new Date();
    date.setDate(date.getDate() - 29 + index);
    const key = [date.getFullYear(), date.getMonth() + 1, date.getDate()]
      .map(number => String(number).padStart(2, '0')).join('-');
    return { key, label: new Intl.DateTimeFormat('en', { month: 'short', day: 'numeric' }).format(date) };
  });
  const weights = [62, 80, 44, 70, 92, 30, 6, 58, 72, 50, 66, 26, 4, 2, 64, 74, 52, 44, 20, 8, 14, 6, 10, 4, 6, 0, 0, 0, 0, 0];
  const demoTeams = [
    { id: 'first', name: 'First team', level: 'Senior', players: 26, hours: 48, idle: 0, color: 'g' },
    { id: 'u18', name: 'U18', level: 'Youth', players: 22, hours: 31, idle: 1, color: 'g' },
    { id: 'u15', name: 'U15', level: 'Youth', players: 20, hours: 24, idle: 3, color: 'y' },
    { id: 'u13', name: 'U13', level: 'Youth', players: 18, hours: 9, idle: 6, color: 'r' }
  ];

  function seed() {
    return demoTeams.map((team, teamIndex) => {
      const { hours, idle, ...club } = team;
      const dailyWeights = dates.map((_, index) => {
        if (index >= 30 - idle) return 0;
        return (teamIndex === 3 ? weights[index] : weights[(index + teamIndex * 7 + 4) % 30]) || 4;
      });
      const sum = dailyWeights.reduce((total, value) => total + value, 0);
      let running = 0;
      let assigned = 0;
      const activity = Object.fromEntries(dates.map(({ key }, index) => {
        running += dailyWeights[index];
        const next = Math.round(hours * 60 * running / sum);
        const minutes = next - assigned;
        assigned = next;
        return [key, minutes];
      }));
      return { ...club, activity, demo: true };
    });
  }

  function stored() {
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey));
      if (Array.isArray(saved?.clubs) && saved.clubs.length) return saved;
    } catch { /* A browser may disable storage for a local file. */ }
    return { clubs: seed(), selectedId: 'u13' };
  }

  const state = stored();
  let dayIndex = null;
  const root = document.querySelector('[data-screen$="-teams"]');
  const mobile = root.classList.contains('mstage');
  const selected = () => state.clubs.find(club => club.id === state.selectedId) ?? state.clubs[0];
  const daily = club => dates.map(date => club.activity[date.key] ?? 0);
  const total = club => daily(club).reduce((sum, value) => sum + value, 0);
  const hours = minutes => `${Number((minutes / 60).toFixed(1))}h`;
  const latest = club => daily(club).findLastIndex(minutes => minutes > 0);

  function activityStatus(club) {
    const day = latest(club);
    if (day === -1) return 'No activity in this period';
    if (day === 29) return 'Active today';
    if (day === 28) return 'Active yesterday';
    return `${day >= 25 ? 'Active' : 'Idle'} ${29 - day} days ago`;
  }

  function save() {
    try { localStorage.setItem(storageKey, JSON.stringify(state)); }
    catch { /* Changes still work for this tab. */ }
  }

  if (mobile) {
    root.querySelector('.mhero').outerHTML = `<div class="mobile-team-panel"><div class="mobile-team-title"><div><h2 id="detailName"></h2><p id="detailNote"></p></div><b id="detailHours"></b></div><div class="sub">DAILY ACTIVITY · LAST 30 DAYS</div><div class="chart"></div><p class="day-detail" aria-live="polite"></p><button class="open" type="button" data-open-club>OPEN <span id="openName"></span></button></div>`;
    root.querySelector('.mtiles').remove();
    root.querySelectorAll('.mrow').forEach(row => row.remove());
    root.querySelector('.mbody').insertAdjacentHTML('beforeend', '<div class="mobile-clubs"></div><button class="addclub" type="button" data-add-club>+ ADD CLUB</button>');
  } else {
    root.querySelector('.clubs').innerHTML = '<div class="club-list"></div><button class="addclub" type="button" data-add-club>+ ADD CLUB</button>';
    root.querySelector('.detail .open').outerHTML = '<button class="open" type="button" data-open-club>OPEN <span id="openName"></span></button>';
    const comparison = root.querySelector('.teamrow').parentElement;
    comparison.className = 'team-comparison';
    comparison.removeAttribute('style');
    const actions = document.createElement('div');
    actions.className = 'detail-actions';
    comparison.before(actions);
    actions.append(comparison, root.querySelector('[data-open-club]'));
    root.querySelector('.axis').insertAdjacentHTML('afterend', '<p class="day-detail" aria-live="polite"></p>');
  }

  const clubList = root.querySelector(mobile ? '.mobile-clubs' : '.club-list');
  const chart = root.querySelector('.chart');
  chart.setAttribute('role', 'group');
  chart.setAttribute('aria-label', 'Daily team activity');
  const dayLabel = root.querySelector('.day-detail');
  const dialog = document.createElement('dialog');
  dialog.className = 'club-dialog';
  dialog.innerHTML = `<div class="dialog-head"><h2 id="club-dialog-title"></h2><button type="button" data-close aria-label="Close">×</button></div><div class="dialog-content"></div>`;
  dialog.setAttribute('aria-labelledby', 'club-dialog-title');
  document.body.append(dialog);
  dialog.querySelector('[data-close]').addEventListener('click', () => dialog.close());

  function clubButton(club) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `club ${club.color}`;
    button.dataset.club = club.id;
    button.innerHTML = '<span><strong></strong><small></small></span><b></b>';
    button.querySelector('strong').textContent = club.name;
    button.querySelector('small').textContent = `${club.level} · ${activityStatus(club)}`;
    button.querySelector('b').textContent = hours(total(club));
    return button;
  }

  function comparisonButton(club) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'teamrow';
    button.dataset.club = club.id;
    button.innerHTML = '<span></span><div class="track"><i></i></div><b></b>';
    button.querySelector('span').textContent = club.name;
    const peak = Math.max(1, ...state.clubs.map(total));
    const bar = button.querySelector('i');
    bar.style.width = `${total(club) / peak * 100}%`;
    bar.className = club.color;
    button.querySelector('b').textContent = hours(total(club));
    return button;
  }

  function chooseDay(index) {
    dayIndex = index;
    chart.toggleAttribute('data-has-selection', index !== null);
    chart.querySelectorAll('button').forEach((button, day) => button.setAttribute('aria-pressed', String(day === index)));
    const club = selected();
    dayLabel.textContent = index === null ? 'Select a bar to see the minutes logged that day.' : `${dates[index].label} · ${daily(club)[index]} min · ${club.name}`;
  }

  function render() {
    const club = selected();
    const time = daily(club);
    const peak = Math.max(1, ...time);
    const attention = latest(club) < 25;
    clubList.replaceChildren(...state.clubs.map(clubButton));
    root.querySelector('.team-comparison')?.replaceChildren(...state.clubs.map(comparisonButton));
    root.querySelectorAll('[data-club]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.club === club.id));
      button.classList.toggle('on', button.dataset.club === club.id);
    });
    const detailName = root.querySelector('#detailName');
    detailName.textContent = club.name;
    detailName.toggleAttribute('data-long-name', club.name.length > 12);
    root.querySelector('#detailHours').textContent = hours(total(club));
    root.querySelector('#openName').textContent = club.name;
    root.querySelector('#detailNote').textContent = `${club.players} players · ${activityStatus(club)}${club.demo ? ' · Demo team' : ''}`;
    if (!mobile) {
      const tag = root.querySelector('.detail .tag');
      tag.textContent = attention ? 'NEEDS ATTENTION' : 'ACTIVE TEAM';
      tag.classList.toggle('red', attention);
      root.querySelector('#detailLede').textContent = attention ? 'LOW RECENT ACTIVITY' : 'REVIEW TEAM ACTIVITY';
      root.querySelector('.pagehead p').textContent = `${state.clubs.length} teams · ${state.clubs.reduce((sum, item) => sum + item.players, 0)} players · ${hours(state.clubs.reduce((sum, item) => sum + total(item), 0))} logged in 30 days · Demo workspace`;
    }
    chart.replaceChildren(...time.map((minutes, index) => {
      const button = document.createElement('button');
      button.className = `day-bar ${attention && index >= 14 ? 'r' : 'y'}`;
      button.type = 'button';
      button.dataset.day = index;
      button.style.setProperty('--height', `${Math.max(2, minutes / peak * 93)}%`);
      button.setAttribute('aria-label', `${dates[index].label}: ${minutes} minutes`);
      button.title = `${dates[index].label} · ${minutes} min`;
      return button;
    }));
    chooseDay(dayIndex);
    window.dispatchEvent(new Event('replay-teams-change'));
  }

  function showForm(title, content, onSave) {
    const area = dialog.querySelector('.dialog-content');
    dialog.querySelector('h2').textContent = title;
    area.innerHTML = `<form>${content}<p class="form-error" role="alert"></p><button type="submit" class="app-cta">Save</button></form>`;
    area.querySelector('form').addEventListener('submit', event => {
      event.preventDefault();
      const error = onSave(new FormData(event.currentTarget));
      if (error) { area.querySelector('.form-error').textContent = error; return; }
      dialog.close();
      save();
      render();
    });
    dialog.showModal();
  }

  root.addEventListener('click', event => {
    const clubButton = event.target.closest('[data-club]');
    const dayButton = event.target.closest('[data-day]');
    if (clubButton) {
      state.selectedId = clubButton.dataset.club;
      dayIndex = null;
      save();
      const fromComparison = clubButton.classList.contains('teamrow');
      render();
      const focusScope = fromComparison ? root.querySelector('.team-comparison') : clubList;
      [...focusScope.querySelectorAll('[data-club]')].find(button => button.dataset.club === state.selectedId)?.focus();
    } else if (dayButton) chooseDay(Number(dayButton.dataset.day));
    else if (event.target.closest('[data-add-club]')) {
      showForm('Add a club', '<label>Club name<input name="name" required maxlength="28"></label><label>Level<select name="level"><option>Youth</option><option>Senior</option></select></label><label>Players<input name="players" type="number" min="0" max="999" value="0" required></label>', data => {
        const name = data.get('name').trim();
        if (!name) return 'Enter a club name.';
        if (state.clubs.some(club => club.name.toLowerCase() === name.toLowerCase())) return 'This club already exists.';
        const club = { id: `club-${Date.now()}`, name, level: data.get('level'), players: Number(data.get('players')), color: 'g', activity: {} };
        state.clubs.push(club);
        state.selectedId = club.id;
        dayIndex = null;
        return null;
      });
    } else if (event.target.closest('[data-open-club]')) {
      const club = selected();
      const date = dates[dayIndex ?? 29];
      showForm(club.name, `<p>Log activity for ${date.label}. Select a different date on the chart to edit that day.</p><label>Minutes<input name="minutes" type="number" min="0" max="1440" value="${club.activity[date.key] ?? 0}" required></label>`, data => {
        club.activity[date.key] = Number(data.get('minutes'));
        return null;
      });
    }
  });

  window.replayTeams = { get clubs() { return state.clubs; }, total, hours, select(id) { state.selectedId = id; dayIndex = null; save(); render(); } };
  render();
})();
