/* Team activity: the 30-day window, the four demo teams and the sums both
   interfaces show. No DOM and no storage, so UI A and UI B share one copy. */
(function () {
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

  window.replayTeamData = { dates, seed, daily, total, hours, latest, activityStatus };
})();
