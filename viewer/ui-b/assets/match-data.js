// Derived from the bundled 30-second scenario and the Stage 11 decision records.
window.replaySampleMatch = {
  "duration": 30000,
  "frameCount": 750,
  "tracks": 33,
  "segments": [
    {
      "start": 0,
      "end": 5000,
      "frames": 125,
      "observed": 87,
      "inferred": 6
    },
    {
      "start": 5000,
      "end": 10000,
      "frames": 125,
      "observed": 117,
      "inferred": 8
    },
    {
      "start": 10000,
      "end": 15000,
      "frames": 125,
      "observed": 108,
      "inferred": 17
    },
    {
      "start": 15000,
      "end": 20000,
      "frames": 125,
      "observed": 108,
      "inferred": 17
    },
    {
      "start": 20000,
      "end": 25000,
      "frames": 125,
      "observed": 86,
      "inferred": 39
    },
    {
      "start": 25000,
      "end": 30000,
      "frames": 125,
      "observed": 82,
      "inferred": 33
    }
  ],
  "moments": [
    {
      "time": 880,
      "action": "DRIVE",
      "actor": 30,
      "reference": 19
    }
  ],
  "positions": [
    {
      "name": "P003",
      "id": 3,
      "team": "TEAM_B",
      "x": 68.22,
      "y": 11.5
    },
    {
      "name": "P004",
      "id": 4,
      "team": "TEAM_B",
      "x": 47.9,
      "y": 36.53
    },
    {
      "name": "P005",
      "id": 5,
      "team": "TEAM_A",
      "x": 47.61,
      "y": 12.25
    },
    {
      "name": "P006",
      "id": 6,
      "team": "TEAM_B",
      "x": 51.02,
      "y": 14.98
    },
    {
      "name": "P007",
      "id": 7,
      "team": "TEAM_B",
      "x": 69.46,
      "y": 35.7
    },
    {
      "name": "P008",
      "id": 8,
      "team": "TEAM_B",
      "x": 61.5,
      "y": 35.92
    },
    {
      "name": "P009",
      "id": 9,
      "team": "TEAM_A",
      "x": 45.72,
      "y": 34.17
    },
    {
      "name": "P010",
      "id": 10,
      "team": "TEAM_A",
      "x": 53.42,
      "y": 21.84
    },
    {
      "name": "P011",
      "id": 11,
      "team": "TEAM_A",
      "x": 48.08,
      "y": 68.98
    },
    {
      "name": "P012",
      "id": 12,
      "team": "TEAM_B",
      "x": 61.13,
      "y": 53.42
    },
    {
      "name": "P014",
      "id": 14,
      "team": "TEAM_A",
      "x": 67.48,
      "y": 38.92
    },
    {
      "name": "P015",
      "id": 15,
      "team": "TEAM_B",
      "x": 69.36,
      "y": 43.93
    },
    {
      "name": "P016",
      "id": 16,
      "team": "TEAM_B",
      "x": 68.1,
      "y": 64.42
    },
    {
      "name": "P018",
      "id": 18,
      "team": "TEAM_B",
      "x": 58.36,
      "y": 15.36
    },
    {
      "name": "P019",
      "id": 19,
      "team": "TEAM_A",
      "x": 68.88,
      "y": 53.34
    },
    {
      "name": "P020",
      "id": 20,
      "team": "TEAM_A",
      "x": 56.93,
      "y": 43.52
    },
    {
      "name": "P022",
      "id": 22,
      "team": "TEAM_A",
      "x": 66.46,
      "y": 87.49
    },
    {
      "name": "P023",
      "id": 23,
      "team": "TEAM_B",
      "x": 60.77,
      "y": 6.82
    },
    {
      "name": "P025",
      "id": 25,
      "team": "TEAM_A",
      "x": 61.6,
      "y": 11.11
    }
  ]
};
// Coach and player workspace sample data. The same numbers are used on every
// screen: match 15 has 6 flagged mistakes (3 fixed), the season has 61, and the
// three clips waiting in #10's app are the three open clips from his own list.
window.replayCoach = {
  club: 'NILE FC U18',
  league: 'Egyptian Premier League · Youth',
  coach: 'Hazem Salem',
  squad: 24,
  match: { number: 15, opponent: 'Delta Academy', date: '22 Dec', score: '2\u20131', clips: 30, mistakes: 6, fixed: 3, replayed: 3 },
  season: { matches: 15, clips: 1284, mistakes: 61, xgLost: 4.28, fixedRate: 31, repeatPlayers: 9, mrSessions: 9 },
  types: [
    { id: 'pass', label: 'Wrong pass', count: 24 },
    { id: 'mark', label: 'Lost mark', count: 14 },
    { id: 'press', label: 'Late press', count: 9 },
    { id: 'shape', label: 'Shape broke', count: 7 },
    { id: 'watch', label: 'Ball watching', count: 4 },
    { id: 'recover', label: 'Slow recovery', count: 3 }
  ],
  players: [
    { number: 10, name: 'Youssef Hany', count: 12, position: 'Left wing', age: 17, minutes: 1140 },
    { number: 4, name: 'Omar Tarek', count: 9, position: 'Centre back', age: 17, minutes: 1290 },
    { number: 6, name: 'Karim Fouad', count: 8, position: 'Midfield', age: 18, minutes: 1215 },
    { number: 8, name: 'Ahmed Selim', count: 6, position: 'Midfield', age: 17, minutes: 1080 },
    { number: 5, name: 'Hassan Kamal', count: 5, position: 'Centre back', age: 18, minutes: 1170 }
  ],
  // at = position in the bundled 30-second reconstruction, used by the replay action.
  mistakes: [
    { id: 'm15-3236', clock: '32:36', at: 0.88, type: 'pass', label: 'Wrong pass', number: 10, player: 'Youssef Hany',
      xg: -0.18, state: 'open', match: 15, opponent: 'Delta Academy', better: '21 \u2192 92 was open',
      note: 'He forced it into 21 with two defenders on him. The switch to 92 was open on the far side. Delta won it back and got a shot away inside four seconds.' },
    { id: 'm15-2812', clock: '28:12', at: 2.4, type: 'press', label: 'Late press', number: 6, player: 'Karim Fouad',
      xg: -0.09, state: 'open', match: 15, opponent: 'Delta Academy', better: 'Hold, then press together',
      note: 'He pressed alone two seconds after the trigger. The line behind him never stepped, so the pass went through the gap he left.' },
    { id: 'm15-1940', clock: '19:40', at: 4.1, type: 'mark', label: 'Lost mark', number: 4, player: 'Omar Tarek',
      xg: -0.24, state: 'open', match: 15, opponent: 'Delta Academy', better: 'Check your shoulder first',
      note: 'He followed the runner and lost the ball-side shoulder. The cross found the player he left, not the one he chased.' },
    { id: 'm15-1105', clock: '11:05', at: 6.7, type: 'shape', label: 'Shape broke', number: 8, player: 'Ahmed Selim',
      xg: -0.12, state: 'fixed', match: 15, opponent: 'Delta Academy', better: 'Hold the central lane',
      note: 'He stepped out of the midfield three to press and left the centre open. Replayed on 22 Dec and fixed in the same session.' },
    { id: 'm15-6318', clock: '63:18', at: 9.3, type: 'press', label: 'Late press', number: 6, player: 'Karim Fouad',
      xg: -0.15, state: 'fixed', match: 15, opponent: 'Delta Academy', better: 'Press on the pass, not after it',
      note: 'Second late press of the match, same player. The trigger was the backwards pass and he moved a beat late. Fixed in the 22 Dec session.' },
    { id: 'm15-7104', clock: '71:04', at: 12.5, type: 'watch', label: 'Ball watching', number: 5, player: 'Hassan Kamal',
      xg: -0.11, state: 'fixed', match: 15, opponent: 'Delta Academy', better: 'Track the runner, not the ball',
      note: 'Eyes on the ball for three seconds while the runner went behind him. Fixed in the 22 Dec session.' },
    { id: 'm14-0814', clock: '08:14', at: 16.8, type: 'pass', label: 'Wrong pass', number: 10, player: 'Youssef Hany',
      xg: -0.16, state: 'open', match: 14, opponent: 'Zamalek', better: 'Play the return ball',
      note: 'Same pattern as match 15: he took the harder pass under pressure instead of the return ball behind the press.' },
    { id: 'm13-5502', clock: '55:02', at: 21.2, type: 'pass', label: 'Wrong pass', number: 10, player: 'Youssef Hany',
      xg: -0.09, state: 'open', match: 13, opponent: 'Pyramids', better: 'Switch to the far side',
      note: 'The switch was on and he played inside. Pyramids turned it into a counter down his side.' }
  ],
  series: [
    { match: 11, opponent: 'Zamalek', score: '2\u20132', wrongPasses: 4, spark: [4, 5, 4] },
    { match: 12, opponent: 'Pyramids', score: '0\u20131', wrongPasses: 3, spark: [4, 3, 3] },
    { match: 13, opponent: 'Al Ahly', score: '1\u20133', wrongPasses: 3, spark: [3, 3, 3] },
    { match: 14, opponent: 'Ismaily', score: '2\u20130', wrongPasses: 2, spark: [3, 2, 2] },
    { match: 15, opponent: 'Delta Academy', score: '2\u20131', wrongPasses: 1, spark: [2, 2, 1] }
  ],
  playerFocus: {
    number: 10, name: 'Youssef Hany', position: 'Left wing', age: 17, minutes: 1140,
    perMatch: 1, previous: 4, squadAverage: 2.4,
    replayed: 14, assigned: 17, fixed: 1, fixedOf: 1,
    rightChoice: 62, rightChoiceNow: 81,
    types: [
      { label: 'Wrong pass', count: 7 },
      { label: 'Lost mark', count: 3 },
      { label: 'Late press', count: 1 },
      { label: 'Shape broke', count: 1 }
    ]
  },
  app: { waiting: 3, seasonMistakes: 12, replayed: 14, assigned: 17, fixedRate: 31, sessions: 9, lastOpened: '2 days ago' }
};
