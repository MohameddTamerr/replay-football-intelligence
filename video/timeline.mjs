export const shots = [
  { from: 0, to: 8, card: 'title' },
  { from: 8, to: 24, section: 'The problem', title: 'The coach sees the mistake.', src: 'source.mp4' },
  { from: 24, to: 40, section: 'The problem', title: 'The player never gets that moment back.', src: 'source.mp4', start: 14 },
  { from: 40, to: 54, section: 'Match', title: 'Start with the broadcast.', detail: 'Keep the original play tied to the clip timestamp.', src: 'source.mp4', start: 2 },
  { from: 54, to: 68, section: 'Analyse', title: 'Read the match evidence.', detail: 'Player tracking and a metric pitch projection from the same clip.', src: 'analysis.mp4' },
  { from: 68, to: 76, section: 'Recreate', title: 'Orbit the pitch.', detail: 'The viewer’s tactical camera, frozen at frame 22 · 0.880 s.', src: 'orbit.mp4' },
  { from: 76, to: 82, section: 'Recreate', src: 'push.mp4', fullBleed: true },
  { from: 82, to: 88, section: 'Replay', title: 'See it from player height.', detail: 'Observed tracker P019. The viewer simulates the look direction.', src: 'first-person.mp4' },
  { from: 88, to: 95, section: 'Replay', title: 'Watch the carry.', detail: 'Original play at 0.5× speed.', src: 'replay-half.mp4' },
  { from: 95, to: 98.5, section: 'Replay', title: 'Replay at match speed.', detail: 'The same original play at 1× speed.', src: 'replay-normal.mp4' },
  { from: 98.5, to: 102, section: 'Replay', title: 'Review the passing option.', detail: 'Stage 11 compares the actual carry with a possible pass to P019.', src: 'reference-option.mp4' },
  { from: 102, to: 110, section: 'Measure', title: 'Review player occupancy.', detail: 'The highlighted point marks P019 at the event peak. The heatmap covers the clip.', src: 'push.mp4', start: 3.2, available: 2.75 },
  { from: 110, to: 140, card: 'evidence' },
  { from: 140, to: 155, card: 'roadmap' },
  { from: 155, to: 165, card: 'closing' },
];

export const platform = 'AI Sports Intelligence & Mixed Reality Training Platform';
export const credit = 'RE:PLAY team · Arab Academy for Science, Technology & Maritime Transport';
export const roadmap = ['OpenXR headset orientation', 'Mixed reality spatial anchors and boundaries', 'Headset-based decision training'];

export const evidenceCards = metrics => [
  [metrics.python, '', 'Python tests passed in the recorded CV41 full-suite run.'],
  [metrics.javascript, '', 'JavaScript tests passed in the tactical viewer suite.'],
  [metrics.clipSeconds, ' s', 'Match clip reconstructed end to end.'],
  [metrics.unavailable, ` of ${metrics.total.toLocaleString('en-US')}`, `Frames without calibration on the ${metrics.limitSeconds}-second clip.`],
];
