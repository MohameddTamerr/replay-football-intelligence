const capture = name => `video/work/captures/${name}.mp4`;
const stage = (name, file) => `outputs/validation/${name}/${file}.mp4`;
const sample = 'data/test/sample_match.mp4';
const known = 'data/test/known_true_replay.mp4';
const replay = 'data/test/broadcast_replay_test.mp4';

export const recut = [
  { from: 0, to: 8, card: 'title' },
  { from: 8, to: 14, src: sample, start: 1, section: 'The problem', title: 'One play. One broadcast angle.' },
  { from: 14, to: 20, src: replay, start: 38, section: 'The problem', title: 'The camera follows the ball.' },
  { from: 20, to: 26, src: known, start: 25.6, section: 'The problem', title: 'A cut breaks spatial continuity.' },
  { from: 26, to: 32, src: stage('stage_02', 'calibration_overlay'), start: 6, section: 'The problem', title: 'The pitch has to be recovered.' },
  { from: 32, to: 36, src: stage('stage_07', 'action_spotting_overlay'), start: 9, section: 'The problem', title: 'A coach can flag the moment.' },
  { from: 36, to: 40, src: stage('combined_pipeline_v2/sample_match', 'tactical_minimap'), start: 22, section: 'The problem', title: 'Give the player a way back into it.' },
  { from: 40, to: 46, src: sample, start: 21, section: 'Match', title: 'Start with the source broadcast.' },
  { from: 46, to: 52, src: stage('combined_pipeline_v2/sample_match', 'annotated'), start: 16, section: 'Match', title: 'Track the entities through the play.' },
  { from: 52, to: 59, src: stage('combined_best_pipeline/sample_match', 'side_by_side_tactical_2d'), start: 9, section: 'Analyse', title: 'Project the tracks onto a metric pitch.' },
  { from: 59, to: 65, src: stage('stage_11', 'mistake_context_overlay'), section: 'Analyse', title: 'Inspect a flagged carry.' },
  { from: 65, to: 73, src: capture('orbit'), section: 'Recreate', title: 'Tactical view · frame 22 at 0.880 s' },
  { from: 73, to: 79, src: capture('push') },
  { from: 79, to: 95, src: 'video/work/viewer-chapter.mp4' },
  { from: 95, to: 101, src: capture('first-person'), section: 'Replay', title: 'First person · P019 at player height' },
  { from: 101, to: 105, src: 'video/public/reference-option.mp4', section: 'Replay', title: 'Compare the carry with the proposed pass.' },
  { from: 105, to: 110, src: capture('coach-metrics'), start: 1, section: 'Measure', title: 'Switch the analysis without leaving the clip.' },
  { from: 110, to: 115, src: capture('tacticore'), section: 'Companion project · TactiCore', title: 'Compare observed play with a what-if scenario.' },
  { from: 115, to: 121, metric: 0 },
  { from: 121, to: 127, metric: 1 },
  { from: 127, to: 133, metric: 2 },
  { from: 133, to: 140, metric: 3 },
  { from: 140, to: 145, card: 'roadmap', item: 0 },
  { from: 145, to: 150, card: 'roadmap', item: 1 },
  { from: 150, to: 155, card: 'roadmap', item: 2 },
  { from: 155, to: 160, src: capture('tactical-play'), start: 1, section: 'RE:PLAY demo', title: '[DEMO LINK]' },
  { from: 160, to: 165, card: 'closing' },
];
