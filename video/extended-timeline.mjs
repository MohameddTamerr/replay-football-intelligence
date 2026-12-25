import { recut } from './recut-timeline.mjs';

const validation = 'outputs/validation/';
const captures = 'video/work/captures/';
const match = 'data/test/known_true_replay.mp4';
const footage = (seconds, src, start, section, title) => ({ seconds, src, start, section, title });
const proof = (seconds, src, start, section, title) => footage(seconds, validation + src, start, section, title);
const live = (seconds, src, section, title) => footage(seconds, captures + src + '.mp4', 0, section, title);

const extensions = new Map([
  [52, [
    proof(6, 'stage_03/detection_overlay.mp4', 2, 'Computer vision', 'Detect players, officials, and the ball.'),
    proof(6, 'stage_05/identity_overlay_fixed.mp4', 12, 'Computer vision', 'Build tracker and team identities.'),
    proof(6, 'ball_reliability_patch/ball_reliability_overlay.mp4', 9, 'Computer vision', 'Keep observed and inferred ball states visible.'),
    proof(6, 'broadcast_transition_patch/cut_0013_temporal_proof.mp4', 6, 'Broadcast analysis', 'Inspect a broadcast transition in context.'),
    proof(6, 'cross_view_replay_patch/known_true_replay_cross_view_temporal_proof.mp4', 3, 'Broadcast analysis', 'Compare a replay candidate across camera views.'),
  ]],
  [95, [
    proof(5, 'phase3d21/locomotion_before_after.mp4', 0, 'Player motion', 'Compare the two locomotion renders.'),
    proof(6, 'phase3d22/rigged_locomotion_lab.mp4', 0, 'Experimental motion lab', 'Inspect authored animation in isolation.'),
    proof(3, 'phase3d22/video_b_run_sprint.mp4', 0, 'Experimental motion lab', 'Review the run-to-sprint transition.'),
    proof(2, 'phase3d22/video_d_procedural_vs_rigged.mp4', 0, 'Experimental motion lab', 'Compare procedural and rigged playback.'),
    proof(2, 'phase3d22/video_c_stop_turn_limit.mp4', 0.5, 'Experimental motion lab', 'Flag unsupported turn animations.'),
  ]],
  [101, [
    live(12, 'decision-training', 'Player training', 'Pause the play and record a decision.'),
    proof(9, 'phase3d13_gaze/browser_demo/gaze_modes_browser_demo.mp4', 3, 'Player training', 'Compare assisted look with other camera modes.'),
    proof(10, 'phase3d14_head_scanning/browser_demo/scanning_experiences_demo.mp4', 1, 'Player training', 'Review a desktop scanning exercise.'),
    proof(8, 'phase3d15/browser_demo/phase3d15_coach_training_demo.mp4', 2, 'Player training', 'Send a selected moment from Coach Mode to training.'),
  ]],
  [110, [
    live(12, 'coach-review', 'Coach review', 'Inspect a candidate and its evidence.'),
    live(8, 'coach-annotation', 'Coach review', 'Keep coach interpretations separate from observations.'),
    live(8, 'coach-source', 'Coach review', 'Reopen the same moment in source video and 3D.'),
    live(8, 'coach-coverage', 'Coach review', 'Check how much of the clip supports the analysis.'),
  ]],
  [115, [
    footage(6, match, 65, 'Calibration validation', 'This interval has pitch calibration.'),
    footage(6, match, 76, 'Calibration validation', 'Calibration is unavailable in this interval.'),
  ]],
]);

function extend() {
  let cursor = 0;
  const place = ({ seconds, ...shot }) => {
    const from = cursor;
    cursor += seconds;
    return { ...shot, from, to: cursor };
  };
  return recut.flatMap(({ from, to, ...shot }) => [
    ...(extensions.get(from) ?? []).map(place),
    place({ ...shot, seconds: to - from }),
  ]);
}

export const extended = extend();

const captions = new Map([
  [8, 'The broadcast only shows what fits inside the frame.'],
  [14, 'As the camera pans, the players move across the image.'],
  [20, 'A camera cut changes the view in a single frame.'],
  [26, 'The pitch lines tell us where the camera is pointing.'],
  [32, 'The pass marker shows when the system spotted an action.'],
  [36, 'The same positions, projected onto a top-down pitch.'],
  [40, 'This is the original broadcast, before tracking.'],
  [46, 'Player boxes stay on screen as the play moves.'],
  [52, 'The detector finds players, officials and the ball.'],
  [58, 'Track IDs let us follow players from frame to frame.'],
  [64, 'When the ball disappears, the overlay marks estimates separately.'],
  [70, 'We review the footage on both sides of the cut.'],
  [76, 'Side by side, we can check if it’s the same play.'],
  [82, 'On the right, those tracks become positions on the pitch.'],
  [89, 'The decision audit flags this carry for review.'],
  [95, 'Frame 22 is frozen. Only the camera moves.'],
  [103, 'The dot marks P019 at the selected moment on the heatmap.'],
  [125, 'Same tracked path, two ways of animating the player.'],
  [130, 'In the lab, we can see how each stride looks.'],
  [136, 'Watch the stride lengthen as the player speeds up.'],
  [139, 'Procedural movement and skeletal animation, side by side.'],
  [141, 'Some turns are still unavailable in the animation set.'],
  [143, 'At eye level, nearby players can block parts of the view.'],
  [149, 'Freeze the play and pick a pass. The choice isn’t scored.'],
  [161, 'Switch between free look, camera assistance and body heading.'],
  [170, 'Play back the camera movements from the scanning drill.'],
  [180, 'The coach can turn a selected moment into a drill.'],
  [188, 'The audit compares the carry with a possible pass to P019.'],
  [192, 'Switch the map from time spent in each area to movement intensity.'],
  [197, 'Open a flagged moment to see the evidence behind it.'],
  [209, 'The coach’s note goes into the timeline as a draft.'],
  [217, 'Both views are on frame 22. Check the 3D positions against the broadcast.'],
  [225, 'Coverage shows what was observed, inferred or missing.'],
  [233, 'In TactiCore, compare a what-if scenario with observed play.'],
  [238, 'Here, the pitch position is available from calibration.'],
  [244, 'Here, calibration is unavailable, so pitch positions are uncertain.'],
  [290, 'One play, from the broadcast to the pitch.'],
]);

export const showcase = [
  {
    from: 0, to: 5, opener: true,
    views: ['orbit', 'hero-third', 'hero-first'].map(name => captures + name + '.mp4'),
  },
  { from: 5, to: 8, card: 'title', concise: true },
  ...extended.slice(1).map(shot => ({
    ...shot,
    title: captions.get(shot.from),
    crop: shot.from === 130 ? '790:650:0:70' : undefined,
  })),
];
