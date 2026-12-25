const clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));
const smooth = x => { const t = clamp(x); return t * t * (3 - 2 * t); };
export const angleDelta = (target, from) => Math.atan2(Math.sin(target - from), Math.cos(target - from));
// Pitch (x,y) becomes world (x,-z); tracked groups face local -Z.
export const travelHeading = (vx, vy) => Math.atan2(-vx, vy);
const observed = item => item?.observation_state === 'observed' && Number.isFinite(item.x_m) && Number.isFinite(item.y_m);
const distance = (a, b) => Math.hypot(a.x_m - b.x_m, a.y_m - b.y_m);

export function buildFootballMotion(scenario) {
  const frames = scenario.frames;
  const samples = frames.map(frame => new Map(frame.entities.map(entity => [entity.entity_id, entity])));
  let rollX = 0, rollZ = 0;
  const roll = frames.map((frame, i) => {
    const last = frames[i - 1];
    if (observed(frame.ball) && observed(last?.ball) && last.shot_id === frame.shot_id &&
        distance(last.ball, frame.ball) < 2) {
      rollX -= (frame.ball.y_m - last.ball.y_m) / .13;
      rollZ -= (frame.ball.x_m - last.ball.x_m) / .13;
    }
    return [rollX, rollZ];
  });
  const touchCandidates = [];
  const speed = (a, b) => {
    const span = frames[b].scenario_time_ms - frames[a].scenario_time_ms;
    if (span <= 0 || span > 190 || frames[a].shot_id !== frames[b].shot_id) return null;
    if (!frames.slice(a, b + 1).every(frame => observed(frame.ball))) return null;
    return 1000 * distance(frames[a].ball, frames[b].ball) / span;
  };
  for (let i = 3; i < frames.length - 4; i++) {
    const { ball, scenario_time_ms: at } = frames[i];
    if (!observed(ball)) continue;
    const before = speed(i - 3, i);
    const after = speed(i, i + 3);
    if (before == null || after == null || Math.max(before, after) > 36) continue;
    const kind = after >= 5 && after - before >= 3.3 ? 'kick'
      : before >= 4 && before - after >= 2.6 ? 'receive' : null;
    if (!kind) continue;
    let owner, nearest = 1.2;
    for (const player of frames[i].entities) {
      if (!observed(player)) continue;
      const gap = distance(player, ball);
      if (gap < nearest) { nearest = gap; owner = player; }
    }
    if (!owner) continue;
    const vx = owner.velocity_x_mps ?? 0, vy = owner.velocity_y_mps ?? 0;
    const dx = ball.x_m - owner.x_m, dy = ball.y_m - owner.y_m;
    const approach = Math.hypot(dx, dy) > .12 ? travelHeading(dx, dy) : travelHeading(vx, vy);
    const facing = Math.hypot(vx, vy) > .4 ? travelHeading(vx, vy) : approach;
    const relative = angleDelta(approach, facing);
    const nextPlayer = samples[i+4].get(owner.entity_id);
    const exitX = nextPlayer?.velocity_x_mps ?? 0, exitY = nextPlayer?.velocity_y_mps ?? 0;
    const exitHeading = Math.hypot(exitX, exitY) >= .3 ? travelHeading(exitX, exitY) : facing;
    touchCandidates.push({ kind, id: owner.entity_id, at, i, before, after, distance: nearest, approach,
      exitHeading,
      foot: relative > 0 ? 'left' : 'right', reach: clamp(nearest - .22, .06, .36),
      score: Math.abs(before - after) - nearest * 2 });
  }
  const events = [];
  for (const event of touchCandidates.sort((a, b) => b.score - a.score)) {
    if (events.some(other => Math.abs(event.at - other.at) < (event.kind === other.kind ? 380 : 230))) continue;
    events.push(event);
  }
  events.sort((a, b) => a.at - b.at);
  const flights = [];
  for (const event of events.filter(e => e.kind === 'kick' && e.after >= 7)) {
    const origin = frames[event.i];
    let end = origin;
    const nextTouch = events.find(e => e.at > event.at + 250);
    for (let i = event.i + 1; i < frames.length; i++) {
      const frame = frames[i];
      if (!observed(frame.ball) || frame.shot_id !== origin.shot_id ||
          frame.scenario_time_ms - event.at > 950 || (nextTouch && frame.scenario_time_ms > nextTouch.at)) break;
      end = frame;
    }
    const length = distance(origin.ball, end.ball);
    if (length >= 6) flights.push({ start: event.at, end: end.scenario_time_ms, height: .15 * length });
  }
  return {
    events,
    rollAt(a, b, phase) {
      return roll[a].map((angle,i) => angle + (roll[b][i] - angle) * phase);
    },
    sampleHeading(id, frameIndex, sample, previous) {
      let x = 0, y = 0, weight = 0;
      for (let offset = -2; offset <= 2; offset++) {
        const index = frameIndex + offset;
        if (frames[index]?.shot_id !== frames[frameIndex]?.shot_id) continue;
        const peer = samples[index]?.get(id);
        if (!observed(peer) || !Number.isFinite(peer.velocity_x_mps) || !Number.isFinite(peer.velocity_y_mps)) continue;
        const w = 3 - Math.abs(offset);
        x += peer.velocity_x_mps * w;
        y += peer.velocity_y_mps * w;
        weight += w;
      }
      const vx = sample.velocity_x_mps ?? 0, vy = sample.velocity_y_mps ?? 0;
      const rawSpeed = Math.hypot(vx, vy);
      const raw = rawSpeed >= .3 ? travelHeading(vx, vy) : null;
      const heading = weight && Math.hypot(x, y) / weight >= .3 ? travelHeading(x, y) : raw;
      const tracked = sample.tracked_heading_rad ?? sample.heading_rad;
      return { raw, rawSpeed, heading: rawSpeed >= .3 ? heading : Number.isFinite(tracked)
        ? -tracked : previous ?? heading };
    },
    touchAt(ms) {
      return events.find(e => ms >= e.at - (e.kind === 'kick' ? 250 : 140)
        && ms <= e.at + (e.kind === 'kick' ? 200 : 340));
    },
    heightAt(ms) {
      const flight = flights.find(f => ms >= f.start && ms <= f.end);
      if (!flight) return 0;
      const t = (ms - flight.start) / (flight.end - flight.start);
      return 4 * flight.height * t * (1 - t);
    },
  };
}

export function touchPose(base, event, ms) {
  const seconds = (ms - event.at) / 1000;
  const kick = event.kind === 'kick';
  const prestep = kick ? .25 : .14;
  const blend = seconds < 0 ? smooth((seconds + prestep) / .07)
    : 1 - smooth(seconds / (kick ? .20 : .34));
  const strike = smooth((seconds + .10) / .10);
  const backswing = smooth((seconds + .25) / .15);
  const thigh = kick ? -.42 * backswing + 1.13 * strike : .32 + .15 * smooth((seconds + .14) / .14);
  const calf = kick ? -.98 * backswing + 1.15 * strike : -.42;
  const pose = { ...base, plantSide: event.foot === 'left' ? 'right' : 'left' };
  const mix = (key, value) => { pose[key] += (value - pose[key]) * blend; };
  for (const [suffix, angle] of [['hip_rad', thigh], ['knee_rad', calf], ['ankle_rad', -.12], ['foot_offset_z_m', -event.reach * (kick ? strike : 1)]]) {
    mix(`${event.foot}_${suffix}`, angle);
  }
  mix(`${pose.plantSide}_hip_rad`, -.10);
  mix(`${pose.plantSide}_knee_rad`, -.10);
  mix(`${pose.plantSide}_ankle_rad`, .17);
  mix(`${pose.plantSide}_foot_offset_z_m`, 0);
  mix('torso_lean_rad', kick ? -.20 : -.10);
  return pose;
}
