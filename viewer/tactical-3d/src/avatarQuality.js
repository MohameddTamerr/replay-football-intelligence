export const AVATAR_QUALITY_LEVELS = Object.freeze(['AUTO', 'HIGH', 'MEDIUM', 'LOW']);
export const QUALITY_UPDATE_INTERVAL = Object.freeze({ HIGH: 1, MEDIUM: 2, LOW: 3 });
const finite = value => value !== null && value !== '' && Number.isFinite(Number(value));

export function avatarQualityForDistance(distanceM, previous = null, { mode = 'AUTO', focal = false } = {}) {
  const requested = String(mode || 'AUTO').toUpperCase();
  if (requested !== 'AUTO') return AVATAR_QUALITY_LEVELS.includes(requested) ? requested : 'LOW';
  if (focal) return 'HIGH';
  const distance = finite(distanceM) ? Math.max(0, Number(distanceM)) : Infinity;
  if (previous === 'HIGH' && distance <= 15) return 'HIGH';
  if (previous === 'MEDIUM' && distance > 10 && distance <= 36) return 'MEDIUM';
  if (distance <= 12) return 'HIGH';
  if (distance <= 32) return 'MEDIUM';
  return 'LOW';
}
