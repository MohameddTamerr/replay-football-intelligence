/* The editorial skin is the default everywhere, because that is the look that
   was approved. The Figma look is one click away in More > Appearance, or
   ?skin=figma in a link, and applies to admin and sign-in only: the other
   roles' live match components are styled in the editorial skin alone. */
(function () {
  const KEY = 'replay-ui-b-skin';
  const FIGMA_ROLES = ['admin', 'login'];
  const sheet = document.querySelector('[data-editorial-skin]');
  const asked = new URLSearchParams(location.search).get('skin');
  let current = 'editorial';
  try { current = localStorage.getItem(KEY) || current; } catch { /* default */ }
  if (['figma', 'editorial'].includes(asked)) current = asked;
  const paint = () => {
    const role = window.ReplayUIB?.role || 'login';
    const figma = current !== 'editorial' && FIGMA_ROLES.includes(role);
    /* media, not disabled: a disabled sheet is fetched again and flashes the old colours */
    sheet.media = figma ? 'not all' : 'all';
    document.documentElement.dataset.skin = figma ? 'figma' : 'editorial';
    document.querySelectorAll('button[data-skin]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.skin === current)));
  };
  paint();
  document.addEventListener('DOMContentLoaded', paint);
  window.addEventListener('replay-ui-route', paint);
  window.replaySkin = {
    get current() { return current; },
    set(next) { current = next === 'editorial' ? 'editorial' : 'figma'; try { localStorage.setItem(KEY, current); } catch { /* this visit */ } paint(); },
  };
})();
