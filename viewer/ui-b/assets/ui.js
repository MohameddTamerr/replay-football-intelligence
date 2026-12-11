(function () {
  var params = new URLSearchParams(location.search);
  var theme = params.get('theme') === 'dark' ? 'dark' : 'light';
  var screens = Array.prototype.slice.call(document.querySelectorAll('.screen'));
  var isMobile = !!document.querySelector('.mstage');
  var routes = ['home', 'teams', 'analysis', 'matches', 'more'];
  var prefix = isMobile ? 'm-' : 'web-';

  function applyTheme() {
    document.body.className = theme;
    document.querySelectorAll('.mtop .logo, .wnav .logo').forEach(function (logo) {
      logo.src = theme === 'dark' ? 'img/logo-dark.png' : 'img/logo-light.png';
    });
  }

  function go(route) {
    if (routes.indexOf(route) === -1) route = 'home';
    var target = document.getElementById(prefix + route);
    if (!target) { target = document.getElementById(prefix + 'home'); route = 'home'; }
    screens.forEach(function (s) { s.hidden = s !== target; });
    document.querySelectorAll('[data-page]').forEach(function (a) {
      a.classList.toggle('on', a.getAttribute('data-page') === route);
    });
    var want = '?theme=' + theme + '#' + route;
    if (location.search + location.hash !== want) history.replaceState(null, '', want);
    fit();
  }

  function fit() {
    var shown = screens.filter(function (s) { return !s.hidden; })[0];
    if (!shown) return;
    var w = shown.offsetWidth, h = shown.offsetHeight;
    var vw = window.innerWidth, vh = window.innerHeight - (isMobile ? 24 : 0);
    var scale = Math.min(vw / w, vh / h, isMobile ? 1 : 1);
    shown.style.transform = 'scale(' + scale + ')';
    shown.style.position = 'absolute';
    shown.style.left = Math.max(0, (vw - w * scale) / 2) + 'px';
    shown.style.top = Math.max(0, (vh - h * scale) / 2) + 'px';
    document.body.style.height = Math.max(vh, h * scale) + 'px';
  }

  document.addEventListener('click', function (e) {
    var link = e.target.closest('[data-page]');
    if (link) { e.preventDefault(); go(link.getAttribute('data-page')); return; }
    var club = e.target.closest('[data-club]');
    if (club) {
      document.querySelectorAll('.club').forEach(function (c) { c.classList.remove('on'); });
      club.classList.add('on');
      var name = club.getAttribute('data-club');
      var hours = club.querySelector('b').textContent;
      var state = club.querySelector('p').textContent;
      document.getElementById('detailName').textContent = name;
      document.getElementById('detailHours').textContent = hours;
      document.getElementById('openName').textContent = name;
      var idle = /Idle ([0-9]+) days/i.exec(state);
      document.getElementById('detailLede').textContent = idle ? 'BARELY USED THE APP THIS MONTH' : 'ACTIVE THIS MONTH';
      document.getElementById('detailNote').textContent = idle
        ? hours + ' worked. ' + state + '. Worth a call to the coach.'
        : hours + ' worked. ' + state + '.';
      return;
    }
    var themeBtn = e.target.closest('[data-theme]');
    if (themeBtn) {
      theme = themeBtn.getAttribute('data-theme');
      applyTheme();
      history.replaceState(null, '', '?theme=' + theme + (location.hash || '#home'));
      return;
    }
  });

  document.addEventListener('keydown', function (e) {
    if (e.key === 't' || e.key === 'T') {
      theme = theme === 'dark' ? 'light' : 'dark';
      applyTheme();
    }
  });

  window.addEventListener('resize', fit);
  applyTheme();
  go((location.hash || '#home').slice(1).split('?')[0]);
})();
