// Plotly build of the three charts that are really charts: the mistake-type
// breakdown, the player's own type split, and the right-choice trend. The
// per-match chart stays plain markup because it is a table with a track, not a
// plot. Every chart takes its paper, fonts and colours from the CSS variables,
// so it sits in the ui-b look instead of on top of it.
(function () {
  const C = window.replayCoach;
  if (!C || !window.Plotly) return;

  const css = getComputedStyle(document.documentElement);
  const v = name => css.getPropertyValue(name).trim();
  const dark = document.body.classList.contains('dark');
  const ink = v('--navy') || '#0B1226';
  const muted = v('--muted') || '#6B7690';
  const red = v('--red') || '#E90436';
  const yellow = v('--yellow') || '#FFB21E';
  const blue = v('--blue') || '#2F6BFF';
  const green = v('--green') || '#00B765';
  const font = 'Inter, "Segoe UI", system-ui, sans-serif';

  const config = { displayModeBar: false, staticPlot: false, responsive: false, scrollZoom: false, doubleClick: false };
  const layoutBase = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: font, size: 11, color: muted },
    hoverlabel: { bgcolor: '#0B1226', bordercolor: dark ? yellow : '#0B1226', font: { color: '#FFFFFF', family: font, size: 11 } },
    showlegend: false,
    dragmode: false,
    margin: { l: 0, r: 0, t: 0, b: 0 }
  };
  const axisOff = { showgrid: false, zeroline: false, showline: false, ticks: '', showticklabels: false, fixedrange: true };

  const label = (text, size, color, bold) => ({
    showarrow: false, xanchor: 'left', yanchor: 'middle',
    font: { family: font, size: size, color: color },
    text: bold ? '<b>' + text + '</b>' : text
  });

  // horizontal breakdown: label column on the left, bars, count in a fixed right column
  function breakdown(host, rows, opts) {
    if (!host) return;
    const width = host.clientWidth || 430;
    const height = rows.length * 22;
    const max = opts.max;
    const paperW = width - 118 - 34;
    const slot = document.createElement('div');
    slot.style.height = height + 'px';
    host.replaceChildren(slot);

    window.Plotly.newPlot(slot, [{
      type: 'bar',
      orientation: 'h',
      y: rows.map(r => r.label.toUpperCase()),
      x: rows.map(r => r.count),
      marker: { color: rows.map((r, i) => opts.color(r, i)), line: { width: 0 } },
      hovertemplate: opts.hover + '<extra></extra>'
    }], Object.assign({}, layoutBase, {
      width: width,
      height: height,
      bargap: 0.44,
      xaxis: Object.assign({}, axisOff, { range: [0, max * 1.1] }),
      yaxis: { showgrid: false, zeroline: false, showline: false, ticks: '', showticklabels: false, fixedrange: true, autorange: 'reversed' },
      margin: { l: 118, r: 34, t: 4, b: 4 },
      annotations: rows.map(r => Object.assign(label(r.label.toUpperCase(), 9.5, muted, true), {
        x: -118 / paperW, y: r.label.toUpperCase(), xref: 'paper', yref: 'y', xanchor: 'left'
      })).concat(rows.map(r => Object.assign(label(String(r.count), 12, ink, true), {
        x: max * 1.1, y: r.label.toUpperCase(), xref: 'x', yref: 'y', xanchor: 'right'
      })))
    }), config);

    if (opts.onClick) slot.on('plotly_click', d => opts.onClick(rows[d.points[0].pointIndex]));
    return slot;
  }

  function typeBreakdown() {
    const host = document.querySelector('#web-coach-analysis .tbars');
    if (!host) return;
    breakdown(host, C.types, {
      max: 24,
      color: (t, i) => (i === 0 ? red : i < 3 ? yellow : i < 5 ? blue : green),
      hover: '%{x} mistakes this season',
      onClick: t => {
        const chip = document.querySelector(`#web-coach-analysis [data-filter-type="${t.id}"]`);
        if (chip) chip.click();
      }
    });
  }

  function playerSplit() {
    const host = document.querySelector('#web-coach-player .tbars');
    if (!host) return;
    breakdown(host, C.playerFocus.types, {
      max: 7,
      color: (t, i) => (i === 0 ? red : yellow),
      hover: '%{x} this season for #' + C.playerFocus.number
    });
  }

  function trend() {
    const host = document.querySelector('#web-clips .app-progress .bars');
    if (!host) return;
    const values = [62, 68, 71, 76, C.playerFocus.rightChoiceNow];
    const width = host.clientWidth || 300;
    const slot = document.createElement('div');
    slot.style.height = '64px';
    host.replaceChildren(slot);
    window.Plotly.newPlot(slot, [{
      type: 'bar',
      x: values.map((_, i) => 'M' + (11 + i)),
      y: values,
      marker: { color: values.map((_, i) => (i === values.length - 1 ? green : yellow)), line: { width: 0 } },
      hovertemplate: '%{x} \u00b7 %{y}% right choice<extra></extra>'
    }], Object.assign({}, layoutBase, {
      width: width,
      height: 64,
      bargap: 0.16,
      xaxis: Object.assign({}, axisOff),
      yaxis: Object.assign({}, axisOff, { range: [0, 100] })
    }), config);
  }

  function render() {
    typeBreakdown();
    playerSplit();
    trend();
  }
  if (document.readyState === 'complete') setTimeout(render, 80);
  else window.addEventListener('load', () => setTimeout(render, 80));
})();
