/* Small SVG charts in the UI A style. Values come in, nothing is invented here. */
const esc = window.ReplayApi.escape;

export function area(values, { labels = [], tone = 'red', name, format = String } = {}) {
  const W = 480;
  const H = 230;
  const top = 26;
  const base = H - 26;
  const peak = Math.max(1, ...values);
  const x = i => 20 + i * (W - 40) / Math.max(1, values.length - 1);
  const y = v => base - v / peak * (base - top);
  const line = values.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('');
  const id = `g${Math.random().toString(36).slice(2, 8)}`;
  return `<svg class="chart ${tone}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(`${name}: ${values.map((v, i) => `${labels[i] || i + 1} ${format(v)}`).join(', ')}`)}">
    <defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="currentColor" stop-opacity=".5"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></linearGradient></defs>
    <path d="${line}L${x(values.length - 1)} ${base}L${x(0)} ${base}Z" fill="url(#${id})"/><path d="${line}" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linejoin="round"/>
    ${values.map((v, i) => `<circle cx="${x(i)}" cy="${y(v)}" r="3.5" fill="currentColor"/><text x="${x(i)}" y="${y(v) - 10}" class="value">${esc(format(v))}</text><text x="${x(i)}" y="${H - 6}">${esc(labels[i] ?? '')}</text>`).join('')}
  </svg>`;
}

export function bars(items, { name, format = String } = {}) {
  const W = 560;
  const H = 230;
  const base = H - 28;
  const peak = Math.max(1, ...items.map(item => item.value));
  const slot = (W - 20) / Math.max(items.length, 4);
  const width = Math.min(72, slot * 0.62);
  const lean = 5;
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(`${name}: ${items.map(item => `${item.label} ${format(item.value)}`).join(', ')}`)}">
    ${items.map((item, i) => {
      const x = 14 + i * slot;
      const top = base - Math.max(2, item.value / peak * (base - 28));
      return `<path class="bar ${item.tone || 'yellow'}" d="M${x} ${base}L${x + lean} ${top}H${x + lean + width}L${x + width} ${base}Z"/><text x="${x + width / 2 + lean}" y="${top - 8}" class="value">${esc(format(item.value))}</text><text x="${x + width / 2}" y="${H - 8}">${esc(item.label)}</text>`;
    }).join('')}
  </svg>`;
}

export function spark(values, tone) {
  const peak = Math.max(1, ...values);
  const points = values.map((v, i) => `${(i / Math.max(1, values.length - 1) * 96).toFixed(1)},${(26 - v / peak * 22).toFixed(1)}`).join(' ');
  return `<svg class="spark ${tone}" viewBox="0 0 96 28" aria-hidden="true"><polyline points="${points}" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>`;
}
