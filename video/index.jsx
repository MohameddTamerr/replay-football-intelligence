import React from 'react';
import {
  AbsoluteFill, Composition, Freeze, OffthreadVideo, Sequence, interpolate,
  registerRoot, staticFile, useCurrentFrame, useVideoConfig,
} from 'remotion';
import { credit, evidenceCards, platform, roadmap, shots } from './timeline.mjs';

const ink = '#050a08';
const accent = '#b8ff3d';
const paper = '#edf7f1';
const soft = '#aabbb2';
const font = 'Century Gothic, sans-serif';
const center = { display: 'flex', flexDirection: 'column', justifyContent: 'center' };
const small = {
  color: accent, fontSize: 21, fontWeight: 700, letterSpacing: '0.15em', textTransform: 'uppercase',
};
const heading = { color: paper, margin: 0, fontWeight: 700, lineHeight: 1.07, letterSpacing: '-0.04em' };

function Surface({ children }) {
  return <AbsoluteFill style={{ background: ink, fontFamily: font, color: paper }}>{children}</AbsoluteFill>;
}

function Wordmark({ width }) {
  return <img src={staticFile('replay-logo.png')} width={width} style={{ filter: 'brightness(0) invert(1)' }} />;
}

function Title() {
  return <Surface>
    <div style={{ ...center, position: 'absolute', left: 144, right: 144, top: 0, bottom: 0 }}>
      <Wordmark width={670} />
      <div style={{ height: 4, width: 92, background: accent, marginTop: 62, marginBottom: 34 }} />
      <h1 style={{ ...heading, fontSize: 74, maxWidth: 1290 }}>
        {platform}
      </h1>
      <p style={{ fontSize: 28, color: soft, marginTop: 36 }}>
        {credit}
      </p>
    </div>
  </Surface>;
}

function Footage({ src, start = 0, available }) {
  const frame = useCurrentFrame();
  const clip = <OffthreadVideo src={staticFile(src)} trimBefore={Math.round(start * 30)} muted
    style={{ width: '100%', height: '100%', objectFit: 'contain' }} />;
  if (available && frame >= Math.round(available * 30)) {
    return <Freeze frame={Math.round(available * 30) - 2}>{clip}</Freeze>;
  }
  return clip;
}

function Shot({ section, title, detail, fullBleed, ...media }) {
  if (fullBleed) return <Surface><Footage {...media} /></Surface>;
  return <Surface>
    <div style={{
      ...center, position: 'absolute', left: 74, width: 380, top: 40, bottom: 40, paddingRight: 15,
    }}>
      <div style={small}>{section}</div>
      <h2 style={{ ...heading, fontSize: title.length > 35 ? 54 : 65, marginTop: 24 }}>{title}</h2>
      <div style={{ width: 49, height: 3, background: accent, marginTop: 25 }} />
      {detail && <p style={{ color: soft, fontSize: 26, lineHeight: 1.43, marginTop: 24 }}>{detail}</p>}
    </div>
    <div style={{ position: 'absolute', left: 480, right: 56, top: 0, bottom: 0, ...center }}>
      <div style={{ aspectRatio: '16/9', width: '100%', background: ink, overflow: 'hidden' }}>
        <Footage {...media} />
      </div>
    </div>
  </Surface>;
}

function Count({ value, start }) {
  const frame = useCurrentFrame();
  const current = Math.round(interpolate(frame, [start, start + 65], [0, value], {
    extrapolateLeft: 'clamp', extrapolateRight: 'clamp',
  }));
  return current.toLocaleString('en-US');
}

function Evidence({ metrics }) {
  const cards = evidenceCards(metrics);
  return <Surface>
    <div style={{ position: 'absolute', inset: '105px 136px' }}>
      <div style={small}>Prototype evidence</div>
      <h2 style={{ ...heading, fontSize: 74, marginTop: 22 }}>What we measured</h2>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '55px 90px', marginTop: 77 }}>
        {cards.map(([value, suffix, label], index) => (
          <div key={label} style={{ borderTop: `2px solid ${index === 3 ? accent : '#385144'}`, paddingTop: 28 }}>
            <div style={{ fontSize: index === 3 ? 73 : 102, lineHeight: '1.1', fontWeight: 700, color: accent }}>
              <Count value={value} start={22 + index * 92} />{suffix}
            </div>
            <div style={{ fontSize: 26, color: paper, marginTop: 13 }}>{label}</div>
          </div>
        ))}
      </div>
    </div>
  </Surface>;
}

function Roadmap() {
  return <Surface>
    <div style={{ ...center, position: 'absolute', inset: '0 144px' }}>
      <div style={small}>Roadmap</div>
      <h2 style={{ ...heading, fontSize: 82, marginTop: 30 }}>Designed, still to build</h2>
      <ul style={{ listStyle: 'none', margin: '60px 0 0', padding: 0, width: 1270 }}>
        {roadmap.map(item =>
          <li key={item} style={{ borderTop: '1px solid #385144', padding: '24px 0', fontSize: 42 }}>{item}</li>)}
      </ul>
      <p style={{ color: soft, fontSize: 24, marginTop: 32 }}>The footage shows the desktop training prototype.</p>
    </div>
  </Surface>;
}

function Closing() {
  return <Surface>
    <div style={{ ...center, position: 'absolute', inset: 0, alignItems: 'center', textAlign: 'center' }}>
      <Wordmark width={650} />
      <h2 style={{ ...heading, fontSize: 58, marginTop: 63 }}>See the interactive demo</h2>
      <p style={{ color: accent, fontSize: 30, marginTop: 29 }}>[DEMO LINK]</p>
    </div>
  </Surface>;
}

function Submission({ metrics }) {
  const { fps } = useVideoConfig();
  const cards = { title: <Title />, evidence: <Evidence metrics={metrics} />, roadmap: <Roadmap />, closing: <Closing /> };
  return <Surface>
    {shots.map(({ from, to, card, ...shot }) => (
      <Sequence key={from} from={from * fps} durationInFrames={(to - from) * fps}>
        {card ? cards[card] : <Shot {...shot} />}
      </Sequence>
    ))}
  </Surface>;
}

registerRoot(() => <Composition id="ReplaySubmission" component={Submission} width={1920} height={1080}
  fps={30} durationInFrames={165 * 30} defaultProps={{
    metrics: { python: 773, javascript: 59, clipSeconds: 30, unavailable: 1075, total: 2125, limitSeconds: 85 },
  }} />);
