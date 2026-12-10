import React from 'react';
import { AbsoluteFill, Composition, Sequence, interpolate, registerRoot, staticFile, useCurrentFrame } from 'remotion';
import { credit, evidenceCards, platform, roadmap } from './timeline.mjs';

const ink = '#050a08';
const white = '#edf7f1';
const accent = '#b8ff3d';
const fontFamily = 'Century Gothic, sans-serif';
const heading = { margin: 0, lineHeight: 1.07, letterSpacing: '-0.042em' };
const eyebrow = { color: accent, fontSize: 21, fontWeight: 700, letterSpacing: '0.14em', textTransform: 'uppercase' };
const card = { background: ink, color: white, fontFamily, padding: '0 145px', justifyContent: 'center' };
const defaultMetrics = { python: 773, javascript: 59, clipSeconds: 30, unavailable: 1075, total: 2125, limitSeconds: 85 };

function Wordmark() {
  return <img src={staticFile('replay-logo.png')} width={610} style={{ filter: 'brightness(0) invert(1)', alignSelf: 'flex-start' }} />;
}

function Card({ variant, item, concise }) {
  if (variant === 'title') {
    return <AbsoluteFill style={card}>
      <Wordmark />
      <div style={{ width: 82, height: 4, background: accent, margin: '56px 0 30px' }} />
      <h1 style={{ ...heading, fontSize: 72, maxWidth: 1330 }}>{concise ? 'From broadcast to player view' : platform}</h1>
      <p style={{ margin: '28px 0 0', color: '#aabbb2', fontSize: 27 }}>{credit}</p>
    </AbsoluteFill>;
  }
  if (variant === 'closing') {
    return <AbsoluteFill style={card}>
      <Wordmark />
      <h1 style={{ ...heading, fontSize: 60, marginTop: 64 }}>See the interactive demo</h1>
      <p style={{ color: accent, fontSize: 30, margin: '25px 0 0' }}>[DEMO LINK]</p>
    </AbsoluteFill>;
  }
  return <AbsoluteFill style={card}>
    <div style={eyebrow}>Designed, still to build</div>
    <div style={{ width: 82, height: 4, background: accent, margin: '42px 0 30px' }} />
    <h1 style={{ ...heading, fontSize: 92, maxWidth: 1440 }}>{roadmap[item]}</h1>
    <p style={{ fontSize: 29, color: '#aabbb2', marginTop: 34 }}>The footage shows the desktop training prototype.</p>
  </AbsoluteFill>;
}

function Overlay({ section, title, editorial }) {
  if (editorial) {
    return <AbsoluteFill style={{ color: white, fontFamily }}>
      <div style={{ position: 'absolute', left: 0, right: 0, bottom: 0, height: 220,
        background: 'linear-gradient(transparent, rgba(5, 10, 8, .84))' }} />
      <div style={{ position: 'absolute', left: 84, right: 84, bottom: 55, textAlign: 'center',
        fontFamily: 'Segoe UI, sans-serif', fontSize: 34, fontWeight: 600 }}>{title}</div>
    </AbsoluteFill>;
  }
  return <AbsoluteFill style={{ color: white, fontFamily }}>
    <div style={{ position: 'absolute', left: 194, bottom: 121, padding: '16px 24px 19px',
      borderLeft: `4px solid ${accent}`, background: ink }}>
      <div style={{ ...eyebrow, fontSize: 18, marginBottom: 8 }}>{section}</div>
      <div style={{ fontSize: 31, fontWeight: 700, letterSpacing: '-0.025em' }}>{title}</div>
    </div>
  </AbsoluteFill>;
}

function OpeningLabels() {
  return <AbsoluteFill style={{ color: white, fontFamily }}>
    {['TACTICAL', 'THIRD PERSON', 'FIRST PERSON'].map((view, index) =>
      <div key={view} style={{ position: 'absolute', top: 65, left: index * 640, width: 640, textAlign: 'center',
        color: white, fontSize: 22, fontWeight: 700, letterSpacing: '0.12em',
        textShadow: '0 1px 5px #050a08' }}>{view}</div>
    )}
    {[640, 1280].map(x => <div key={x} style={{ position: 'absolute', left: x - 1, width: 2, height: '100%', background: ink }} />)}
    <div style={{ position: 'absolute', bottom: 0, left: 0, right: 0, background: 'linear-gradient(transparent,#050a08ec)',
      display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '28px 66px' }}>
      <div style={{ fontSize: 64, fontWeight: 700, letterSpacing: '-0.045em' }}>One play. Three views.</div>
      <div style={{ color: accent, fontSize: 26, fontFamily: 'monospace', fontWeight: 700 }}>FRAME 22 / 00:00.880</div>
    </div>
  </AbsoluteFill>;
}

function Metric({ entry }) {
  const frame = useCurrentFrame();
  const [value, suffix, label] = entry;
  const count = Math.round(interpolate(frame, [8, 59], [0, value], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' }));
  return <AbsoluteFill style={card}>
    <div style={eyebrow}>Prototype evidence</div>
    <div style={{ width: 125, height: 4, background: accent, margin: '45px 0 30px' }} />
    <strong style={{ color: accent, fontSize: suffix.length > 4 ? 155 : 237, lineHeight: 1.07, letterSpacing: '-0.045em' }}>
      {count.toLocaleString('en-US')}{suffix}
    </strong>
    <div style={{ fontSize: 41, marginTop: 30, maxWidth: 1440 }}>{label}</div>
  </AbsoluteFill>;
}

function Metrics({ metrics }) {
  return evidenceCards(metrics).map((entry, index) => (
    <Sequence key={entry[2]} from={index * 75} durationInFrames={75}>
      <Metric entry={entry} />
    </Sequence>
  ));
}

registerRoot(() => <>
  <Composition id="RecutCard" component={Card} width={1920} height={1080} fps={30}
    durationInFrames={1} defaultProps={{ variant: 'title', item: 0 }} />
  <Composition id="RecutOverlay" component={Overlay} width={1920} height={1080} fps={30}
    durationInFrames={1} defaultProps={{ section: 'Replay', title: 'Select a tracked player' }} />
  <Composition id="OpeningLabels" component={OpeningLabels} width={1920} height={1080} fps={30} durationInFrames={1} />
  <Composition id="RecutMetrics" component={Metrics} width={1920} height={1080} fps={30}
    durationInFrames={300} defaultProps={{ metrics: defaultMetrics }} />
</>);
