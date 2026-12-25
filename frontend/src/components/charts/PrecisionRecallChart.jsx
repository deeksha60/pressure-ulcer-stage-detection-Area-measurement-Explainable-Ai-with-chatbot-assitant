import React, { useMemo, useState } from "react";

const COLORS = ["#0d9488", "#5b47b0", "#1e3a5f", "#d97706"];

/*
 * Small multiples: one panel per stage.
 *
 * The four one-vs-rest curves are all near-perfect, so on a single shared plot
 * they sat on top of each other in the top-right corner and could not be told
 * apart. Giving each stage its own panel removes the overlap entirely.
 *
 * Each curve is drawn as the interpolated precision envelope (the best
 * precision reachable at that recall or higher). sklearn's raw output ends with
 * a vertical run at recall = 1 down to the class prevalence (~0.25), which is
 * just the "call everything positive" thresholds and read as a spurious cliff.
 *
 * The axes are fitted to the data instead of a fixed 0-1: with the current
 * model every stage sits between 94% and 100%, which on a 0-1 axis was a thin
 * sliver in the corner. The range is shared by all panels so they compare
 * directly, and each panel also states the trade-off in image counts.
 */
const W = 520;
const H = 320;
const PAD = { top: 14, right: 18, bottom: 50, left: 62 };
const PLOT_W = W - PAD.left - PAD.right;
const PLOT_H = H - PAD.top - PAD.bottom;
const TICK_STEPS = [0.02, 0.05, 0.1, 0.2, 0.25];
const MAX_TICK_INTERVALS = 6;

const label = (name) => name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const tickText = (t) => `${Math.round(t * 100)}%`;

// Sorted by recall ascending, deduplicated, with precision replaced by the
// running max over all points at that recall or higher.
function envelope(curve) {
  const precision = curve.precision || [];
  const recall = curve.recall || [];
  const byRecall = new Map();
  recall.forEach((r, i) => {
    const p = precision[i] ?? 0;
    byRecall.set(r, Math.max(byRecall.get(r) ?? 0, p));
  });
  const pts = [...byRecall.entries()].map(([r, p]) => ({ r, p })).sort((a, b) => a.r - b.r);
  for (let i = pts.length - 2; i >= 0; i -= 1) pts[i].p = Math.max(pts[i].p, pts[i + 1].p);
  return pts;
}

// Interpolated precision at recall r: first envelope point with recall >= r.
function precisionAt(pts, r) {
  const hit = pts.find((pt) => pt.r >= r - 1e-9);
  return hit ? hit.p : 0;
}

// Recall moves in steps of 1/positives, so the smallest non-zero recall gives
// the number of test images of that stage.
function positiveCount(curve) {
  const smallest = Math.min(...(curve.recall || []).filter((r) => r > 0));
  return Number.isFinite(smallest) ? Math.round(1 / smallest) : 0;
}

// Lower bound rounded down to a multiple of 0.1, never above 90% so there is
// always at least a 10-point window.
function axisFloor(v) {
  return Math.min(0.9, Math.max(0, Math.floor((v + 1e-9) * 10) / 10));
}

function axisTicks(lo) {
  const step = TICK_STEPS.find((s) => (1 - lo) / s <= MAX_TICK_INTERVALS + 1e-9) ?? 0.25;
  const count = Math.round((1 - lo) / step);
  return Array.from({ length: count + 1 }, (_, i) => Math.round((lo + i * step) * 1e4) / 1e4);
}

function Summary({ positives, tp, precision }) {
  const missed = positives - tp;
  const falseAlarms = precision > 0 ? Math.round(tp / precision - tp) : 0;
  return (
    <p className="prReadout">
      {missed === 0 ? <>Finding all <strong>{positives}</strong> cases</> : <>Missing <strong>{missed}</strong> of {positives} cases</>}
      {" → "}<strong>{falseAlarms}</strong> false alarm{falseAlarms === 1 ? "" : "s"}{" "}
      <span className="prReadoutDetail">(precision {pct(precision)}, recall {pct(tp / positives)})</span>
    </p>
  );
}

function Panel({ name, color, ap, pts, positives, domain }) {
  const [hoverTp, setHoverTp] = useState(null);
  const { xLo, yLo, xTicks, yTicks } = domain;
  const sx = (r) => PAD.left + ((r - xLo) / (1 - xLo)) * PLOT_W;
  const sy = (p) => PAD.top + (1 - (p - yLo) / (1 - yLo)) * PLOT_H;

  // Start the curve exactly at the left edge of the visible range.
  const visible = [{ r: xLo, p: precisionAt(pts, xLo) }, ...pts.filter((pt) => pt.r > xLo)];
  const line = visible.reduce(
    (d, pt, i) => (i === 0 ? `M${sx(pt.r)},${sy(pt.p)}` : `${d} L${sx(visible[i - 1].r)},${sy(pt.p)} L${sx(pt.r)},${sy(pt.p)}`),
    "",
  );
  const area = `${line} L${sx(1)},${sy(yLo)} L${sx(xLo)},${sy(yLo)} Z`;
  const clipId = `prClip-${name}`;

  const tp = hoverTp ?? positives;
  const precision = precisionAt(pts, tp / positives);

  // Snap the hover to whole images: recall can only be k / positives.
  function onMove(event) {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * W;
    const r = xLo + ((x - PAD.left) / PLOT_W) * (1 - xLo);
    const minTp = Math.ceil(xLo * positives - 1e-9);
    setHoverTp(Math.min(positives, Math.max(minTp, Math.round(r * positives))));
  }

  return (
    <div className="prPanel">
      <div className="prPanelHead">
        <span className="prPanelName"><span className="prSwatch" style={{ background: color }} />{label(name)}</span>
        <span className="prPanelAp">AP <strong>{ap.toFixed(3)}</strong></span>
      </div>
      {positives > 0 && <Summary positives={positives} tp={tp} precision={precision} />}
      <svg
        className="chartSvg prSvg"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${label(name)} precision-recall curve, average precision ${ap.toFixed(3)}`}
        onPointerMove={positives > 0 ? onMove : undefined}
        onPointerLeave={() => setHoverTp(null)}
      >
        <defs>
          <clipPath id={clipId}><rect x={PAD.left} y={PAD.top - 2} width={PLOT_W + 2} height={PLOT_H + 4} /></clipPath>
        </defs>
        {xTicks.map((t) => (
          <g key={`x${t}`}>
            <line x1={sx(t)} y1={PAD.top} x2={sx(t)} y2={PAD.top + PLOT_H} className="chartGrid" />
            <text x={sx(t)} y={PAD.top + PLOT_H + 20} className="chartTick" textAnchor="middle">{tickText(t)}</text>
          </g>
        ))}
        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line x1={PAD.left} y1={sy(t)} x2={W - PAD.right} y2={sy(t)} className="chartGrid" />
            <text x={PAD.left - 8} y={sy(t) + 4.5} className="chartTick" textAnchor="end">{tickText(t)}</text>
          </g>
        ))}
        <g clipPath={`url(#${clipId})`}>
          <path d={area} fill={color} opacity="0.12" />
          <path d={line} fill="none" stroke={color} strokeWidth="2.5" strokeLinejoin="round" />
        </g>
        <line x1={PAD.left} y1={PAD.top + PLOT_H} x2={W - PAD.right} y2={PAD.top + PLOT_H} className="chartAxis" />
        <line x1={PAD.left} y1={PAD.top} x2={PAD.left} y2={PAD.top + PLOT_H} className="chartAxis" />
        {hoverTp != null && precision >= yLo && (
          <g pointerEvents="none">
            <line x1={sx(tp / positives)} y1={PAD.top} x2={sx(tp / positives)} y2={PAD.top + PLOT_H} className="prCrosshair" />
            <circle cx={sx(tp / positives)} cy={sy(precision)} r="5" fill={color} className="prPoint" />
          </g>
        )}
        <text x={PAD.left + PLOT_W / 2} y={H - 6} className="chartAxisTitle" textAnchor="middle">Recall (cases found)</text>
        <text x="14" y={PAD.top + PLOT_H / 2} className="chartAxisTitle" textAnchor="middle" transform={`rotate(-90 14 ${PAD.top + PLOT_H / 2})`}>Precision</text>
      </svg>
    </div>
  );
}

export default function PrecisionRecallChart({ curves = {} }) {
  const entries = useMemo(
    () => Object.entries(curves).map(([name, curve], index) => ({
      name,
      color: COLORS[index % COLORS.length],
      ap: curve.average_precision ?? 0,
      pts: envelope(curve),
      positives: positiveCount(curve),
    })),
    [curves],
  );

  // Shared axis range for every panel.
  //  x: start a little before the first recall at which any stage's precision
  //     drops below 100% (everything left of that is a flat line at the top).
  //  y: down to the lowest precision any stage reaches (at recall = 100%).
  const domain = useMemo(() => {
    const firstDrop = entries.reduce((m, e) => {
      const drop = e.pts.find((pt) => pt.p < 1 - 1e-9);
      return drop ? Math.min(m, drop.r) : m;
    }, 1);
    const lowestPrecision = entries.reduce((m, e) => Math.min(m, precisionAt(e.pts, 1)), 1);
    const xLo = axisFloor(firstDrop - 0.02);
    const yLo = axisFloor(lowestPrecision);
    return { xLo, yLo, xTicks: axisTicks(xLo), yTicks: axisTicks(yLo) };
  }, [entries]);

  const xStart = tickText(domain.xLo);
  const yStart = tickText(domain.yLo);

  return (
    <figure className="chartFigure fluid prFigure">
      <div className="prGrid">
        {entries.map((e) => <Panel key={e.name} {...e} domain={domain} />)}
      </div>
      <figcaption className="chartCaption">
        One-vs-rest precision–recall curve for each stage, from the ResNet50 test-set probabilities. The axes are fitted to
        the data: recall starts at {xStart} and precision at {yStart}
        {domain.xLo > 0 && `; below ${xStart} recall every stage stays at 100% precision`}. A false alarm is an image of
        another stage that the model labels as this one. Hover a panel to step through one case at a time.
      </figcaption>
    </figure>
  );
}
