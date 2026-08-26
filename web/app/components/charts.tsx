"use client";

// Hand-built SVG rather than a charting library. Every chart on this page is a
// scatter, a polyline or a bar row, and the whole file is smaller than the
// smallest chart dependency would be.

import { prettyFeature, type Coefficient } from "../lib/data";

/**
 * The page's spectrum, as an SVG gradient.
 *
 * A CSS gradient cannot fill an SVG shape, so the palette has to be restated
 * here. Both ends read from the same custom properties the stylesheet uses, so
 * a theme change moves the charts with it instead of leaving them behind.
 */
function Spectrum({ id, horizontal = true }: { id: string; horizontal?: boolean }) {
  return (
    <defs>
      <linearGradient id={id} x1="0" y1="0" x2={horizontal ? "1" : "0"} y2={horizontal ? "0" : "1"}>
        <stop offset="0%" stopColor="var(--violet)" />
        <stop offset="52%" stopColor="var(--fuchsia)" />
        <stop offset="100%" stopColor="var(--cyan)" />
      </linearGradient>
    </defs>
  );
}

const PAD = { top: 14, right: 16, bottom: 34, left: 56 };

type Box = { width: number; height: number };

function useScale(domain: [number, number], range: [number, number]) {
  const [d0, d1] = domain;
  const span = d1 - d0 || 1;
  return (value: number) => range[0] + ((value - d0) / span) * (range[1] - range[0]);
}

function ticks(min: number, max: number, count = 4) {
  const step = (max - min) / count;
  return Array.from({ length: count + 1 }, (_, i) => min + i * step);
}

export function Scatter({
  x, y, xLabel, yLabel, width = 460, height = 340, reference, format,
}: {
  x: number[];
  y: number[];
  xLabel: string;
  yLabel: string;
  reference?: "diagonal" | "zero";
  format?: (value: number) => string;
} & Partial<Box>) {
  const xMin = Math.min(...x);
  const xMax = Math.max(...x);
  const yMin = Math.min(...y);
  const yMax = Math.max(...y);

  const sx = useScale([xMin, xMax], [PAD.left, width - PAD.right]);
  const sy = useScale([yMin, yMax], [height - PAD.bottom, PAD.top]);
  const short = format ?? ((v: number) => (Math.abs(v) >= 1000 ? `${Math.round(v / 1000)}k` : v.toFixed(0)));

  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img"
         aria-label={`${yLabel} against ${xLabel}`}>
      {ticks(yMin, yMax).map((t) => (
        <g key={t}>
          <line className="grid" x1={PAD.left} x2={width - PAD.right} y1={sy(t)} y2={sy(t)} />
          <text x={PAD.left - 8} y={sy(t) + 3.5} textAnchor="end">{short(t)}</text>
        </g>
      ))}
      {ticks(xMin, xMax).map((t) => (
        <text key={t} x={sx(t)} y={height - PAD.bottom + 16} textAnchor="middle">{short(t)}</text>
      ))}

      <Spectrum id="scatter-spectrum" />
      {x.map((value, index) => (
        <circle
          key={index}
          cx={sx(value)}
          cy={sy(y[index])}
          r={1.8}
          fill="url(#scatter-spectrum)"
          fillOpacity={0.38}
        />
      ))}

      {reference === "diagonal" && (
        <line
          x1={sx(Math.max(xMin, yMin))} y1={sy(Math.max(xMin, yMin))}
          x2={sx(Math.min(xMax, yMax))} y2={sy(Math.min(xMax, yMax))}
          stroke="var(--bad)" strokeWidth={1.25} strokeDasharray="5 4"
        />
      )}
      {reference === "zero" && yMin < 0 && yMax > 0 && (
        <line x1={PAD.left} x2={width - PAD.right} y1={sy(0)} y2={sy(0)}
              stroke="var(--bad)" strokeWidth={1.25} strokeDasharray="5 4" />
      )}

      <line className="axis" x1={PAD.left} x2={width - PAD.right}
            y1={height - PAD.bottom} y2={height - PAD.bottom} />
      <text x={(width + PAD.left) / 2} y={height - 4} textAnchor="middle">{xLabel}</text>
      <text x={12} y={height / 2} textAnchor="middle" transform={`rotate(-90 12 ${height / 2})`}>
        {yLabel}
      </text>
    </svg>
  );
}

export function RocCurve({
  points, marker, width = 380, height = 340,
}: { points: number[][]; marker?: { fpr: number; tpr: number } } & Partial<Box>) {
  const sx = useScale([0, 1], [PAD.left, width - PAD.right]);
  const sy = useScale([0, 1], [height - PAD.bottom, PAD.top]);
  const path = points.map(([f, t], i) => `${i === 0 ? "M" : "L"}${sx(f).toFixed(1)} ${sy(t).toFixed(1)}`).join(" ");

  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img"
         aria-label="Receiver operating characteristic curve">
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <g key={t}>
          <line className="grid" x1={PAD.left} x2={width - PAD.right} y1={sy(t)} y2={sy(t)} />
          <text x={PAD.left - 8} y={sy(t) + 3.5} textAnchor="end">{t}</text>
          <text x={sx(t)} y={height - PAD.bottom + 16} textAnchor="middle">{t}</text>
        </g>
      ))}
      <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)}
            stroke="var(--muted)" strokeWidth={1} strokeDasharray="4 4" />
      <Spectrum id="roc-spectrum" />
      <path
        d={`${path} L${sx(1).toFixed(1)} ${sy(0).toFixed(1)} Z`}
        fill="url(#roc-spectrum)"
        fillOpacity={0.14}
        stroke="none"
      />
      <path d={path} fill="none" stroke="url(#roc-spectrum)" strokeWidth={2.5} />
      {marker && (
        <circle cx={sx(marker.fpr)} cy={sy(marker.tpr)} r={5}
                fill="var(--warn)" stroke="var(--panel)" strokeWidth={2} />
      )}
      <line className="axis" x1={PAD.left} x2={width - PAD.right}
            y1={height - PAD.bottom} y2={height - PAD.bottom} />
      <text x={(width + PAD.left) / 2} y={height - 4} textAnchor="middle">
        false positive rate
      </text>
      <text x={12} y={height / 2} textAnchor="middle" transform={`rotate(-90 12 ${height / 2})`}>
        true positive rate
      </text>
    </svg>
  );
}

export function CoefficientBars({
  data, unit, width = 560,
}: { data: Coefficient[]; unit: string } & Partial<Box>) {
  const rowHeight = 26;
  const left = 148;
  const height = data.length * rowHeight + 34;
  const extent = Math.max(...data.map((d) => Math.abs(d.value)));
  // The value sits outside the end of its bar, so the drawing area has to stop
  // short of the edge or the longest bar's number is clipped off the chart.
  const labelRoom = 52;
  const zero = left + (width - left - labelRoom) / 2;
  const half = (width - left - labelRoom) / 2;

  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img"
         aria-label={`Coefficients in ${unit}`}>
      <Spectrum id="coef-spectrum" />
      {data.map((row, index) => {
        const y = index * rowHeight + 8;
        const length = (Math.abs(row.value) / extent) * half;
        const positive = row.value >= 0;
        return (
          <g key={row.name}>
            <text x={left - 10} y={y + rowHeight / 2 + 3.5} textAnchor="end">
              {prettyFeature(row.name)}
            </text>
            <rect
              x={positive ? zero : zero - length}
              y={y + 4}
              width={Math.max(length, 1)}
              height={rowHeight - 12}
              rx={2}
              fill={row.kind === "numeric" ? "url(#coef-spectrum)" : "var(--violet)"}
              fillOpacity={row.kind === "numeric" ? 1 : 0.42}
            />
            <text
              x={positive ? zero + length + 6 : zero - length - 6}
              y={y + rowHeight / 2 + 3.5}
              textAnchor={positive ? "start" : "end"}
            >
              {row.value >= 0 ? "+" : "−"}
              {Math.abs(row.value) >= 100
                ? Math.round(Math.abs(row.value)).toLocaleString("en-US")
                : Math.abs(row.value).toFixed(2)}
            </text>
          </g>
        );
      })}
      <line x1={zero} x2={zero} y1={4} y2={height - 26} className="axis" />
      <text x={zero} y={height - 10} textAnchor="middle">{unit}</text>
    </svg>
  );
}

/** Paired bars per sample size, for the leakage comparison. */
export function PairedBars({
  rows, width = 560, height = 310,
}: {
  rows: { label: string; a: number; b: number }[];
} & Partial<Box>) {
  const values = rows.flatMap((r) => [r.a, r.b]);
  // Zero-based, deliberately. Starting this axis near the data would turn a
  // 0.006 difference into a visibly shorter bar, which is exactly the false
  // impression this panel exists to argue against. The pairs should look
  // identical here, because they are; the printed gap carries the detail.
  const min = 0;
  const max = Math.max(...values) * 1.05;
  // Three stacked labels live under this axis - size, gap, caption - so it
  // needs more room below the bars than the shared padding allows.
  const bottom = 56;
  const sy = useScale([min, max], [height - bottom, PAD.top]);
  const groupWidth = (width - PAD.left - PAD.right) / rows.length;
  const barWidth = Math.min(26, groupWidth / 2.8);

  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img"
         aria-label="R² with correct and leaky preprocessing, by sample size">
      <Spectrum id="paired-spectrum" horizontal={false} />
      {ticks(min, max, 4).map((t) => (
        <g key={t}>
          <line className="grid" x1={PAD.left} x2={width - PAD.right} y1={sy(t)} y2={sy(t)} />
          <text x={PAD.left - 8} y={sy(t) + 3.5} textAnchor="end">{t.toFixed(2)}</text>
        </g>
      ))}
      {rows.map((row, index) => {
        const centre = PAD.left + groupWidth * (index + 0.5);
        const base = height - bottom;
        // Anything under half a thousandth prints as a plain zero: "-0.000" is
        // a rounding artefact, not a finding.
        const raw = row.b - row.a;
        const gap = Math.abs(raw) < 5e-4 ? 0 : raw;
        return (
          <g key={row.label}>
            <rect x={centre - barWidth - 2} y={sy(row.a)} width={barWidth}
                  height={Math.max(base - sy(row.a), 1)} fill="url(#paired-spectrum)" rx={2} />
            <rect x={centre + 2} y={sy(row.b)} width={barWidth}
                  height={Math.max(base - sy(row.b), 1)} fill="var(--warn)" rx={2} />
            <text x={centre} y={base + 15} textAnchor="middle">{row.label}</text>
            <text x={centre} y={base + 29} textAnchor="middle"
                  fill={Math.abs(gap) >= 0.001 ? "var(--warn)" : "var(--muted)"}>
              {gap > 0 ? "+" : ""}{gap.toFixed(3)}
            </text>
          </g>
        );
      })}
      <line className="axis" x1={PAD.left} x2={width - PAD.right}
            y1={height - bottom} y2={height - bottom} />
      <text x={(width + PAD.left) / 2} y={height - 6} textAnchor="middle">
        rows available before the 80/20 split · gap in R² beneath each pair
      </text>
    </svg>
  );
}

export function Legend({ items }: { items: { swatch: string; label: string }[] }) {
  return (
    <p className="chart-note" style={{ display: "flex", gap: "1.1rem", flexWrap: "wrap" }}>
      {items.map((item) => (
        <span key={item.label} style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
          <span
            aria-hidden="true"
            style={{
              width: 10, height: 10, borderRadius: 2,
              background: item.swatch, display: "inline-block",
            }}
          />
          {item.label}
        </span>
      ))}
    </p>
  );
}
