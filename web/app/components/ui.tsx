"use client";

import { useId, useState } from "react";

/** A small "?" that explains a term without spending a paragraph on it. */
export function Tip({ label, text }: { label: string; text: string }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return (
    <span
      className="tip"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        aria-label={`What is ${label}?`}
        aria-expanded={open}
        aria-describedby={open ? id : undefined}
        onClick={() => setOpen((v) => !v)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
      >
        ?
      </button>
      {open && (
        <span className="bubble" id={id} role="tooltip">
          {text}
        </span>
      )}
    </span>
  );
}

export function Slider({
  label, value, min, max, step, onChange, format,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  format: (value: number) => string;
}) {
  return (
    <div className="control">
      <div className="row">
        <label htmlFor={`slider-${label}`}>{label}</label>
        <span className="value mono">{format(value)}</span>
      </div>
      <input
        id={`slider-${label}`}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </div>
  );
}

export function Choice({
  label, value, options, onChange, hint,
}: {
  label: string;
  value: string;
  options: string[];
  onChange: (value: string) => void;
  hint?: string;
}) {
  return (
    <div className="control">
      <div className="row">
        <label htmlFor={`choice-${label}`}>{label}</label>
        {hint && <span className="value">{hint}</span>}
      </div>
      <select
        id={`choice-${label}`}
        value={value}
        onChange={(event) => onChange(event.target.value)}
      >
        {options.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
    </div>
  );
}

export function Toggle<T extends string>({
  options, value, onChange,
}: {
  options: { id: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <div className="toggle" role="group">
      {options.map((option) => (
        <button
          key={option.id}
          type="button"
          aria-pressed={value === option.id}
          onClick={() => onChange(option.id)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

/** A brilliant-cut plan view: the page's one piece of ornament, drawn from the subject. */
export function Facets({ size = 132 }: { size?: number }) {
  const r = size / 2;
  const points = (count: number, radius: number, offset = 0) =>
    Array.from({ length: count }, (_, i) => {
      const angle = (i / count) * Math.PI * 2 + offset;
      return [r + radius * Math.cos(angle), r + radius * Math.sin(angle)] as const;
    });

  const outer = points(8, r - 4);
  const middle = points(8, (r - 4) * 0.62, Math.PI / 8);
  const table = points(8, (r - 4) * 0.3);
  const path = (pts: readonly (readonly [number, number])[]) =>
    pts.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ") + " Z";

  return (
    <svg
      className="facets"
      width={size}
      height={size}
      viewBox={`0 0 ${size} ${size}`}
      aria-hidden="true"
      fill="none"
      stroke="currentColor"
      strokeWidth="1"
      style={{ color: "var(--line)", filter: "drop-shadow(0 0 14px rgba(192,38,211,0.28))" }}
    >
      <defs>
        <linearGradient id="facet-spectrum" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="var(--violet)" />
          <stop offset="52%" stopColor="var(--fuchsia)" />
          <stop offset="100%" stopColor="var(--cyan)" />
        </linearGradient>
      </defs>
      <path d={path(outer)} stroke="url(#facet-spectrum)" strokeOpacity={0.75} />
      <path d={path(middle)} stroke="url(#facet-spectrum)" strokeOpacity={0.5} />
      <path d={path(table)} stroke="url(#facet-spectrum)" strokeWidth={1.6} />
      {outer.map(([x, y], i) => (
        <line key={i} x1={x} y1={y} x2={middle[i][0]} y2={middle[i][1]} />
      ))}
      {middle.map(([x, y], i) => (
        <line key={i} x1={x} y1={y} x2={table[i][0]} y2={table[i][1]} />
      ))}
    </svg>
  );
}
