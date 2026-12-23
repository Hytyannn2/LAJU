"use client";

// Small parts every page of LAJU shares. Their look is in globals.css.
import { useState, type CSSProperties, type ReactNode } from "react";

export const n0 = (x: number) => Math.round(x).toLocaleString("en-US");

// One choice out of a few, always all in view.
export function Seg<K extends string>({ label, options, value, onChange }: { label: string; options: [K, ReactNode][]; value: K; onChange: (k: K) => void }) {
  return (
    <div role="radiogroup" aria-label={label} className="seg">
      {options.map(([k, name]) => (
        <button key={k} role="radio" aria-checked={value === k} onClick={() => onChange(k)}>
          {name}
        </button>
      ))}
    </div>
  );
}

// A "?" that opens a short explanation: long text stays off the page until somebody asks.
export function Help({ id, children }: { id: string; children: ReactNode }) {
  return (
    <>
      <button type="button" className="help" popoverTarget={id} aria-label="What does this mean?">
        ?
      </button>
      <div id={id} popover="auto" className="pop">
        {children}
      </div>
    </>
  );
}

export type Fact = [name: string, value: string, note?: string, help?: ReactNode]; // note: what the value is about
export function Facts({ rows }: { rows: Fact[] }) {
  return (
    <dl className="facts">
      {rows.map(([name, value, note, help]) => (
        <div key={name}>
          <dt>
            {name}
            {help}
          </dt>
          <dd>
            <b>{value}</b> {note && <span>{note}</span>}
          </dd>
        </div>
      ))}
    </dl>
  );
}

export type Pick = { label: string; value: number; min: number; max: number; onChange: (v: number) => void };

// Takes a number as soon as it is in range, any other on Enter or on leaving the box.
export function Box({ label, value, show = n0, min, max, onChange }: Pick & { show?: (v: number) => string }) {
  const [typed, setTyped] = useState<string | null>(null);
  const number = (s: string) => (s.trim() ? Number(s.replace(/[,\s×x]/gi, "")) : NaN);
  return (
    <input
      aria-label={label}
      inputMode="decimal"
      value={typed ?? show(value)}
      onFocus={(e) => e.target.select()}
      onChange={(e) => {
        setTyped(e.target.value);
        const v = number(e.target.value);
        if (v >= min && v <= max) onChange(v);
      }}
      onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
      onBlur={() => {
        const v = number(typed ?? "");
        if (!Number.isNaN(v)) onChange(v);
        setTyped(null);
      }}
    />
  );
}

function Slide({ label, value, min, max, step, onChange }: Pick & { step: number }) {
  const at = { "--at": `${(100 * (Math.min(value, max) - min)) / (max - min)}%` } as CSSProperties; // how much of its track is filled
  return <input type="range" aria-label={`${label}, slider`} min={min} max={max} step={step} value={value} style={at} onChange={(e) => onChange(Number(e.target.value))} className="slide" />;
}

// A number to type or to slide.
export function Control({ unit, help, show, step = 1, ...pick }: Pick & { unit: string; help?: ReactNode; show?: (v: number) => string; step?: number }) {
  return (
    <div className="control">
      <span className="name">
        {pick.label}
        {help}
      </span>
      <span className="typed">
        <Box {...pick} show={show} />
        <span>{unit}</span>
      </span>
      <Slide {...pick} step={step} />
    </div>
  );
}
