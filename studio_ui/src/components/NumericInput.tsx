import React, { useEffect, useState } from 'react';

interface NumericBoxProps {
  value: number;
  min: number;
  max: number;
  step?: number;
  integer?: boolean;
  unit?: string;
  disabled?: boolean;
  className?: string;
  inputClassName?: string;
  ariaLabel?: string;
  onChange: (val: number) => void;
}

function formatNum(val: number, integer?: boolean, step?: number): string {
  if (!Number.isFinite(val)) return '0';
  if (integer) return String(Math.round(val));
  if (step !== undefined && step < 1) {
    const dec = step < 0.05 ? 2 : 1;
    return Number(val.toFixed(dec)).toString();
  }
  return Number(val.toFixed(2)).toString();
}

/**
 * Direct-input numeric field with draft-state isolation:
 * - While focused, user can clear, type multi-digit numbers, or type decimals freely without premature clamping.
 * - Commits, parses, and clamps to [min, max] on Enter or onBlur.
 * - Reverts cleanly to committed value on Escape.
 * - Disables accidental mouse-wheel changes via onWheel blur.
 */
export const NumericBox: React.FC<NumericBoxProps> = ({
  value,
  min,
  max,
  step = 1,
  integer = false,
  unit,
  disabled = false,
  className = '',
  inputClassName = '',
  ariaLabel,
  onChange,
}) => {
  const [focused, setFocused] = useState(false);
  const [draft, setDraft] = useState<string>(() => formatNum(value, integer, step));

  useEffect(() => {
    if (!focused) {
      setDraft(formatNum(value, integer, step));
    }
  }, [value, integer, step, focused]);

  const commit = () => {
    const trimmed = draft.trim();
    const parsed = Number(trimmed);
    if (trimmed === '' || !Number.isFinite(parsed)) {
      setDraft(formatNum(value, integer, step));
      return;
    }
    const clamped = Math.max(min, Math.min(max, integer ? Math.round(parsed) : parsed));
    setDraft(formatNum(clamped, integer, step));
    if (Math.abs(clamped - value) > 1e-9) {
      onChange(clamped);
    }
  };

  return (
    <div
      className={`inline-flex items-center h-7 rounded border border-[#CBD5E1] bg-white focus-within:border-[#2563EB] focus-within:ring-1 focus-within:ring-[#2563EB]/20 transition-colors ${
        disabled ? 'bg-[#F1F5F9] opacity-70' : ''
      } ${className}`}
    >
      <input
        type="text"
        inputMode={integer ? 'numeric' : 'decimal'}
        aria-label={ariaLabel}
        disabled={disabled}
        value={draft}
        onFocus={(e) => {
          setFocused(true);
          e.currentTarget.select();
        }}
        onChange={(e) => {
          // Allow digits, optional minus, and optional decimal dot while typing
          const raw = e.target.value;
          if (/^-?\d*\.?\d*$/.test(raw)) {
            setDraft(raw);
          }
        }}
        onBlur={() => {
          setFocused(false);
          commit();
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            commit();
            e.currentTarget.blur();
          } else if (e.key === 'Escape') {
            setDraft(formatNum(value, integer, step));
            setFocused(false);
            e.currentTarget.blur();
          } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            const next = Math.min(max, value + step);
            onChange(integer ? Math.round(next) : Number(next.toFixed(3)));
          } else if (e.key === 'ArrowDown') {
            e.preventDefault();
            const next = Math.max(min, value - step);
            onChange(integer ? Math.round(next) : Number(next.toFixed(3)));
          }
        }}
        onWheel={(e) => e.currentTarget.blur()}
        className={`w-full min-w-0 h-full bg-transparent px-1.5 font-mono tabular-nums text-[13px] font-medium text-[#111827] focus:outline-none ${inputClassName}`}
      />
      {unit && (
        <span className="pr-1.5 pl-0.5 text-[12px] font-mono text-[#64748B] select-none shrink-0">
          {unit}
        </span>
      )}
    </div>
  );
};

interface OptionalNumericBoxProps {
  value: number | null;
  min: number;
  max: number;
  placeholder?: string;
  unit?: string;
  className?: string;
  onChange: (val: number | null) => void;
}

export const OptionalNumericBox: React.FC<OptionalNumericBoxProps> = ({
  value,
  min,
  max,
  placeholder = 'Optional',
  unit,
  className = '',
  onChange,
}) => {
  const [focused, setFocused] = useState(false);
  const [draft, setDraft] = useState<string>(value !== null ? String(value) : '');

  useEffect(() => {
    if (!focused) {
      setDraft(value !== null ? String(value) : '');
    }
  }, [value, focused]);

  const commit = () => {
    const trimmed = draft.trim();
    if (trimmed === '') {
      setDraft('');
      if (value !== null) onChange(null);
      return;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) {
      setDraft(value !== null ? String(value) : '');
      return;
    }
    const clamped = Math.max(min, Math.min(max, parsed));
    setDraft(String(clamped));
    if (value === null || Math.abs(clamped - value) > 1e-9) {
      onChange(clamped);
    }
  };

  return (
    <div
      className={`inline-flex items-center h-7 rounded border border-[#CBD5E1] bg-white focus-within:border-[#2563EB] focus-within:ring-1 focus-within:ring-[#2563EB]/20 transition-colors ${className}`}
    >
      <input
        type="text"
        inputMode="decimal"
        placeholder={placeholder}
        value={draft}
        onFocus={(e) => {
          setFocused(true);
          e.currentTarget.select();
        }}
        onChange={(e) => {
          if (/^\d*\.?\d*$/.test(e.target.value)) setDraft(e.target.value);
        }}
        onBlur={() => {
          setFocused(false);
          commit();
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            commit();
            e.currentTarget.blur();
          } else if (e.key === 'Escape') {
            setDraft(value !== null ? String(value) : '');
            setFocused(false);
            e.currentTarget.blur();
          }
        }}
        onWheel={(e) => e.currentTarget.blur()}
        className="w-full min-w-0 h-full bg-transparent px-1.5 font-mono tabular-nums text-[13px] font-medium text-[#111827] placeholder:text-[#94A3B8] focus:outline-none"
      />
      {unit && (
        <span className="pr-1.5 pl-0.5 text-[12px] font-mono text-[#64748B] select-none shrink-0">
          {unit}
        </span>
      )}
    </div>
  );
};

interface NumericStepperProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  integer?: boolean;
  unit?: string;
  disabled?: boolean;
  onChange: (v: number) => void;
}

/**
 * Stepper + Direct Input: [-] [ Editable NumericBox ] [+]
 */
export const NumericStepper: React.FC<NumericStepperProps> = ({
  label,
  value,
  min,
  max,
  step = 1,
  integer = true,
  unit,
  disabled = false,
  onChange,
}) => (
  <div className="flex items-center justify-between gap-2">
    <span className="text-[13px] text-[#334155] leading-tight">{label}</span>
    <div className="flex items-center gap-1 shrink-0">
      <button
        type="button"
        disabled={disabled || value <= min}
        onClick={() => onChange(Math.max(min, integer ? Math.round(value - step) : Number((value - step).toFixed(3))))}
        className="w-6 h-7 rounded border border-[#CBD5E1] bg-white hover:bg-[#F7F8FA] disabled:opacity-45 text-[#111827] font-mono text-[13px] flex items-center justify-center"
        aria-label={`Decrease ${label}`}
      >
        -
      </button>
      <NumericBox
        value={value}
        min={min}
        max={max}
        step={step}
        integer={integer}
        unit={unit}
        disabled={disabled}
        ariaLabel={label}
        className="w-[82px]"
        inputClassName="text-right"
        onChange={onChange}
      />
      <button
        type="button"
        disabled={disabled || value >= max}
        onClick={() => onChange(Math.min(max, integer ? Math.round(value + step) : Number((value + step).toFixed(3))))}
        className="w-6 h-7 rounded border border-[#CBD5E1] bg-white hover:bg-[#F7F8FA] disabled:opacity-45 text-[#111827] font-mono text-[13px] flex items-center justify-center"
        aria-label={`Increase ${label}`}
      >
        +
      </button>
    </div>
  </div>
);

interface NumericSliderProps {
  label: string;
  value: number;
  min: number;
  sliderMax: number;
  inputMax?: number;
  step?: number;
  integer?: boolean;
  unit?: string;
  accent?: string;
  onChange: (val: number) => void;
}

/**
 * Slider + Direct Input: label + editable NumericBox on top row, smooth range slider below.
 * Allows typing values up to `inputMax` even when larger than the comfortable `sliderMax`.
 */
export const NumericSlider: React.FC<NumericSliderProps> = ({
  label,
  value,
  min,
  sliderMax,
  inputMax,
  step = 1,
  integer = false,
  unit,
  accent,
  onChange,
}) => {
  const effectiveInputMax = inputMax ?? sliderMax;
  const sliderVal = Math.max(min, Math.min(sliderMax, value));

  return (
    <div>
      <div className="flex items-center justify-between gap-2 text-[13px] mb-1">
        <span className="text-[#334155] truncate">{label}</span>
        <NumericBox
          value={value}
          min={min}
          max={effectiveInputMax}
          step={step}
          integer={integer}
          unit={unit}
          ariaLabel={label}
          className="w-[88px] shrink-0"
          inputClassName={`text-right ${accent ?? ''}`}
          onChange={onChange}
        />
      </div>
      <input
        type="range"
        min={min}
        max={sliderMax}
        step={step}
        value={sliderVal}
        onChange={(e) => {
          const v = parseFloat(e.target.value);
          onChange(integer ? Math.round(v) : v);
        }}
        className="w-full studio-range"
      />
    </div>
  );
};
