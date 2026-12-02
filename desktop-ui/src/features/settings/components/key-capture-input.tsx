// SPDX-License-Identifier: GPL-3.0-or-later

import type { MessageDescriptor } from '@lingui/core';
import { Trans, useLingui } from '@lingui/react/macro';
import { useCallback, useEffect, useRef, useState } from 'react';
import { backendClient } from '../../../lib/backend/client';
import { cn } from '../../../lib/cn';
import {
  buildCombo,
  buildModifierCombo,
  buildMouseCombo,
  displayCombo,
  isModifierCode,
  validateCombo,
} from './hotkey-utils';

/** How long a bare Escape must be held before it aborts the capture. */
const CANCEL_HOLD_MS = 600;

/** Renewal interval for the hotkey pause, well inside its 15 s lifetime. */
const PAUSE_RENEW_MS = 5_000;

/** Bindings that type nothing and that few shortcuts use, offered as one-click picks. */
const QUIET_PICKS = ['RightAlt', 'Ctrl+LeftSuper', 'F13'];

interface KeyCaptureInputProps {
  value: string;
  onChange: (combo: string) => void;
  className?: string;
  disabled?: boolean;
  /**
   * Accept modifiers held and released on their own ("RightAlt",
   * "Ctrl+LeftSuper"), and offer the quiet picks.
   */
  allowModifierOnly?: boolean;
}

/** Keep the running hotkey from starting a dictation while `active`. */
function useHotkeysPaused(active: boolean) {
  useEffect(() => {
    if (!active) return;

    function pause(paused: boolean) {
      backendClient.pauseHotkeys(paused).catch((e) => {
        console.warn('[key-capture] could not pause the hotkey', e);
      });
    }

    pause(true);
    const renew = window.setInterval(() => pause(true), PAUSE_RENEW_MS);
    return () => {
      window.clearInterval(renew);
      pause(false);
    };
  }, [active]);
}

/** One-click bindings for someone who has no spare key in mind. */
function QuietPicks({ onPick }: { onPick: (combo: string) => void }) {
  return (
    <div className="flex flex-wrap items-center justify-end gap-1.5">
      <span className="text-sm text-content-subtle">
        <Trans>Or pick a key that types nothing:</Trans>
      </span>
      {QUIET_PICKS.map((pick) => (
        <button
          key={pick}
          type="button"
          className="btn btn-ghost btn-xs font-mono"
          onClick={() => onPick(pick)}
        >
          {displayCombo(pick)}
        </button>
      ))}
    </div>
  );
}

export function KeyCaptureInput({
  value,
  onChange,
  className,
  disabled = false,
  allowModifierOnly = false,
}: KeyCaptureInputProps) {
  const { t, i18n } = useLingui();
  const [listening, setListening] = useState(false);
  const [pendingCombo, setPendingCombo] = useState<string | null>(null);
  const [validationError, setValidationError] = useState<MessageDescriptor | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  const cancelHoldRef = useRef<number | null>(null);
  // Codes of the modifier keys held, in the order they went down. A ref, so a
  // re-render mid-press cannot lose them.
  const heldModifiersRef = useRef<string[]>([]);

  const commit = useCallback(
    (combo: string) => {
      heldModifiersRef.current = [];
      const error = validateCombo(combo);
      if (error) {
        setValidationError(error);
        setPendingCombo(combo);
        return;
      }

      setValidationError(null);
      setPendingCombo(null);
      setListening(false);
      onChange(combo);
    },
    [onChange],
  );

  useEffect(() => {
    if (!listening) return;

    function clearHold() {
      if (cancelHoldRef.current === null) return;
      window.clearTimeout(cancelHoldRef.current);
      cancelHoldRef.current = null;
    }

    function handleKeyDown(event: KeyboardEvent) {
      event.preventDefault();
      event.stopPropagation();
      if (event.repeat) return;

      if (allowModifierOnly && isModifierCode(event.code)) {
        const held = heldModifiersRef.current;
        if (!held.includes(event.code)) held.push(event.code);
        setValidationError(null);
        setPendingCombo(buildModifierCombo(held));
        return;
      }

      const combo = buildCombo(event);
      if (!combo) return;

      // Escape stays bindable — it is the default for cancelling a recording —
      // so it cannot simply mean "abort capture". A tap binds it; holding it
      // aborts. That hold is the keyboard-only way out, since every key here is
      // swallowed and the other two exits (click the button again, click away)
      // are mouse-only.
      if (combo === 'Escape') {
        setValidationError(null);
        setPendingCombo(combo);
        clearHold();
        cancelHoldRef.current = window.setTimeout(() => {
          cancelHoldRef.current = null;
          setPendingCombo(null);
          setListening(false);
        }, CANCEL_HOLD_MS);
        return;
      }

      commit(combo);
    }

    function handleKeyUp(event: KeyboardEvent) {
      // Modifiers let go with no other key pressed are the binding. Any other
      // key would have committed on its way down and ended the capture.
      if (heldModifiersRef.current.includes(event.code)) {
        const combo = buildModifierCombo(heldModifiersRef.current);
        if (combo) commit(combo);
        return;
      }
      if (event.key !== 'Escape' || cancelHoldRef.current === null) return;
      clearHold();
      commit('Escape');
    }

    function handleMouseDown(event: MouseEvent) {
      const combo = buildMouseCombo(event);
      if (!combo) return;
      event.preventDefault();
      event.stopPropagation();
      clearHold();
      commit(combo);
    }

    // A key-up that happens while another window has focus never arrives, so
    // modifiers held across a focus loss would join the next binding.
    function handleBlur() {
      if (heldModifiersRef.current.length === 0) return;
      heldModifiersRef.current = [];
      setPendingCombo(null);
    }

    window.addEventListener('keydown', handleKeyDown, { capture: true });
    window.addEventListener('keyup', handleKeyUp, { capture: true });
    window.addEventListener('mousedown', handleMouseDown, { capture: true });
    window.addEventListener('blur', handleBlur);
    return () => {
      clearHold();
      window.removeEventListener('blur', handleBlur);
      window.removeEventListener('keydown', handleKeyDown, { capture: true });
      window.removeEventListener('keyup', handleKeyUp, { capture: true });
      window.removeEventListener('mousedown', handleMouseDown, { capture: true });
    };
  }, [listening, allowModifierOnly, commit]);

  useHotkeysPaused(listening);

  // Clicking anywhere outside the control abandons the capture — the pointer
  // equivalent of holding Escape.
  useEffect(() => {
    if (!listening) return;

    function handlePointerDown(event: PointerEvent) {
      // A side button is a binding, not a click away.
      if (buildMouseCombo(event)) return;
      if (containerRef.current?.contains(event.target as Node)) return;
      setPendingCombo(null);
      setValidationError(null);
      setListening(false);
    }

    window.addEventListener('pointerdown', handlePointerDown, { capture: true });
    return () => window.removeEventListener('pointerdown', handlePointerDown, { capture: true });
  }, [listening]);

  function handleClick() {
    if (disabled) return;
    setPendingCombo(null);
    setValidationError(null);
    heldModifiersRef.current = [];
    setListening((active) => !active);
  }

  const displayValue = listening ? (pendingCombo ?? '…') : value;

  return (
    <div ref={containerRef} className={cn('flex flex-col items-end gap-1 sm:gap-1.5', className)}>
      <button
        type="button"
        onClick={handleClick}
        disabled={disabled}
        aria-label={
          listening
            ? t`Press keys to set hotkey. Hold Escape to cancel, or click again to keep the current one`
            : t`Current binding: ${value}. Click to change.`
        }
        aria-invalid={validationError ? 'true' : undefined}
        aria-describedby={validationError ? 'key-capture-error' : undefined}
        className={cn(
          'inline-flex h-10 min-w-28 select-none items-center justify-center gap-2 rounded-field border px-4 font-mono text-sm font-semibold tracking-[0.02em] transition-[background,border-color,box-shadow,color,transform]',
          'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary',
          'sm:min-w-36',
          listening
            ? 'animate-pulse border-primary/55 bg-primary/18 text-content-strong shadow-glow'
            : 'border-surface-border-strong bg-surface-elevated text-content shadow-soft hover:border-surface-border-strong hover:bg-surface-hover active:translate-y-px',
          disabled && 'cursor-not-allowed opacity-50',
        )}
      >
        {listening ? (
          <>
            <span className="h-1.5 w-1.5 rounded-full bg-primary shrink-0" />
            <span>{pendingCombo ? displayCombo(pendingCombo) : t`Press keys…`}</span>
          </>
        ) : (
          <span>{displayCombo(displayValue)}</span>
        )}
      </button>

      {listening && !validationError && (
        <p className="text-sm text-content-subtle">
          <Trans>Press your combo — hold Esc or click away to cancel</Trans>
        </p>
      )}

      {listening && allowModifierOnly && <QuietPicks onPick={commit} />}

      {validationError && (
        <p id="key-capture-error" className="text-sm text-error max-w-52 sm:max-w-64 text-end">
          {i18n._(validationError)}
        </p>
      )}
    </div>
  );
}
