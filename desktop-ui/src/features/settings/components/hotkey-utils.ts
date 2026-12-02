// SPDX-License-Identifier: GPL-3.0-or-later

import type { MessageDescriptor } from '@lingui/core';
import { msg } from '@lingui/core/macro';

/** Build a combo string from a KeyboardEvent (e.g. "Ctrl+Shift+F5"). */
export function buildCombo(event: KeyboardEvent): string | null {
  const modifierKeys = new Set(['Control', 'Shift', 'Alt', 'Meta']);
  if (modifierKeys.has(event.key)) {
    return null;
  }

  const key = normalizeKey(event.key);
  if (!key) return null;

  return withModifiers(event, key);
}

/** `MouseEvent.button` values of the side buttons the backend can bind. */
const MOUSE_BUTTONS: Readonly<Record<number, string>> = { 3: 'Mouse4', 4: 'Mouse5' };

/** Build a combo from a mouse side button (e.g. "Mouse4"); null for any other button. */
export function buildMouseCombo(event: MouseEvent): string | null {
  const key = MOUSE_BUTTONS[event.button];
  return key ? withModifiers(event, key) : null;
}

/**
 * Physical modifier keys by `KeyboardEvent.code`: the sided name the backend
 * binds as a key, and the side-agnostic modifier it counts as beside one.
 */
const MODIFIER_KEYS: Readonly<Record<string, { key: string; modifier: string }>> = {
  ControlLeft: { key: 'LeftCtrl', modifier: 'Ctrl' },
  ControlRight: { key: 'RightCtrl', modifier: 'Ctrl' },
  ShiftLeft: { key: 'LeftShift', modifier: 'Shift' },
  ShiftRight: { key: 'RightShift', modifier: 'Shift' },
  AltLeft: { key: 'LeftAlt', modifier: 'Alt' },
  AltRight: { key: 'RightAlt', modifier: 'Alt' },
  MetaLeft: { key: 'LeftSuper', modifier: 'Meta' },
  MetaRight: { key: 'RightSuper', modifier: 'Meta' },
  OSLeft: { key: 'LeftSuper', modifier: 'Meta' },
  OSRight: { key: 'RightSuper', modifier: 'Meta' },
};

/** Whether `code` is a modifier key a binding can be made of. */
export function isModifierCode(code: string): boolean {
  return code in MODIFIER_KEYS;
}

/**
 * Build a modifier-only combo from the modifier key codes held, in the order
 * they went down (e.g. "RightAlt", "Ctrl+LeftSuper"). The last one pressed is
 * the key; the rest are its modifiers.
 */
export function buildModifierCombo(codes: readonly string[]): string | null {
  const held = codes.flatMap((code) => MODIFIER_KEYS[code] ?? []);
  const last = held.pop();
  if (!last) return null;
  const order = ['Ctrl', 'Shift', 'Alt', 'Meta'];
  const modifiers = held.map((entry) => entry.modifier);
  modifiers.sort((a, b) => order.indexOf(a) - order.indexOf(b));
  return [...modifiers, last.key].join('+');
}

/** A combo as shown to the user: "Ctrl + Left Super". */
export function displayCombo(combo: string): string {
  return combo
    .split('+')
    .map((part) => part.replace(/^(Left|Right)(?=[A-Z])/, '$1 '))
    .join(' + ');
}

function withModifiers(event: KeyboardEvent | MouseEvent, key: string): string {
  const parts: string[] = [];
  if (event.ctrlKey) parts.push('Ctrl');
  if (event.shiftKey) parts.push('Shift');
  if (event.altKey) parts.push('Alt');
  if (event.metaKey) parts.push('Meta');
  parts.push(key);
  return parts.join('+');
}

function normalizeKey(key: string): string {
  if (key === ' ') return 'Space';
  // Map browser KeyboardEvent.key values to the single-token names the
  // Rust backend expects (case-insensitive match in key_name_to_code).
  const MAP: Record<string, string> = {
    // Navigation
    ArrowUp: 'Up',
    ArrowDown: 'Down',
    ArrowLeft: 'Left',
    ArrowRight: 'Right',
    ContextMenu: 'Menu',
    // Punctuation — browsers return the character, backend expects names
    '-': 'Minus',
    '=': 'Equal',
    '[': 'BracketLeft',
    ']': 'BracketRight',
    '\\': 'Backslash',
    ';': 'Semicolon',
    "'": 'Quote',
    '`': 'Grave',
    ',': 'Comma',
    '.': 'Period',
    '/': 'Slash',
  };
  return MAP[key] ?? key;
}

// Keys both hotkey backends resolve (`key_name_to_code`, `key_name_to_vk`).
// Their tests read this list and fail on any name they lack.
const SUPPORTED_KEYS = new Set([
  'space',
  'escape',
  'esc',
  'return',
  'enter',
  'tab',
  'backspace',
  'delete',
  'insert',
  'home',
  'end',
  'pageup',
  'pagedown',
  'up',
  'down',
  'left',
  'right',
  'capslock',
  'numlock',
  'scrolllock',
  'pause',
  'printscreen',
  'sysrq',
  'menu',
  'compose',
  'f1',
  'f2',
  'f3',
  'f4',
  'f5',
  'f6',
  'f7',
  'f8',
  'f9',
  'f10',
  'f11',
  'f12',
  'f13',
  'f14',
  'f15',
  'f16',
  'f17',
  'f18',
  'f19',
  'f20',
  'f21',
  'f22',
  'f23',
  'f24',
  'a',
  'b',
  'c',
  'd',
  'e',
  'f',
  'g',
  'h',
  'i',
  'j',
  'k',
  'l',
  'm',
  'n',
  'o',
  'p',
  'q',
  'r',
  's',
  't',
  'u',
  'v',
  'w',
  'x',
  'y',
  'z',
  '0',
  '1',
  '2',
  '3',
  '4',
  '5',
  '6',
  '7',
  '8',
  '9',
  'minus',
  'equal',
  'equals',
  'leftbrace',
  'bracketleft',
  'rightbrace',
  'bracketright',
  'backslash',
  'semicolon',
  'apostrophe',
  'quote',
  'grave',
  'backtick',
  'comma',
  'dot',
  'period',
  'slash',
  'mouse4',
  'mouse5',
  'leftctrl',
  'rightctrl',
  'leftshift',
  'rightshift',
  'leftalt',
  'rightalt',
  'leftsuper',
  'rightsuper',
]);

/** Sided modifier keys, lowercased, by the modifier each one counts as. */
const SIDED_MODIFIERS: Readonly<Record<string, string>> = Object.fromEntries(
  Object.values(MODIFIER_KEYS).map(({ key, modifier }) => [key.toLowerCase(), modifier]),
);

/** Too common in shortcuts to mean anything held on their own. Lowercased. */
const BUSY_ALONE = new Set(['leftctrl', 'leftshift', 'leftalt']);

/**
 * Validate combo: non-modifier required, single letters need modifier, key must
 * be backend-supported. A sided modifier ("RightAlt") counts as the key, which
 * makes a modifier-only combo. Returns the failure as a message to translate at
 * the point it is shown, so the rule stays usable outside React.
 */
export function validateCombo(combo: string): MessageDescriptor | null {
  const parts = combo.split('+');
  const modifierSet = new Set(['Ctrl', 'Shift', 'Alt', 'Meta']);
  const nonModifiers = parts.filter((p) => !modifierSet.has(p));

  if (nonModifiers.length === 0) {
    return msg`Combo must include a non-modifier key.`;
  }

  const triggerKey = nonModifiers[nonModifiers.length - 1];
  const hasModifier = parts.length > nonModifiers.length;

  if (triggerKey.length === 1 && !hasModifier) {
    return msg`Single letter keys require at least one modifier (Ctrl, Shift, Alt, or Meta).`;
  }

  if (BUSY_ALONE.has(triggerKey.toLowerCase()) && !hasModifier) {
    const shown = displayCombo(triggerKey);
    return msg`${shown} on its own is part of too many shortcuts. Use the right-hand key or add another modifier.`;
  }

  const side = SIDED_MODIFIERS[triggerKey.toLowerCase()];
  if (side && parts.includes(side)) {
    return msg`Use only one side of each modifier.`;
  }

  if (!SUPPORTED_KEYS.has(triggerKey.toLowerCase())) {
    return msg`"${triggerKey}" isn't supported as a hotkey.`;
  }

  return null;
}
