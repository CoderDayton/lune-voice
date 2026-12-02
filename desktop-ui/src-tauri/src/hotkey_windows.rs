// SPDX-License-Identifier: GPL-3.0-or-later

//! Windows global hotkey detection via low-level keyboard and mouse hooks.
//!
//! `tauri-plugin-global-shortcut` cannot serve this app on Windows: it reports
//! a single "activated" callback, so there is no key *release* to end a
//! push-to-talk hold on. `WH_KEYBOARD_LL` sees raw down/up transitions for
//! every key on the machine, which is the only Windows API that can express
//! both activation modes.
//!
//! The hooks observe the stream and forward everything they did not match, so
//! there is no passthrough device to maintain. Mouse side buttons arrive as
//! `VK_XBUTTON1`/`VK_XBUTTON2` and go through the same state machine as keys.
//!
//! The decision core below is deliberately free of Win32 types and compiles on
//! every platform, so the activation-mode state machine is unit-tested on the
//! build host. Only `start` and the hook thread are Windows-gated.

use lune_core::config::{ActivationMode, HotkeyConfig, Modifier};

use crate::hotkey::HotkeyAction;

// ─── Virtual-key codes ───────────────────────────────────────────────────────
//
// Spelled out rather than pulled from `windows-sys` so the decision core stays
// portable. These are stable ABI constants; they cannot drift.

/// A Windows virtual-key code. Only 0..=254 are assignable.
pub(crate) type Vk = u16;

const VK_LSHIFT: Vk = 0xA0;
const VK_RSHIFT: Vk = 0xA1;
const VK_LCONTROL: Vk = 0xA2;
const VK_RCONTROL: Vk = 0xA3;
const VK_LMENU: Vk = 0xA4;
const VK_RMENU: Vk = 0xA5;
const VK_LWIN: Vk = 0x5B;
const VK_RWIN: Vk = 0x5C;
const VK_XBUTTON1: Vk = 0x05;
const VK_XBUTTON2: Vk = 0x06;

/// Sentinel for "no cancel key bound", mirroring the Linux backend's use of
/// `KEY_RESERVED`. `0x00` is not an assignable virtual-key code.
const VK_NONE: Vk = 0x00;

/// The two physical keys that count as one modifier. A binding says "Ctrl",
/// never "left Ctrl", so either side satisfies it and either side alone is
/// enough to make an unbound modifier "extra".
const fn modifier_keys(m: Modifier) -> Option<(Vk, Vk)> {
    Some(match m {
        Modifier::Ctrl => (VK_LCONTROL, VK_RCONTROL),
        Modifier::Shift => (VK_LSHIFT, VK_RSHIFT),
        Modifier::Alt => (VK_LMENU, VK_RMENU),
        Modifier::Meta => (VK_LWIN, VK_RWIN),
        // `Modifier` is #[non_exhaustive]; an unknown one binds nothing rather
        // than silently matching everything.
        _ => return None,
    })
}

/// Every modifier family, for the "no extra modifiers held" check.
const ALL_MODIFIERS: [Modifier; 4] = [
    Modifier::Ctrl,
    Modifier::Shift,
    Modifier::Alt,
    Modifier::Meta,
];

/// Map a config key name to a virtual-key code.
///
/// Accepts exactly the names `hotkey_linux::key_name_to_code` accepts, so one
/// `settings.toml` describes the same binding on both platforms.
pub(crate) fn key_name_to_vk(name: &str) -> Option<Vk> {
    let lower = name.to_ascii_lowercase();
    Some(match lower.as_str() {
        "space" => 0x20,
        "escape" | "esc" => 0x1B,
        "return" | "enter" => 0x0D,
        "tab" => 0x09,
        "backspace" => 0x08,
        "delete" => 0x2E,
        "insert" => 0x2D,
        "home" => 0x24,
        "end" => 0x23,
        "pageup" => 0x21,
        "pagedown" => 0x22,
        "up" => 0x26,
        "down" => 0x28,
        "left" => 0x25,
        "right" => 0x27,
        "capslock" => 0x14,
        "numlock" => 0x90,
        "scrolllock" => 0x91,
        // VK_APPS, the context-menu key.
        "menu" | "compose" => 0x5D,
        "pause" => 0x13,
        "printscreen" | "sysrq" => 0x2C,
        "minus" => 0xBD,
        "equal" | "equals" => 0xBB,
        "leftbrace" | "bracketleft" => 0xDB,
        "rightbrace" | "bracketright" => 0xDD,
        "backslash" => 0xDC,
        "semicolon" => 0xBA,
        "apostrophe" | "quote" => 0xDE,
        "grave" | "backtick" => 0xC0,
        "comma" => 0xBC,
        "dot" | "period" => 0xBE,
        "slash" => 0xBF,
        "mouse4" => VK_XBUTTON1,
        "mouse5" => VK_XBUTTON2,
        "leftctrl" => VK_LCONTROL,
        "rightctrl" => VK_RCONTROL,
        "leftshift" => VK_LSHIFT,
        "rightshift" => VK_RSHIFT,
        "leftalt" => VK_LMENU,
        "rightalt" => VK_RMENU,
        "leftsuper" => VK_LWIN,
        "rightsuper" => VK_RWIN,
        _ => alphanumeric_or_function_key(&lower)?,
    })
}

/// The three name families that map by rule rather than by table.
fn alphanumeric_or_function_key(lower: &str) -> Option<Vk> {
    let mut chars = lower.chars();
    let (c, rest) = (chars.next()?, chars.as_str());
    match c {
        // VK_A..VK_Z and VK_0..VK_9 are the ASCII values.
        'a'..='z' if rest.is_empty() => Some(c.to_ascii_uppercase() as Vk),
        '0'..='9' if rest.is_empty() => Some(c as Vk),
        // F1..F24 are contiguous from VK_F1, and `ff` must not parse as a
        // function key at all.
        'f' => rest
            .parse::<u16>()
            .ok()
            .filter(|n| (1..=24).contains(n))
            .map(|n| 0x70 + (n - 1)),
        _ => None,
    }
}

// ─── Pressed-key set ─────────────────────────────────────────────────────────

/// Which virtual keys are physically down. Fixed 256-bit set: the virtual-key
/// space is exactly one byte, so this can never need to grow or allocate — and
/// the hook callback must not allocate.
#[derive(Default, Clone, Copy)]
pub(crate) struct PressedVks {
    w: [u64; 4],
}

impl PressedVks {
    fn insert(&mut self, vk: Vk) {
        if let Some(i) = Self::index(vk) {
            self.w[i / 64] |= 1u64 << (i % 64);
        }
    }

    fn remove(&mut self, vk: Vk) {
        if let Some(i) = Self::index(vk) {
            self.w[i / 64] &= !(1u64 << (i % 64));
        }
    }

    fn contains(&self, vk: Vk) -> bool {
        Self::index(vk).is_some_and(|i| (self.w[i / 64] >> (i % 64)) & 1 != 0)
    }

    const fn index(vk: Vk) -> Option<usize> {
        if vk < 256 { Some(vk as usize) } else { None }
    }

    /// Every key that is down. Iterates a copy, so the set may change under it.
    fn iter(self) -> impl Iterator<Item = Vk> {
        (0..256u16).filter(move |vk| self.contains(*vk))
    }
}

const fn is_modifier_vk(vk: Vk) -> bool {
    matches!(
        vk,
        VK_LSHIFT | VK_RSHIFT | VK_LCONTROL | VK_RCONTROL | VK_LMENU | VK_RMENU | VK_LWIN | VK_RWIN
    )
}

// ─── Resolved binding ────────────────────────────────────────────────────────

/// A `HotkeyConfig` resolved to virtual-key codes. The parse happens once, off
/// the hook thread, so a key event never touches a string.
#[derive(Clone)]
pub(crate) struct WinSnapshot {
    main_trigger: Vk,
    main_mods: Vec<Modifier>,
    cancel_trigger: Vk,
    cancel_mods: Vec<Modifier>,
    mode: ActivationMode,
}

impl WinSnapshot {
    /// `None` when the *toggle* key name is unrecognised — that one is
    /// load-bearing. An unrecognised cancel key only disables cancel.
    pub(crate) fn from_config(config: &HotkeyConfig, mode: ActivationMode) -> Option<Self> {
        let main_trigger = key_name_to_vk(&config.toggle_dictation.key)?;
        let cancel_trigger = key_name_to_vk(&config.cancel_dictation.key).unwrap_or_else(|| {
            tracing::warn!(
                key = %config.cancel_dictation.key,
                "unknown cancel hotkey key; cancel hotkey disabled"
            );
            VK_NONE
        });
        Some(Self {
            main_trigger,
            main_mods: config.toggle_dictation.modifiers.clone(),
            cancel_trigger,
            cancel_mods: config.cancel_dictation.modifiers.clone(),
            mode,
        })
    }
}

// ─── Decision core ───────────────────────────────────────────────────────────

/// What the hook should do with the key it just saw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Decision {
    /// Intent to publish, if this transition completed one.
    pub(crate) action: Option<HotkeyAction>,
    /// Whether to withhold this key from the rest of the desktop.
    ///
    /// Only the matched trigger is swallowed, and only while its modifiers are
    /// satisfied — otherwise binding a bare letter would make that letter
    /// untypeable everywhere.
    pub(crate) swallow: bool,
    /// Whether to inject the no-op mask key now. A modifier-only binding
    /// leaves Win or Alt to reach the desktop, where a press and release with
    /// nothing in between opens Start or focuses the menu bar; the mask key
    /// is that something in between.
    pub(crate) mask: bool,
}

/// The activation-mode state machine, one instance owned by the hook thread.
pub(crate) struct WinHotkeyState {
    pressed: PressedVks,
    snap: WinSnapshot,
    hold_active: bool,
    /// Whether the trigger's *current* press was withheld from the desktop.
    ///
    /// The release has to follow the press it belongs to. Deciding it afresh
    /// from the modifiers held at release time gets it wrong whenever they
    /// changed in between — a Space forwarded to the app, then Ctrl pressed,
    /// would have its release swallowed and leave the key wedged down there.
    trigger_swallowed: bool,
    /// Set when `Cancel` ended a hold whose trigger is still physically down.
    ///
    /// Holds the machine out of the hold state until the combo is actually
    /// released, so the eventual release cannot emit a `Stop` for a session
    /// cancel already ended, and key repeat on the still-held trigger cannot
    /// restart one.
    hold_suppressed: bool,
    /// Another key joined a modifier-only binding. It stays out of play
    /// until every one of its keys is released.
    spoiled: bool,
    /// Set while the settings page records a new binding. A trigger pressed
    /// then reaches the desktop, so the recorder can see it.
    pub(crate) paused: bool,
}

impl WinHotkeyState {
    pub(crate) fn new(snap: WinSnapshot) -> Self {
        Self {
            pressed: PressedVks::default(),
            snap,
            hold_active: false,
            trigger_swallowed: false,
            hold_suppressed: false,
            spoiled: false,
            paused: false,
        }
    }

    /// Swap the binding in place, preserving the physical pressed-key set.
    ///
    /// `hold_active` resets: a hold in progress under the old combo must not
    /// emit a `Stop` for the new one.
    pub(crate) fn retarget(&mut self, snap: WinSnapshot) {
        self.snap = snap;
        self.hold_active = false;
        // The old trigger's release is forwarded anyway once the binding no
        // longer names it, so nothing is owed to the desktop here.
        self.trigger_swallowed = false;
        self.hold_suppressed = false;
        self.spoiled = false;
    }

    /// Whether `vk` going down should first drop keys that are no longer
    /// held. A key-up this hook never saw — the lock screen and elevated
    /// windows hide them — would otherwise count as "another key" against a
    /// modifier-only binding for good.
    #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
    pub(crate) fn wants_prune(&self, vk: Vk, pressed: bool) -> bool {
        pressed && is_modifier_vk(self.snap.main_trigger) && self.names(vk)
    }

    /// Forget every tracked key that `is_down` says is up.
    #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
    pub(crate) fn prune_pressed(&mut self, mut is_down: impl FnMut(Vk) -> bool) {
        for vk in self.pressed.iter() {
            if !is_down(vk) {
                self.pressed.remove(vk);
            }
        }
    }

    /// Whether `vk` is one of the keys the main binding is made of.
    fn names(&self, vk: Vk) -> bool {
        vk == self.snap.main_trigger
            || self
                .snap
                .main_mods
                .iter()
                .any(|m| modifier_keys(*m).is_some_and(|(l, r)| vk == l || vk == r))
    }

    /// A modifier-only binding counts only while its keys are the only ones
    /// down. Any other key makes the press a shortcut, for as long as one of
    /// the binding's keys stays held. Nothing is swallowed: the modifiers have
    /// to keep working as modifiers.
    fn alone_decision(&mut self) -> Decision {
        let mut any_binding_key = false;
        let mut foreign = false;
        for vk in self.pressed.iter() {
            if self.names(vk) {
                any_binding_key = true;
            } else if !matches!(vk, VK_XBUTTON1 | VK_XBUTTON2) {
                // A click is not part of a shortcut, and the hook sees only
                // the side buttons anyway.
                foreign = true;
            }
        }
        if !any_binding_key {
            self.spoiled = false;
        } else if foreign {
            self.spoiled = true;
        }

        let was_active = self.hold_active;
        let mods_down = self.snap.main_mods.iter().all(|m| {
            modifier_keys(*m)
                .is_some_and(|(l, r)| self.pressed.contains(l) || self.pressed.contains(r))
        });
        self.hold_active =
            !self.spoiled && self.pressed.contains(self.snap.main_trigger) && mods_down;
        let hold = self.snap.mode == ActivationMode::Hold;
        let action = match (was_active, self.hold_active) {
            (false, true) => hold.then_some(HotkeyAction::Press { alone: true }),
            (true, false) if self.spoiled => hold.then_some(HotkeyAction::Interrupt),
            // Toggle fires on the release, once the press is known to be clean.
            (true, false) if hold => Some(HotkeyAction::Release),
            (true, false) => Some(HotkeyAction::Toggle),
            _ => None,
        };
        Decision {
            action,
            swallow: false,
            // Not while a binding is being recorded: the recorder would read
            // the mask key as the key pressed.
            mask: !was_active && self.hold_active && !self.paused && self.reaches_a_menu(),
        }
    }

    /// Whether the main binding holds Win or Alt, whose lone release Windows
    /// acts on.
    fn reaches_a_menu(&self) -> bool {
        matches!(
            self.snap.main_trigger,
            VK_LMENU | VK_RMENU | VK_LWIN | VK_RWIN
        ) || self
            .snap
            .main_mods
            .iter()
            .any(|m| matches!(m, Modifier::Alt | Modifier::Meta))
    }

    /// Feed one key transition. `pressed` is false for a key-up.
    pub(crate) fn handle(&mut self, vk: Vk, pressed: bool) -> Decision {
        let was_trigger = self.pressed.contains(self.snap.main_trigger);
        let was_hold = self.hold_active;

        if pressed {
            self.pressed.insert(vk);
        } else {
            self.pressed.remove(vk);
        }

        // Cancel (Escape) in any activation mode. A session can be started by
        // clicking the pill — which has no key to release — so Escape must be
        // able to stop it even in Hold mode. Emitting Cancel when idle is
        // harmless: the dispatcher no-ops unless a session is active.
        //
        // Never swallowed. Escape is load-bearing in every other app, and this
        // hook sees the whole machine's keyboard.
        if pressed
            && vk == self.snap.cancel_trigger
            && self.snap.cancel_trigger != VK_NONE
            && self.mods_exact(&self.snap.cancel_mods)
        {
            // Cancel ends the session, so any hold feeding it is over too.
            // Leaving `hold_active` set would emit a `Stop` for a session that
            // no longer exists once the trigger is let go, and key repeat on
            // the still-held trigger would start a fresh one. Latch instead;
            // the latch lifts when the combo is genuinely released.
            //
            // To a modifier-only binding the cancel key is another key, which
            // spoils it until its keys are let go.
            if is_modifier_vk(self.snap.main_trigger) {
                let _ = self.alone_decision();
            }
            self.hold_suppressed = self.hold_active;
            self.hold_active = false;
            return Decision {
                action: Some(HotkeyAction::Cancel),
                swallow: false,
                mask: false,
            };
        }

        if is_modifier_vk(self.snap.main_trigger) {
            return self.alone_decision();
        }

        let trigger = self.pressed.contains(self.snap.main_trigger);
        let exact = self.mods_exact(&self.snap.main_mods);
        // Press and release are one decision, taken on the press edge and
        // remembered. Swallowing only the release of a press the desktop
        // already saw would strand that key down in the foreground window;
        // forwarding only the release of a press we consumed does the same in
        // reverse. Key repeat re-delivers the down transition and must inherit
        // the original answer rather than re-derive it.
        let swallow = if vk == self.snap.main_trigger {
            if pressed {
                if !was_trigger {
                    self.trigger_swallowed = exact && !self.paused;
                }
                self.trigger_swallowed
            } else {
                std::mem::take(&mut self.trigger_swallowed)
            }
        } else {
            false
        };

        let action = match self.snap.mode {
            ActivationMode::Hold => {
                let engaged = trigger && exact;
                if !engaged {
                    self.hold_suppressed = false;
                }
                self.hold_active = engaged && !self.hold_suppressed;
                match (was_hold, self.hold_active) {
                    (false, true) => Some(HotkeyAction::Press { alone: false }),
                    (true, false) => Some(HotkeyAction::Release),
                    _ => None,
                }
            }
            // Toggle, and any mode added later: fire once on the press edge.
            _ => (!was_trigger && trigger && exact).then_some(HotkeyAction::Toggle),
        };

        Decision {
            action,
            swallow,
            mask: false,
        }
    }

    /// Every required modifier is down and no unrequired one is.
    fn mods_exact(&self, required: &[Modifier]) -> bool {
        ALL_MODIFIERS.iter().all(|m| {
            let Some((l, r)) = modifier_keys(*m) else {
                return true;
            };
            let down = self.pressed.contains(l) || self.pressed.contains(r);
            down == required.contains(m)
        })
    }
}

// ─── Windows hook thread ─────────────────────────────────────────────────────

#[cfg(target_os = "windows")]
mod hook;

/// Install the low-level keyboard hook on a dedicated thread.
///
/// Returns `None` if the binding cannot be resolved or the thread will not
/// start; the caller then falls back to the global-shortcut plugin.
#[cfg(target_os = "windows")]
pub fn start(
    config: &HotkeyConfig,
    mode: ActivationMode,
    sink: crate::hotkey::HotkeySink,
) -> Option<std::sync::Arc<dyn crate::hotkey::HotkeyBackend>> {
    hook::start(config, mode, sink)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lune_core::config::{HotkeyConfig, KeyCombo};

    const VK_SPACE: Vk = 0x20;
    const VK_ESCAPE: Vk = 0x1B;

    fn config(toggle_mods: Vec<Modifier>, toggle_key: &str) -> HotkeyConfig {
        HotkeyConfig {
            toggle_dictation: KeyCombo {
                modifiers: toggle_mods,
                key: toggle_key.into(),
            },
            cancel_dictation: KeyCombo {
                modifiers: vec![],
                key: "escape".into(),
            },
        }
    }

    fn state(mods: Vec<Modifier>, key: &str, mode: ActivationMode) -> WinHotkeyState {
        WinHotkeyState::new(WinSnapshot::from_config(&config(mods, key), mode).unwrap())
    }

    /// The hook swallows a matched side button, so the browser's Back never
    /// sees it, and the release follows the press.
    #[test]
    fn a_bound_mouse_button_holds_and_is_swallowed() {
        assert_eq!(key_name_to_vk("Mouse4"), Some(VK_XBUTTON1));
        assert_eq!(key_name_to_vk("mouse5"), Some(VK_XBUTTON2));

        let mut s = state(vec![], "mouse4", ActivationMode::Hold);
        assert_eq!(
            s.handle(VK_XBUTTON1, true),
            Decision {
                action: Some(HotkeyAction::Press { alone: false }),
                swallow: true,
                mask: false
            }
        );
        assert_eq!(
            s.handle(VK_XBUTTON1, false),
            Decision {
                action: Some(HotkeyAction::Release),
                swallow: true,
                mask: false
            }
        );
        assert!(
            !s.handle(VK_XBUTTON2, true).swallow,
            "an unbound button passes"
        );
    }

    /// A trigger pressed while paused reaches the recorder, and its release
    /// follows the press even when the pause has ended in between.
    #[test]
    fn a_paused_trigger_is_not_swallowed_on_press_or_release() {
        let mut s = state(vec![], "mouse4", ActivationMode::Hold);
        s.paused = true;
        assert!(!s.handle(VK_XBUTTON1, true).swallow);
        s.paused = false;
        assert!(!s.handle(VK_XBUTTON1, false).swallow);
        assert!(
            s.handle(VK_XBUTTON1, true).swallow,
            "swallowed again once unpaused"
        );
    }

    #[test]
    fn letters_digits_and_function_keys_map_to_their_vk_codes() {
        assert_eq!(key_name_to_vk("a"), Some(0x41));
        assert_eq!(key_name_to_vk("Z"), Some(0x5A));
        assert_eq!(key_name_to_vk("0"), Some(0x30));
        assert_eq!(key_name_to_vk("9"), Some(0x39));
        assert_eq!(key_name_to_vk("f1"), Some(0x70));
        assert_eq!(key_name_to_vk("f12"), Some(0x7B));
        assert_eq!(key_name_to_vk("F13"), Some(0x7C));
        assert_eq!(key_name_to_vk("f24"), Some(0x87));
        assert_eq!(key_name_to_vk("RightAlt"), Some(VK_RMENU));
        assert_eq!(key_name_to_vk("LeftSuper"), Some(VK_LWIN));
        assert_eq!(key_name_to_vk("space"), Some(0x20));
        assert_eq!(key_name_to_vk("esc"), Some(0x1B));
    }

    /// `f25` and `ff` both start with 'f' and must not fall into the F-key arm.
    #[test]
    fn unknown_key_names_are_rejected_rather_than_guessed() {
        assert_eq!(key_name_to_vk("f25"), None);
        assert_eq!(key_name_to_vk("f0"), None);
        assert_eq!(key_name_to_vk("ff"), None);
        assert_eq!(key_name_to_vk("hyper"), None);
        assert_eq!(key_name_to_vk(""), None);
    }

    const ALONE: Option<HotkeyAction> = Some(HotkeyAction::Press { alone: true });
    const VK_E: Vk = 0x45;

    /// Win held alone is a hold, never swallowed, and masked so that letting
    /// go does not open Start.
    #[test]
    fn a_modifier_held_alone_is_a_masked_hold() {
        let mut s = state(vec![Modifier::Ctrl], "leftsuper", ActivationMode::Hold);
        assert_eq!(s.handle(VK_LCONTROL, true).action, None);
        assert_eq!(
            s.handle(VK_LWIN, true),
            Decision {
                action: ALONE,
                swallow: false,
                mask: true
            }
        );
        assert_eq!(
            s.handle(VK_LWIN, false),
            Decision {
                action: Some(HotkeyAction::Release),
                swallow: false,
                mask: false
            }
        );
    }

    /// Right Ctrl has no menu behind it, so nothing is injected for it.
    #[test]
    fn a_binding_without_win_or_alt_is_not_masked() {
        let mut s = state(vec![], "rightctrl", ActivationMode::Hold);
        let d = s.handle(VK_RCONTROL, true);
        assert_eq!(d.action, ALONE);
        assert!(!d.mask);
    }

    /// The hook feeds only the side buttons, so no mouse button may count as
    /// the other key of a shortcut.
    #[test]
    fn a_mouse_button_does_not_interrupt_a_modifier_hold() {
        let mut s = state(vec![], "rightalt", ActivationMode::Hold);
        assert_eq!(s.handle(VK_RMENU, true).action, ALONE);
        assert_eq!(s.handle(VK_XBUTTON1, true).action, None);
        assert_eq!(s.handle(VK_XBUTTON1, false).action, None);
        assert_eq!(
            s.handle(VK_RMENU, false).action,
            Some(HotkeyAction::Release)
        );
    }

    /// A key the recorder accepts and this table lacks saves as an error.
    #[test]
    fn every_key_the_recorder_accepts_resolves() {
        for name in crate::hotkey::recorder_key_names() {
            assert!(key_name_to_vk(name).is_some(), "{name}");
        }
    }

    #[test]
    fn another_key_turns_a_modifier_hold_into_a_shortcut() {
        let mut s = state(vec![], "rightalt", ActivationMode::Hold);
        assert_eq!(s.handle(VK_RMENU, true).action, ALONE);
        assert_eq!(s.handle(VK_E, true).action, Some(HotkeyAction::Interrupt));
        assert_eq!(s.handle(VK_E, false).action, None, "no re-arm");
        assert_eq!(s.handle(VK_RMENU, false).action, None);
        assert_eq!(s.handle(VK_RMENU, true).action, ALONE);
    }

    #[test]
    fn a_modifier_pressed_while_another_key_is_down_does_nothing() {
        let mut s = state(vec![], "rightalt", ActivationMode::Hold);
        s.handle(VK_E, true);
        assert_eq!(s.handle(VK_RMENU, true).action, None);
        assert_eq!(s.handle(VK_E, false).action, None);
        assert_eq!(s.handle(VK_RMENU, false).action, None);
    }

    #[test]
    fn toggle_mode_fires_a_modifier_binding_on_a_clean_release() {
        let mut s = state(vec![], "rightalt", ActivationMode::Toggle);
        let down = s.handle(VK_RMENU, true);
        assert_eq!(down.action, None);
        assert!(down.mask, "a lone Alt release would focus the menu bar");
        assert_eq!(s.handle(VK_RMENU, false).action, Some(HotkeyAction::Toggle));

        s.handle(VK_RMENU, true);
        s.handle(VK_E, true);
        s.handle(VK_E, false);
        assert_eq!(s.handle(VK_RMENU, false).action, None);
    }

    /// A cancel combo built on the binding's own modifier is still another
    /// key: letting it go must not re-arm the hold or toggle.
    #[test]
    fn a_cancel_combo_spoils_the_modifier_binding_under_it() {
        const VK_X: Vk = 0x58;
        for mode in [ActivationMode::Hold, ActivationMode::Toggle] {
            let mut cfg = config(vec![], "rightalt");
            cfg.cancel_dictation = KeyCombo {
                modifiers: vec![Modifier::Alt],
                key: "x".into(),
            };
            let mut s = WinHotkeyState::new(WinSnapshot::from_config(&cfg, mode).unwrap());
            s.handle(VK_RMENU, true);
            assert_eq!(s.handle(VK_X, true).action, Some(HotkeyAction::Cancel));
            assert_eq!(s.handle(VK_X, false).action, None, "{mode:?}");
            assert_eq!(s.handle(VK_RMENU, false).action, None, "{mode:?}");
        }
    }

    /// The settings recorder must see only the keys the user pressed.
    #[test]
    fn no_mask_key_is_sent_while_a_binding_is_recorded() {
        let mut s = state(vec![], "rightalt", ActivationMode::Hold);
        s.paused = true;
        assert!(!s.handle(VK_RMENU, true).mask);
    }

    /// Win+L locks the session and the hook never sees L come up. Without a
    /// prune that phantom L spoils every later press of the binding.
    #[test]
    fn pruning_a_key_whose_release_was_missed_revives_the_binding() {
        const VK_L: Vk = 0x4C;
        let mut s = state(vec![], "rightalt", ActivationMode::Hold);
        s.handle(VK_L, true);
        assert!(!s.wants_prune(VK_L, true), "only a binding key asks");
        assert!(s.wants_prune(VK_RMENU, true));

        s.prune_pressed(|vk| vk != VK_L);
        assert_eq!(s.handle(VK_RMENU, true).action, ALONE);
    }

    #[test]
    fn toggle_mode_fires_once_on_the_press_edge() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Toggle);

        assert_eq!(s.handle(VK_LCONTROL, true).action, None);
        assert_eq!(
            s.handle(VK_SPACE, true).action,
            Some(HotkeyAction::Toggle),
            "press with the modifier held should fire"
        );
        // Key repeat re-delivers the same down transition; it must not re-fire.
        assert_eq!(s.handle(VK_SPACE, true).action, None);
        assert_eq!(s.handle(VK_SPACE, false).action, None, "release is silent");
    }

    #[test]
    fn hold_mode_starts_on_press_and_stops_on_release() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Hold);

        s.handle(VK_LCONTROL, true);
        assert_eq!(
            s.handle(VK_SPACE, true).action,
            Some(HotkeyAction::Press { alone: false })
        );
        assert_eq!(
            s.handle(VK_SPACE, false).action,
            Some(HotkeyAction::Release)
        );
    }

    /// Letting go of the modifier first is the common way a hold ends.
    #[test]
    fn hold_mode_stops_when_the_modifier_is_released_first() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Hold);

        s.handle(VK_LCONTROL, true);
        assert_eq!(
            s.handle(VK_SPACE, true).action,
            Some(HotkeyAction::Press { alone: false })
        );
        assert_eq!(
            s.handle(VK_LCONTROL, false).action,
            Some(HotkeyAction::Release)
        );
    }

    #[test]
    fn either_side_of_a_modifier_satisfies_the_binding() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Toggle);

        s.handle(VK_RCONTROL, true);
        assert_eq!(s.handle(VK_SPACE, true).action, Some(HotkeyAction::Toggle));
    }

    #[test]
    fn an_unrequired_modifier_blocks_the_match() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Toggle);

        s.handle(VK_LCONTROL, true);
        s.handle(VK_LSHIFT, true);
        assert_eq!(
            s.handle(VK_SPACE, true).action,
            None,
            "Ctrl+Shift+Space must not fire a Ctrl+Space binding"
        );
    }

    #[test]
    fn a_missing_modifier_blocks_the_match() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Toggle);
        assert_eq!(s.handle(VK_SPACE, true).action, None);
    }

    #[test]
    fn escape_cancels_in_hold_mode_and_is_never_swallowed() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Hold);

        let d = s.handle(VK_ESCAPE, true);
        assert_eq!(d.action, Some(HotkeyAction::Cancel));
        assert!(!d.swallow, "Escape must still reach the focused app");
    }

    /// Cancel ends the session; the trigger release that follows must stay
    /// silent rather than `Stop` a session that is already gone.
    #[test]
    fn cancel_during_a_hold_swallows_the_trailing_stop() {
        let mut s = state(vec![], "f9", ActivationMode::Hold);
        let vk_f9 = key_name_to_vk("f9").unwrap();

        assert_eq!(
            s.handle(vk_f9, true).action,
            Some(HotkeyAction::Press { alone: false })
        );
        assert_eq!(s.handle(VK_ESCAPE, true).action, Some(HotkeyAction::Cancel));
        assert_eq!(
            s.handle(vk_f9, false).action,
            None,
            "the cancelled session must not also be stopped"
        );
    }

    /// Key repeat keeps delivering key-down while the trigger stays held, so a
    /// cancel that only cleared `hold_active` would immediately restart.
    #[test]
    fn a_cancelled_hold_does_not_restart_on_key_repeat() {
        let mut s = state(vec![], "f9", ActivationMode::Hold);
        let vk_f9 = key_name_to_vk("f9").unwrap();

        s.handle(vk_f9, true);
        s.handle(VK_ESCAPE, true);
        assert_eq!(
            s.handle(vk_f9, true).action,
            None,
            "repeat must not restart"
        );

        // Letting go and pressing again is a fresh hold.
        assert_eq!(s.handle(vk_f9, false).action, None);
        assert_eq!(
            s.handle(vk_f9, true).action,
            Some(HotkeyAction::Press { alone: false })
        );
    }

    /// The mirror of the stuck-key rule the Linux backend spells out: a press
    /// the desktop received must get its release, whatever the modifiers say
    /// by then.
    #[test]
    fn a_forwarded_press_keeps_its_release() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Toggle);

        assert!(
            !s.handle(VK_SPACE, true).swallow,
            "bare Space reaches the app"
        );
        s.handle(VK_LCONTROL, true);
        assert!(
            !s.handle(VK_SPACE, false).swallow,
            "the app that got the press must get the release, or Space sticks down"
        );
    }

    /// Key repeat under a held combo must not flip the answer mid-press.
    #[test]
    fn a_repeated_swallowed_press_stays_swallowed() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Toggle);

        s.handle(VK_LCONTROL, true);
        assert!(s.handle(VK_SPACE, true).swallow);
        assert!(
            s.handle(VK_SPACE, true).swallow,
            "repeat keeps the decision"
        );
        // Letting go of the modifier first must not hand the desktop a lone
        // release for a press it never saw.
        s.handle(VK_LCONTROL, false);
        assert!(s.handle(VK_SPACE, false).swallow);
    }

    #[test]
    fn the_matched_trigger_is_swallowed_but_a_bare_press_is_not() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Toggle);

        assert!(
            !s.handle(VK_SPACE, true).swallow,
            "typing Space with no modifier must reach the app"
        );
        s.handle(VK_SPACE, false);

        s.handle(VK_LCONTROL, true);
        assert!(s.handle(VK_SPACE, true).swallow);
        assert!(
            s.handle(VK_SPACE, false).swallow,
            "the release of a swallowed press must be swallowed too"
        );
    }

    /// A hold ended by a re-target would otherwise emit a `Stop` for a combo
    /// the user never pressed.
    #[test]
    fn retarget_clears_an_active_hold_without_emitting_stop() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Hold);
        s.handle(VK_LCONTROL, true);
        assert_eq!(
            s.handle(VK_SPACE, true).action,
            Some(HotkeyAction::Press { alone: false })
        );

        s.retarget(
            WinSnapshot::from_config(&config(vec![Modifier::Alt], "f9"), ActivationMode::Hold)
                .unwrap(),
        );
        assert_eq!(s.handle(VK_SPACE, false).action, None);
    }

    #[test]
    fn switching_mode_mid_hold_does_not_double_fire() {
        let mut s = state(vec![Modifier::Ctrl], "space", ActivationMode::Hold);
        s.handle(VK_LCONTROL, true);
        s.handle(VK_SPACE, true);

        s.retarget(
            WinSnapshot::from_config(
                &config(vec![Modifier::Ctrl], "space"),
                ActivationMode::Toggle,
            )
            .unwrap(),
        );
        assert_eq!(s.handle(VK_SPACE, false).action, None);
    }

    #[test]
    fn an_unknown_toggle_key_refuses_the_whole_snapshot() {
        assert!(
            WinSnapshot::from_config(&config(vec![], "hyper"), ActivationMode::Toggle).is_none()
        );
    }

    /// An unrecognised cancel key must not take the toggle binding down with
    /// it — cancel simply stops working.
    #[test]
    fn an_unknown_cancel_key_only_disables_cancel() {
        let mut cfg = config(vec![Modifier::Ctrl], "space");
        cfg.cancel_dictation.key = "nonsense".into();
        let mut s =
            WinHotkeyState::new(WinSnapshot::from_config(&cfg, ActivationMode::Toggle).unwrap());

        assert_eq!(s.handle(VK_ESCAPE, true).action, None);
        s.handle(VK_LCONTROL, true);
        assert_eq!(s.handle(VK_SPACE, true).action, Some(HotkeyAction::Toggle));
    }
}
