// SPDX-License-Identifier: GPL-3.0-or-later

//! Finds desktop shortcuts that fire on the same keys as a Lune hotkey.
//!
//! The Linux listener reads keys without taking them, so a combo the desktop
//! also binds runs both. Only KDE Plasma is read — its shortcuts sit in two
//! plain files. Every other desktop reports nothing.

use lune_core::config::{KeyCombo, Modifier};

use crate::dto::HotkeyClashesDto;

const CTRL: u8 = 1;
const SHIFT: u8 = 2;
const ALT: u8 = 4;
const META: u8 = 8;

/// One key with its modifiers, the key lowercased in KDE's spelling.
#[derive(Debug, PartialEq, Eq)]
struct Chord {
    mods: u8,
    key: String,
}

/// What the running desktop also does with `combo`. Empty off KDE.
pub fn desktop_clashes(combo: &KeyCombo) -> HotkeyClashesDto {
    let on_kde = std::env::var("XDG_CURRENT_DESKTOP")
        .is_ok_and(|desktop| desktop.split(':').any(|part| part == "KDE"));
    let Some(config) = on_kde.then(config_dir).flatten() else {
        return HotkeyClashesDto::default();
    };
    let read = |name: &str| std::fs::read_to_string(config.join(name)).unwrap_or_default();
    HotkeyClashesDto {
        shortcuts: kde_shortcut_clashes(&read("kglobalshortcutsrc"), combo),
        launcher: is_lone_super(combo) && kde_meta_opens_launcher(&read("kwinrc")),
    }
}

fn config_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME")
        .filter(|dir| !dir.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| Some(std::path::PathBuf::from(std::env::var_os("HOME")?).join(".config")))
}

/// Names of the shortcuts in a `kglobalshortcutsrc` bound to exactly `combo`.
fn kde_shortcut_clashes(rc: &str, combo: &KeyCombo) -> Vec<String> {
    let Some(want) = lune_chord(combo) else {
        return Vec::new();
    };
    let mut section = "";
    let mut found = Vec::new();
    for line in rc.lines() {
        if let Some(header) = line.strip_prefix('[') {
            section = header.trim_end_matches(']');
            continue;
        }
        let Some((action, value)) = line.split_once('=') else {
            continue;
        };
        // `active shortcuts,default shortcuts,friendly name`; a launcher entry
        // has the first field only. Several shortcuts are joined by a literal
        // `\t`.
        let mut fields = value.splitn(3, ',');
        let active = fields.next().unwrap_or_default();
        let friendly = fields.nth(1).filter(|name| !name.is_empty());
        if active.split("\\t").filter_map(kde_chord).any(|c| c == want) {
            found.push(friendly.map_or_else(|| unnamed_action(section, action), str::to_owned));
        }
    }
    found
}

/// A name for an entry with no friendly one: the app a launcher entry starts,
/// else the action id.
fn unnamed_action(section: &str, action: &str) -> String {
    let app = section
        .rsplit("][")
        .next()
        .and_then(|file| file.strip_suffix(".desktop"))
        .and_then(|id| id.rsplit('.').next());
    app.unwrap_or(action).to_owned()
}

/// Parse one KDE shortcut such as `Meta+Ctrl+PgUp`.
fn kde_chord(shortcut: &str) -> Option<Chord> {
    // `Ctrl+K, Ctrl+C` is a key sequence, which no single press matches.
    if shortcut.contains(", ") {
        return None;
    }
    let mut mods = 0;
    let mut rest = shortcut;
    while let Some((head, tail)) = rest.split_once('+') {
        let bit = match head {
            "Ctrl" => CTRL,
            "Shift" => SHIFT,
            "Alt" => ALT,
            "Meta" => META,
            _ => break,
        };
        mods |= bit;
        rest = tail;
    }
    (!rest.is_empty() && rest != "none").then(|| Chord {
        mods,
        key: rest.to_lowercase(),
    })
}

/// `combo` as KDE would spell it. `None` for keys KDE cannot bind globally:
/// mouse buttons and lone modifiers.
fn lune_chord(combo: &KeyCombo) -> Option<Chord> {
    let mods = combo.modifiers.iter().fold(0, |bits, m| {
        bits | match m {
            Modifier::Ctrl => CTRL,
            Modifier::Shift => SHIFT,
            Modifier::Alt => ALT,
            Modifier::Meta => META,
            _ => 0,
        }
    });
    let key = combo.key.to_ascii_lowercase();
    let key = match key.as_str() {
        "escape" => "esc",
        "enter" => "return",
        "delete" => "del",
        "insert" => "ins",
        "pageup" => "pgup",
        "pagedown" => "pgdown",
        "printscreen" | "sysrq" => "print",
        "minus" => "-",
        "equal" | "equals" => "=",
        "leftbrace" | "bracketleft" => "[",
        "rightbrace" | "bracketright" => "]",
        "compose" => "menu",
        "backslash" => "\\",
        "semicolon" => ";",
        "apostrophe" | "quote" => "'",
        "grave" | "backtick" => "`",
        "comma" => ",",
        "dot" | "period" => ".",
        "slash" => "/",
        "mouse4" | "mouse5" => return None,
        name if name.starts_with("left") && name != "left" => return None,
        name if name.starts_with("right") && name != "right" => return None,
        name => name,
    };
    Some(Chord {
        mods,
        key: key.to_owned(),
    })
}

fn is_lone_super(combo: &KeyCombo) -> bool {
    combo.modifiers.is_empty()
        && matches!(
            combo.key.to_ascii_lowercase().as_str(),
            "leftsuper" | "rightsuper"
        )
}

/// Whether a tap of Meta opens the application launcher, per `kwinrc`. It
/// does by default; an empty `Meta=` under `[ModifierOnlyShortcuts]` turns it
/// off.
fn kde_meta_opens_launcher(kwinrc: &str) -> bool {
    let mut in_section = false;
    for line in kwinrc.lines() {
        if line.starts_with('[') {
            in_section = line == "[ModifierOnlyShortcuts]";
        } else if in_section && let Some(value) = line.strip_prefix("Meta=") {
            return !value.trim().is_empty();
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lines in the shape Plasma 6 writes them.
    const RC: &str = "\
[kmix]
mic_mute=Microphone Mute\\tMeta+Volume Mute,Microphone Mute\\tMeta+Volume Mute,Mute Microphone

[kwin]
Expose=Ctrl+F9\\tMeta+F9,Ctrl+F9\\tMeta+F9,Toggle Present Windows (Current desktop)
Window Restore=Meta+Backspace,Meta+Backspace,Restore Window
Edit Tiles=Meta+T,Meta+T,Toggle Tiles Editor
Cycle Overview=none,none,Cycle through Overview and Grid View
Was Ctrl Shift Space=none,Ctrl+Shift+Space,Unbound Now

[services][net.local.vicinae.desktop]
_launch=Ctrl+Shift+Space
";

    fn combo(modifiers: &[Modifier], key: &str) -> KeyCombo {
        KeyCombo {
            modifiers: modifiers.to_vec(),
            key: key.into(),
        }
    }

    /// The case this exists for: a launcher on the same keys runs alongside
    /// the dictation, because nothing here can take the key away from it.
    #[test]
    fn a_launcher_on_the_same_keys_is_named_by_its_app() {
        let clash = kde_shortcut_clashes(RC, &combo(&[Modifier::Ctrl, Modifier::Shift], "Space"));
        assert_eq!(clash, ["vicinae"]);
    }

    #[test]
    fn a_second_shortcut_of_an_action_is_found_and_named() {
        let clash = kde_shortcut_clashes(RC, &combo(&[Modifier::Meta], "F9"));
        assert_eq!(clash, ["Toggle Present Windows (Current desktop)"]);
    }

    #[test]
    fn lune_key_names_are_matched_in_kdes_spelling() {
        let clash = kde_shortcut_clashes(RC, &combo(&[Modifier::Meta], "Backspace"));
        assert_eq!(clash, ["Restore Window"]);
        assert_eq!(
            lune_chord(&combo(&[], "PageUp")).map(|c| c.key).as_deref(),
            Some("pgup")
        );
    }

    /// Same key, different modifiers, or bound only by default: no clash.
    #[test]
    fn near_misses_are_not_clashes() {
        assert!(kde_shortcut_clashes(RC, &combo(&[Modifier::Ctrl], "Space")).is_empty());
        assert!(kde_shortcut_clashes(RC, &combo(&[Modifier::Ctrl], "T")).is_empty());
        assert!(kde_shortcut_clashes(RC, &combo(&[], "none")).is_empty());
    }

    /// KDE cannot bind these, so nothing in its file can clash with them.
    #[test]
    fn mouse_buttons_and_lone_modifiers_have_no_kde_spelling() {
        assert_eq!(lune_chord(&combo(&[], "Mouse4")), None);
        assert_eq!(lune_chord(&combo(&[], "RightAlt")), None);
        assert_eq!(lune_chord(&combo(&[Modifier::Ctrl], "LeftSuper")), None);
        assert!(lune_chord(&combo(&[], "Left")).is_some(), "the arrow key");
    }

    #[test]
    fn a_plus_key_survives_the_modifier_split() {
        assert_eq!(
            kde_chord("Ctrl++"),
            Some(Chord {
                mods: CTRL,
                key: "+".into()
            })
        );
        assert_eq!(kde_chord("Ctrl+K, Ctrl+C"), None);
        assert_eq!(kde_chord("none"), None);
    }

    #[test]
    fn a_lone_super_clashes_with_the_launcher_unless_kwin_has_it_off() {
        assert!(is_lone_super(&combo(&[], "LeftSuper")));
        assert!(!is_lone_super(&combo(&[Modifier::Ctrl], "LeftSuper")));

        assert!(kde_meta_opens_launcher(""), "on by default");
        assert!(!kde_meta_opens_launcher(
            "[Windows]\nFoo=1\n[ModifierOnlyShortcuts]\nMeta=\n"
        ));
        assert!(kde_meta_opens_launcher(
            "[ModifierOnlyShortcuts]\nMeta=org.kde.plasmashell,/PlasmaShell\n"
        ));
        assert!(kde_meta_opens_launcher("[Other]\nMeta=\n"));
    }
}
