// SPDX-License-Identifier: GPL-3.0-or-later

//! Clipboard-paste delivery via uinput virtual keyboard.
//!
//! Primary path: set clipboard via `wl-copy`/`xclip` → detect if focused window
//! is a terminal → emit Ctrl+V or Ctrl+Shift+V via uinput evdev events.
//!
//! Fallback: per-key typing for paste-hostile apps or when clipboard tools are
//! missing. ASCII-only, ~2ms/char.
//!
//! First run: if /dev/uinput is not writable, uses pkexec to install a
//! systemd-logind uaccess udev rule via a native GUI password dialog.
//! After that, access is permanent — no further prompts.

use std::{
    borrow::Cow,
    fs::OpenOptions,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use evdev::{AttributeSet, EventType, InputEvent, KeyCode, uinput::VirtualDevice};
use lune_core::config::TerminalMode;
use tracing::{debug, error, info, warn};

use crate::delivery::TypeOutcome;
use crate::focus::{WindowTarget, restore_focus};
use crate::probe::{drain, output_with_timeout, status_with_timeout};

// Hard ceiling on the clipboard subprocesses delivery spawns. Looser than an
// ordinary probe's budget because wl-copy/xclip have to round-trip through the
// compositor's clipboard manager.
const CLIPBOARD_TIMEOUT: Duration = Duration::from_secs(2);

// ─── Bootstrap ───────────────────────────────────────────────────────────────

const UDEV_RULE: &str = include_str!("../../../assets/udev/70-lune-voice-input.rules");

/// Where the runtime installs the rule when nothing else has.
///
/// `/etc/udev/rules.d` is the local-administrator directory, which is what a
/// self-installing rule belongs in — and, unlike the vendor directory, it is
/// ours to remove again ([`remove_uinput_rule`]).
///
/// The .deb and .rpm ship the same rule to `/usr/lib/udev/rules.d` instead, so
/// a packaged install never reaches this path and the package manager owns the
/// file's whole life. Only AppImage and `cargo run` fall back to installing it
/// here at runtime.
const UDEV_RULE_PATH: &str = "/etc/udev/rules.d/70-lune-voice-input.rules";

const LEGACY_UDEV_RULE_PATH: &str = "/etc/udev/rules.d/99-lune-voice-uinput.rules";

/// Whether this session can already write to `/dev/uinput`.
///
/// The question the setup screen has to ask, and deliberately not the same as
/// [`uinput_rule_is_self_installed`]: a .deb/.rpm ships the rule, and a user may
/// have granted access some other way entirely (a distro rule, group
/// membership). What matters is whether typing will work, not who arranged it.
pub fn uinput_access_ready() -> bool {
    uinput_writable() && keyboard_access_ready(keyboard_nodes())
}

fn uinput_writable() -> bool {
    OpenOptions::new().write(true).open("/dev/uinput").is_ok()
}

fn keyboard_nodes() -> Vec<(bool, bool)> {
    let Ok(entries) = std::fs::read_dir("/sys/class/input") else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let node = entry.file_name().into_string().ok()?;
            node.starts_with("event").then_some(())?;
            let device = entry.path().join("device");
            let name = std::fs::read_to_string(device.join("name")).unwrap_or_default();
            if name.starts_with("lune-voice") {
                return None;
            }
            let caps = std::fs::read_to_string(device.join("capabilities/key")).unwrap_or_default();
            let typing = is_typing_keyboard_caps(&caps);
            let readable = typing
                && OpenOptions::new()
                    .read(true)
                    .open(format!("/dev/input/{node}"))
                    .is_ok();
            Some((typing, readable))
        })
        .collect()
}

fn has_key(caps: &str, key: KeyCode) -> bool {
    let bits = usize::BITS as usize;
    let code = usize::from(key.0);
    let words: Vec<&str> = caps.split_whitespace().collect();
    let Some(word) = words
        .len()
        .checked_sub(1 + code / bits)
        .and_then(|i| words.get(i))
    else {
        return false;
    };
    usize::from_str_radix(word, 16).is_ok_and(|w| (w >> (code % bits)) & 1 == 1)
}

fn is_typing_keyboard_caps(caps: &str) -> bool {
    [KeyCode::KEY_A, KeyCode::KEY_SPACE, KeyCode::KEY_ENTER]
        .into_iter()
        .all(|key| has_key(caps, key))
        && (has_key(caps, KeyCode::KEY_LEFTSHIFT) || has_key(caps, KeyCode::KEY_RIGHTSHIFT))
}

fn keyboard_access_ready(nodes: impl IntoIterator<Item = (bool, bool)>) -> bool {
    let mut any_keyboard = false;
    for (typing, readable) in nodes {
        if typing && readable {
            return true;
        }
        any_keyboard |= typing;
    }
    !any_keyboard
}

/// Install the udev rule so this user can synthesise keystrokes.
///
/// Blocking: raises a polkit password prompt. Exposed so setup can ask *before*
/// the first dictation — the same request arriving mid-sentence, after the user
/// has already spoken, reads as a malfunction, and cancelling it loses the
/// utterance. A no-op when access already works.
///
/// Returns whether typing works *now*: `Ok(false)` means the rule was installed
/// but the kernel has not applied it to the existing device, which a reboot
/// fixes. That is a different thing to tell the user than a failed install, so
/// only a failure of the installation itself is an `Err`.
pub fn grant_uinput_access() -> Result<bool, String> {
    match ensure_kernel_access(uinput_access_ready) {
        Ok(()) => Ok(true),
        Err(e) if e == REBOOT_REQUIRED => Ok(false),
        Err(e) => Err(e),
    }
}

/// Returned by [`ensure_kernel_access`] when the rule is in place but the ACL
/// has not taken effect yet. Matched rather than reported verbatim by
/// [`grant_uinput_access`], so the two cannot drift apart.
const REBOOT_REQUIRED: &str = "udev rule installed but /dev/uinput or the keyboards are still inaccessible — reboot may be required";

/// Whether the runtime-installed rule is present.
///
/// Only the copy this app wrote counts. A rule shipped by the package manager
/// is not ours to report on or remove — `dpkg`/`rpm` owns it, and deleting it
/// from under them would leave the package believing it is still installed.
pub fn uinput_rule_is_self_installed() -> bool {
    [UDEV_RULE_PATH, LEGACY_UDEV_RULE_PATH]
        .iter()
        .any(|path| std::path::Path::new(path).is_file())
}

/// Remove the rule this app installed, restoring the system to how it was.
///
/// Worth offering because the rule is not a private setting: `TAG+="uaccess"`
/// grants **every** process running as the logged-in user permanent read/write
/// on `/dev/uinput`, which is a keystroke-injection primitive into any
/// application. Leaving that behind after someone stops using the app — or
/// uninstalls it — is not a decision to make silently on their behalf.
///
/// Blocking: raises a polkit prompt. Returns `Ok(false)` when there was nothing
/// to remove.
pub fn remove_uinput_rule() -> Result<bool, String> {
    if !uinput_rule_is_self_installed() {
        return Ok(false);
    }

    let script = remove_script();
    let Some(status) =
        crate::probe::status_with_timeout("pkexec", &["/bin/sh", "-c", &script], PKEXEC_TIMEOUT)
    else {
        return Err(format!(
            "no answer from pkexec within {}s — is a polkit agent running?",
            PKEXEC_TIMEOUT.as_secs()
        ));
    };
    if !status.success() {
        return Err("pkexec authentication cancelled or failed".into());
    }

    if uinput_rule_is_self_installed() {
        return Err("the udev rule is still present after removal".into());
    }
    info!("removed the uinput udev rule");
    Ok(true)
}

/// The two independent decisions the paste path needs about its target.
///
/// Separate fields because they fail in opposite directions — see
/// [`crate::focus::must_flatten`].
#[derive(Debug, Clone, Copy)]
struct PasteTarget {
    /// Send Ctrl+Shift+V rather than Ctrl+V.
    terminal_chord: bool,
    /// Collapse newlines and tabs before emitting anything.
    flatten: bool,
    /// Least time to leave the dictated text on the clipboard after the chord.
    read_floor: Duration,
}

/// How long to wait on a `pkexec` call before giving up on it.
///
/// Generous because the user is typing a password into the polkit prompt. It
/// is a bound on "no agent ever answers", not on human speed.
const PKEXEC_TIMEOUT: Duration = Duration::from_secs(120);

/// Make a rule change take effect on `/dev/uinput` now rather than at the
/// next boot. Best-effort, so it never fails the script: if it does not
/// apply, the access check afterwards reports that a reboot is needed.
const APPLY_UDEV_RULES: &str = "udevadm control --reload-rules; \
     udevadm trigger --subsystem-match=misc --sysname-match=uinput; \
     udevadm trigger --subsystem-match=input --property-match=ID_INPUT_KEYBOARD=1; \
     udevadm trigger --subsystem-match=input --property-match=ID_INPUT_MOUSE=1; exit 0";

/// Root half of [`grant_uinput_access`], run as `pkexec /bin/sh -c`: write
/// the rule from stdin, then apply it. One `pkexec` is one password prompt,
/// so everything that needs root happens in this one call. A failed write
/// exits non-zero; applying is best-effort.
fn grant_script() -> String {
    format!("cat > {UDEV_RULE_PATH} || exit 1; rm -f {LEGACY_UDEV_RULE_PATH}; {APPLY_UDEV_RULES}")
}

/// Root half of [`remove_uinput_rule`], shaped like [`grant_script`].
fn remove_script() -> String {
    format!("rm -f {UDEV_RULE_PATH} || exit 1; rm -f {LEGACY_UDEV_RULE_PATH}; {APPLY_UDEV_RULES}")
}

fn ensure_kernel_access(ready: fn() -> bool) -> Result<(), String> {
    if ready() {
        return Ok(());
    }

    info!("first-time setup: requesting uinput access via pkexec");

    use std::io::Write;
    let mut child = Command::new("pkexec")
        .args(["/bin/sh", "-c", &grant_script()])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("pkexec spawn failed: {e}"))?;
    let mut wrote = false;
    if let Some(ref mut stdin) = child.stdin {
        wrote = stdin.write_all(UDEV_RULE.as_bytes()).is_ok();
    }
    // `cat` only sees EOF once every write end is closed, and the `Child`
    // holds one.
    child.stdin.take();
    // Bounded: with no polkit agent running — bare Sway or Hyprland without
    // `polkit-gnome` autostarted — `pkexec` never returns, and this runs on
    // the delivery thread before it reaches its receive loop. An unbounded
    // wait here means every dictation is silently dropped for the life of the
    // process.
    let Some(status) = crate::probe::wait_with_timeout(&mut child, PKEXEC_TIMEOUT) else {
        return Err(format!(
            "no answer from pkexec within {}s — is a polkit agent running?",
            PKEXEC_TIMEOUT.as_secs()
        ));
    };
    if !status.success() {
        return Err("pkexec authentication cancelled or failed".into());
    }
    // `cat` exits 0 having written an empty file if the pipe broke, which would
    // otherwise leave a silently useless root-owned rule in /etc.
    if !wrote {
        let _ = crate::probe::status_with_timeout(
            "pkexec",
            &["rm", "-f", UDEV_RULE_PATH],
            PKEXEC_TIMEOUT,
        );
        return Err("could not write the udev rule".into());
    }

    // Give udevd 500ms to apply the new ACL.
    std::thread::sleep(Duration::from_millis(500));

    if !ready() {
        return Err(REBOOT_REQUIRED.into());
    }

    info!("uinput access granted permanently via uaccess rule");
    Ok(())
}

// ─── Clipboard ───────────────────────────────────────────────────────────────

fn is_wayland() -> bool {
    std::env::var("WAYLAND_DISPLAY").is_ok()
}

/// Set clipboard contents. Uses `wl-copy` on Wayland, `xclip` on X11.
///
/// Capped at `CLIPBOARD_TIMEOUT` — a wedged clipboard daemon used to block
/// delivery indefinitely. On timeout the child is killed and the caller
/// falls back to per-key typing.
pub fn set_clipboard(text: &str) -> Result<(), String> {
    let (cmd, args): (&str, &[&str]) = if is_wayland() {
        ("wl-copy", &["--"])
    } else {
        ("xclip", &["-selection", "clipboard"])
    };
    pipe_text_to_command(cmd, args, text, CLIPBOARD_TIMEOUT)
}

/// Set the clipboard to `text` for a *transient* paste, tagged with the
/// `x-kde-passwordManagerHint` exclusion MIME so clipboard-history managers
/// (Klipper, cliphist, clipman, wl-clip-persist, …) don't durably record the
/// dictated text during the brief set → paste → restore window.
///
/// Uses `arboard` (native `wlr-data-control` on Wayland, X11 selections
/// otherwise) — the only Linux clipboard path here that can co-advertise the
/// exclusion hint *alongside* the text. `wl-copy`/`xclip` serve a single target
/// and can't (co-advertising via `wl-copy --type … --type …` drops the text
/// target entirely), which is why the transient path can't reuse `set_clipboard`.
///
/// The returned owner MUST be kept alive until the paste has been consumed: on
/// X11 its background thread serves the selection for exactly as long as the
/// value lives; on Wayland a detached daemon is forked to serve it and the
/// value is incidental. Callers fall back to `set_clipboard` on `Err` so
/// delivery still works when arboard can't initialise (e.g. no display).
fn set_clipboard_excluded(text: &str) -> Result<arboard::Clipboard, String> {
    use arboard::SetExtLinux;
    let mut clipboard =
        arboard::Clipboard::new().map_err(|e| format!("arboard init failed: {e}"))?;
    clipboard
        .set()
        .exclude_from_history()
        .text(text.to_owned())
        .map_err(|e| format!("arboard set failed: {e}"))?;
    Ok(clipboard)
}

/// A byte-for-byte snapshot of the clipboard: the source's preferred MIME type
/// and its exact bytes.
///
/// Wayland/X11 clipboards aren't buffers you can hold a handle to — the data is
/// served live by the owning app, and the instant we set our own text we seize
/// ownership with no protocol way to hand it back. So preserving the user's
/// clipboard means copying its bytes out and re-serving them ourselves.
/// Capturing the raw bytes of the source's preferred format (rather than
/// forcing text/plain) round-trips images and other binary content intact. The
/// one case CLI tooling can't fully reproduce is a single clipboard offering
/// several independent formats at once — we re-serve only the primary one.
struct ClipboardSnapshot {
    /// Empty on X11 — xclip restores the default selection without a target.
    mime: String,
    bytes: Vec<u8>,
}

/// A clipboard MIME type is remote-controlled data (the owning app chooses it),
/// and it is passed as a `--type` argument to `wl-paste`/`wl-copy`. It is never
/// shell-expanded, so it cannot inject a command, but an unexpected value could
/// still be a flag-like string or a malformed type. Accept only well-formed
/// RFC 6838 MIME types (optionally with `;key=value` parameters): no leading
/// `-`, no whitespace, no control or shell-interesting characters.
fn is_safe_mime(mime: &str) -> bool {
    if mime.is_empty() || mime.starts_with('-') {
        return false;
    }
    // The base type must be `type/subtype` with exactly one `/` and non-empty
    // sides (RFC 6838). `charset=utf-8` etc. live after the first `;`.
    let base = mime.split(';').next().unwrap_or("");
    let mut parts = base.split('/');
    let (Some(t), Some(s)) = (parts.next(), parts.next()) else {
        return false;
    };
    if t.is_empty() || s.is_empty() || parts.next().is_some() {
        return false;
    }
    // No empty parameter separators/values: `;;`, trailing `;`, `=`, or `;=`.
    if mime.contains(";;") || mime.ends_with(';') || mime.ends_with('=') || mime.contains(";=") {
        return false;
    }
    mime.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '+' | '-' | ';' | '='))
}

/// Capture the current clipboard so it can be restored after a paste.
///
/// `Ok(None)` means the clipboard is genuinely empty — safe to clear on
/// restore. `Err` means we couldn't read it reliably: a timeout (e.g. a
/// multi-MB image exceeding `CLIPBOARD_TIMEOUT`) or a missing tool. The caller
/// must NOT clear in that case, or it would destroy content it failed to
/// snapshot. Uses `wl-paste` on Wayland, `xclip -o` on X11.
fn get_clipboard() -> Result<Option<ClipboardSnapshot>, String> {
    if is_wayland() {
        // Pick the source's preferred (first-listed) offered type. A killed or
        // timed-out child yields None from output_with_timeout → propagate as
        // Err (don't clear); a clean non-success exit means nothing is copied.
        let types = output_with_timeout("wl-paste", &["--list-types"], CLIPBOARD_TIMEOUT)
            .ok_or("wl-paste --list-types failed or timed out")?;
        if !types.status.success() {
            return Ok(None);
        }
        let mime = match String::from_utf8_lossy(&types.stdout)
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
        {
            Some(m) if is_safe_mime(m) => m.to_owned(),
            // A type we refuse to forward means there IS content here that we
            // cannot snapshot. That is the `Err` case, not `Ok(None)`: the
            // caller clears the clipboard on `Ok(None)`, which would destroy
            // the very content we just failed to read.
            Some(_) => return Err("clipboard advertises an unsupported MIME type".into()),
            // Nothing advertised at all: the clipboard is genuinely empty.
            None => return Ok(None),
        };
        // Strip wl-paste's appended trailing newline for text only — doing so to
        // binary (an image whose last byte happens to be 0x0a) would corrupt it.
        let mut read_args: Vec<&str> = Vec::new();
        if mime.starts_with("text/") {
            read_args.push("--no-newline");
        }
        read_args.push("--type");
        read_args.push(&mime);
        let out = output_with_timeout("wl-paste", &read_args, CLIPBOARD_TIMEOUT)
            .ok_or("wl-paste --type read failed or timed out")?;
        if !out.status.success() || out.stdout.is_empty() {
            return Ok(None);
        }
        Ok(Some(ClipboardSnapshot {
            mime,
            bytes: out.stdout,
        }))
    } else {
        let out = output_with_timeout(
            "xclip",
            &["-selection", "clipboard", "-o"],
            CLIPBOARD_TIMEOUT,
        )
        .ok_or("xclip -o failed or timed out")?;
        if !out.status.success() || out.stdout.is_empty() {
            return Ok(None);
        }
        Ok(Some(ClipboardSnapshot {
            mime: String::new(),
            bytes: out.stdout,
        }))
    }
}

/// Current clipboard contents as text, if the clipboard holds text — used by
/// snippet `{clipboard}` placeholders. Best-effort: `None` when the clipboard
/// is empty, unreadable, or holds non-text content (e.g. an image).
pub fn clipboard_text() -> Option<String> {
    let snap = get_clipboard().ok().flatten()?;
    // Empty mime = X11 default selection (text); Wayland reports a text/* type.
    if !(snap.mime.is_empty() || snap.mime.starts_with("text/")) {
        return None;
    }
    let text = String::from_utf8_lossy(&snap.bytes).into_owned();
    (!text.is_empty()).then_some(text)
}

/// Restore a captured clipboard snapshot verbatim.
fn set_clipboard_snapshot(snap: &ClipboardSnapshot) -> Result<(), String> {
    if is_wayland() {
        pipe_bytes_to_command(
            "wl-copy",
            &["--type", &snap.mime],
            &snap.bytes,
            CLIPBOARD_TIMEOUT,
        )
    } else {
        pipe_bytes_to_command(
            "xclip",
            &["-selection", "clipboard"],
            &snap.bytes,
            CLIPBOARD_TIMEOUT,
        )
    }
}

/// Empty the clipboard — the restore-to-nothing path when there was no prior
/// text to put back. `wl-copy --clear` on Wayland; an empty selection on X11.
fn clear_clipboard() -> Result<(), String> {
    if is_wayland() {
        match status_with_timeout("wl-copy", &["--clear"], CLIPBOARD_TIMEOUT) {
            Some(s) if s.success() => Ok(()),
            Some(s) => Err(format!("wl-copy --clear exited with {s}")),
            None => Err("wl-copy --clear failed or timed out".into()),
        }
    } else {
        pipe_text_to_command("xclip", &["-selection", "clipboard"], "", CLIPBOARD_TIMEOUT)
    }
}

/// Spawn `cmd` with a piped stdin, write `text`, close the pipe so the
/// child sees EOF, then poll for exit up to `timeout`. On timeout the
/// child is killed and an error is returned.
fn pipe_text_to_command(
    cmd: &str,
    args: &[&str],
    text: &str,
    timeout: Duration,
) -> Result<(), String> {
    pipe_bytes_to_command(cmd, args, text.as_bytes(), timeout)
}

/// Byte-exact variant of `pipe_text_to_command` — used to restore a captured
/// clipboard snapshot verbatim, including binary payloads like images.
fn pipe_bytes_to_command(
    cmd: &str,
    args: &[&str],
    bytes: &[u8],
    timeout: Duration,
) -> Result<(), String> {
    let mut child = Command::new(cmd)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{cmd} spawn failed: {e}"))?;

    // Drain stderr for the whole wait. The pipe holds about 64 KiB before the
    // writer blocks, so an unread one wedges a chatty helper short of exit and
    // the deadline below then kills a `wl-copy`/`xclip` that was working.
    // Draining also gives the failure messages something to say.
    let mut errors = Some(drain(child.stderr.take()));

    // Feed stdin from a thread so the deadline below covers the write too:
    // `write_all` blocks once the payload outgrows the pipe buffer (~64 KB)
    // and the child stops draining it, which is the wedged-helper case the
    // deadline exists for. The thread owns stdin, so finishing closes the pipe
    // and signals EOF — without that, wl-copy/xclip read forever and we always
    // time out.
    use std::io::Write;
    let mut writer = child.stdin.take().map(|mut stdin| {
        let payload = bytes.to_vec();
        std::thread::spawn(move || stdin.write_all(&payload))
    });

    let deadline = Instant::now() + timeout;
    loop {
        // A writer that has finished and failed means the child is not taking
        // our payload; kill it now instead of waiting out the whole deadline.
        // `Child` does not kill on drop, so a misbehaving wl-copy/xclip would
        // otherwise keep running.
        if let Some(handle) = writer.take_if(|h| h.is_finished())
            && let Ok(Err(e)) = handle.join()
        {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "{cmd} write failed: {e}{}",
                stderr_note(errors.take())
            ));
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return Err(format!(
                        "{cmd} exited with {status}{}",
                        stderr_note(errors.take())
                    ));
                }
                return Ok(());
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "{cmd} timed out after {timeout:?}{}",
                        stderr_note(errors.take())
                    ));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(format!("{cmd} wait failed: {e}")),
        }
    }
}

/// Render what the child said on stderr as a suffix for a failure message.
///
/// Empty when it said nothing, so the caller's message reads unchanged in the
/// common case. Bounded in length, because a helper that failed loudly should
/// not put a megabyte of its own output into a log line — and bounded in time,
/// because the drain thread only finishes when *every* writer closes the pipe.
/// `wl-copy` and `xclip` fork a selection-owner that inherits stderr and
/// outlives the process we spawned, so an unconditional `join` would block for
/// as long as that owner holds the clipboard, defeating the very deadline this
/// message is reporting. Past the grace period we report the failure without
/// the child's words rather than hang delivery.
fn stderr_note(drained: Option<std::thread::JoinHandle<Vec<u8>>>) -> String {
    const MAX: usize = 400;
    const GRACE: Duration = Duration::from_millis(50);
    let Some(handle) = drained else {
        return String::new();
    };
    let deadline = Instant::now() + GRACE;
    while !handle.is_finished() {
        if Instant::now() >= deadline {
            return String::new();
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let Ok(bytes) = handle.join() else {
        return String::new();
    };
    let text = String::from_utf8_lossy(&bytes);
    let text = text.trim();
    if text.is_empty() {
        return String::new();
    }
    match text.char_indices().nth(MAX) {
        Some((cut, _)) => format!(": {}…", &text[..cut]),
        None => format!(": {text}"),
    }
}

// ─── Key mapping (US QWERTY) ─────────────────────────────────────────────────

/// Maps each lowercase ASCII letter to its Linux key code (US QWERTY layout).
/// The order follows the alphabet (a–z); codes are non-sequential because they
/// mirror physical QWERTY rows, so we cannot compute them arithmetically.
const LETTER_KEYS: [(u8, KeyCode); 26] = [
    (b'a', KeyCode::KEY_A),
    (b'b', KeyCode::KEY_B),
    (b'c', KeyCode::KEY_C),
    (b'd', KeyCode::KEY_D),
    (b'e', KeyCode::KEY_E),
    (b'f', KeyCode::KEY_F),
    (b'g', KeyCode::KEY_G),
    (b'h', KeyCode::KEY_H),
    (b'i', KeyCode::KEY_I),
    (b'j', KeyCode::KEY_J),
    (b'k', KeyCode::KEY_K),
    (b'l', KeyCode::KEY_L),
    (b'm', KeyCode::KEY_M),
    (b'n', KeyCode::KEY_N),
    (b'o', KeyCode::KEY_O),
    (b'p', KeyCode::KEY_P),
    (b'q', KeyCode::KEY_Q),
    (b'r', KeyCode::KEY_R),
    (b's', KeyCode::KEY_S),
    (b't', KeyCode::KEY_T),
    (b'u', KeyCode::KEY_U),
    (b'v', KeyCode::KEY_V),
    (b'w', KeyCode::KEY_W),
    (b'x', KeyCode::KEY_X),
    (b'y', KeyCode::KEY_Y),
    (b'z', KeyCode::KEY_Z),
];

fn char_to_key(ch: char) -> Option<(KeyCode, bool)> {
    // Handle all 26 letters with a single table lookup.
    if ch.is_ascii_alphabetic() {
        let lower = ch.to_ascii_lowercase() as u8;
        let key = LETTER_KEYS
            .iter()
            .find(|(b, _)| *b == lower)
            .map(|&(_, k)| k)?;
        return Some((key, ch.is_uppercase()));
    }

    let pair = match ch {
        '1' | '!' => (KeyCode::KEY_1, ch == '!'),
        '2' | '@' => (KeyCode::KEY_2, ch == '@'),
        '3' | '#' => (KeyCode::KEY_3, ch == '#'),
        '4' | '$' => (KeyCode::KEY_4, ch == '$'),
        '5' | '%' => (KeyCode::KEY_5, ch == '%'),
        '6' | '^' => (KeyCode::KEY_6, ch == '^'),
        '7' | '&' => (KeyCode::KEY_7, ch == '&'),
        '8' | '*' => (KeyCode::KEY_8, ch == '*'),
        '9' | '(' => (KeyCode::KEY_9, ch == '('),
        '0' | ')' => (KeyCode::KEY_0, ch == ')'),

        '-' | '_' => (KeyCode::KEY_MINUS, ch == '_'),
        '=' | '+' => (KeyCode::KEY_EQUAL, ch == '+'),
        '[' | '{' => (KeyCode::KEY_LEFTBRACE, ch == '{'),
        ']' | '}' => (KeyCode::KEY_RIGHTBRACE, ch == '}'),
        '\\' | '|' => (KeyCode::KEY_BACKSLASH, ch == '|'),
        ';' | ':' => (KeyCode::KEY_SEMICOLON, ch == ':'),
        '\'' | '"' => (KeyCode::KEY_APOSTROPHE, ch == '"'),
        ',' | '<' => (KeyCode::KEY_COMMA, ch == '<'),
        '.' | '>' => (KeyCode::KEY_DOT, ch == '>'),
        '/' | '?' => (KeyCode::KEY_SLASH, ch == '?'),
        '`' | '~' => (KeyCode::KEY_GRAVE, ch == '~'),

        ' ' => (KeyCode::KEY_SPACE, false),
        '\n' => (KeyCode::KEY_ENTER, false),
        // No `'\t' => KEY_TAB`. Pressing Tab is an action, not a character:
        // in a GUI it moves focus to the next widget, so the rest of the
        // transcript lands in a different control, and at a shell prompt it
        // requests completion. A tab therefore has no keystroke and routes
        // the whole text to a clipboard paste, where it stays literal.
        _ => return None,
    };
    Some(pair)
}

/// True when every character in `text` can be emitted as a US-QWERTY
/// keystroke. Anything else (accents, CJK, emoji, smart quotes) must be
/// delivered via the clipboard rather than silently dropped.
fn is_keystroke_typeable(text: &str) -> bool {
    text.chars().all(|c| char_to_key(c).is_some())
}

/// True when per-key typing is unsafe or impossible for `text`, so delivery
/// must go through a clipboard paste instead.
///
/// Two reasons: a character with no US-QWERTY keystroke — which now includes
/// tab, see `char_to_key` — so it would be dropped, or a newline, which
/// `char_to_key` turns into KEY_ENTER and which submits the form or runs the
/// shell line being typed into instead of inserting a line break.
fn needs_paste_delivery(text: &str) -> bool {
    !is_keystroke_typeable(text) || text.contains('\n')
}

/// Whether `do_clipboard_paste`'s clipboard-failure fallback may type `text`
/// per-key. Deliberately the inverse of `needs_paste_delivery`: text routed to
/// the clipboard *because* it cannot be typed safely must not be typed anyway
/// when the clipboard turns out to be unavailable (missing `wl-copy`/`xclip`,
/// wedged clipboard daemon, no display) — a dropped delivery beats a literal
/// Enter submitting the form or running the shell line.
fn keystroke_fallback_allowed(text: &str) -> bool {
    !needs_paste_delivery(text)
}

/// Substitute spaces for tabs so the per-key fallback can still run.
///
/// A tab has no keystroke by design (see `char_to_key`), which routes text
/// containing one to a clipboard paste. When the clipboard is what failed,
/// that same rule would refuse to type the text at all and drop the whole
/// utterance over one whitespace character.
fn tabs_to_spaces(text: &str) -> Cow<'_, str> {
    if text.contains('\t') {
        Cow::Owned(text.replace('\t', " "))
    } else {
        Cow::Borrowed(text)
    }
}

// ─── Adaptive paste timing ───────────────────────────────────────────────────

/// Minimum post-paste delay — floor even on the fastest systems.
const MIN_POST_PASTE_MS: u64 = 40;
/// Maximum post-paste delay — ceiling for very slow systems / Electron apps.
const MAX_POST_PASTE_MS: u64 = 300;
/// Initial post-paste delay before any adaptation.
const INITIAL_POST_PASTE_MS: u64 = 100;
/// EMA smoothing factor (0..1). Higher = faster adaptation, more jitter.
const EMA_ALPHA: f64 = 0.3;
/// Multiplier applied to clipboard round-trip EMA to derive post-paste delay.
/// Paste read is typically faster than a full clipboard round-trip, so 2× is
/// conservative while still adapting to system speed.
const RTT_MULTIPLIER: f64 = 2.0;

/// Settle delay: let modifier keys from hotkey release settle before emitting paste.
const MODIFIER_SETTLE_MS: u64 = 30;

/// Gap between the key-down/up/modifier events *within* one synthetic
/// character. Without it a fast shift release races the next key (stray
/// mid-word capitals) and a too-brief key press is coalesced away (dropped
/// spaces) on busy Wayland/X11 input pipelines.
const KEY_EVENT_GAP_MS: u64 = 2;
/// Gap *between* characters in per-key typing. The old 2 ms was fast enough
/// that the compositor dropped keys (notably SPACE); this gives it headroom.
const PER_CHAR_GAP_MS: u64 = 6;

/// Above this many characters, per-key typing is routed to a clipboard paste
/// instead.
///
/// At `PER_CHAR_GAP_MS` + `KEY_EVENT_GAP_MS` a character costs ~8 ms, so 80
/// characters is roughly 0.6 s of visible typing — about where a paste (flat,
/// ~100–360 ms including the clipboard restore) becomes the faster of the two.
/// Below it, per-key wins and leaves the clipboard untouched.
const PASTE_THRESHOLD_CHARS: usize = 80;

/// Whether `text` is long enough that pasting beats typing it out.
fn is_long_enough_to_paste(text: &str) -> bool {
    text.chars().count() > PASTE_THRESHOLD_CHARS
}

/// Gap between the key events of the one-shot paste chord (`emit_paste`). Uses
/// the same drop-safe headroom as `PER_CHAR_GAP_MS` rather than the tighter
/// `KEY_EVENT_GAP_MS`: the chord fires once per dictation, so the few extra
/// milliseconds are free, and a dropped modifier *release* here strands
/// Shift/Ctrl logically down across the desktop (a stuck modifier).
const CHORD_GAP_MS: u64 = 6;

/// Tracks clipboard operation latency and adapts the post-paste delay.
struct AdaptivePasteDelay {
    /// EMA of how long staging the clipboard takes, in ms. The snapshot read is
    /// normally primed ahead of the paste, so only the set is on this path.
    rtt_ema_ms: f64,
    /// Current computed delay.
    current_ms: u64,
}

impl AdaptivePasteDelay {
    fn new() -> Self {
        Self {
            rtt_ema_ms: INITIAL_POST_PASTE_MS as f64 / RTT_MULTIPLIER,
            current_ms: INITIAL_POST_PASTE_MS,
        }
    }

    /// Record a clipboard round-trip measurement and update the delay.
    fn record_rtt(&mut self, rtt: Duration) {
        let sample_ms = rtt.as_secs_f64() * 1000.0;
        self.rtt_ema_ms = EMA_ALPHA * sample_ms + (1.0 - EMA_ALPHA) * self.rtt_ema_ms;
        let derived = (self.rtt_ema_ms * RTT_MULTIPLIER) as u64;
        self.current_ms = derived.clamp(MIN_POST_PASTE_MS, MAX_POST_PASTE_MS);
    }

    fn delay(&self) -> Duration {
        Duration::from_millis(self.current_ms)
    }
}

pub struct UinputTyper {
    device: VirtualDevice,
    terminal_mode: TerminalMode,
    paste_delay: AdaptivePasteDelay,
    /// Clipboard captured at dictation start (see `prime_clipboard`) so the
    /// snapshot's up-to-2s subprocess round-trip overlaps ASR instead of
    /// freezing the paste. Consumed once by the next `do_clipboard_paste`.
    primed_clipboard: Option<Result<Option<ClipboardSnapshot>, String>>,
}

impl UinputTyper {
    pub fn with_terminal_mode(terminal_mode: TerminalMode) -> Result<Self, String> {
        ensure_kernel_access(uinput_writable)?;

        let mut keys = AttributeSet::<KeyCode>::new();
        for i in 1u16..255 {
            keys.insert(KeyCode(i));
        }

        let device = VirtualDevice::builder()
            .map_err(|e| format!("uinput builder: {e}"))?
            .name("lune-voice")
            .with_keys(&keys)
            .map_err(|e| format!("uinput with_keys: {e}"))?
            .build()
            .map_err(|e| format!("uinput build: {e}"))?;

        // Give the compositor 200ms to register the new virtual device.
        std::thread::sleep(Duration::from_millis(200));

        debug!(?terminal_mode, "uinput ghost keyboard ready");
        Ok(Self {
            device,
            terminal_mode,
            paste_delay: AdaptivePasteDelay::new(),
            primed_clipboard: None,
        })
    }

    /// Snapshot the clipboard ahead of the paste so the restore-after-paste
    /// read doesn't sit on the delivery hot path. Called at dictation start
    /// (via the delivery thread's `Prime` job), it overlaps the seconds of
    /// recording + ASR that follow — by paste time the bytes are already
    /// captured. Overwrites any prior prime; only the latest dictation matters.
    ///
    /// Because the capture happens at start, a clipboard change the user makes
    /// *during* the dictation is not preserved on restore — an accepted trade
    /// for keeping the paste responsive (the snapshot's up-to-2s read no longer
    /// blocks it).
    pub fn prime_clipboard(&mut self) {
        let start = Instant::now();
        let snap = get_clipboard();
        debug!(
            prime_ms = start.elapsed().as_millis() as u64,
            captured = matches!(snap, Ok(Some(_))),
            "clipboard primed at dictation start"
        );
        self.primed_clipboard = Some(snap);
    }

    #[inline]
    fn emit_raw(&mut self, ev_type: EventType, code: u16, value: i32) {
        if let Err(e) = self.device.emit(&[
            InputEvent::new(ev_type.0, code, value),
            InputEvent::new(EventType::SYNCHRONIZATION.0, 0, 0),
        ]) {
            tracing::warn!(error = %e, code, value, "uinput emit failed");
        }
    }

    /// Emit Ctrl+V (normal) or Ctrl+Shift+V (terminal) paste chord.
    fn emit_paste(&mut self, terminal: bool) {
        // Settle after hotkey modifier release
        std::thread::sleep(Duration::from_millis(MODIFIER_SETTLE_MS));
        let gap = Duration::from_millis(CHORD_GAP_MS);

        // Press the modifiers, each given time to register before V — the same
        // chord race `type_char` guards against (without the gaps a composited
        // system can drop V or apply it without the modifier).
        self.emit_raw(EventType::KEY, KeyCode::KEY_LEFTCTRL.0, 1);
        std::thread::sleep(gap);
        if terminal {
            self.emit_raw(EventType::KEY, KeyCode::KEY_LEFTSHIFT.0, 1);
            std::thread::sleep(gap); // shift must register before the key
        }

        // Press+release V, holding it down long enough to register.
        self.emit_raw(EventType::KEY, KeyCode::KEY_V.0, 1);
        std::thread::sleep(gap);
        self.emit_raw(EventType::KEY, KeyCode::KEY_V.0, 0);
        std::thread::sleep(gap); // V must release before the modifiers, or they leak

        // Release the modifiers in reverse order, each spaced by `gap`. The gap
        // BETWEEN the two releases matters as much as the rest: without it a
        // busy compositor can coalesce or drop the Shift release and strand
        // Shift logically down — a stuck modifier that outlives the dictation.
        if terminal {
            self.emit_raw(EventType::KEY, KeyCode::KEY_LEFTSHIFT.0, 0);
            std::thread::sleep(gap);
        }
        self.emit_raw(EventType::KEY, KeyCode::KEY_LEFTCTRL.0, 0);
    }

    /// Resolve both target decisions at once, honoring `terminal_mode`.
    /// `target` is the window captured at dictation start, when there was one.
    fn resolve_paste_target(&self, target: Option<&WindowTarget>) -> PasteTarget {
        // One probe, not two: without a captured target each question would
        // otherwise ask the compositor separately, doubling a subprocess
        // round-trip on the delivery hot path and letting the two answers
        // disagree if focus moves between them.
        let (terminal_chord, flatten) = crate::focus::paste_decisions(self.terminal_mode, target);
        PasteTarget {
            terminal_chord,
            flatten,
            read_floor: crate::focus::paste_read_floor(target.and_then(|t| t.class.as_deref())),
        }
    }

    /// Put focus back on the window the dictation started in, when we hold a
    /// handle for it.
    fn restore_target_focus(target: &WindowTarget) {
        if let Some(ref token) = target.focus_token {
            if !restore_focus(token) {
                warn!("could not restore focus to original window");
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    pub fn type_str(&mut self, text: &str, keep_clipboard: bool) -> TypeOutcome {
        let target = self.resolve_paste_target(None);
        self.do_clipboard_paste(text, target, "emitting paste", keep_clipboard)
    }

    pub fn type_str_to(
        &mut self,
        text: &str,
        target: &WindowTarget,
        keep_clipboard: bool,
    ) -> TypeOutcome {
        Self::restore_target_focus(target);
        let paste = self.resolve_paste_target(Some(target));
        self.do_clipboard_paste(text, paste, "emitting paste to target", keep_clipboard)
    }

    /// Set clipboard, emit the appropriate paste chord, and wait for the
    /// target app to consume it.  Falls back to per-key typing on clipboard
    /// failure.  `label` is passed through to the info log.
    ///
    /// Reports both whether the text reached the app and whether it is left on
    /// the clipboard afterwards (the latter true only when `keep_clipboard`
    /// and the paste succeeded).
    fn do_clipboard_paste(
        &mut self,
        text: &str,
        target: PasteTarget,
        label: &str,
        keep_clipboard: bool,
    ) -> TypeOutcome {
        // A terminal runs what it receives: every newline in a paste is a line
        // the shell executes and every tab is a completion request. Collapse
        // both to spaces so the target gets one inert line and nothing happens
        // until the user presses Enter themselves. Only the terminal path is
        // affected; ordinary text fields keep their line breaks.
        //
        // This assumes everything arriving here is transcript content. A future
        // caller that wants to press a real Enter (a "new line" voice command,
        // say) must not route through the paste path — it would get a space.
        //
        // The clipboard below carries the flattened text too, so what the user
        // keeps (`copy_to_clipboard`) is what was actually pasted.
        let flattened = if target.flatten {
            crate::sanitize::flatten_for_terminal(text)
        } else {
            Cow::Borrowed(text)
        };
        if flattened != text {
            warn!("collapsed line breaks and tabs in text pasted into a terminal");
        }
        let text: &str = &flattened;
        // Flattening a transcript that was nothing but line breaks leaves
        // nothing to paste. `delivery.rs` screens empty text, but it does so
        // before this step.
        if text.is_empty() {
            return TypeOutcome::DROPPED;
        }

        // The clipboard is only a transport for the paste chord. Unless the user
        // opted to keep the dictated text (copy_to_clipboard), preserve whatever
        // they had on the clipboard so we can put it back after the paste —
        // otherwise every dictation silently overwrites it. The snapshot is
        // normally captured ahead of time at dictation start (see
        // `prime_clipboard`) to keep its wl-paste cost off this hot path.
        //
        // Prefer that primed snapshot; always `take()` so a primed-but-unused
        // one (when keeping our text) can't leak into a later paste's restore.
        // Fall back to a synchronous read only when this paste wasn't primed.
        let primed = self.primed_clipboard.take();
        let prior = if keep_clipboard {
            Ok(None)
        } else if let Some(snap) = primed {
            snap
        } else {
            let snap_start = Instant::now();
            let snap = get_clipboard();
            debug!(
                snapshot_ms = snap_start.elapsed().as_millis() as u64,
                captured = matches!(snap, Ok(Some(_))),
                "clipboard snapshot taken (unprimed fallback)"
            );
            snap
        };

        let rtt_start = Instant::now();
        // On the transient path (dictated text not kept) set the clipboard via
        // arboard with the history-exclusion hint so clipboard-history managers
        // skip recording it, and hold the returned owner alive until after the
        // paste+restore below — on X11 the selection is served only while it
        // lives. On the keep path the user wants the text on their clipboard, so
        // set it plainly (and let it be recorded). Either set failing falls back
        // to per-key typing; an arboard-specific failure first retries the plain
        // CLI set so a missing display never drops the paste.
        let _excluded_owner = if keep_clipboard {
            if let Err(e) = set_clipboard(text) {
                warn!(error = %e, "clipboard set failed, falling back to per-key typing");
                // Prior contents are still intact and our text never reached the
                // clipboard — nothing to restore.
                return self.fallback_to_keys(text);
            }
            None
        } else {
            match set_clipboard_excluded(text) {
                Ok(owner) => Some(owner),
                Err(e) => {
                    warn!(error = %e, "history-excluded clipboard set failed, falling back to plain set");
                    if let Err(e) = set_clipboard(text) {
                        warn!(error = %e, "clipboard set failed, falling back to per-key typing");
                        return self.fallback_to_keys(text);
                    }
                    None
                }
            }
        };
        self.paste_delay.record_rtt(rtt_start.elapsed());

        let chord = if target.terminal_chord {
            "Ctrl+Shift+V"
        } else {
            "Ctrl+V"
        };
        info!(
            chord,
            post_paste_ms = self.paste_delay.current_ms,
            "{label}"
        );
        self.emit_paste(target.terminal_chord);
        std::thread::sleep(self.paste_delay.delay().max(target.read_floor));

        // Restore the user's clipboard now that the target app has had the
        // post-paste window to read our text.
        if !keep_clipboard {
            match prior {
                // Had content — put it back byte-for-byte.
                Ok(Some(prev)) => {
                    if let Err(e) = set_clipboard_snapshot(&prev) {
                        warn!(error = %e, "clipboard restore failed; dictated text left on clipboard");
                    }
                }
                // Genuinely empty before — clear our staged text back to empty.
                Ok(None) => {
                    if let Err(e) = clear_clipboard() {
                        warn!(error = %e, "clipboard clear failed; dictated text left on clipboard");
                    }
                }
                // Couldn't read it (timeout / missing tool) — must NOT clear, or
                // we'd destroy content we failed to snapshot; leave our text.
                Err(e) => {
                    warn!(error = %e, "clipboard snapshot failed; dictated text left on clipboard");
                }
            }
        }

        TypeOutcome::delivered(keep_clipboard)
    }

    /// Per-key typing entry point. Keystrokes are US-QWERTY/ASCII only, so if
    /// `text` contains any character that can't be represented as a keystroke
    /// (accented, CJK, emoji, smart quotes) the whole string is delivered via
    /// the clipboard instead — non-ASCII transcripts are never silently
    /// dropped.
    ///
    /// `target` is the window captured when the dictation started: focus goes
    /// back to it first, and a paste decides about terminals from it.
    pub fn type_str_keys(
        &mut self,
        text: &str,
        target: Option<&WindowTarget>,
        keep_clipboard: bool,
    ) -> TypeOutcome {
        if let Some(target) = target {
            Self::restore_target_focus(target);
        }
        // Multi-line snippet bodies are the normal source of newlines here;
        // see `needs_paste_delivery` for why they must not be typed per-key.
        if needs_paste_delivery(text) {
            let target = self.resolve_paste_target(target);
            let reason = if text.contains('\n') {
                "multi-line text — emitting paste (Enter would submit)"
            } else {
                "non-ASCII text — emitting paste"
            };
            return self.do_clipboard_paste(text, target, reason, keep_clipboard);
        }
        // Per-key typing costs ~8 ms per character, all of it after the
        // transcript is ready: a long paragraph types for seconds while the
        // user watches. A paste is flat in length. Short text still goes
        // per-key — it is faster than a clipboard round trip and leaves the
        // clipboard alone, which is what people expect for a quick phrase.
        if is_long_enough_to_paste(text) {
            let target = self.resolve_paste_target(target);
            return self.do_clipboard_paste(
                text,
                target,
                "long text — emitting paste (per-key typing would take seconds)",
                keep_clipboard,
            );
        }
        // Per-key typing never touches the clipboard.
        self.type_keys_raw(text);
        TypeOutcome::delivered(false)
    }

    /// Last-resort per-key typing when the clipboard itself is unavailable.
    ///
    /// Applies the same rule as `needs_paste_delivery`: text the clipboard was
    /// chosen for because it *cannot* be typed per-key must not be typed
    /// anyway. A `'\n'` maps to `KEY_ENTER`, which submits the form or runs the
    /// shell line instead of inserting a line break — dropping the delivery is
    /// strictly safer than that. The refusal is reported through the returned
    /// [`TypeOutcome`] so `delivery.rs` can warn the user rather than let a
    /// dropped dictation look like a successful one.
    ///
    /// Tabs are the one exception. A tab has no keystroke by design (see
    /// `char_to_key`) but is only whitespace, so it becomes a space here
    /// instead of costing the user the whole utterance over one character.
    fn fallback_to_keys(&mut self, text: &str) -> TypeOutcome {
        let text = tabs_to_spaces(text);
        if !keystroke_fallback_allowed(&text) {
            error!(
                multi_line = text.contains('\n'),
                untypeable = !is_keystroke_typeable(&text),
                "clipboard unavailable and text cannot be typed per-key safely; \
                 dictation not delivered"
            );
            return TypeOutcome::DROPPED;
        }
        self.type_keys_raw(&text);
        TypeOutcome::delivered(false)
    }

    /// Raw per-key emitter. Paced (see `KEY_EVENT_GAP_MS` / `PER_CHAR_GAP_MS`)
    /// so the compositor reliably registers each key in order — at speed the
    /// pipeline drops spaces and leaks the shift modifier into later letters.
    /// Used once `text` is known to be keystroke-typeable, and as the last
    /// resort when the clipboard itself is unavailable — in that case any
    /// non-typeable char is unavoidably skipped.
    fn type_keys_raw(&mut self, text: &str) {
        std::thread::sleep(Duration::from_millis(MODIFIER_SETTLE_MS));
        for ch in text.chars() {
            self.type_char(ch);
            std::thread::sleep(Duration::from_millis(PER_CHAR_GAP_MS));
        }
    }

    fn type_char(&mut self, ch: char) {
        let Some((key, needs_shift)) = char_to_key(ch) else {
            warn!(%ch, "uinput: no US-QWERTY keystroke for char, skipping (clipboard unavailable)");
            return;
        };
        let gap = Duration::from_millis(KEY_EVENT_GAP_MS);
        if needs_shift {
            self.emit_raw(EventType::KEY, KeyCode::KEY_LEFTSHIFT.0, 1);
            std::thread::sleep(gap); // shift must register before the key
        }
        self.emit_raw(EventType::KEY, key.0, 1);
        std::thread::sleep(gap); // hold the key down long enough to register
        self.emit_raw(EventType::KEY, key.0, 0);
        if needs_shift {
            std::thread::sleep(gap); // key must release before shift, or shift leaks
            self.emit_raw(EventType::KEY, KeyCode::KEY_LEFTSHIFT.0, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PASTE_THRESHOLD_CHARS, is_long_enough_to_paste, is_safe_mime, keystroke_fallback_allowed,
        needs_paste_delivery, pipe_text_to_command, tabs_to_spaces,
    };

    /// Each `pkexec` is its own password prompt, so writing the rule and
    /// applying it are one root command, not three.
    #[test]
    fn the_rule_sorts_before_systemd_applies_uaccess() {
        let name = super::UDEV_RULE_PATH.rsplit('/').next().unwrap();
        let order: u32 = name.split('-').next().unwrap().parse().unwrap();
        assert!(order < 73, "{name}");
    }

    #[test]
    fn a_rule_change_removes_the_legacy_rule() {
        for script in [super::grant_script(), super::remove_script()] {
            assert!(
                script.contains(&format!("rm -f {}", super::LEGACY_UDEV_RULE_PATH)),
                "{script}"
            );
        }
    }

    #[test]
    fn a_rule_change_is_one_root_command() {
        for (script, action) in [
            (super::grant_script(), "cat > "),
            (super::remove_script(), "rm -f "),
        ] {
            assert!(
                script.contains(&format!("{action}{}", super::UDEV_RULE_PATH)),
                "{script}"
            );
            assert!(
                script.contains("udevadm control --reload-rules"),
                "{script}"
            );
            assert!(script.contains("udevadm trigger"), "{script}");
        }
    }

    /// An unfiltered `udevadm trigger` replays a change event for every
    /// device on the machine; only the uinput node needs its ACL refreshed.
    #[test]
    fn a_rule_change_retriggers_only_the_uinput_node() {
        for script in [super::grant_script(), super::remove_script()] {
            let trigger = script
                .split(';')
                .find(|step| step.contains("udevadm trigger"))
                .expect("a trigger step");
            assert!(trigger.contains("--subsystem-match=misc"), "{trigger}");
            assert!(trigger.contains("--sysname-match=uinput"), "{trigger}");
        }
    }

    #[test]
    fn a_rule_change_retriggers_keyboards_and_nothing_unfiltered() {
        for script in [super::grant_script(), super::remove_script()] {
            let triggers: Vec<&str> = script
                .split(';')
                .filter(|step| step.contains("udevadm trigger"))
                .collect();
            assert!(
                triggers
                    .iter()
                    .any(|t| t.contains("--subsystem-match=input")
                        && t.contains("--property-match=ID_INPUT_KEYBOARD=1")),
                "{script}"
            );
            assert!(
                triggers
                    .iter()
                    .any(|t| t.contains("--property-match=ID_INPUT_MOUSE=1")),
                "{script}"
            );
            assert!(
                triggers.iter().all(|t| t.contains("--subsystem-match=")),
                "{script}"
            );
        }
    }

    #[test]
    fn the_rule_grants_keyboards_and_mice() {
        for property in ["ID_INPUT_KEYBOARD", "ID_INPUT_MOUSE"] {
            assert!(
                super::UDEV_RULE.lines().any(|line| {
                    line.contains(r#"SUBSYSTEM=="input""#)
                        && line.contains(&format!(r#"ENV{{{property}}}=="1""#))
                        && line.contains(r#"TAG+="uaccess""#)
                }),
                "{property}"
            );
        }
    }

    const KEYCHRON_KEYBOARD: &str =
        "1000000000007 ff98007a000007ff febeffdfffefffff fffffffffffffffe";
    const KEYCHRON_CONSUMER_CONTROL: &str = "733fff 0 0 483ffff17aff32d bfd4444600000000 1 \
         130ff38b17c000 677bfad9415fed 19ed68000004400 10000002";
    const MOUSE: &str = "ff0000 0 0 0 0";
    const SLEEP_BUTTON: &str = "4000 0 0";

    #[test]
    fn sysfs_key_caps_identify_a_typing_keyboard() {
        assert!(super::is_typing_keyboard_caps(KEYCHRON_KEYBOARD));
        assert!(!super::is_typing_keyboard_caps(KEYCHRON_CONSUMER_CONTROL));
        assert!(!super::is_typing_keyboard_caps(MOUSE));
        assert!(!super::is_typing_keyboard_caps(SLEEP_BUTTON));
        assert!(!super::is_typing_keyboard_caps(""));
    }

    #[test]
    fn keyboard_access_needs_one_readable_keyboard() {
        assert!(super::keyboard_access_ready([]));
        assert!(super::keyboard_access_ready([(false, false)]));
        assert!(!super::keyboard_access_ready([(true, false)]));
        assert!(super::keyboard_access_ready([(true, false), (true, true)]));
    }

    /// A short phrase types faster than the clipboard round trip and leaves the
    /// clipboard alone; a paragraph does not, and at ~8 ms per character it
    /// spends seconds visibly typing after the transcript is already known.
    #[test]
    fn only_long_text_is_routed_to_a_paste() {
        assert!(!is_long_enough_to_paste("send this"));
        assert!(!is_long_enough_to_paste(&"a".repeat(PASTE_THRESHOLD_CHARS)));
        assert!(is_long_enough_to_paste(
            &"a".repeat(PASTE_THRESHOLD_CHARS + 1)
        ));
    }

    /// The threshold counts characters, not bytes: a multi-byte transcript must
    /// not be pushed over it by its encoding.
    #[test]
    fn the_paste_threshold_counts_characters_not_bytes() {
        let text = "é".repeat(PASTE_THRESHOLD_CHARS);
        assert!(
            text.len() > PASTE_THRESHOLD_CHARS,
            "multi-byte by construction"
        );
        assert!(!is_long_enough_to_paste(&text));
    }
    use std::borrow::Cow;
    use std::time::{Duration, Instant};

    /// A clipboard failure must not reopen the Enter hazard: the fallback
    /// `do_clipboard_paste` takes when `set_clipboard` fails refuses exactly
    /// the text that was routed to the clipboard in the first place.
    #[test]
    fn clipboard_failure_fallback_refuses_paste_only_text() {
        for text in ["Best regards,\nDayton", "line one\n", "café", "日本語"] {
            assert!(needs_paste_delivery(text));
            assert!(
                !keystroke_fallback_allowed(text),
                "{text:?} must never be typed per-key"
            );
        }
        assert!(keystroke_fallback_allowed("plain single line"));
    }

    /// A newline typed per-key is KEY_ENTER, which submits whatever the text
    /// is going into — the multi-line snippet body "Best regards,\nDayton"
    /// would send the message after the first line and type the rest into
    /// whatever gained focus. Such text must go through the clipboard.
    #[test]
    fn multi_line_text_is_routed_to_the_clipboard() {
        assert!(needs_paste_delivery("Best regards,\nDayton"));
        assert!(needs_paste_delivery("line one\n"));
        assert!(needs_paste_delivery("a\n\nb"));
    }

    #[test]
    fn single_line_ascii_is_typed_per_key() {
        assert!(!needs_paste_delivery("Best regards, Dayton"));
        // A tab has no keystroke: pressing Tab would move focus mid-transcript.
        assert!(needs_paste_delivery("tabs\tgo through the clipboard"));
    }

    /// Routing a tab to the clipboard must not mean losing the dictation when
    /// the clipboard is the thing that failed. `fallback_to_keys` substitutes
    /// spaces first, so only the genuinely untypeable cases are refused.
    #[test]
    fn a_tab_does_not_cost_the_whole_utterance_when_the_clipboard_is_down() {
        assert!(
            keystroke_fallback_allowed(&tabs_to_spaces("review\tthis")),
            "a tab is whitespace; it must degrade to a space, not drop the text"
        );
        assert_eq!(tabs_to_spaces("review\tthis"), "review this");
        assert!(matches!(tabs_to_spaces("no tabs here"), Cow::Borrowed(_)));

        // The two refusals that must survive: Enter is an action, and a
        // character with no keystroke would be silently swallowed.
        assert!(!keystroke_fallback_allowed(&tabs_to_spaces("a\tb\nc")));
        assert!(!keystroke_fallback_allowed(&tabs_to_spaces("café\tx")));
        assert!(!needs_paste_delivery(""));
    }

    /// Unchanged by the newline rule: text with no US-QWERTY keystroke still
    /// has to paste, or those characters would be dropped.
    #[test]
    fn non_ascii_still_requires_paste() {
        assert!(needs_paste_delivery("café"));
        assert!(needs_paste_delivery("日本語"));
    }

    #[test]
    fn safe_mimes_are_well_formed_rfc6838_types() {
        for mime in [
            "text/plain",
            "text/plain;charset=utf-8",
            "image/png",
            "application/x-www-form-urlencoded",
            "text/plain;charset=utf-8;q=0.9",
        ] {
            assert!(is_safe_mime(mime), "{mime} should be accepted");
        }
    }

    #[test]
    fn unsafe_mimes_are_rejected() {
        for mime in [
            "",
            "-o",
            "--type",
            "text/plain --flag",
            "text/plain;charset=utf-8\nimage/png",
            "text/plain\nother",
            "text/<script>",
            "text/plain;charset=ü",
            "image/png;",
            "text/plain;;charset=utf-8",
            "text/plain;charset=",
            "text/plain;=utf-8",
            "text/plain;charset=utf-8=",
        ] {
            assert!(!is_safe_mime(mime), "{mime:?} should be rejected");
        }
    }

    /// Regression: `pipe_text_to_command` must `take()` the child's stdin
    /// so dropping the writer closes the pipe and the child sees EOF.
    /// Earlier code left stdin owned by `Child`, so wl-copy/xclip kept
    /// reading forever and every `set_clipboard` call timed out. `cat`
    /// is a POSIX stand-in that reads stdin to EOF then exits 0.
    #[test]
    fn pipe_text_to_command_closes_stdin_so_child_exits() {
        let result = pipe_text_to_command("cat", &[], "hello", Duration::from_secs(2));
        assert!(result.is_ok(), "expected Ok; got {result:?}");
    }

    /// Regression: the polling loop must kill the child once `timeout`
    /// elapses. `sleep 5` ignores stdin entirely and is a wedged-child
    /// proxy — we assert the helper terminates well before the sleep
    /// would have finished.
    #[test]
    fn pipe_text_to_command_kills_after_timeout() {
        let started = Instant::now();
        let result = pipe_text_to_command("sleep", &["5"], "x", Duration::from_millis(200));
        let elapsed = started.elapsed();
        assert!(result.is_err(), "expected timeout Err; got {result:?}");
        assert!(
            elapsed < Duration::from_secs(2),
            "expected ~200ms termination via kill; elapsed: {elapsed:?}"
        );
    }

    /// Regression: when `write_all` fails (e.g. broken pipe because the
    /// child closed its stdin), the helper must kill and reap the child
    /// instead of dropping it. `std::process::Child` does NOT kill on
    /// drop, so without explicit cleanup the spawned process keeps
    /// running for the lifetime of the parent.
    ///
    /// The script closes its own stdin (forcing EPIPE on our large
    /// write), then sleeps and touches a sentinel file. If the child
    /// was killed on the write-failure path, the sentinel never
    /// appears; without the fix, it shows up within ~400ms.
    /// The deadline covers the write, not just the wait: a child that never
    /// drains stdin blocks `write_all` once the payload outgrows the pipe
    /// buffer, which would park the delivery thread for as long as the child
    /// lives.
    #[test]
    fn pipe_text_to_command_bounds_a_write_that_never_drains() {
        let big = "x".repeat(1_000_000);
        let started = Instant::now();
        let result = pipe_text_to_command("sleep", &["5"], &big, Duration::from_millis(200));
        let elapsed = started.elapsed();
        assert!(result.is_err(), "expected timeout Err; got {result:?}");
        assert!(
            elapsed < Duration::from_secs(2),
            "the write blocked past the deadline; elapsed: {elapsed:?}"
        );
    }

    /// A helper that says a lot on stderr must not deadlock on its own pipe.
    /// The pipe holds ~64 KiB before the writer blocks, so with nothing reading
    /// it a chatty `wl-copy`/`xclip` never reaches exit and the deadline kills a
    /// process that was working. `probe::output_with_timeout` drains both pipes
    /// for exactly this reason; this path has to as well.
    #[test]
    fn pipe_text_to_command_reads_a_child_that_floods_stderr() {
        let result = pipe_text_to_command(
            "sh",
            &["-c", "cat > /dev/null; head -c 262144 /dev/zero >&2"],
            "clipboard payload",
            Duration::from_secs(10),
        );
        assert!(
            result.is_ok(),
            "a chatty child must not read as a timeout: {result:?}"
        );
    }

    /// `wl-copy` and `xclip` fork a selection-owner process that inherits our
    /// stderr pipe and outlives the process we spawned, so the pipe never
    /// reaches EOF. Reading what the helper said must therefore be bounded:
    /// joining the drain thread outright would block for as long as that owner
    /// holds the clipboard, defeating the deadline the message is reporting.
    #[test]
    fn pipe_text_to_command_reports_failure_when_the_helper_detaches() {
        let started = Instant::now();
        let result = pipe_text_to_command(
            "sh",
            &["-c", "cat > /dev/null; sleep 30 & exit 3"],
            "clipboard payload",
            Duration::from_secs(2),
        );
        let elapsed = started.elapsed();
        assert!(
            result.is_err(),
            "expected the non-zero exit; got {result:?}"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "reading the helper's stderr blocked on a detached grandchild; elapsed: {elapsed:?}"
        );
    }

    #[test]
    fn pipe_text_to_command_kills_child_on_write_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sentinel = dir.path().join("touched");
        let sentinel_str = sentinel.to_str().expect("utf-8 path");
        let script = format!("exec </dev/null; sleep 0.4; touch {sentinel_str}");

        let big = "x".repeat(200_000);
        let result = pipe_text_to_command("sh", &["-c", &script], &big, Duration::from_secs(10));
        assert!(
            result.is_err(),
            "expected write-failure Err; got {result:?}"
        );

        std::thread::sleep(Duration::from_millis(900));
        assert!(
            !sentinel.exists(),
            "child was not killed on write failure — sentinel file exists",
        );
    }
}
