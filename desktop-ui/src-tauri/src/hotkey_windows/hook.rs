// SPDX-License-Identifier: GPL-3.0-or-later

//! The Win32 half of the Windows hotkey backend: `WH_KEYBOARD_LL` and
//! `WH_MOUSE_LL` hooks and the thread that pumps messages for them.
//!
//! Everything that decides *what a key means* lives in the parent module and
//! is portable. This file only moves bytes between Win32 and that state
//! machine, so it holds no policy of its own.
//!
//! Two constraints shape it:
//!
//! * A low-level hook callback runs on the thread that installed it, and only
//!   while that thread pumps a message loop. Hence a dedicated thread whose
//!   whole job is `GetMessageW`.
//! * Windows silently removes a hook whose callback overruns
//!   `LowLevelHooksTimeout` (~300 ms by default), and the hook sits in the
//!   delivery path of every keystroke on the machine. So the callback does no
//!   I/O, takes no lock that another thread holds while doing I/O, and
//!   publishes through `HotkeySink`, which cannot block.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use tracing::{info, warn};

use windows_sys::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, SendInput,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, DispatchMessageW, GetMessageW, KBDLLHOOKSTRUCT, MSG, MSLLHOOKSTRUCT,
    SetWindowsHookExW, TranslateMessage, WH_KEYBOARD_LL, WH_MOUSE_LL, WM_KEYDOWN, WM_KEYUP,
    WM_SYSKEYDOWN, WM_SYSKEYUP, WM_XBUTTONDOWN, WM_XBUTTONUP,
};

use lune_core::config::{ActivationMode, HotkeyConfig};

use super::{VK_XBUTTON1, VK_XBUTTON2, Vk, WinHotkeyState, WinSnapshot};
use crate::hotkey::{HotkeyBackend, HotkeySink};

/// `nCode` value that means "this is a real event, act on it". Any negative
/// code obliges us to pass the event on untouched.
const HC_ACTION: i32 = 0;

/// `KBDLLHOOKSTRUCT::flags` bit marking a synthesised keystroke.
///
/// Load-bearing: this app types its own output with `enigo`, including the
/// Ctrl+V paste chord. Feeding those back into the state machine would let a
/// dictation's own delivery look like the user pressing modifiers.
const LLKHF_INJECTED: u32 = 0x10;

/// `MSLLHOOKSTRUCT::flags` bit marking a synthesised mouse event.
const LLMHF_INJECTED: u32 = 0x01;

/// High word of `MSLLHOOKSTRUCT::mouseData` for the first X button.
const XBUTTON1: u32 = 0x0001;

/// Swallow the key: return non-zero instead of chaining.
const SWALLOW: LRESULT = 1;

/// A virtual key no keyboard has and no application binds. Pressed between a
/// Win or Alt going down and coming up, it stops Windows reading the pair as
/// a lone tap that opens Start or focuses the menu bar. AutoHotkey masks with
/// the same key.
const VK_MASK: u16 = 0xE8;

// ─── Live configuration ──────────────────────────────────────────────────────

/// The binding, swappable while the hook is installed.
///
/// Same shape as the Linux backend's `LiveHotkeyConfig` and for the same
/// reason: the hook thread reads `generation` once per key event (one atomic
/// load) and re-reads the snapshot only when it changed, so a settings save
/// never has to tear down the hook.
pub(super) struct LiveWinConfig {
    inner: RwLock<WinSnapshot>,
    generation: AtomicU64,
}

impl LiveWinConfig {
    fn new(snap: WinSnapshot) -> Self {
        Self {
            inner: RwLock::new(snap),
            generation: AtomicU64::new(0),
        }
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn snapshot(&self) -> WinSnapshot {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl HotkeyBackend for LiveWinConfig {
    fn update(&self, config: &HotkeyConfig, mode: ActivationMode) -> Result<(), String> {
        let snap = WinSnapshot::from_config(config, mode)
            .ok_or_else(|| format!("unknown hotkey key name: {}", config.toggle_dictation.key))?;
        *self.inner.write().unwrap_or_else(|e| e.into_inner()) = snap;
        self.generation.fetch_add(1, Ordering::Release);
        info!(
            key = %config.toggle_dictation.key,
            ?mode,
            "hotkey configuration hot-reloaded"
        );
        Ok(())
    }

    fn name(&self) -> &'static str {
        "win-hook"
    }
}

// ─── Hook thread state ───────────────────────────────────────────────────────

/// Everything the callback touches. Thread-local because a low-level hook
/// callback always runs on the thread that installed it — so this is reachable
/// from exactly one thread and needs no lock of its own.
struct HookState {
    machine: WinHotkeyState,
    sink: HotkeySink,
    live: Arc<LiveWinConfig>,
    generation: u64,
}

thread_local! {
    static STATE: RefCell<Option<HookState>> = const { RefCell::new(None) };
}

/// Translate a Win32 message id into a key transition.
///
/// `WM_SYSKEYDOWN`/`WM_SYSKEYUP` carry Alt-modified keys and Alt itself; they
/// are ordinary transitions here, and omitting them would make every Alt
/// binding silently dead.
const fn transition(wparam: WPARAM) -> Option<bool> {
    match wparam as u32 {
        WM_KEYDOWN | WM_SYSKEYDOWN => Some(true),
        WM_KEYUP | WM_SYSKEYUP => Some(false),
        _ => None,
    }
}

/// The hook callback. Runs for every keystroke on the machine.
///
/// # Safety
/// Called by Windows with `lparam` pointing to a valid `KBDLLHOOKSTRUCT` for
/// the lifetime of the call whenever `code == HC_ACTION`.
unsafe extern "system" fn keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    // A negative code is a documented "not yours to inspect" — chain it on
    // before touching anything else.
    if code < HC_ACTION {
        return unsafe { CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam) };
    }

    let swallow = transition(wparam).is_some_and(|pressed| {
        // SAFETY: `code >= HC_ACTION` guarantees `lparam` is a live
        // `KBDLLHOOKSTRUCT` for the duration of this call.
        let event = unsafe { &*(lparam as *const KBDLLHOOKSTRUCT) };
        event.flags & LLKHF_INJECTED == 0
            && Vk::try_from(event.vkCode).is_ok_and(|vk| feed(vk, pressed))
    });

    if swallow {
        return SWALLOW;
    }
    unsafe { CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam) }
}

/// The mouse hook callback. Runs for every pointer event on the machine, so
/// anything that is not an X-button transition leaves at once.
///
/// # Safety
/// Called by Windows with `lparam` pointing to a valid `MSLLHOOKSTRUCT` for
/// the lifetime of the call whenever `code == HC_ACTION`.
unsafe extern "system" fn mouse_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code < HC_ACTION {
        return unsafe { CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam) };
    }

    let pressed = match wparam as u32 {
        WM_XBUTTONDOWN => Some(true),
        WM_XBUTTONUP => Some(false),
        _ => None,
    };
    let swallow = pressed.is_some_and(|pressed| {
        // SAFETY: `code >= HC_ACTION` guarantees `lparam` is a live
        // `MSLLHOOKSTRUCT` for the duration of this call.
        let event = unsafe { &*(lparam as *const MSLLHOOKSTRUCT) };
        let vk = if event.mouseData >> 16 == XBUTTON1 {
            VK_XBUTTON1
        } else {
            VK_XBUTTON2
        };
        event.flags & LLMHF_INJECTED == 0 && feed(vk, pressed)
    });

    if swallow {
        return SWALLOW;
    }
    unsafe { CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam) }
}

/// Whether Windows reports `vk` as physically held right now.
fn key_is_down(vk: Vk) -> bool {
    // SAFETY: no pointers; any virtual-key code is a valid argument.
    unsafe { GetAsyncKeyState(i32::from(vk)) < 0 }
}

/// Tap the mask key. The hooks skip it on the way back in: it is injected.
fn send_mask_key() {
    let key = |flags| INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: VK_MASK,
                wScan: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };
    let taps = [key(0), key(KEYEVENTF_KEYUP)];
    // SAFETY: `taps` is a live array of `taps.len()` initialised `INPUT`s.
    let sent = unsafe {
        SendInput(
            taps.len() as u32,
            taps.as_ptr(),
            std::mem::size_of::<INPUT>() as i32,
        )
    };
    if sent != taps.len() as u32 {
        warn!("mask key not sent; a lone Win or Alt release may open its menu");
    }
}

/// Feed one transition to the state machine, publish its action, and report
/// whether to swallow the event. Shared by both hooks, which run on the same
/// thread.
fn feed(vk: Vk, pressed: bool) -> bool {
    let decision = STATE.with(|state| {
        let Ok(mut state) = state.try_borrow_mut() else {
            // Re-entered while borrowed. Impossible on one thread that never
            // re-enters, but a panic here would take the hook down and with it
            // every hotkey, so the safe answer is to pass the event through.
            return None;
        };
        let state = state.as_mut()?;

        // Pick up a settings save without restarting the hook.
        let generation = state.live.generation();
        if generation != state.generation {
            state.machine.retarget(state.live.snapshot());
            state.generation = generation;
        }

        state.machine.paused = state.sink.is_paused();
        if state.machine.wants_prune(vk, pressed) {
            state
                .machine
                .prune_pressed(|held| held == vk || key_is_down(held));
        }
        let decision = state.machine.handle(vk, pressed);
        if let Some(action) = decision.action {
            state.sink.emit(action);
        }
        Some(decision)
    });
    let Some(decision) = decision else {
        return false;
    };
    // Sent with the state borrow released: the injected key comes back
    // through this same hook.
    if decision.mask {
        send_mask_key();
    }
    decision.swallow
}

// ─── Entry point ─────────────────────────────────────────────────────────────

/// Install the hook on a dedicated thread and return the live binding.
///
/// `None` if the binding cannot be resolved, the thread will not start, or
/// `SetWindowsHookExW` refuses — the caller reads that as "no native backend"
/// and falls back to the global-shortcut plugin, so reporting success before
/// the hook is actually installed would leave the user with no hotkeys at all
/// and no fallback. Hence the wait: the answer arrives in microseconds, and
/// the thread then runs for the process lifetime, so its join handle is
/// dropped deliberately.
pub(super) fn start(
    config: &HotkeyConfig,
    mode: ActivationMode,
    sink: HotkeySink,
) -> Option<Arc<dyn HotkeyBackend>> {
    let snap = WinSnapshot::from_config(config, mode)?;
    let live = Arc::new(LiveWinConfig::new(snap.clone()));
    let thread_live = Arc::clone(&live);
    let (installed_tx, installed_rx) = std::sync::mpsc::channel();

    std::thread::Builder::new()
        .name("hotkey-winhook".into())
        .spawn(move || run_hook(snap, sink, thread_live, &installed_tx))
        .map_err(|e| warn!(error = %e, "failed to spawn hotkey hook thread"))
        .ok()?;

    // `Err` means the thread died before reporting, which is a failure too.
    if installed_rx.recv().unwrap_or(false) {
        Some(live)
    } else {
        None
    }
}

/// Install the hook, then pump messages until the process ends.
///
/// `installed` carries the one fact `start` cannot observe from outside the
/// thread, and is reported exactly once either way.
fn run_hook(
    snap: WinSnapshot,
    sink: HotkeySink,
    live: Arc<LiveWinConfig>,
    installed: &std::sync::mpsc::Sender<bool>,
) {
    let generation = live.generation();
    STATE.with(|state| {
        *state.borrow_mut() = Some(HookState {
            machine: WinHotkeyState::new(snap),
            sink,
            live,
            generation,
        });
    });

    // SAFETY: a null module handle with a zero thread id installs a global
    // low-level hook owned by this thread, which is what the callback's
    // thread-local state assumes.
    let handle =
        unsafe { SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_proc), std::ptr::null_mut(), 0) };
    if handle.is_null() {
        warn!("SetWindowsHookExW failed; falling back to the global-shortcut plugin");
        let _ = installed.send(false);
        return;
    }
    let _ = installed.send(true);
    info!("low-level keyboard hook installed");

    // SAFETY: as above.
    let mouse =
        unsafe { SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), std::ptr::null_mut(), 0) };
    if mouse.is_null() {
        warn!("mouse hook failed; Mouse4/Mouse5 hotkeys are off");
    } else {
        info!("low-level mouse hook installed");
    }

    // The hooks only fire while this thread pumps messages. Nothing posts to
    // this thread, so the loop exists purely to keep the callback alive.
    let mut msg = MSG {
        hwnd: std::ptr::null_mut(),
        message: 0,
        wParam: 0,
        lParam: 0,
        time: 0,
        pt: windows_sys::Win32::Foundation::POINT { x: 0, y: 0 },
    };
    // SAFETY: `msg` is a valid, owned message buffer for the whole loop.
    while unsafe { GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) } > 0 {
        unsafe {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    warn!("hotkey hook message loop exited; global hotkeys are dead");
}
