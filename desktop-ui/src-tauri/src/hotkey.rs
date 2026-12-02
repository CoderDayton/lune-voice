// SPDX-License-Identifier: GPL-3.0-or-later

//! Platform-neutral global-hotkey core.
//!
//! Everything here is true of a hotkey listener on any OS: what a press
//! *means* (`HotkeyAction`), how a listener publishes intent without ever
//! blocking (`HotkeySink`/`HotkeyIntents`), and what the app may ask a
//! listener to do afterwards (`HotkeyBackend`). The OS-specific halves live in
//! `hotkey_linux` (evdev reader) and `hotkey_windows` (low-level keyboard hook),
//! and are reachable only through `start`.
//!
//! The split exists because the two platforms disagree about almost
//! everything *except* this contract: Linux reads the keyboards alongside the
//! compositor and can swallow nothing, Windows sits in the hook chain and
//! swallows only the combo it matched. Neither detail belongs in the caller,
//! and neither can be expressed in the other's vocabulary.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use tracing::{info, warn};

use lune_core::config::{ActivationMode, HotkeyConfig};

// ─── What a hotkey means ─────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyAction {
    Toggle,
    Start,
    Stop,
    Cancel,
    /// The Hold binding went down. `alone` marks a modifier-only binding,
    /// which has to stay held on its own before it counts.
    Press {
        alone: bool,
    },
    /// The Hold binding was let go.
    Release,
    /// Another key joined a modifier-only binding, so it was a shortcut.
    Interrupt,
}

/// An action and when the listener saw it. The consumer can run seconds
/// behind; the gesture timing must not.
#[derive(Debug, Clone, Copy)]
pub struct Intent {
    pub action: HotkeyAction,
    pub at: Instant,
}

/// The hotkey action a second launch asks the running app for:
/// `lune-voice --start|--stop|--toggle`. Lets a desktop's own key or mouse
/// binding drive dictation, which also keeps the binding from apps.
pub fn cli_action(args: &[String]) -> Option<HotkeyAction> {
    args.iter().skip(1).find_map(|arg| match arg.as_str() {
        "--start" => Some(HotkeyAction::Start),
        "--stop" => Some(HotkeyAction::Stop),
        "--toggle" => Some(HotkeyAction::Toggle),
        _ => None,
    })
}

// ─── Intent channel ──────────────────────────────────────────────────────────
//
// The listener thread carries two obligations with very different weights.
//
// Forwarding is absolute on Windows: the low-level hook sits in the delivery
// path of every key the machine sees. Miss that deadline and the whole machine
// appears frozen, not just this app. On Linux the listener only reads, but a
// stalled thread still misses the release that ends a hold.
//
// Publishing intent is best-effort: the runtime that consumes it applies
// actions serially against one state machine, and a single start can take
// seconds while a model loads. Miss that deadline and one dictation is lost.
//
// So the channel between them is built to make the second incapable of
// delaying the first — not merely unlikely to.

/// Priority-lane codes for the actions that *end* a session. Ordered so
/// `fetch_max` merges two overflows into the stronger of the pair: someone who
/// reached for cancel gets cancel, not stop.
const SAFETY_NONE: u8 = 0;
const SAFETY_STOP: u8 = 1;
const SAFETY_CANCEL: u8 = 2;

/// How many intents may be in flight before the sink starts shedding.
///
/// Depth buys latency here, not reliability: the consumer is serial and one
/// action can take seconds, so anything queued behind it is stale before it
/// runs. Sized for a burst of double-taps and nothing more.
const INTENT_CAPACITY: usize = 16;

impl HotkeyAction {
    /// Which lane this action travels in when the channel is full.
    ///
    /// The two directions fail differently, so they cannot share a shedding
    /// policy. `Start`/`Toggle` begin work: losing one means nothing happens
    /// and the next press still works. `Stop`/`Cancel` end it: losing one
    /// leaves a live microphone the user believes they already closed.
    const fn safety_code(self) -> u8 {
        match self {
            Self::Stop | Self::Release => SAFETY_STOP,
            // A lost interrupt has no release behind it to end the hold.
            Self::Cancel | Self::Interrupt => SAFETY_CANCEL,
            Self::Start | Self::Toggle | Self::Press { .. } => SAFETY_NONE,
        }
    }
}

/// The listener's end of the intent channel. Cannot block, by construction.
///
/// Handing the listener thread a bare `Sender` left `blocking_send` one edit
/// away, and that call is what turns a slow runtime into a system-wide
/// keyboard freeze. This type exposes no blocking operation to reach for.
#[derive(Clone)]
pub struct HotkeySink {
    tx: mpsc::Sender<Intent>,
    deferred_stop: Arc<AtomicU8>,
    /// `now_ms` deadline before which starting intents are dropped.
    paused_until: Arc<AtomicU64>,
}

/// How long one `pause` lasts unless renewed. A deadline rather than a flag,
/// so a webview that dies mid-recording cannot leave the hotkey off for good.
pub const PAUSE_TTL: Duration = Duration::from_secs(15);

/// Milliseconds on a process-local monotonic clock, for lock-free deadlines.
fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

impl HotkeySink {
    /// Drop starting intents for `PAUSE_TTL`, or stop doing so. Set while the
    /// settings page records a new binding, which the old one must not start a
    /// dictation from.
    pub fn set_paused(&self, paused: bool) {
        let until = if paused {
            now_ms() + PAUSE_TTL.as_millis() as u64
        } else {
            0
        };
        self.paused_until.store(until, Ordering::Release);
    }

    pub fn is_paused(&self) -> bool {
        now_ms() < self.paused_until.load(Ordering::Acquire)
    }

    /// Publish an intent. Returns immediately, always.
    ///
    /// Only `Start`/`Toggle` respect a pause: a stop or cancel must still end a
    /// dictation that was running when the pause began.
    pub fn emit(&self, action: HotkeyAction) {
        if action.safety_code() == SAFETY_NONE && self.is_paused() {
            info!(
                ?action,
                "hotkey paused while a binding is recorded; intent dropped"
            );
            return;
        }
        info!(?action, "hotkey dispatched");
        let intent = Intent {
            action,
            at: Instant::now(),
        };
        match self.tx.try_send(intent) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(intent)) => self.shed(intent.action),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                warn!("hotkey consumer is gone; intent discarded");
            }
        }
    }

    /// A full queue means the consumer has not run in a long time. What that
    /// costs depends entirely on which direction the action was going.
    fn shed(&self, action: HotkeyAction) {
        let code = action.safety_code();
        if code == SAFETY_NONE {
            warn!(?action, "hotkey queue full; intent dropped");
            return;
        }
        self.deferred_stop.fetch_max(code, Ordering::Release);
        warn!(
            ?action,
            "hotkey queue full; stop moved to the priority lane"
        );
    }
}

/// The consumer's end of the intent channel.
pub struct HotkeyIntents {
    rx: mpsc::Receiver<Intent>,
    deferred_stop: Arc<AtomicU8>,
}

impl HotkeyIntents {
    /// The next intent to act on, or `None` once the listener is gone.
    ///
    /// A deferred stop preempts the queue. It was pressed *after* everything
    /// waiting there, and asking to stop makes those older intents moot —
    /// replaying them would restart exactly what the user just ended.
    ///
    /// No wakeup can be lost, and the channel needs no side-band notification
    /// to prove it: `deferred_stop` is only ever set when `try_send` reported
    /// the channel full, a full channel holds at least one item, and a
    /// non-empty channel makes the `recv` below ready immediately. A consumer
    /// parked on an empty channel is therefore a consumer no sender is
    /// shedding into, so checking before awaiting is sufficient.
    pub async fn recv(&mut self) -> Option<Intent> {
        if let Some(action) = self.take_deferred_stop() {
            let discarded = self.drain();
            if discarded > 0 {
                warn!(discarded, "deferred stop preempted stale hotkey intents");
            }
            return Some(Intent {
                action,
                at: Instant::now(),
            });
        }
        self.rx.recv().await
    }

    #[cfg(test)]
    async fn recv_action(&mut self) -> Option<HotkeyAction> {
        self.recv().await.map(|intent| intent.action)
    }

    #[cfg(test)]
    fn try_action(&mut self) -> Option<HotkeyAction> {
        self.rx.try_recv().ok().map(|intent| intent.action)
    }

    fn take_deferred_stop(&self) -> Option<HotkeyAction> {
        match self.deferred_stop.swap(SAFETY_NONE, Ordering::Acquire) {
            SAFETY_STOP => Some(HotkeyAction::Stop),
            SAFETY_CANCEL => Some(HotkeyAction::Cancel),
            _ => None,
        }
    }

    fn drain(&mut self) -> usize {
        let mut discarded = 0;
        while self.rx.try_recv().is_ok() {
            discarded += 1;
        }
        discarded
    }
}

/// Build the listener/consumer pair. Keeping both ends and the shedding policy
/// in one place is deliberate: neither side can misuse the channel on its own.
pub fn intent_channel() -> (HotkeySink, HotkeyIntents) {
    let (tx, rx) = mpsc::channel(INTENT_CAPACITY);
    let deferred_stop = Arc::new(AtomicU8::new(SAFETY_NONE));
    (
        HotkeySink {
            tx,
            deferred_stop: Arc::clone(&deferred_stop),
            paused_until: Arc::new(AtomicU64::new(0)),
        },
        HotkeyIntents { rx, deferred_stop },
    )
}

// ─── Hold gestures ───────────────────────────────────────────────────────────

/// What the dispatcher runs against the dictation runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    Toggle,
    /// `pressed_at` is when the key went down, so the capture pre-roll can
    /// reach back to it however late the start runs.
    Start {
        pressed_at: Instant,
    },
    Stop,
    Cancel,
    /// A hold the gesture threw away: a tap too short to hold speech, or one a
    /// shortcut interrupted. Unlike the cancel key it is never debounced, since
    /// it can follow a start by any interval.
    Discard,
}

/// How long a modifier-only binding must be held alone before it starts a
/// dictation. Shortcuts built on the same modifiers land inside it.
pub const ARM_DELAY: Duration = Duration::from_millis(200);

/// A press released within this is a tap, not a hold.
const TAP_MAX: Duration = Duration::from_millis(200);

/// A second tap must begin within this of the first to lock dictation on.
const DOUBLE_TAP_WINDOW: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    /// Held alone, not started yet.
    Arming {
        pressed_at: Instant,
    },
    /// Dictating while the binding is held. `after_tap`: this press followed
    /// a tap, so releasing it quickly locks instead of stopping.
    Holding {
        pressed_at: Instant,
        after_tap: bool,
    },
    /// Dictating hands-free after a double tap. `pressing`: the binding is
    /// down again, and letting it go cleanly stops.
    Locked {
        pressing: bool,
    },
}

/// Turns Hold-mode key edges into dictation commands: hold to talk, double-tap
/// to keep dictating hands-free, tap again to stop.
///
/// Pure, and timed by the stamps on its inputs, so a consumer that reads them
/// late still reaches the decision the user's fingers made.
pub struct HoldGesture {
    phase: Phase,
    /// When the last clean tap went down.
    last_tap: Option<Instant>,
}

impl Default for HoldGesture {
    fn default() -> Self {
        Self {
            phase: Phase::Idle,
            last_tap: None,
        }
    }
}

impl HoldGesture {
    /// When `on_deadline` next has something to do.
    pub fn deadline(&self) -> Option<Instant> {
        match self.phase {
            Phase::Arming { pressed_at } => Some(pressed_at + ARM_DELAY),
            _ => None,
        }
    }

    /// A binding held alone through the arm delay starts dictating.
    pub fn on_deadline(&mut self, now: Instant) -> Option<Command> {
        match self.phase {
            Phase::Arming { pressed_at } if now >= pressed_at + ARM_DELAY => {
                self.phase = Phase::Holding {
                    pressed_at,
                    after_tap: false,
                };
                Some(Command::Start { pressed_at })
            }
            _ => None,
        }
    }

    pub fn is_locked(&self) -> bool {
        matches!(self.phase, Phase::Locked { .. })
    }

    /// Forget everything: the dictation this was tracking ended some other way.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn on_event(&mut self, action: HotkeyAction, at: Instant) -> Vec<Command> {
        // An event stamped past the deadline means the hold armed first,
        // however late both are read.
        let mut out: Vec<Command> = self.on_deadline(at).into_iter().collect();
        match action {
            HotkeyAction::Press { alone } => self.press(alone, at, &mut out),
            HotkeyAction::Release => self.release(at, &mut out),
            HotkeyAction::Interrupt => self.interrupt(&mut out),
            // Not a hold edge: a toggle binding, the CLI, or the priority
            // lane. Whatever hold was in flight is void.
            HotkeyAction::Toggle => {
                self.reset();
                out.push(Command::Toggle);
            }
            HotkeyAction::Start => {
                self.reset();
                out.push(Command::Start { pressed_at: at });
            }
            HotkeyAction::Stop => {
                self.reset();
                out.push(Command::Stop);
            }
            HotkeyAction::Cancel => {
                self.reset();
                out.push(Command::Cancel);
            }
        }
        out
    }

    fn press(&mut self, alone: bool, at: Instant, out: &mut Vec<Command>) {
        match self.phase {
            Phase::Idle => {
                let after_tap = self
                    .last_tap
                    .take()
                    .is_some_and(|tap| at.duration_since(tap) <= DOUBLE_TAP_WINDOW);
                if alone && !after_tap {
                    self.phase = Phase::Arming { pressed_at: at };
                } else {
                    self.phase = Phase::Holding {
                        pressed_at: at,
                        after_tap,
                    };
                    out.push(Command::Start { pressed_at: at });
                }
            }
            Phase::Locked { .. } => self.phase = Phase::Locked { pressing: true },
            // A press with no release before it: the release was lost.
            Phase::Arming { .. } | Phase::Holding { .. } => {}
        }
    }

    fn release(&mut self, at: Instant, out: &mut Vec<Command>) {
        match self.phase {
            Phase::Arming { pressed_at } => {
                self.phase = Phase::Idle;
                self.last_tap = Some(pressed_at);
            }
            Phase::Holding {
                pressed_at,
                after_tap,
            } => {
                let tapped = at.duration_since(pressed_at) < TAP_MAX;
                if tapped && after_tap {
                    self.phase = Phase::Locked { pressing: false };
                } else if tapped {
                    // Too short to hold speech; it may open a double tap.
                    self.phase = Phase::Idle;
                    self.last_tap = Some(pressed_at);
                    out.push(Command::Discard);
                } else {
                    self.phase = Phase::Idle;
                    out.push(Command::Stop);
                }
            }
            Phase::Locked { pressing: true } => {
                self.phase = Phase::Idle;
                out.push(Command::Stop);
            }
            Phase::Locked { pressing: false } | Phase::Idle => {}
        }
    }

    fn interrupt(&mut self, out: &mut Vec<Command>) {
        match self.phase {
            Phase::Arming { .. } => self.reset(),
            Phase::Holding { .. } => {
                self.reset();
                out.push(Command::Discard);
            }
            // A shortcut typed while dictating hands-free is not the stop tap.
            Phase::Locked { .. } => self.phase = Phase::Locked { pressing: false },
            Phase::Idle => {}
        }
    }
}

/// The key names the settings recorder accepts, read out of the frontend so
/// each backend's table can be held to them.
#[cfg(test)]
pub(crate) fn recorder_key_names() -> Vec<&'static str> {
    let source = include_str!("../../src/features/settings/components/hotkey-utils.ts");
    let (_, list) = source
        .split_once("const SUPPORTED_KEYS = new Set([")
        .expect("SUPPORTED_KEYS is gone from hotkey-utils.ts");
    let (list, _) = list.split_once("]);").expect("SUPPORTED_KEYS never closes");
    let names: Vec<_> = list
        .lines()
        .map(|line| line.trim().trim_end_matches(',').trim_matches('\''))
        .filter(|name| !name.is_empty())
        .collect();
    assert!(names.len() > 100, "parsed only {} names", names.len());
    names
}

// ─── The platform contract ───────────────────────────────────────────────────

/// A running OS hotkey listener, seen from the app side.
///
/// Deliberately tiny. A listener is started once and then never stopped — both
/// backends run for the process lifetime — so the only thing the app ever asks
/// of one afterwards is to re-target: apply a new binding or activation mode
/// without reopening the keyboards (Linux) or re-installing the hook
/// (Windows). Anything larger would be a contract only one platform could
/// honour.
pub trait HotkeyBackend: Send + Sync + 'static {
    /// Apply a new binding and activation mode in place.
    ///
    /// On an unrecognised key name the previous configuration must be kept and
    /// an error returned: a half-applied hotkey is worse than a stale one.
    fn update(&self, config: &HotkeyConfig, mode: ActivationMode) -> Result<(), String>;

    /// Short identifier for logs, e.g. `"evdev"` or `"win-hook"`.
    fn name(&self) -> &'static str;

    /// Whether this listener is still reading the keyboard.
    ///
    /// A backend whose listener has exited answers `false`, so the controller
    /// can drop it and re-register the plugin fallback instead of re-targeting
    /// something that can never fire again. Backends that cannot die on their
    /// own keep the default.
    fn is_live(&self) -> bool {
        true
    }
}

/// Start the listener this platform uses, if it has one.
///
/// `None` means no native listener exists here and the caller should fall back
/// to `tauri-plugin-global-shortcut` — which only ever reports a press, so it
/// cannot serve push-to-talk. Both real backends can.
pub fn start(
    config: &HotkeyConfig,
    mode: ActivationMode,
    sink: HotkeySink,
) -> Option<Arc<dyn HotkeyBackend>> {
    #[cfg(target_os = "linux")]
    {
        crate::hotkey_linux::start(config, mode, sink)
    }
    #[cfg(target_os = "windows")]
    {
        crate::hotkey_windows::start(config, mode, sink)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (config, mode, sink);
        None
    }
}

// ─── Controller ──────────────────────────────────────────────────────────────

/// The toggle-only `tauri-plugin-global-shortcut` binding, seen from here.
///
/// Implemented over the app handle in `lib.rs`. It exists as a trait so the
/// controller can retire the plugin the moment a native listener takes over —
/// leaving both bound means one keypress fires two toggles.
pub trait PluginHotkeys: Send + Sync + 'static {
    /// Bind toggle and cancel, replacing whatever pair was bound before.
    fn rebind(&self, config: &HotkeyConfig) -> Result<(), String>;

    /// Unbind everything this app registered with the plugin.
    fn clear(&self);
}

type Starter = Box<
    dyn Fn(&HotkeyConfig, ActivationMode, HotkeySink) -> Option<Arc<dyn HotkeyBackend>>
        + Send
        + Sync,
>;

/// Whichever hotkey listener is live, and the way back to a working one.
///
/// A native backend is not guaranteed to exist at startup: `start` also returns
/// `None` when the configured key name does not resolve, which leaves the
/// plugin holding a binding the user is about to repair. So `update` is not a
/// simple delegation — it starts the native listener late when one becomes
/// startable, and otherwise re-registers the plugin. Without that, a binding
/// fixed in the UI would not take effect until the next launch.
pub struct HotkeyController {
    state: std::sync::Mutex<ControllerState>,
    plugin: Box<dyn PluginHotkeys>,
    starter: Starter,
}

struct ControllerState {
    native: Option<Arc<dyn HotkeyBackend>>,
    /// Kept for a late start. Holding a clone also keeps the intent channel
    /// open, so the consumer task survives a startup with no native listener.
    sink: HotkeySink,
}

impl HotkeyController {
    pub fn new(
        native: Option<Arc<dyn HotkeyBackend>>,
        sink: HotkeySink,
        plugin: Box<dyn PluginHotkeys>,
    ) -> Self {
        Self::with_starter(native, sink, plugin, Box::new(start))
    }

    fn with_starter(
        native: Option<Arc<dyn HotkeyBackend>>,
        sink: HotkeySink,
        plugin: Box<dyn PluginHotkeys>,
        starter: Starter,
    ) -> Self {
        Self {
            state: std::sync::Mutex::new(ControllerState { native, sink }),
            plugin,
            starter,
        }
    }

    /// Forget a native listener that has stopped reading the keyboard.
    ///
    /// Leaving it in place makes `update` re-target a dead backend and report
    /// success, so the UI keeps showing a hotkey that can never fire. Dropping
    /// it lets the callers fall through to a fresh start, then the plugin.
    fn retire_dead_native(state: &mut ControllerState) {
        if let Some(native) = state.native.as_ref()
            && !native.is_live()
        {
            warn!(
                backend = native.name(),
                "native hotkey listener has stopped; falling back"
            );
            state.native = None;
        }
    }

    /// Apply a new binding and activation mode to whatever is listening.
    pub fn update(&self, config: &HotkeyConfig, mode: ActivationMode) -> Result<(), String> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Self::retire_dead_native(&mut state);

        if let Some(native) = state.native.as_ref() {
            return native.update(config, mode);
        }

        if let Some(backend) = (self.starter)(config, mode, state.sink.clone()) {
            info!(
                backend = backend.name(),
                "native hotkey listener started from a settings save"
            );
            self.plugin.clear();
            state.native = Some(backend);
            return Ok(());
        }

        self.plugin.rebind(config)
    }

    /// Publish an action as if a hotkey had produced it.
    pub fn emit(&self, action: HotkeyAction) {
        self.sink().emit(action);
    }

    /// See [`HotkeySink::set_paused`].
    pub fn set_paused(&self, paused: bool) {
        self.sink().set_paused(paused);
    }

    fn sink(&self) -> HotkeySink {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sink.clone()
    }

    /// Whether push-to-talk works right now.
    ///
    /// Only a native listener reports key releases. Without one the plugin
    /// fallback is in charge, and it treats `ActivationMode::Hold` as a toggle.
    pub fn hold_available(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Self::retire_dead_native(&mut state);
        state.native.is_some()
    }

    /// Try to start the native listener now, if one is not already running.
    ///
    /// For the case where the *environment* changed rather than the config:
    /// installing the udev rule lets the evdev listener read keyboards it could
    /// not before, and nothing in [`update`](Self::update)'s path would run
    /// until the user happened to save a setting. Returns whether a native
    /// listener is live afterwards.
    ///
    /// Only the uinput permission grant calls this, and that is Linux-only.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub fn retry_native(&self, config: &HotkeyConfig, mode: ActivationMode) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Self::retire_dead_native(&mut state);
        if state.native.is_some() {
            return true;
        }
        match (self.starter)(config, mode, state.sink.clone()) {
            Some(backend) => {
                info!(
                    backend = backend.name(),
                    "native hotkey listener started after a permission grant"
                );
                self.plugin.clear();
                state.native = Some(backend);
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_second_launch_maps_its_flag_to_an_action() {
        let cases = [
            ("--start", HotkeyAction::Start),
            ("--stop", HotkeyAction::Stop),
            ("--toggle", HotkeyAction::Toggle),
        ];
        for (flag, action) in cases {
            assert_eq!(cli_action(&args(&["lune-voice", flag])), Some(action));
        }
    }

    /// A plain relaunch only focuses the window; the program name itself is
    /// never read as a flag.
    #[test]
    fn a_launch_without_a_command_is_not_an_action() {
        assert_eq!(cli_action(&args(&["lune-voice"])), None);
        assert_eq!(cli_action(&args(&["--toggle"])), None);
        assert_eq!(cli_action(&args(&["lune-voice", "--version"])), None);
    }

    /// While a binding is being recorded the old one must not start a
    /// dictation, but a stop still has to end one already running.
    #[test]
    fn a_pause_drops_starts_but_lets_stops_through() {
        let (sink, mut intents) = intent_channel();
        sink.set_paused(true);
        sink.emit(HotkeyAction::Start);
        sink.emit(HotkeyAction::Toggle);
        sink.emit(HotkeyAction::Stop);
        assert_eq!(intents.try_action(), Some(HotkeyAction::Stop));
        assert!(intents.try_action().is_none());

        sink.set_paused(false);
        sink.emit(HotkeyAction::Start);
        assert_eq!(intents.try_action(), Some(HotkeyAction::Start));
    }

    // ── Hold gestures ───────────────────────────────────────────────────────

    const ALONE: HotkeyAction = HotkeyAction::Press { alone: true };
    const COMBO: HotkeyAction = HotkeyAction::Press { alone: false };

    /// Feeds a gesture events at millisecond offsets from one fixed origin.
    struct Timeline {
        gesture: HoldGesture,
        origin: Instant,
    }

    impl Timeline {
        fn new() -> Self {
            Self {
                gesture: HoldGesture::default(),
                origin: Instant::now(),
            }
        }

        fn at(&self, ms: u64) -> Instant {
            self.origin + Duration::from_millis(ms)
        }

        fn feed(&mut self, ms: u64, action: HotkeyAction) -> Vec<Command> {
            self.gesture.on_event(action, self.at(ms))
        }

        fn started(&self, ms: u64) -> Command {
            Command::Start {
                pressed_at: self.at(ms),
            }
        }
    }

    /// The case the arm delay exists for: Ctrl+Shift+Space typed with a
    /// Ctrl+Shift binding must not flash a dictation.
    #[test]
    fn a_shortcut_on_a_modifier_binding_starts_nothing() {
        let mut t = Timeline::new();
        assert!(t.feed(0, ALONE).is_empty());
        assert!(t.feed(80, HotkeyAction::Interrupt).is_empty());
        assert_eq!(t.gesture.deadline(), None);
        assert!(t.feed(150, HotkeyAction::Release).is_empty());
    }

    #[test]
    fn a_modifier_held_alone_starts_after_the_delay_and_stops_on_release() {
        let mut t = Timeline::new();
        assert!(t.feed(0, ALONE).is_empty());
        assert_eq!(t.gesture.deadline(), Some(t.at(200)));
        assert_eq!(t.gesture.on_deadline(t.at(199)), None);
        assert_eq!(t.gesture.on_deadline(t.at(200)), Some(t.started(0)));
        assert_eq!(t.feed(900, HotkeyAction::Release), [Command::Stop]);
    }

    /// The consumer can be seconds behind. The stamps decide, not the moment
    /// the events are read.
    #[test]
    fn events_read_late_are_judged_by_their_own_time() {
        let mut t = Timeline::new();
        t.feed(0, ALONE);
        // Never polled in between: the release alone shows the hold armed.
        assert_eq!(
            t.feed(900, HotkeyAction::Release),
            [t.started(0), Command::Stop]
        );

        t.feed(2000, ALONE);
        assert_eq!(
            t.feed(2600, HotkeyAction::Interrupt),
            [t.started(2000), Command::Discard]
        );
    }

    #[test]
    fn a_key_joining_a_started_hold_cancels_it() {
        let mut t = Timeline::new();
        t.feed(0, ALONE);
        t.gesture.on_deadline(t.at(200));
        assert_eq!(t.feed(700, HotkeyAction::Interrupt), [Command::Discard]);
        // The platform sends no release for an interrupted hold; a stray one
        // must not stop anything.
        assert!(t.feed(800, HotkeyAction::Release).is_empty());
    }

    #[test]
    fn a_combo_starts_at_once_and_stops_on_release() {
        let mut t = Timeline::new();
        assert_eq!(t.feed(0, COMBO), [t.started(0)]);
        assert_eq!(t.feed(600, HotkeyAction::Release), [Command::Stop]);
    }

    #[test]
    fn a_double_tap_locks_and_a_third_tap_stops() {
        for press in [ALONE, COMBO] {
            let mut t = Timeline::new();
            t.feed(0, press);
            t.feed(90, HotkeyAction::Release);
            assert_eq!(t.feed(250, press), [t.started(250)], "{press:?}");
            assert!(t.feed(330, HotkeyAction::Release).is_empty(), "{press:?}");
            assert!(t.gesture.is_locked());

            assert!(t.feed(5000, press).is_empty(), "{press:?}");
            assert_eq!(t.feed(5080, HotkeyAction::Release), [Command::Stop]);
            assert!(!t.gesture.is_locked());
        }
    }

    /// A tap of a combo already started a dictation; too short to hold speech,
    /// it is discarded rather than transcribed.
    #[test]
    fn a_lone_tap_of_a_combo_is_cancelled() {
        let mut t = Timeline::new();
        assert_eq!(t.feed(0, COMBO), [t.started(0)]);
        assert_eq!(t.feed(120, HotkeyAction::Release), [Command::Discard]);
    }

    /// Let go too early, then press again and hold: that is a hold, and its
    /// release has to stop it.
    #[test]
    fn a_tap_then_a_long_hold_is_not_a_lock() {
        let mut t = Timeline::new();
        t.feed(0, ALONE);
        t.feed(90, HotkeyAction::Release);
        assert_eq!(t.feed(300, ALONE), [t.started(300)]);
        assert_eq!(t.feed(2000, HotkeyAction::Release), [Command::Stop]);
        assert!(!t.gesture.is_locked());
    }

    #[test]
    fn two_taps_too_far_apart_do_not_lock() {
        let mut t = Timeline::new();
        t.feed(0, ALONE);
        t.feed(90, HotkeyAction::Release);
        assert!(t.feed(700, ALONE).is_empty(), "arms again instead");
        assert_eq!(t.gesture.deadline(), Some(t.at(900)));
    }

    /// Ctrl+Super+Left while dictating hands-free on a Ctrl+Super binding is a
    /// shortcut, not the stop tap.
    #[test]
    fn a_shortcut_while_locked_does_not_stop() {
        let mut t = Timeline::new();
        t.feed(0, ALONE);
        t.feed(90, HotkeyAction::Release);
        t.feed(250, ALONE);
        t.feed(330, HotkeyAction::Release);

        assert!(t.feed(4000, ALONE).is_empty());
        assert!(t.feed(4050, HotkeyAction::Interrupt).is_empty());
        assert!(t.feed(4200, HotkeyAction::Release).is_empty());
        assert!(t.gesture.is_locked());
    }

    #[test]
    fn a_command_from_elsewhere_passes_through_and_voids_the_hold() {
        let mut t = Timeline::new();
        t.feed(0, ALONE);
        assert_eq!(t.feed(50, HotkeyAction::Toggle), [Command::Toggle]);
        assert_eq!(t.gesture.deadline(), None);

        assert_eq!(t.feed(100, HotkeyAction::Start), [t.started(100)]);
        assert_eq!(t.feed(200, HotkeyAction::Stop), [Command::Stop]);
        assert_eq!(t.feed(300, HotkeyAction::Cancel), [Command::Cancel]);
    }

    /// A lost interrupt would leave a hold with no release to end it.
    #[tokio::test]
    async fn hold_edges_that_end_a_dictation_survive_a_full_queue() {
        let (sink, mut intents) = saturated();
        sink.emit(HotkeyAction::Release);
        assert_eq!(intents.recv_action().await, Some(HotkeyAction::Stop));

        let (sink, mut intents) = saturated();
        sink.emit(HotkeyAction::Interrupt);
        assert_eq!(intents.recv_action().await, Some(HotkeyAction::Cancel));
    }

    /// Fill the channel without consuming anything, leaving the sink in the
    /// state that used to freeze the keyboard.
    fn saturated() -> (HotkeySink, HotkeyIntents) {
        let (sink, intents) = intent_channel();
        for _ in 0..INTENT_CAPACITY {
            sink.emit(HotkeyAction::Toggle);
        }
        (sink, intents)
    }

    /// The defect this channel exists to prevent: on Windows the listener
    /// thread sits in every keystroke's delivery path, so a send that waits on
    /// the runtime freezes the user's keyboard system-wide. If `emit` ever waits
    /// again, this test stops finishing — hence the timeout, which turns a
    /// hang into a failure instead of a stuck CI job.
    #[tokio::test]
    async fn emit_returns_while_the_queue_is_full() {
        let (sink, _intents) = saturated();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::task::spawn_blocking(move || {
                for _ in 0..1000 {
                    sink.emit(HotkeyAction::Toggle);
                    sink.emit(HotkeyAction::Start);
                }
            })
            .await
            .expect("emit must never block the listener thread");
        })
        .await
        .expect("emit blocked on a full queue");
    }

    #[tokio::test]
    async fn a_dropped_start_costs_only_that_press() {
        let (sink, mut intents) = saturated();
        sink.emit(HotkeyAction::Start);
        // Nothing was promoted, so the queue still holds only what fit.
        for _ in 0..INTENT_CAPACITY {
            assert!(matches!(
                intents.recv_action().await,
                Some(HotkeyAction::Toggle)
            ));
        }
        assert!(
            intents.try_action().is_none(),
            "the Start was shed, not kept"
        );
    }

    /// Losing a stop leaves the microphone open on a session the user believes
    /// they closed, so it must survive a full queue.
    #[tokio::test]
    async fn a_stop_survives_a_full_queue_and_preempts_it() {
        let (sink, mut intents) = saturated();
        sink.emit(HotkeyAction::Stop);

        assert!(
            matches!(intents.recv_action().await, Some(HotkeyAction::Stop)),
            "the stop must arrive before the backlog it was pressed after"
        );
        assert!(
            intents.try_action().is_none(),
            "intents older than the stop must not replay and restart it"
        );
    }

    #[tokio::test]
    async fn cancel_wins_over_stop_when_both_overflow() {
        let (sink, mut intents) = saturated();
        sink.emit(HotkeyAction::Stop);
        sink.emit(HotkeyAction::Cancel);
        assert!(matches!(
            intents.recv_action().await,
            Some(HotkeyAction::Cancel)
        ));

        // Order of arrival must not change the answer.
        let (sink, mut intents) = saturated();
        sink.emit(HotkeyAction::Cancel);
        sink.emit(HotkeyAction::Stop);
        assert!(matches!(
            intents.recv_action().await,
            Some(HotkeyAction::Cancel)
        ));
    }

    #[tokio::test]
    async fn an_uncontended_channel_is_plain_fifo() {
        let (sink, mut intents) = intent_channel();
        sink.emit(HotkeyAction::Start);
        sink.emit(HotkeyAction::Toggle);
        sink.emit(HotkeyAction::Stop);
        assert!(matches!(
            intents.recv_action().await,
            Some(HotkeyAction::Start)
        ));
        assert!(matches!(
            intents.recv_action().await,
            Some(HotkeyAction::Toggle)
        ));
        assert!(matches!(
            intents.recv_action().await,
            Some(HotkeyAction::Stop)
        ));
    }

    #[tokio::test]
    async fn recv_ends_when_the_listener_is_gone() {
        let (sink, mut intents) = intent_channel();
        sink.emit(HotkeyAction::Start);
        drop(sink);
        assert!(matches!(
            intents.recv_action().await,
            Some(HotkeyAction::Start)
        ));
        assert!(intents.recv_action().await.is_none());
    }

    // ── Controller ──────────────────────────────────────────────────────────

    use std::sync::atomic::{AtomicBool, AtomicUsize};

    fn combo(key: &str) -> lune_core::config::KeyCombo {
        lune_core::config::KeyCombo {
            key: key.to_string(),
            modifiers: Vec::new(),
        }
    }

    fn config(key: &str) -> HotkeyConfig {
        HotkeyConfig {
            toggle_dictation: combo(key),
            cancel_dictation: combo("escape"),
        }
    }

    #[derive(Default)]
    struct FakeBackend {
        updates: AtomicUsize,
        reject: bool,
        dead: AtomicBool,
    }

    impl HotkeyBackend for FakeBackend {
        fn update(&self, _config: &HotkeyConfig, _mode: ActivationMode) -> Result<(), String> {
            self.updates.fetch_add(1, Ordering::SeqCst);
            if self.reject {
                return Err("unknown key".into());
            }
            Ok(())
        }
        fn name(&self) -> &'static str {
            "fake"
        }
        fn is_live(&self) -> bool {
            !self.dead.load(Ordering::SeqCst)
        }
    }

    #[derive(Default)]
    struct FakePlugin {
        rebinds: AtomicUsize,
        clears: AtomicUsize,
    }

    impl PluginHotkeys for Arc<FakePlugin> {
        fn rebind(&self, _config: &HotkeyConfig) -> Result<(), String> {
            self.rebinds.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn clear(&self) {
            self.clears.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Number of times the injected starter was asked to start a listener.
    type Starts = Arc<AtomicUsize>;

    fn controller(
        native: Option<Arc<dyn HotkeyBackend>>,
        started_by_retry: Option<Arc<dyn HotkeyBackend>>,
    ) -> (HotkeyController, Arc<FakePlugin>, Starts) {
        let (sink, _intents) = intent_channel();
        // The receiver is dropped here; nothing in these tests reads intents,
        // and the controller never sends.
        let plugin = Arc::new(FakePlugin::default());
        let starts: Starts = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&starts);
        let controller = HotkeyController::with_starter(
            native,
            sink,
            Box::new(Arc::clone(&plugin)),
            Box::new(move |_c, _m, _s| {
                seen.fetch_add(1, Ordering::SeqCst);
                started_by_retry.clone()
            }),
        );
        (controller, plugin, starts)
    }

    #[test]
    fn a_live_native_listener_is_retargeted_in_place() {
        let backend = Arc::new(FakeBackend::default());
        let (controller, plugin, starts) = controller(Some(backend.clone()), None);

        assert!(
            controller
                .update(&config("f9"), ActivationMode::Toggle)
                .is_ok()
        );
        assert_eq!(backend.updates.load(Ordering::SeqCst), 1);
        assert_eq!(starts.load(Ordering::SeqCst), 0, "no restart was needed");
        assert_eq!(plugin.rebinds.load(Ordering::SeqCst), 0);
    }

    /// A listener that has stopped — its uinput sink went away after a
    /// suspend, say — must not keep absorbing updates. The user gets the
    /// toggle-only plugin back instead of a hotkey that silently never fires.
    #[test]
    fn a_stopped_native_listener_is_retired_and_the_plugin_takes_over() {
        let backend = Arc::new(FakeBackend::default());
        let (controller, plugin, starts) = controller(Some(backend.clone()), None);
        backend.dead.store(true, Ordering::SeqCst);

        assert!(
            controller
                .update(&config("f9"), ActivationMode::Toggle)
                .is_ok()
        );
        assert_eq!(
            backend.updates.load(Ordering::SeqCst),
            0,
            "a dead listener must not be re-targeted"
        );
        assert_eq!(starts.load(Ordering::SeqCst), 1, "a restart was attempted");
        assert_eq!(
            plugin.rebinds.load(Ordering::SeqCst),
            1,
            "the plugin fallback must be re-registered"
        );
    }

    /// The same retirement lets a permission grant restart a dead listener,
    /// rather than reporting the stale one as already live.
    #[test]
    fn retry_native_restarts_a_stopped_listener() {
        let dead = Arc::new(FakeBackend::default());
        dead.dead.store(true, Ordering::SeqCst);
        let started = Arc::new(FakeBackend::default());
        let (controller, _plugin, starts) = controller(Some(dead), Some(started));

        assert!(controller.retry_native(&config("f9"), ActivationMode::Hold));
        assert_eq!(starts.load(Ordering::SeqCst), 1);
    }

    /// Hold needs a release event, which only a native listener reports. The
    /// settings page reads this to warn that the plugin fallback toggles.
    #[test]
    fn hold_is_available_only_while_a_native_listener_is_live() {
        let (without, _plugin, _starts) = controller(None, None);
        assert!(!without.hold_available());

        let backend = Arc::new(FakeBackend::default());
        let (with, _plugin, _starts) = controller(Some(backend.clone()), None);
        assert!(with.hold_available());

        backend.dead.store(true, Ordering::SeqCst);
        assert!(
            !with.hold_available(),
            "a stopped listener cannot report a release"
        );
    }

    /// The repair path: a key name that did not resolve at startup left the
    /// plugin in charge, and the user has just fixed it in the UI.
    #[test]
    fn a_repaired_binding_starts_the_native_listener_and_retires_the_plugin() {
        let started = Arc::new(FakeBackend::default());
        let (controller, plugin, starts) = controller(None, Some(started.clone()));

        assert!(
            controller
                .update(&config("f9"), ActivationMode::Hold)
                .is_ok()
        );
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        assert_eq!(
            plugin.clears.load(Ordering::SeqCst),
            1,
            "the plugin binding must go, or both fire on one press"
        );
        assert_eq!(plugin.rebinds.load(Ordering::SeqCst), 0);

        // Now adopted: a second save re-targets it rather than starting again.
        assert!(
            controller
                .update(&config("f10"), ActivationMode::Hold)
                .is_ok()
        );
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        assert_eq!(started.updates.load(Ordering::SeqCst), 1);
    }

    /// No native backend on this platform, or the new binding is broken too:
    /// the plugin must still pick up the change instead of staying stale.
    #[test]
    fn without_a_native_listener_the_plugin_binding_is_re_registered() {
        let (controller, plugin, starts) = controller(None, None);

        assert!(
            controller
                .update(&config("f9"), ActivationMode::Toggle)
                .is_ok()
        );
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        assert_eq!(plugin.rebinds.load(Ordering::SeqCst), 1);
        assert_eq!(plugin.clears.load(Ordering::SeqCst), 0);
    }

    /// Granting `/dev/uinput` access changes the environment, not the
    /// config, so nothing in `update`'s path would ever run. Without a retry
    /// hook the user grants access, sees "granted", and still has no hotkey
    /// until they restart or happen to save a setting.
    #[test]
    fn a_permission_grant_can_start_the_native_listener() {
        let started = Arc::new(FakeBackend::default());
        let (controller, plugin, starts) = controller(None, Some(started.clone()));

        assert!(controller.retry_native(&config("f9"), ActivationMode::Hold));
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        assert_eq!(plugin.clears.load(Ordering::SeqCst), 1);

        // Already adopted: a second grant must not start a second listener.
        assert!(controller.retry_native(&config("f9"), ActivationMode::Hold));
        assert_eq!(starts.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_grant_that_does_not_help_leaves_the_plugin_in_charge() {
        let (controller, plugin, starts) = controller(None, None);

        assert!(!controller.retry_native(&config("f9"), ActivationMode::Toggle));
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        assert_eq!(plugin.clears.load(Ordering::SeqCst), 0);
    }

    /// A backend that refuses the new binding keeps the old one, and the
    /// rejection has to reach the caller rather than being papered over with a
    /// plugin registration on top of a live native listener.
    #[test]
    fn a_rejected_binding_surfaces_and_does_not_fall_back() {
        let backend = Arc::new(FakeBackend {
            reject: true,
            ..Default::default()
        });
        let (controller, plugin, _) = controller(Some(backend.clone()), None);

        assert!(
            controller
                .update(&config("nonsense"), ActivationMode::Toggle)
                .is_err()
        );
        assert_eq!(plugin.rebinds.load(Ordering::SeqCst), 0);
    }
}
