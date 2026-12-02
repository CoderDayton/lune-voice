// SPDX-License-Identifier: GPL-3.0-or-later

//! Linux-only global hotkey detection via evdev.
//!
//! Reads physical keyboards alongside the compositor, without grabbing them:
//! every key, the hotkey included, still reaches apps straight from the
//! kernel. Works on X11 and Wayland.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock, mpsc as std_mpsc};
use std::time::Duration;

use evdev::{AttributeSet, Device, EventType, InputEvent, KeyCode, RelativeAxisCode};
use tracing::{debug, info, warn};

use lune_core::config::{ActivationMode, HotkeyConfig, Modifier};

use crate::hotkey::{HotkeyAction, HotkeyBackend, HotkeySink};

/// Live-updatable hotkey configuration shared between the settings-save
/// path and the evdev listener thread. The listener polls `generation` per
/// key event (a single atomic load) and re-reads the snapshot only when it
/// changed, so every hotkey setting — trigger key, modifiers, cancel key,
/// activation mode — applies immediately without restarting the listener.
pub struct LiveHotkeyConfig {
    inner: RwLock<HotkeySnapshot>,
    generation: AtomicU64,
    /// Cleared when the listener thread exits, so the controller can stop
    /// re-targeting a backend that no longer reads the keyboard.
    alive: Arc<AtomicBool>,
}

#[derive(Clone)]
struct HotkeySnapshot {
    main: Binding,
    cancel: Binding,
    mode: ActivationMode,
}

/// A trigger key and the exact modifiers that must be held with it.
#[derive(Clone)]
struct Binding {
    trigger: KeyCode,
    mods: Vec<Modifier>,
}

impl Binding {
    /// A binding made only of modifiers, like `RightAlt` or `Ctrl+LeftSuper`.
    fn is_modifier_only(&self) -> bool {
        is_modifier_key(self.trigger)
    }

    /// Whether `code` is one of the keys this binding is made of.
    fn names(&self, code: KeyCode) -> bool {
        code == self.trigger
            || self.mods.iter().any(|m| {
                let (l, r) = modifier_keycodes(*m);
                code == l || code == r
            })
    }
}

impl HotkeySnapshot {
    fn from_config(config: &HotkeyConfig, mode: ActivationMode) -> Option<Self> {
        let main_trigger = key_name_to_code(&config.toggle_dictation.key)?;
        let cancel_trigger = key_name_to_code(&config.cancel_dictation.key).unwrap_or_else(|| {
            warn!(
                key = %config.cancel_dictation.key,
                "unknown cancel hotkey key; cancel hotkey disabled"
            );
            KeyCode::KEY_RESERVED
        });
        Some(Self {
            main: Binding {
                trigger: main_trigger,
                mods: config.toggle_dictation.modifiers.clone(),
            },
            cancel: Binding {
                trigger: cancel_trigger,
                mods: config.cancel_dictation.modifiers.clone(),
            },
            mode,
        })
    }
}

impl LiveHotkeyConfig {
    /// Returns `None` when the trigger key name is unknown.
    pub fn new(config: &HotkeyConfig, mode: ActivationMode) -> Option<Self> {
        Some(Self {
            inner: RwLock::new(HotkeySnapshot::from_config(config, mode)?),
            generation: AtomicU64::new(0),
            alive: Arc::new(AtomicBool::new(true)),
        })
    }

    /// Swap in a new configuration. On an unknown trigger key the previous
    /// config is kept and an error returned — a half-applied hotkey is worse
    /// than a stale one.
    pub fn update(&self, config: &HotkeyConfig, mode: ActivationMode) -> Result<(), String> {
        let snap = HotkeySnapshot::from_config(config, mode)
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

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn snapshot(&self) -> HotkeySnapshot {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl HotkeyBackend for LiveHotkeyConfig {
    fn update(&self, config: &HotkeyConfig, mode: ActivationMode) -> Result<(), String> {
        LiveHotkeyConfig::update(self, config, mode)
    }

    fn name(&self) -> &'static str {
        "evdev"
    }

    fn is_live(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }
}

/// Start the evdev listener. The `hotkey::start` entry point for Linux.
///
/// The listener thread runs for the process lifetime, so its join handle is
/// deliberately dropped: there is no shutdown path that could use it, and the
/// listener must outlive every caller.
pub fn start(
    config: &HotkeyConfig,
    mode: ActivationMode,
    sink: HotkeySink,
) -> Option<Arc<dyn HotkeyBackend>> {
    let live = Arc::new(LiveHotkeyConfig::new(config, mode)?);
    spawn(Arc::clone(&live), sink)?;
    Some(live)
}

/// How long to wait for the listener to say whether it opened any keyboards.
///
/// Enumeration is a directory read and a few ioctls, so this is far more than
/// it needs. Being wrong costs one launch falling back to the toggle-only
/// plugin, which the next settings save repairs.
const LISTENER_READY_TIMEOUT: Duration = Duration::from_secs(2);

/// Spawn the evdev hotkey listener on a background OS thread.
///
/// Returns `None` if the hotkey config references unknown key names or no
/// keyboards are accessible.
///
/// Waits for the listener to confirm it has devices rather than reporting
/// success the moment the thread exists. A thread that spawns and then finds
/// nothing it may read — the usual AppImage/tarball case before a reboot — would
/// otherwise be indistinguishable from a working one: the caller skips the
/// global-shortcut fallback, `HotkeyController::update` re-targets a listener
/// that is not there and returns `Ok(())`, and every UI affordance reports a
/// hotkey that can never fire.
fn spawn(live: Arc<LiveHotkeyConfig>, sink: HotkeySink) -> Option<std::thread::JoinHandle<()>> {
    let (ready_tx, ready_rx) = std_mpsc::sync_channel::<bool>(1);
    let alive = Arc::clone(&live.alive);
    let handle = std::thread::Builder::new()
        .name("hotkey-evdev".into())
        .spawn(move || {
            run_listener(live, sink, ready_tx);
            // However the loop ended — a dead sink, no devices — this backend
            // no longer reads the keyboard, and the controller has to know.
            alive.store(false, Ordering::Release);
            warn!("evdev hotkey listener stopped");
        })
        .map_err(|e| warn!(error = %e, "failed to spawn hotkey listener thread"))
        .ok()?;

    match ready_rx.recv_timeout(LISTENER_READY_TIMEOUT) {
        Ok(true) => Some(handle),
        Ok(false) => {
            warn!("evdev listener found no readable keyboard; falling back to global shortcuts");
            None
        }
        Err(std_mpsc::RecvTimeoutError::Disconnected) => {
            warn!(
                "evdev listener thread ended before reporting readiness; falling back to global shortcuts"
            );
            None
        }
        // Still enumerating. Failing here would add the global-shortcut fallback
        // beside a listener about to read every keyboard, so one press fires
        // twice. A slow enumeration is the lesser problem, so adopt it.
        Err(std_mpsc::RecvTimeoutError::Timeout) => {
            warn!(
                timeout_s = LISTENER_READY_TIMEOUT.as_secs(),
                "evdev listener is still enumerating; adopting it rather than racing a fallback"
            );
            Some(handle)
        }
    }
}

// ─── Listener core ───────────────────────────────────────────────────────────

/// How long the listener waits for a key event before counting an idle tick.
/// The sweep and the rescan are paced in these ticks.
const IDLE_TICK: Duration = Duration::from_millis(90);

/// Idle ticks between kernel-truth sweeps — roughly half a second of quiet.
const SWEEP_EVERY: u32 = 5;

/// Idle ticks that must pass before the listener looks for new keyboards —
/// roughly two seconds. It also rate-limits respawning: a node that dies the
/// moment it is opened can cost at most one reader thread per interval.
const RESCAN_COOLDOWN_TICKS: u32 = 22;

/// What a reader thread can tell the listener.
enum DeviceEvent {
    Input(InputEvent),
    /// This node is no longer being read. The listener drops it so a rescan
    /// will read it again if it comes back — without this a keyboard that
    /// sleeps, or a receiver that re-enumerates, is ignored until restart.
    Gone(PathBuf),
}

/// Everything the listener loop needs from the OS.
struct ListenerIo {
    /// Nodes that currently have a reader thread.
    watched: std::collections::HashSet<PathBuf>,
    /// Second handles on the watched nodes. They are never read
    /// from — they exist only to answer `EVIOCGKEY`, the kernel's record of
    /// which keys are physically held. That is the one source of truth the
    /// event stream cannot lie about, and `sweep` repairs drift against it.
    probes: Vec<(PathBuf, Device)>,
    /// Kept alive by the listener so the channel outlives every reader: with
    /// no keyboard attached the loop must keep ticking, not exit.
    tx: std_mpsc::Sender<DeviceEvent>,
    rx: std_mpsc::Receiver<DeviceEvent>,
}

fn open_devices() -> Option<ListenerIo> {
    let (tx, rx) = std_mpsc::channel::<DeviceEvent>();
    let mut io = ListenerIo {
        watched: std::collections::HashSet::new(),
        probes: Vec::new(),
        tx,
        rx,
    };
    if attach_new_devices(&mut io) == 0 {
        if !input_rule_active() {
            return None;
        }
        // A Bluetooth keyboard that pairs later, or one plugged in after
        // launch, is picked up by the rescan.
        warn!("no accessible input devices found; waiting for one to appear");
    }
    Some(io)
}

/// Whether the udev rule that lets this user read keyboards is in effect.
///
/// With no keyboard attached there is nothing to try reading, so this checks
/// the other half of the same rule: write access to `/dev/uinput`. Opening it
/// creates no device.
fn input_rule_active() -> bool {
    std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/uinput")
        .is_ok()
}

/// Start a reader for every input device that has none yet. Returns how many were
/// added. Used for the initial attach and for every rescan, so a keyboard
/// present at launch and one plugged in later take the same path.
fn attach_new_devices(io: &mut ListenerIo) -> usize {
    let mut added = 0;
    for (path, dev) in enumerate_inputs() {
        if !io.watched.insert(path.clone()) {
            continue;
        }
        open_probe(io, &path);
        let name = dev.name().unwrap_or("unknown").to_string();
        let tx = io.tx.clone();
        let reader_path = path.clone();
        match std::thread::Builder::new()
            .name(format!("evdev-{name}"))
            .spawn(move || read_device(reader_path, dev, tx))
        {
            Ok(_) => added += 1,
            Err(e) => {
                warn!(error = %e, device = %name, "failed to spawn evdev reader thread");
                io.watched.remove(&path);
                io.probes.retain(|(p, _)| p != &path);
            }
        }
    }
    if added > 0 {
        info!(added, watched = io.watched.len(), "input devices attached");
    }
    added
}

/// Open the second handle a node needs to answer `EVIOCGKEY`.
///
/// Worth reporting when it fails: without one, `physical_keys` has no truth to
/// compare against and the sweep stands down entirely, so the drift repair is
/// off until the handle opens.
fn open_probe(io: &mut ListenerIo, path: &PathBuf) {
    match Device::open(path) {
        Ok(probe) => io.probes.push((path.clone(), probe)),
        Err(e) => warn!(
            path = %path.display(),
            error = %e,
            "no probe handle for this keyboard; drift repair is off until it opens"
        ),
    }
}

/// Retry the probe handles that never opened. The reader can win the race with
/// udev's ACL on a freshly plugged keyboard, leaving a watched node with no
/// probe; the node is already in `watched`, so only this reopens it — otherwise
/// the sweep stays disabled until the device is physically reconnected.
fn retry_missing_probes(io: &mut ListenerIo) {
    let missing: Vec<PathBuf> = io
        .watched
        .iter()
        .filter(|path| !io.probes.iter().any(|(probed, _)| probed == *path))
        .cloned()
        .collect();
    for path in missing {
        open_probe(io, &path);
    }
}

/// Whether to go looking for keyboards again.
///
/// Never more often than the cooldown, and then only when something actually
/// changed: a reader thread reported its device gone, or the set of nodes in
/// `/dev/input` moved. A device removed and re-added under the same node name
/// leaves the directory looking identical, which is why the dead reader is a
/// signal in its own right.
fn rescan_due(ticks_since_rescan: u32, reader_lost: bool, nodes_changed: bool) -> bool {
    ticks_since_rescan >= RESCAN_COOLDOWN_TICKS && (reader_lost || nodes_changed)
}

/// A cheap fingerprint of `/dev/input`: the sorted event-node names. Comparing
/// it costs one directory read, against re-opening and interrogating every
/// device, and it changes exactly when a node appears or disappears.
fn input_node_signature() -> Vec<String> {
    let Ok(entries) = std::fs::read_dir("/dev/input") else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("event"))
        .collect();
    names.sort_unstable();
    names
}

fn run_listener(live: Arc<LiveHotkeyConfig>, sink: HotkeySink, ready: std_mpsc::SyncSender<bool>) {
    let mut io = match open_devices() {
        Some(io) => {
            let _ = ready.send(true);
            io
        }
        None => {
            let _ = ready.send(false);
            return;
        }
    };

    let mut config_gen = live.generation();
    let mut snap = live.snapshot();

    let mut state = HotkeyState::new(snap.main.clone(), snap.cancel.clone());

    let mut idle_ticks: u32 = 0;
    let mut ticks_since_rescan: u32 = 0;
    let mut reader_lost = false;
    let mut sweep_soon = false;
    let mut node_sig = input_node_signature();

    loop {
        let raw = match io.rx.recv_timeout(IDLE_TICK) {
            Ok(DeviceEvent::Input(raw)) => {
                idle_ticks = 0;
                raw
            }
            Ok(DeviceEvent::Gone(path)) => {
                info!(path = %path.display(), "input device detached");
                io.watched.remove(&path);
                io.probes.retain(|(p, _)| p != &path);
                // Whatever it was holding will never send a release, and its
                // probe can no longer vouch for anything. Sweep at the next
                // opportunity rather than waiting out the usual interval.
                sweep_soon = true;
                reader_lost = true;
                continue;
            }
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                idle_ticks += 1;
                ticks_since_rescan = ticks_since_rescan.saturating_add(1);

                let due = sweep_soon || idle_ticks >= SWEEP_EVERY;
                if due {
                    idle_ticks = 0;
                    sweep_soon = false;
                }
                let probes = Probes {
                    handles: &io.probes,
                    watched: io.watched.len(),
                };
                if due && let Some(action) = sweep(&mut state, probes, snap.mode) {
                    sink.emit(action);
                }

                // Cheap gate: only touch the filesystem once the cooldown has
                // elapsed, and only re-enumerate when something moved.
                if ticks_since_rescan >= RESCAN_COOLDOWN_TICKS {
                    // A watched node whose probe never opened is checked every
                    // cooldown, not just when the device set moves: the ACL it
                    // lost the race to is granted without any node changing.
                    retry_missing_probes(&mut io);
                    let sig = input_node_signature();
                    if rescan_due(ticks_since_rescan, reader_lost, sig != node_sig) {
                        reader_lost = false;
                        attach_new_devices(&mut io);
                    }
                    node_sig = sig;
                    ticks_since_rescan = 0;
                }
                continue;
            }
            // Unreachable while `io.tx` is alive, and it lives as long as this
            // loop — a keyboardless machine must keep waiting, not give up.
            Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
        };

        // Hot-reload: one atomic load per event; rebuild targeting only when
        // a settings save bumped the generation. Pressed-key tracking is
        // preserved so a mid-combo reload can't wedge the state machine.
        let current_gen = live.generation();
        if current_gen != config_gen {
            config_gen = current_gen;
            snap = live.snapshot();
            state.retarget(snap.main.clone(), snap.cancel.clone());
        }

        if let Some(action) = handle_event(raw, &mut state, snap.mode) {
            sink.emit(action);
        }
    }
    info!("hotkey listener exiting");
}

/// The kernel's `KEY_CNT`: the size of evdev's `AttributeSet<KeyCode>`, which
/// panics on a code at or past it.
const KEY_CNT: u16 = 0x300;

/// Feed one raw keyboard event to the state machine and return the hotkey
/// action it produced, if any. Apps get the event from the kernel regardless.
fn handle_event(
    raw: InputEvent,
    state: &mut HotkeyState,
    mode: ActivationMode,
) -> Option<HotkeyAction> {
    // Auto-repeat (value 2) changes nothing about which keys are held.
    if raw.event_type() != EventType::KEY || raw.value() == 2 || raw.code() >= KEY_CNT {
        return None;
    }
    state.handle(KeyCode(raw.code()), raw.value() == 1, mode)
}

/// Reconcile the state machine's pressed-key set against the kernel's.
///
/// A key release can go missing for reasons this process never observes: a
/// wireless keyboard that sleeps and re-enumerates mid-press, or a device node
/// replaced underneath a reader thread. The phantom pressed key then reads as
/// an unwanted modifier in `extra_mods`, so the hotkey silently stops
/// matching, or a hold never ends. `EVIOCGKEY` knows the truth, which turns
/// that into drift that heals within half a second of quiet.
fn sweep(
    state: &mut HotkeyState,
    probes: Probes<'_>,
    mode: ActivationMode,
) -> Option<HotkeyAction> {
    // An incomplete answer is not "every key is up": acting on it would end a
    // hold the user is still pressing.
    let Some(physical) = probes.physical_keys() else {
        debug!("kernel key state unavailable; skipping this sweep");
        return None;
    };
    state.sync_pressed(&physical, mode)
}

/// The handles the sweep reads kernel truth from, carried together
/// with the number of keyboards they are supposed to cover. The two travel as
/// one because an answer from only some of them is not an answer.
#[derive(Clone, Copy)]
struct Probes<'a> {
    handles: &'a [(PathBuf, Device)],
    watched: usize,
}

impl Probes<'_> {
    /// Which keys the kernel currently reports as physically held, across every
    /// keyboard this listener watches.
    ///
    /// `None` when the answer would be incomplete — a watched node with no
    /// probe handle, or an `EVIOCGKEY` that failed. An incomplete answer is not
    /// the same as "no keys are held": the caller treats every key missing
    /// from this set as released, so a keyboard that silently contributes
    /// nothing would end a hold under the user's fingers.
    fn physical_keys(&self) -> Option<AttributeSet<KeyCode>> {
        if self.handles.len() < self.watched {
            return None;
        }
        let mut set = AttributeSet::new();
        for (_, dev) in self.handles {
            for code in dev.get_key_state().ok()?.iter() {
                set.insert(code);
            }
        }
        Some(set)
    }
}

// ─── Device enumeration ──────────────────────────────────────────────────────

const SELF_PREFIX: &str = "lune-voice";

/// USB vendor/product pair. Every event node a physical device exposes carries
/// the same one, which is how a mouse's keyboard interface can be told from a
/// keyboard: the pointer node sitting beside it shares its id.
type DeviceIdent = (u16, u16);

fn device_ident(dev: &Device) -> DeviceIdent {
    let id = dev.input_id();
    (id.vendor(), id.product())
}

/// Whether this node is a pointer. Gate on pointer *movement* (REL_X) or mouse
/// buttons — NOT any relative axis, or a keyboard's rotary knob / volume wheel
/// (REL_WHEEL / REL_DIAL) would wrongly mark the keyboard a pointer.
fn is_pointer_node(dev: &Device) -> bool {
    dev.supported_keys()
        .is_some_and(|k| k.contains(KeyCode::BTN_LEFT))
        || dev
            .supported_relative_axes()
            .is_some_and(|a| a.contains(RelativeAxisCode::REL_X))
}

/// Every node the hotkey can come from: typing keyboards, and pointers with
/// side buttons (`Mouse4`/`Mouse5`).
fn enumerate_inputs() -> Vec<(PathBuf, Device)> {
    let all: Vec<(PathBuf, Device)> = evdev::enumerate()
        .filter(|(path, dev)| {
            let is_self = dev.name().is_some_and(|n| n.starts_with(SELF_PREFIX));
            if is_self {
                debug!(path = %path.display(), "skipping self device");
            }
            !is_self
        })
        .collect();

    let pointer_idents: Vec<DeviceIdent> = all
        .iter()
        .filter(|(_, dev)| is_pointer_node(dev))
        .map(|(_, dev)| device_ident(dev))
        .collect();

    all.into_iter()
        .filter(|(path, dev)| {
            let Some(keys) = dev.supported_keys() else {
                return false;
            };
            let typing = is_typing_keyboard_caps(
                keys.contains(KeyCode::KEY_A),
                keys.contains(KeyCode::KEY_SPACE),
                keys.contains(KeyCode::KEY_LEFTSHIFT) || keys.contains(KeyCode::KEY_RIGHTSHIFT),
                keys.contains(KeyCode::KEY_ENTER),
                is_pointer_node(dev),
            );
            if node_is_watchable(typing, device_ident(dev), &pointer_idents) {
                info!(name = ?dev.name(), path = %path.display(), "found keyboard");
                return true;
            }
            if is_pointer_node(dev)
                && (keys.contains(KeyCode::BTN_SIDE) || keys.contains(KeyCode::BTN_EXTRA))
            {
                info!(name = ?dev.name(), path = %path.display(), "found mouse with side buttons");
                return true;
            }
            debug!(name = ?dev.name(), path = %path.display(), "skipping node");
            false
        })
        .collect()
}

/// Whether a node that looks like a typing keyboard should actually be watched.
///
/// A gaming mouse's keyboard interface advertises a full keyboard key map and
/// carries no pointer bits of its own, so capabilities alone cannot tell the
/// two apart — but its sibling pointer node can, because both nodes report the
/// same vendor/product. Watching one lets a mouse's macro keys drive the
/// hotkey state machine.
fn node_is_watchable(
    is_typing_keyboard: bool,
    ident: DeviceIdent,
    pointer_idents: &[DeviceIdent],
) -> bool {
    if !is_typing_keyboard {
        return false;
    }
    // `(0, 0)` is the unset id shared by unrelated virtual devices. It
    // identifies nothing, so it must not drag a real keyboard down with a
    // stranger's mouse.
    ident == (0, 0) || !pointer_idents.contains(&ident)
}

/// Whether a device's capabilities mark it a real typing keyboard: letters,
/// space, a Shift, and Enter, and not a pointer. Pure so the rule is
/// unit-tested. The old filter accepted any device exposing `A`+`Space`, which
/// also matched a QMK board's consumer-control node; requiring Shift+Enter
/// rejects that. It cannot reject a gaming mouse's keyboard interface, which
/// advertises the full key map — `node_is_watchable` does that instead.
///
/// A board that exposes two genuine typing nodes (a QMK keyboard's 6KRO and
/// NKRO interfaces, say) is still watched on both, deliberately: the firmware
/// chooses between them at runtime, so watching only one drops keys.
fn is_typing_keyboard_caps(
    has_a: bool,
    has_space: bool,
    has_shift: bool,
    has_enter: bool,
    is_pointer: bool,
) -> bool {
    has_a && has_space && has_shift && has_enter && !is_pointer
}

fn read_device(path: PathBuf, mut dev: Device, tx: std_mpsc::Sender<DeviceEvent>) {
    let name = dev.name().unwrap_or("unknown").to_string();
    info!(name, "watching input device");
    loop {
        let events = match dev.fetch_events() {
            Ok(events) => events,
            Err(e) => {
                debug!(error = %e, name, "device disconnected");
                break;
            }
        };
        // Only key events matter; a mouse would otherwise flood the listener
        // with motion.
        for ev in events.filter(|ev| ev.event_type() == EventType::KEY) {
            if tx.send(DeviceEvent::Input(ev)).is_err() {
                // The listener is gone; there is nobody left to tell.
                return;
            }
        }
    }
    // Hand the node back, so the same device returning — or a replacement on
    // the same path — is read again instead of ignored until restart.
    let _ = tx.send(DeviceEvent::Gone(path));
}

// ─── Hotkey state machine ────────────────────────────────────────────────────

struct HotkeyState {
    pressed: AttributeSet<KeyCode>,
    main: Binding,
    cancel: Binding,
    /// The binding is down and counts: a hold in Hold mode, a clean press
    /// awaiting its release for a modifier-only binding in Toggle mode.
    hold_active: bool,
    /// Another key joined a modifier-only binding. It stays out of play
    /// until every one of its keys is released.
    spoiled: bool,
}

impl HotkeyState {
    fn new(main: Binding, cancel: Binding) -> Self {
        Self {
            pressed: AttributeSet::new(),
            main,
            cancel,
            hold_active: false,
            spoiled: false,
        }
    }

    /// Swap key/modifier targets in place, preserving the physical
    /// pressed-key set. `hold_active` resets — a hold in progress under the
    /// old combo must not emit a release for the new one.
    fn retarget(&mut self, main: Binding, cancel: Binding) {
        self.main = main;
        self.cancel = cancel;
        self.hold_active = false;
        self.spoiled = false;
    }

    /// Replace the tracked pressed-key set with the kernel's ground truth.
    ///
    /// Returns the end of a hold whose keys are no longer held: without it a
    /// lost release keeps the microphone open on a session the user believes
    /// they ended. A stale key is equally damaging when idle — `extra_mods`
    /// counts it as an unwanted modifier, so the hotkey stops matching
    /// entirely.
    fn sync_pressed(
        &mut self,
        physical: &AttributeSet<KeyCode>,
        mode: ActivationMode,
    ) -> Option<HotkeyAction> {
        self.pressed = physical.clone();
        let edge = if self.main.is_modifier_only() {
            self.alone_edge(mode)
        } else if mode == ActivationMode::Hold {
            self.combo_hold_edge()
        } else {
            None
        };
        // A sweep repairs a lost release. It never begins anything.
        edge.filter(|action| matches!(action, HotkeyAction::Release | HotkeyAction::Interrupt))
    }

    /// Hold mode for a key combo: down while the trigger and exactly its
    /// modifiers are.
    fn combo_hold_edge(&mut self) -> Option<HotkeyAction> {
        let was_hold = self.hold_active;
        self.hold_active = self.pressed.contains(self.main.trigger)
            && self.mods_down(&self.main.mods)
            && !self.extra_mods(&self.main.mods);
        match (was_hold, self.hold_active) {
            (false, true) => Some(HotkeyAction::Press { alone: false }),
            (true, false) => Some(HotkeyAction::Release),
            _ => None,
        }
    }

    /// A modifier-only binding counts only while its keys are the only ones
    /// down. Any other key makes the press a shortcut, for as long as one of
    /// the binding's keys stays held.
    fn alone_edge(&mut self, mode: ActivationMode) -> Option<HotkeyAction> {
        let mut any_binding_key = false;
        let mut foreign = false;
        for code in self.pressed.iter() {
            if self.main.names(code) {
                any_binding_key = true;
            } else if !is_mouse_button(code) {
                foreign = true;
            }
        }
        if !any_binding_key {
            self.spoiled = false;
        } else if foreign {
            self.spoiled = true;
        }

        let was_active = self.hold_active;
        self.hold_active = !self.spoiled
            && self.pressed.contains(self.main.trigger)
            && self.mods_down(&self.main.mods);
        let hold = mode == ActivationMode::Hold;
        match (was_active, self.hold_active) {
            (false, true) => hold.then_some(HotkeyAction::Press { alone: true }),
            (true, false) if self.spoiled => hold.then_some(HotkeyAction::Interrupt),
            // Toggle fires on the release, once the press is known to be clean.
            (true, false) if hold => Some(HotkeyAction::Release),
            (true, false) => Some(HotkeyAction::Toggle),
            _ => None,
        }
    }

    fn handle(
        &mut self,
        code: KeyCode,
        pressed: bool,
        mode: ActivationMode,
    ) -> Option<HotkeyAction> {
        let was_trigger = self.pressed.contains(self.main.trigger);

        if pressed {
            self.pressed.insert(code);
        } else {
            self.pressed.remove(code);
        }

        // Cancel (Escape) in any activation mode. A session can be started by
        // clicking the pill — which has no key to release — so Escape must be
        // able to stop it even in Hold mode. Emitting Cancel here is harmless
        // when idle: the dispatcher no-ops unless a session is active, and apps
        // see Escape either way.
        if pressed
            && code == self.cancel.trigger
            && self.cancel.trigger != KeyCode::KEY_RESERVED
            && self.mods_down(&self.cancel.mods)
            && !self.extra_mods(&self.cancel.mods)
        {
            // The cancel key is "another key" to a modifier-only binding held
            // under it; without this its release would re-arm or toggle.
            if self.main.is_modifier_only() {
                let _ = self.alone_edge(mode);
            }
            return Some(HotkeyAction::Cancel);
        }

        if self.main.is_modifier_only() {
            return self.alone_edge(mode);
        }
        if mode == ActivationMode::Hold {
            return self.combo_hold_edge();
        }
        let trigger = self.pressed.contains(self.main.trigger);
        let exact = self.mods_down(&self.main.mods) && !self.extra_mods(&self.main.mods);
        (!was_trigger && trigger && exact).then_some(HotkeyAction::Toggle)
    }

    fn mods_down(&self, mods: &[Modifier]) -> bool {
        mods.iter().all(|m| {
            let (l, r) = modifier_keycodes(*m);
            self.pressed.contains(l) || self.pressed.contains(r)
        })
    }

    fn extra_mods(&self, required: &[Modifier]) -> bool {
        for m in &[
            Modifier::Ctrl,
            Modifier::Shift,
            Modifier::Alt,
            Modifier::Meta,
        ] {
            if required.contains(m) {
                continue;
            }
            let (l, r) = modifier_keycodes(*m);
            if self.pressed.contains(l) || self.pressed.contains(r) {
                return true;
            }
        }
        false
    }
}

// ─── Key mapping ─────────────────────────────────────────────────────────────

fn modifier_keycodes(m: Modifier) -> (KeyCode, KeyCode) {
    match m {
        Modifier::Ctrl => (KeyCode::KEY_LEFTCTRL, KeyCode::KEY_RIGHTCTRL),
        Modifier::Shift => (KeyCode::KEY_LEFTSHIFT, KeyCode::KEY_RIGHTSHIFT),
        Modifier::Alt => (KeyCode::KEY_LEFTALT, KeyCode::KEY_RIGHTALT),
        Modifier::Meta => (KeyCode::KEY_LEFTMETA, KeyCode::KEY_RIGHTMETA),
        _ => (KeyCode::KEY_RESERVED, KeyCode::KEY_RESERVED),
    }
}

fn is_modifier_key(code: KeyCode) -> bool {
    matches!(
        code,
        KeyCode::KEY_LEFTCTRL
            | KeyCode::KEY_RIGHTCTRL
            | KeyCode::KEY_LEFTSHIFT
            | KeyCode::KEY_RIGHTSHIFT
            | KeyCode::KEY_LEFTALT
            | KeyCode::KEY_RIGHTALT
            | KeyCode::KEY_LEFTMETA
            | KeyCode::KEY_RIGHTMETA
    )
}

/// A click is not part of a shortcut. Only mice with side buttons are read at
/// all, so counting one would make a hotkey behave differently per mouse.
fn is_mouse_button(code: KeyCode) -> bool {
    (KeyCode::BTN_LEFT.code()..=KeyCode::BTN_TASK.code()).contains(&code.code())
}

fn key_name_to_code(name: &str) -> Option<KeyCode> {
    Some(match name.to_ascii_lowercase().as_str() {
        "space" => KeyCode::KEY_SPACE,
        "escape" | "esc" => KeyCode::KEY_ESC,
        "return" | "enter" => KeyCode::KEY_ENTER,
        "tab" => KeyCode::KEY_TAB,
        "backspace" => KeyCode::KEY_BACKSPACE,
        "delete" => KeyCode::KEY_DELETE,
        "insert" => KeyCode::KEY_INSERT,
        "home" => KeyCode::KEY_HOME,
        "end" => KeyCode::KEY_END,
        "pageup" => KeyCode::KEY_PAGEUP,
        "pagedown" => KeyCode::KEY_PAGEDOWN,
        "up" => KeyCode::KEY_UP,
        "down" => KeyCode::KEY_DOWN,
        "left" => KeyCode::KEY_LEFT,
        "right" => KeyCode::KEY_RIGHT,
        "capslock" => KeyCode::KEY_CAPSLOCK,
        "numlock" => KeyCode::KEY_NUMLOCK,
        "scrolllock" => KeyCode::KEY_SCROLLLOCK,
        // The PC context-menu key.
        "menu" | "compose" => KeyCode::KEY_COMPOSE,
        "pause" => KeyCode::KEY_PAUSE,
        "printscreen" | "sysrq" => KeyCode::KEY_SYSRQ,
        "leftctrl" => KeyCode::KEY_LEFTCTRL,
        "rightctrl" => KeyCode::KEY_RIGHTCTRL,
        "leftshift" => KeyCode::KEY_LEFTSHIFT,
        "rightshift" => KeyCode::KEY_RIGHTSHIFT,
        "leftalt" => KeyCode::KEY_LEFTALT,
        "rightalt" => KeyCode::KEY_RIGHTALT,
        "leftsuper" => KeyCode::KEY_LEFTMETA,
        "rightsuper" => KeyCode::KEY_RIGHTMETA,
        "a" => KeyCode::KEY_A,
        "b" => KeyCode::KEY_B,
        "c" => KeyCode::KEY_C,
        "d" => KeyCode::KEY_D,
        "e" => KeyCode::KEY_E,
        "f" => KeyCode::KEY_F,
        "g" => KeyCode::KEY_G,
        "h" => KeyCode::KEY_H,
        "i" => KeyCode::KEY_I,
        "j" => KeyCode::KEY_J,
        "k" => KeyCode::KEY_K,
        "l" => KeyCode::KEY_L,
        "m" => KeyCode::KEY_M,
        "n" => KeyCode::KEY_N,
        "o" => KeyCode::KEY_O,
        "p" => KeyCode::KEY_P,
        "q" => KeyCode::KEY_Q,
        "r" => KeyCode::KEY_R,
        "s" => KeyCode::KEY_S,
        "t" => KeyCode::KEY_T,
        "u" => KeyCode::KEY_U,
        "v" => KeyCode::KEY_V,
        "w" => KeyCode::KEY_W,
        "x" => KeyCode::KEY_X,
        "y" => KeyCode::KEY_Y,
        "z" => KeyCode::KEY_Z,
        "0" => KeyCode::KEY_0,
        "1" => KeyCode::KEY_1,
        "2" => KeyCode::KEY_2,
        "3" => KeyCode::KEY_3,
        "4" => KeyCode::KEY_4,
        "5" => KeyCode::KEY_5,
        "6" => KeyCode::KEY_6,
        "7" => KeyCode::KEY_7,
        "8" => KeyCode::KEY_8,
        "9" => KeyCode::KEY_9,
        "minus" => KeyCode::KEY_MINUS,
        "equal" | "equals" => KeyCode::KEY_EQUAL,
        "leftbrace" | "bracketleft" => KeyCode::KEY_LEFTBRACE,
        "rightbrace" | "bracketright" => KeyCode::KEY_RIGHTBRACE,
        "backslash" => KeyCode::KEY_BACKSLASH,
        "semicolon" => KeyCode::KEY_SEMICOLON,
        "apostrophe" | "quote" => KeyCode::KEY_APOSTROPHE,
        "grave" | "backtick" => KeyCode::KEY_GRAVE,
        "comma" => KeyCode::KEY_COMMA,
        "dot" | "period" => KeyCode::KEY_DOT,
        "slash" => KeyCode::KEY_SLASH,
        "mouse4" => KeyCode::BTN_SIDE,
        "mouse5" => KeyCode::BTN_EXTRA,
        other => return function_key(other.strip_prefix('f')?.parse().ok()?),
    })
}

/// `F1`..`F24`. The kernel numbers them in three separate runs.
fn function_key(n: u16) -> Option<KeyCode> {
    Some(KeyCode(match n {
        1..=10 => KeyCode::KEY_F1.code() + (n - 1),
        11..=12 => KeyCode::KEY_F11.code() + (n - 11),
        13..=24 => KeyCode::KEY_F13.code() + (n - 13),
        _ => return None,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode, value: i32) -> InputEvent {
        InputEvent::new(EventType::KEY.0, code.code(), value)
    }

    fn bind(trigger: KeyCode, mods: &[Modifier]) -> Binding {
        Binding {
            trigger,
            mods: mods.to_vec(),
        }
    }

    fn ctrl_space_state() -> HotkeyState {
        HotkeyState::new(
            bind(KeyCode::KEY_SPACE, &[Modifier::Ctrl]),
            bind(KeyCode::KEY_ESC, &[]),
        )
    }

    #[test]
    fn live_config_update_bumps_generation_and_rejects_unknown_keys() {
        let config = HotkeyConfig::default();
        let live = LiveHotkeyConfig::new(&config, ActivationMode::Toggle).unwrap();
        let g0 = live.generation();
        live.update(&config, ActivationMode::Hold).unwrap();
        assert!(live.generation() > g0);
        assert_eq!(live.snapshot().mode, ActivationMode::Hold);

        let mut bad = config.clone();
        bad.toggle_dictation.key = "definitely-not-a-key".into();
        assert!(live.update(&bad, ActivationMode::Toggle).is_err());
        // Failed update keeps the previous config.
        assert_eq!(live.snapshot().mode, ActivationMode::Hold);
    }

    #[test]
    fn retarget_preserves_pressed_keys_and_clears_hold() {
        let mut s = ctrl_space_state();
        let m = ActivationMode::Hold;
        s.handle(KeyCode::KEY_LEFTCTRL, true, m);
        s.handle(KeyCode::KEY_SPACE, true, m); // Start; hold_active = true
        s.retarget(bind(KeyCode::KEY_F9, &[]), bind(KeyCode::KEY_ESC, &[]));
        // Old combo's release must not emit a Stop for the new combo.
        assert!(s.handle(KeyCode::KEY_SPACE, false, m).is_none());
        // Still-held Ctrl counts as an extra modifier for the bare-F9 combo —
        // pressed-key tracking survived the retarget.
        assert!(s.handle(KeyCode::KEY_F9, true, m).is_none());
        s.handle(KeyCode::KEY_F9, false, m);
        s.handle(KeyCode::KEY_LEFTCTRL, false, m);
        // With Ctrl released, the new trigger works.
        assert!(matches!(
            s.handle(KeyCode::KEY_F9, true, m),
            Some(HotkeyAction::Press { alone: false })
        ));
    }

    #[test]
    fn hold_mode_emits_start_on_press_and_stop_on_release() {
        let mut s = ctrl_space_state();
        let m = ActivationMode::Hold;
        assert!(s.handle(KeyCode::KEY_LEFTCTRL, true, m).is_none());
        assert!(matches!(
            s.handle(KeyCode::KEY_SPACE, true, m),
            Some(HotkeyAction::Press { alone: false })
        ));
        // Releasing the trigger stops, regardless of release order.
        assert!(matches!(
            s.handle(KeyCode::KEY_SPACE, false, m),
            Some(HotkeyAction::Release)
        ));
        assert!(s.handle(KeyCode::KEY_LEFTCTRL, false, m).is_none());
    }

    #[test]
    fn hold_mode_stops_when_modifier_released_first() {
        let mut s = ctrl_space_state();
        let m = ActivationMode::Hold;
        s.handle(KeyCode::KEY_LEFTCTRL, true, m);
        assert!(matches!(
            s.handle(KeyCode::KEY_SPACE, true, m),
            Some(HotkeyAction::Press { alone: false })
        ));
        assert!(matches!(
            s.handle(KeyCode::KEY_LEFTCTRL, false, m),
            Some(HotkeyAction::Release)
        ));
    }

    #[test]
    fn mode_switch_mid_session_does_not_panic_or_double_fire() {
        // Listener was in Toggle when the user pressed; settings flip to
        // Hold before release — the release must not emit a spurious action.
        let mut s = ctrl_space_state();
        s.handle(KeyCode::KEY_LEFTCTRL, true, ActivationMode::Toggle);
        assert!(matches!(
            s.handle(KeyCode::KEY_SPACE, true, ActivationMode::Toggle),
            Some(HotkeyAction::Toggle)
        ));
        // Hold-mode evaluation on release: hold_active was never set, so the
        // release is silent rather than a stray Stop.
        assert!(
            s.handle(KeyCode::KEY_SPACE, false, ActivationMode::Hold)
                .is_none()
        );
    }

    #[test]
    fn escape_cancels_in_both_activation_modes() {
        // A pill-started session has no held key to release, so the cancel key
        // (Escape) must emit Cancel regardless of activation mode — the
        // dispatcher gates on an active session, not on the mode.
        for mode in [ActivationMode::Toggle, ActivationMode::Hold] {
            let mut s = ctrl_space_state(); // cancel = bare Escape
            assert!(
                matches!(
                    s.handle(KeyCode::KEY_ESC, true, mode),
                    Some(HotkeyAction::Cancel)
                ),
                "Escape should cancel in {mode:?} mode"
            );
        }
    }

    #[test]
    fn typing_keyboard_filter_rejects_secondary_nodes_and_pointers() {
        // A real keyboard: letters, space, shift, enter, not a pointer.
        assert!(is_typing_keyboard_caps(true, true, true, true, false));
        // The Keychron's secondary node (event7): A+Space but no Shift → reject,
        // so the keyboard is watched once.
        assert!(!is_typing_keyboard_caps(true, true, false, true, false));
        // A gaming mouse's macro interface that advertises a full keyboard but
        // carries pointer axes → reject.
        assert!(!is_typing_keyboard_caps(true, true, true, true, true));
        // A media/macro pad without Enter → reject.
        assert!(!is_typing_keyboard_caps(true, true, true, false, false));
    }

    /// Hold mode with Space landing a moment before Ctrl, auto-repeat events
    /// in between, as the kernel delivers them. The hold must start on Ctrl
    /// and end on the Space release; repeats must not end it early.
    #[test]
    fn space_before_ctrl_holds_through_auto_repeat() {
        let m = ActivationMode::Hold;
        let mut s = ctrl_space_state();
        let space = KeyCode::KEY_SPACE;
        let ctrl = KeyCode::KEY_LEFTCTRL;

        assert!(handle_event(key(space, 1), &mut s, m).is_none());
        assert!(handle_event(key(space, 2), &mut s, m).is_none());
        assert!(matches!(
            handle_event(key(ctrl, 1), &mut s, m),
            Some(HotkeyAction::Press { alone: false })
        ));
        for _ in 0..5 {
            assert!(handle_event(key(space, 2), &mut s, m).is_none());
            assert!(handle_event(key(ctrl, 2), &mut s, m).is_none());
        }
        assert!(matches!(
            handle_event(key(space, 0), &mut s, m),
            Some(HotkeyAction::Release)
        ));
        assert!(handle_event(key(ctrl, 0), &mut s, m).is_none());
    }

    #[test]
    fn mouse_side_buttons_resolve_and_drive_a_hold() {
        assert_eq!(key_name_to_code("Mouse4"), Some(KeyCode::BTN_SIDE));
        assert_eq!(key_name_to_code("mouse5"), Some(KeyCode::BTN_EXTRA));

        let m = ActivationMode::Hold;
        let mut s = HotkeyState::new(bind(KeyCode::BTN_SIDE, &[]), bind(KeyCode::KEY_ESC, &[]));
        assert!(matches!(
            handle_event(key(KeyCode::BTN_SIDE, 1), &mut s, m),
            Some(HotkeyAction::Press { alone: false })
        ));
        assert!(matches!(
            handle_event(key(KeyCode::BTN_SIDE, 0), &mut s, m),
            Some(HotkeyAction::Release)
        ));
    }

    #[test]
    fn function_and_sided_modifier_names_resolve() {
        assert_eq!(key_name_to_code("F1"), Some(KeyCode::KEY_F1));
        assert_eq!(key_name_to_code("f10"), Some(KeyCode::KEY_F10));
        assert_eq!(key_name_to_code("f12"), Some(KeyCode::KEY_F12));
        assert_eq!(key_name_to_code("F13"), Some(KeyCode::KEY_F13));
        assert_eq!(key_name_to_code("f24"), Some(KeyCode::KEY_F24));
        assert_eq!(key_name_to_code("f25"), None);
        assert_eq!(key_name_to_code("f0"), None);
        assert_eq!(key_name_to_code("ff"), None);
        assert_eq!(key_name_to_code("RightAlt"), Some(KeyCode::KEY_RIGHTALT));
        assert_eq!(key_name_to_code("LeftSuper"), Some(KeyCode::KEY_LEFTMETA));
    }

    fn right_alt_state() -> HotkeyState {
        HotkeyState::new(
            bind(KeyCode::KEY_RIGHTALT, &[]),
            bind(KeyCode::KEY_ESC, &[]),
        )
    }

    const ALONE: Option<HotkeyAction> = Some(HotkeyAction::Press { alone: true });

    #[test]
    fn a_modifier_held_alone_is_a_hold() {
        let m = ActivationMode::Hold;
        let mut s = right_alt_state();
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, true, m), ALONE);
        assert_eq!(
            s.handle(KeyCode::KEY_RIGHTALT, false, m),
            Some(HotkeyAction::Release)
        );
    }

    /// Clicking into a field mid-dictation is not a shortcut, and only some
    /// mice are watched at all, so a click must not decide anything.
    #[test]
    fn a_mouse_click_does_not_interrupt_a_modifier_hold() {
        let m = ActivationMode::Hold;
        let mut s = right_alt_state();
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, true, m), ALONE);
        assert_eq!(s.handle(KeyCode::BTN_LEFT, true, m), None);
        assert_eq!(s.handle(KeyCode::BTN_LEFT, false, m), None);
        assert_eq!(s.handle(KeyCode::BTN_SIDE, true, m), None);
        assert_eq!(s.handle(KeyCode::BTN_SIDE, false, m), None);
        assert_eq!(
            s.handle(KeyCode::KEY_RIGHTALT, false, m),
            Some(HotkeyAction::Release)
        );
    }

    /// A key the recorder accepts and this table lacks saves as an error.
    #[test]
    fn every_key_the_recorder_accepts_resolves() {
        for name in crate::hotkey::recorder_key_names() {
            assert!(key_name_to_code(name).is_some(), "{name}");
        }
    }

    /// AltGr+E types a character. The binding must report that as a shortcut
    /// and stay out of play until the modifier itself is let go.
    #[test]
    fn another_key_turns_a_modifier_hold_into_a_shortcut() {
        let m = ActivationMode::Hold;
        let mut s = right_alt_state();
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, true, m), ALONE);
        assert_eq!(
            s.handle(KeyCode::KEY_E, true, m),
            Some(HotkeyAction::Interrupt)
        );
        assert_eq!(s.handle(KeyCode::KEY_E, false, m), None, "no re-arm");
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, false, m), None);
        // Released in full, the next press counts again.
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, true, m), ALONE);
    }

    #[test]
    fn a_modifier_pressed_while_another_key_is_down_does_nothing() {
        let m = ActivationMode::Hold;
        let mut s = right_alt_state();
        s.handle(KeyCode::KEY_A, true, m);
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, true, m), None);
        assert_eq!(s.handle(KeyCode::KEY_A, false, m), None);
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, false, m), None);
    }

    /// The user's case: a Ctrl+Shift binding, and Ctrl+Shift+Space bound
    /// elsewhere on the desktop.
    #[test]
    fn a_modifier_chord_counts_once_complete_and_yields_to_a_shortcut() {
        let m = ActivationMode::Hold;
        let mut s = HotkeyState::new(
            bind(KeyCode::KEY_LEFTSHIFT, &[Modifier::Ctrl]),
            bind(KeyCode::KEY_ESC, &[]),
        );
        assert_eq!(s.handle(KeyCode::KEY_LEFTCTRL, true, m), None);
        assert_eq!(s.handle(KeyCode::KEY_LEFTSHIFT, true, m), ALONE);
        assert_eq!(
            s.handle(KeyCode::KEY_SPACE, true, m),
            Some(HotkeyAction::Interrupt)
        );
    }

    /// The other side of the trigger is a different key, not part of the
    /// binding.
    #[test]
    fn the_other_side_of_a_sided_modifier_does_not_trigger() {
        let m = ActivationMode::Hold;
        let mut s = right_alt_state();
        assert_eq!(s.handle(KeyCode::KEY_LEFTALT, true, m), None);
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, true, m), None);
    }

    #[test]
    fn toggle_mode_fires_a_modifier_binding_on_a_clean_release() {
        let m = ActivationMode::Toggle;
        let mut s = right_alt_state();
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, true, m), None);
        assert_eq!(
            s.handle(KeyCode::KEY_RIGHTALT, false, m),
            Some(HotkeyAction::Toggle)
        );

        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, true, m), None);
        assert_eq!(s.handle(KeyCode::KEY_E, true, m), None);
        assert_eq!(s.handle(KeyCode::KEY_E, false, m), None);
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, false, m), None);
    }

    /// A cancel combo built on the binding's own modifier is still another
    /// key: letting go afterwards must not toggle a dictation back on.
    #[test]
    fn a_cancel_combo_spoils_the_modifier_binding_under_it() {
        let m = ActivationMode::Toggle;
        let mut s = HotkeyState::new(
            bind(KeyCode::KEY_RIGHTALT, &[]),
            bind(KeyCode::KEY_X, &[Modifier::Alt]),
        );
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, true, m), None);
        assert_eq!(
            s.handle(KeyCode::KEY_X, true, m),
            Some(HotkeyAction::Cancel)
        );
        assert_eq!(s.handle(KeyCode::KEY_X, false, m), None);
        assert_eq!(s.handle(KeyCode::KEY_RIGHTALT, false, m), None);
    }

    /// A sweep ends a modifier hold whose release went missing, and never
    /// starts one or toggles.
    #[test]
    fn a_sweep_ends_a_modifier_hold_but_begins_nothing() {
        let mut s = right_alt_state();
        assert_eq!(
            s.handle(KeyCode::KEY_RIGHTALT, true, ActivationMode::Hold),
            ALONE
        );
        assert_eq!(
            s.sync_pressed(&AttributeSet::new(), ActivationMode::Hold),
            Some(HotkeyAction::Release)
        );
        assert_eq!(
            s.sync_pressed(&codes(&[KeyCode::KEY_RIGHTALT]), ActivationMode::Hold),
            None
        );

        let mut s = right_alt_state();
        s.handle(KeyCode::KEY_RIGHTALT, true, ActivationMode::Toggle);
        assert_eq!(
            s.sync_pressed(&AttributeSet::new(), ActivationMode::Toggle),
            None
        );
    }

    fn codes(set: &[KeyCode]) -> AttributeSet<KeyCode> {
        set.iter().collect()
    }

    /// A stale key in the state machine's pressed set reads as an extra
    /// modifier, and `extra_mods` then blocks the hotkey forever — the
    /// "it just stops activating" half of the bug.
    #[test]
    fn sync_pressed_unblocks_a_hotkey_wedged_by_a_stale_key() {
        let mut s = ctrl_space_state();
        let m = ActivationMode::Toggle;
        // A Shift press whose release never arrived.
        s.handle(KeyCode::KEY_LEFTSHIFT, true, m);
        s.handle(KeyCode::KEY_LEFTCTRL, true, m);
        assert!(
            s.handle(KeyCode::KEY_SPACE, true, m).is_none(),
            "stale Shift should block the combo before the sweep"
        );
        s.handle(KeyCode::KEY_SPACE, false, m);

        // The kernel says only Ctrl is really down.
        assert!(
            s.sync_pressed(&codes(&[KeyCode::KEY_LEFTCTRL]), m)
                .is_none()
        );

        assert!(matches!(
            s.handle(KeyCode::KEY_SPACE, true, m),
            Some(HotkeyAction::Toggle)
        ));
    }

    /// A hold whose keys vanished must end the session, not leave the mic open.
    #[test]
    fn sync_pressed_stops_a_hold_whose_keys_vanished() {
        let mut s = ctrl_space_state();
        let m = ActivationMode::Hold;
        s.handle(KeyCode::KEY_LEFTCTRL, true, m);
        assert!(matches!(
            s.handle(KeyCode::KEY_SPACE, true, m),
            Some(HotkeyAction::Press { alone: false })
        ));
        assert!(matches!(
            s.sync_pressed(&AttributeSet::new(), m),
            Some(HotkeyAction::Release)
        ));
        // Idempotent: a second sweep must not re-emit.
        assert!(s.sync_pressed(&AttributeSet::new(), m).is_none());
    }

    /// A sweep only knows what the probes tell it, and a probe that never
    /// opened — a keyboard whose udev ACL landed after the reader's own open —
    /// tells it nothing. Treating that silence as "the kernel says every key is
    /// up" would end a hold the user is still pressing. Without kernel truth
    /// the sweep must do nothing.
    #[test]
    fn a_sweep_without_kernel_truth_keeps_a_hold() {
        let m = ActivationMode::Hold;
        let mut state = ctrl_space_state();
        state.handle(KeyCode::KEY_LEFTCTRL, true, m);
        assert!(matches!(
            state.handle(KeyCode::KEY_SPACE, true, m),
            Some(HotkeyAction::Press { alone: false })
        ));

        // One watched keyboard, no probe handle for it.
        let probes = Probes {
            handles: &[],
            watched: 1,
        };
        assert!(sweep(&mut state, probes, m).is_none());

        assert!(matches!(
            state.handle(KeyCode::KEY_SPACE, false, m),
            Some(HotkeyAction::Release)
        ));
    }

    /// A gaming mouse's keyboard interface has a full keyboard key map and no
    /// pointer bits of its own, so capability alone cannot tell it apart from a
    /// real keyboard. Its sibling pointer node can.
    #[test]
    fn a_keyboard_node_sharing_an_id_with_a_pointer_is_not_watched() {
        let mouse = (0x1038u16, 0x1842u16);
        let keychron = (0x3434u16, 0x0151u16);
        let pointers = [mouse];

        assert!(!node_is_watchable(true, mouse, &pointers));
        assert!(node_is_watchable(true, keychron, &pointers));
        assert!(!node_is_watchable(false, keychron, &pointers));
    }

    /// Rescans are rate-limited so a device that fails to open cannot spin the
    /// listener respawning a reader thread for it.
    #[test]
    fn rescan_waits_for_the_cooldown_even_after_a_reader_dies() {
        assert!(!rescan_due(RESCAN_COOLDOWN_TICKS - 1, true, true));
    }

    #[test]
    fn a_lost_reader_or_a_new_node_triggers_a_rescan() {
        // A keyboard that vanished and came back on the same node name: the
        // directory looks unchanged, so the dead reader is the only signal.
        assert!(rescan_due(RESCAN_COOLDOWN_TICKS, true, false));
        // A node appeared while every reader is still healthy.
        assert!(rescan_due(RESCAN_COOLDOWN_TICKS, false, true));
    }

    #[test]
    fn a_quiet_unchanged_system_is_not_rescanned() {
        assert!(!rescan_due(RESCAN_COOLDOWN_TICKS * 10, false, false));
    }
}
