// SPDX-License-Identifier: GPL-3.0-or-later

import type { DictionaryEntry } from '../../features/dictionary/data/dictionary-data';
import type {
  BackendClient,
  PillSnapshotDto,
  SaveWorkspaceSettingsInput,
  SessionStreamEvent,
  UpdateStateDto,
  WorkspaceSnapshot,
} from './types';

const initialDictionaryEntries: DictionaryEntry[] = [
  { id: 1, phrase: 'github', replacement: 'GitHub', priority: 5 },
  { id: 2, phrase: 'kubernetes', replacement: 'Kubernetes', priority: 8 },
  { id: 3, phrase: 'lune voice', replacement: 'Lune Voice', priority: 10 },
  { id: 4, phrase: 'rust lang', replacement: 'Rust', priority: 5 },
  { id: 5, phrase: 'api', replacement: 'API', priority: 6 },
  { id: 6, phrase: 'llm', replacement: 'LLM', priority: 7 },
];

function createMockSnapshot(): WorkspaceSnapshot {
  return {
    serviceStatus: 'ready',
    capabilities: { pillAllWorkspaces: true },
    settings: {
      activationMode: 'Toggle',
      dictationMode: 'Clipboard',
      copyToClipboard: false,
      soundCuesEnabled: true,
      soundCueVolume: 1.0,
      useGpu: true,
      devicePolicy: 'Auto',
      asrBackendType: 'WhisperCpp',
      whisperModel: 'Medium',
      parakeetModel: 'TdtV3Q8',
      llmEnabled: true,
      confidenceThreshold: 0.55,
      stylePreset: null,
      hotkeyToggle: 'Ctrl+Space',
      hotkeyCancel: 'Escape',
      pillVisibility: 'Always',
      pillAnchor: 'BottomCenter',
      pillLocked: false,
      pillEdgeMargin: 72,
      pillMonitor: null,
      pillAllWorkspaces: true,
      pillSize: 'Standard',
      pillOrientation: 'Horizontal',
      pillCorner: 'Rounded',
      language: 'en',
      dictationLanguage: 'auto',
      modelIdleUnloadMinutes: null,
      inputDevice: null,
      agcMode: 'Auto',
      startMinimized: false,
      checkUpdatesOnLaunch: false,
      brandCasing: true,
      spokenNumbers: true,
      singleDigits: false,
      sessionHistoryDays: 30,
      terminalMode: 'Auto',
      privacyMode: 'LocalOnly',
      openaiAsrBaseUrl: null,
      openaiAsrModel: null,
      openaiAsrApiKeySet: false,
      openaiLlmBaseUrl: 'https://api.openai.com/v1',
      openaiLlmModel: 'gpt-4o-mini',
      openaiLlmApiKeySet: false,
      openaiLlmActive: false,
    },
    history: [
      {
        id: 's1',
        startedAt: new Date(Date.now() - 60_000).toISOString(),
        endedAt: new Date(Date.now() - 38_000).toISOString(),
        transcript:
          "Uh yeah it is working right now but obviously this isn't a very good approach. In particular, the way the data flows through the system needs significant improvement.",
        backend: 'WhisperCpp',
        style: 'casual',
        status: 'completed',
      },
      {
        id: 's2',
        startedAt: new Date(Date.now() - 300_000).toISOString(),
        endedAt: new Date(Date.now() - 298_000).toISOString(),
        transcript: 'Will this work now?',
        backend: 'WhisperCpp',
        style: 'casual',
        status: 'completed',
      },
      {
        id: 's3',
        startedAt: new Date(Date.now() - 600_000).toISOString(),
        endedAt: new Date(Date.now() - 598_000).toISOString(),
        transcript: 'Oh that was exactly right.',
        backend: 'WhisperCpp',
        style: 'casual',
        status: 'completed',
      },
      {
        id: 's4',
        startedAt: new Date(Date.now() - 900_000).toISOString(),
        endedAt: new Date(Date.now() - 894_000).toISOString(),
        transcript:
          "This really needs some quality control. It doesn't understand my voice very well.",
        backend: 'WhisperCpp',
        style: 'casual',
        status: 'completed',
      },
    ],
    dictionary: initialDictionaryEntries.map((entry, index) => ({
      id: index + 1,
      phrase: entry.phrase,
      replacement: entry.replacement,
      priority: entry.priority,
    })),
    snippets: [
      { id: 'snip-1', triggerPhrase: 'signature', body: 'Best regards,\nDayton' },
      {
        id: 'snip-2',
        triggerPhrase: 'meeting header',
        body: '## Meeting — {date}\n\nAttendees:\n- ',
      },
    ],
    defaultFormatting: {
      keybinds: true,
      titleAbbreviations: true,
      autoCapitalization: true,
      brandCasing: null,
      spokenNumbers: null,
      singleDigits: null,
    },
    stats: {
      sessions: 0,
      words: 0,
      seconds: 0,
      sessionsToday: 0,
      wordsToday: 0,
      secondsToday: 0,
    },
    stylePresets: [
      {
        id: 'casual',
        name: 'Casual',
        description: 'Relaxed, conversational tone.',
        isBuiltin: true,
        instructions: '',
        fewShotDirty: false,
        formatting: {
          keybinds: true,
          titleAbbreviations: true,
          autoCapitalization: true,
          brandCasing: null,
          spokenNumbers: null,
          singleDigits: null,
        },
      },
      {
        id: 'professional',
        name: 'Professional',
        description: 'Polished and clear.',
        isBuiltin: true,
        instructions: '',
        fewShotDirty: false,
        formatting: {
          keybinds: true,
          titleAbbreviations: true,
          autoCapitalization: true,
          brandCasing: null,
          spokenNumbers: null,
          singleDigits: null,
        },
      },
      {
        id: 'formal',
        name: 'Formal',
        description: 'Official correspondence.',
        isBuiltin: true,
        instructions: '',
        fewShotDirty: false,
        formatting: {
          keybinds: true,
          titleAbbreviations: true,
          autoCapitalization: true,
          brandCasing: null,
          spokenNumbers: null,
          singleDigits: null,
        },
      },
      {
        id: 'technical',
        name: 'Technical',
        description: 'Code and engineering.',
        isBuiltin: true,
        instructions: '',
        fewShotDirty: false,
        formatting: {
          keybinds: true,
          titleAbbreviations: true,
          autoCapitalization: true,
          brandCasing: null,
          spokenNumbers: null,
          singleDigits: null,
        },
      },
      {
        id: 'writing',
        name: 'Writing',
        description: 'Long-form content.',
        isBuiltin: true,
        instructions: '',
        fewShotDirty: false,
        formatting: {
          keybinds: true,
          titleAbbreviations: true,
          autoCapitalization: true,
          brandCasing: null,
          spokenNumbers: null,
          singleDigits: null,
        },
      },
    ],
  };
}

function computeStats(history: WorkspaceSnapshot['history']) {
  const todayStart = new Date();
  todayStart.setHours(0, 0, 0, 0);
  const todayStartMs = todayStart.getTime();

  let words = 0;
  let seconds = 0;
  let sessions = 0;
  let wordsToday = 0;
  let secondsToday = 0;
  let sessionsToday = 0;
  for (const h of history) {
    if (!h.transcript) continue;
    const w = h.transcript.trim().split(/\s+/).filter(Boolean).length;
    if (w === 0) continue;
    let dt = 0;
    if (h.endedAt) {
      dt = Math.max(
        1,
        Math.round((new Date(h.endedAt).getTime() - new Date(h.startedAt).getTime()) / 1000),
      );
    }
    sessions++;
    words += w;
    seconds += dt;
    if (new Date(h.startedAt).getTime() >= todayStartMs) {
      sessionsToday++;
      wordsToday += w;
      secondsToday += dt;
    }
  }
  return { sessions, words, seconds, sessionsToday, wordsToday, secondsToday };
}

function snapshotWithStats(s: WorkspaceSnapshot): WorkspaceSnapshot {
  return { ...s, stats: computeStats(s.history) };
}

let mockSnapshot: WorkspaceSnapshot = snapshotWithStats(createMockSnapshot());
let nextDictionaryId = 1000;
let nextStyleId = 1000;
let nextSnippetId = 1000;

/// Reset the mock backend to its seeded initial state. `mockSnapshot` and the id
/// counters are module-level mutable state shared across every test file in a run,
/// so a test that creates/deletes dictionary or style entries otherwise leaks into
/// later files. Call this in a test's `beforeEach` for deterministic,
/// order-independent state.
export function resetMockBackend() {
  mockSnapshot = snapshotWithStats(createMockSnapshot());
  nextDictionaryId = 1000;
  nextStyleId = 1000;
  nextSnippetId = 1000;
  clearMockCapture();
  mockCaptureIndex = 0;
}

// The mock's stand-in for the Tauri session stream, so the simulated capture
// reaches the store through the same path real events take.
const mockStreamListeners = new Set<(event: SessionStreamEvent) => void>();

export function subscribeMockSessionStream(
  onEvent: (event: SessionStreamEvent) => void,
): () => void {
  mockStreamListeners.add(onEvent);
  return () => {
    mockStreamListeners.delete(onEvent);
  };
}

// The second phrase carries a sentence capital + terminal period, the way raw
// whisper output actually looks, so the field's normalization is exercisable
// in the browser mock.
const MOCK_CAPTURE_PHRASES = ['meeting header', 'Standup note.', 'signature'];
let mockCaptureTimers: ReturnType<typeof setTimeout>[] = [];
let mockCaptureIndex = 0;

function clearMockCapture() {
  for (const timer of mockCaptureTimers) clearTimeout(timer);
  mockCaptureTimers = [];
}

function simulateMockCapture() {
  clearMockCapture();
  if (mockStreamListeners.size === 0) return;
  const emit = (delay: number, event: SessionStreamEvent) => {
    mockCaptureTimers.push(
      setTimeout(() => {
        for (const listener of mockStreamListeners) listener(event);
      }, delay),
    );
  };
  // A believable level envelope while "listening", then transcription.
  for (let t = 80; t < 1500; t += 90) {
    const level = 0.25 + 0.55 * Math.abs(Math.sin(t / 180)) * (0.7 + 0.3 * Math.random());
    emit(t, { type: 'audioLevel', level });
  }
  emit(1500, { type: 'processing' });
  const phrase = MOCK_CAPTURE_PHRASES[mockCaptureIndex++ % MOCK_CAPTURE_PHRASES.length];
  emit(2200, { type: 'captureText', text: phrase });
  emit(2250, { type: 'sessionStopped' });
}

function applySettings(input: SaveWorkspaceSettingsInput) {
  const {
    openaiAsrApiKey: _openaiAsrApiKey,
    openaiLlmApiKey: _openaiLlmApiKey,
    openaiLlmBaseUrl: _openaiLlmBaseUrl,
    openaiLlmModel: _openaiLlmModel,
    llmBackendType: _llmBackendType,
    ...fields
  } = input;
  // Mirror settings_to_dto: the remote LLM fields are populated whenever
  // styling is enabled — OpenAI-compatible is the only engine now.
  const remote = input.llmEnabled;
  mockSnapshot = {
    ...mockSnapshot,
    settings: {
      ...mockSnapshot.settings,
      ...fields,
      devicePolicy: fields.useGpu ? fields.devicePolicy : 'Cpu',
      whisperModel: fields.whisperModel ?? mockSnapshot.settings.whisperModel,
      parakeetModel: fields.parakeetModel ?? mockSnapshot.settings.parakeetModel,
      openaiAsrApiKeySet: !!_openaiAsrApiKey,
      // Provider persists regardless of the active engine (blank keeps saved).
      openaiLlmBaseUrl:
        _openaiLlmBaseUrl && _openaiLlmBaseUrl.length > 0
          ? _openaiLlmBaseUrl
          : mockSnapshot.settings.openaiLlmBaseUrl,
      openaiLlmModel:
        _openaiLlmModel && _openaiLlmModel.length > 0
          ? _openaiLlmModel
          : mockSnapshot.settings.openaiLlmModel,
      openaiLlmApiKeySet:
        _openaiLlmApiKey && _openaiLlmApiKey.length > 0
          ? true
          : mockSnapshot.settings.openaiLlmApiKeySet,
      openaiLlmActive: remote,
    },
  };
}

export const mockBackendClient: BackendClient = {
  async loadWorkspaceSnapshot() {
    return structuredClone(mockSnapshot);
  },

  async loadPillSnapshot(): Promise<PillSnapshotDto> {
    return {
      serviceStatus: mockSnapshot.serviceStatus,
      activationMode: mockSnapshot.settings.activationMode,
      pillVisibility: mockSnapshot.settings.pillVisibility,
      pillLocked: mockSnapshot.settings.pillLocked,
    };
  },

  async saveWorkspaceSettings(input) {
    applySettings(input);
    return structuredClone(mockSnapshot);
  },

  async createDictionaryEntry(phrase, replacement, priority) {
    mockSnapshot = {
      ...mockSnapshot,
      dictionary: [
        ...mockSnapshot.dictionary,
        {
          id: nextDictionaryId++,
          phrase,
          replacement,
          priority,
        },
      ],
    };

    return structuredClone(mockSnapshot);
  },

  async updateDictionaryEntry(id, phrase, replacement, priority) {
    mockSnapshot = {
      ...mockSnapshot,
      dictionary: mockSnapshot.dictionary.map((entry) =>
        entry.id === id ? { ...entry, phrase, replacement, priority } : entry,
      ),
    };
    return structuredClone(mockSnapshot);
  },

  async deleteDictionaryEntry(id) {
    mockSnapshot = {
      ...mockSnapshot,
      dictionary: mockSnapshot.dictionary.filter((entry) => entry.id !== id),
    };

    return structuredClone(mockSnapshot);
  },

  async saveSnippet(id, triggerPhrase, body) {
    const trigger = triggerPhrase.trim();
    // Mirror the backend's case-insensitive trigger-collision rejection.
    const clash = mockSnapshot.snippets.some(
      (s) => s.id !== id && s.triggerPhrase.trim().toLowerCase() === trigger.toLowerCase(),
    );
    if (clash) throw new Error('another snippet already uses this trigger phrase');
    mockSnapshot = {
      ...mockSnapshot,
      snippets: id
        ? mockSnapshot.snippets.map((s) =>
            s.id === id ? { ...s, triggerPhrase: trigger, body } : s,
          )
        : [
            ...mockSnapshot.snippets,
            { id: `snip-${nextSnippetId++}`, triggerPhrase: trigger, body },
          ],
    };
    return structuredClone(mockSnapshot);
  },

  async deleteSnippet(id) {
    mockSnapshot = {
      ...mockSnapshot,
      snippets: mockSnapshot.snippets.filter((s) => s.id !== id),
    };
    return structuredClone(mockSnapshot);
  },

  async deleteSession(sessionId) {
    mockSnapshot = snapshotWithStats({
      ...mockSnapshot,
      history: mockSnapshot.history.filter((entry) => entry.id !== sessionId),
    });
    return structuredClone(mockSnapshot);
  },

  async deleteSessions(sessionIds) {
    const doomed = new Set(sessionIds);
    mockSnapshot = snapshotWithStats({
      ...mockSnapshot,
      history: mockSnapshot.history.filter((entry) => !doomed.has(entry.id)),
    });
    return structuredClone(mockSnapshot);
  },

  async listHistoryPage(page, pageSize, search) {
    const q = search.trim().toLowerCase();
    const matched = mockSnapshot.history
      .filter((entry) => entry.transcript)
      .filter((entry) => (q ? entry.transcript.toLowerCase().includes(q) : true))
      .sort((a, b) => new Date(b.startedAt).getTime() - new Date(a.startedAt).getTime());
    const start = Math.max(0, (page - 1) * pageSize);
    return {
      sessions: structuredClone(matched.slice(start, start + pageSize)),
      total: matched.length,
    };
  },

  async createCustomStyle(name, description, instructions, formatting) {
    mockSnapshot = {
      ...mockSnapshot,
      stylePresets: [
        ...mockSnapshot.stylePresets,
        {
          id: `custom-${nextStyleId++}`,
          name,
          description,
          instructions,
          isBuiltin: false,
          fewShotDirty: false,
          formatting,
        },
      ],
    };
    return structuredClone(mockSnapshot);
  },
  async updateCustomStyle(id, name, description, instructions, formatting) {
    mockSnapshot = {
      ...mockSnapshot,
      stylePresets: mockSnapshot.stylePresets.map((p) =>
        p.id === id ? { ...p, name, description, instructions, formatting } : p,
      ),
    };
    return structuredClone(mockSnapshot);
  },
  async deleteCustomStyle(styleId) {
    const wasActive = mockSnapshot.settings.stylePreset === styleId;
    mockSnapshot = {
      ...mockSnapshot,
      stylePresets: mockSnapshot.stylePresets.filter((p) => p.id !== styleId),
      settings: wasActive ? { ...mockSnapshot.settings, stylePreset: null } : mockSnapshot.settings,
    };
    return structuredClone(mockSnapshot);
  },
  async generateStyleExamples(_styleId) {
    return structuredClone(mockSnapshot);
  },

  async startDictation() {
    return 'mock-session';
  },

  // The simulated events start after the store has applied `sessionStarted`.
  async startTriggerCapture() {
    simulateMockCapture();
    return 'mock-capture';
  },

  async stopDictation() {},

  async cancelDictation() {},

  async toggleDictation() {
    return 'mock-session';
  },

  async nudgePill() {},

  async savePillPosition() {},

  async resetPillPosition() {},

  // One believable monitor so the picker renders in the browser mock.
  async listMonitors() {
    return [{ name: 'Mock-1', width: 1920, height: 1080, isPrimary: true }];
  },

  // Nothing to update in the browser mock — there is no packaged app to
  // replace, so the check is a no-op rather than a fake "up to date".
  async appVersion() {
    return '0.0.0-mock';
  },

  // There is no updater in a browser tab, so the check reports "started" and
  // the state stays idle — the modal then never opens, which is the honest
  // answer for a build that cannot replace itself.
  async startUpdateCheck() {
    return true;
  },

  async updateState(): Promise<UpdateStateDto> {
    return {
      phase: 'idle',
      currentVersion: '0.0.0-mock',
      availableVersion: null,
      notes: null,
      message: null,
      downloadedBytes: 0,
      totalBytes: 0,
    };
  },

  async installPendingUpdate() {},

  async dismissUpdate() {},

  // No process to kill in a browser tab, and closing the tab from script is
  // blocked anyway — so this is a no-op rather than a misleading failure.
  async quitApp() {},

  // The proxy endpoint is baked into the desktop build only, so the browser
  // mock reports the same "not configured" state a proxyless build would:
  // the dialog then shows its links and hides the form.
  async feedbackAvailable() {
    return false;
  },

  async feedbackCooldownRemaining() {
    return 0;
  },

  async submitFeedback() {
    throw new Error("Feedback sending isn't configured in this build.");
  },

  async uinputRuleInstalled() {
    // The browser/mock runtime installs nothing, so the removal affordance
    // stays hidden rather than offering to undo something that never happened.
    return false;
  },

  async removeUinputRule() {
    return false;
  },

  // A browser tab cannot type into other applications and cannot be granted
  // permission to. Reporting "ready" keeps the setup readiness card out of the
  // way rather than offering a prompt that could never be answered.
  async uinputAccessReady() {
    return true;
  },

  async grantUinputAccess() {
    return true;
  },

  // No hotkey listener runs in a browser tab, so there is nothing to warn about.
  async holdToTalkAvailable() {
    return true;
  },

  async pauseHotkeys() {},

  async hotkeyClashes() {
    return { shortcuts: [], launcher: false };
  },

  async listAudioInputDevices() {
    return ['Mock microphone'];
  },

  async activeModelDownload(): Promise<string | null> {
    return null;
  },

  async cancelModelDownload() {},

  async retryRuntime() {},

  async gpuBackendStatus() {
    // The browser/mock runtime has no native backend at all, so the onboarding
    // GPU affordance and the Settings GPU section both stay hidden.
    return {
      state: 'unsupported' as const,
      devices: [],
      reason: null,
      downloadBytes: 0,
      downloadAvailable: false,
    };
  },
};
