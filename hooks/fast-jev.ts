import type {
  On,
  PluginOptions,
  Register,
  SessionMessage,
  ToolResultSummary,
  ToolUseSummary,
  TurnCompleteInput,
} from 'claude-code';

import { compact, reductionRatio, resolveOptions } from '../src/compact.js';
import { compactByRules } from '../src/rules.js';
import {
  backendMarker,
  buildJevRequest,
  DEFAULT_MODEL,
  parseJevResponse,
  resolveBaseUrl,
  SYSTEM_ONE_URL,
} from '../src/request.js';
import type {
  CompactOptions,
  CompactResult,
  JevAsker,
  Message,
  ToolResult,
  ToolUse,
} from '../src/types.js';

const HOOK_DEFAULTS = {
  compactAtPercent: 60,
  minReductionRatio: 0.25,
  model: DEFAULT_MODEL,
};

export type HookFetchInit = {
  method?: string;
  headers?: Record<string, string>;
  body?: string;
};

export type HookFetchResponse = {
  status: number;
  ok: boolean;
  text: string;
};

/** The shape of `$.http.fetch`, so the hook can be driven without an engine. */
export type HookFetch = (url: string, init?: HookFetchInit) => Promise<HookFetchResponse>;

export type HookConfig = CompactOptions & {
  mode: 'backend' | 'rules';
  /** A non-empty `compactionMode` that names neither mode; compaction refuses to run. */
  invalidMode?: string;
  apiKey?: string;
  compactAtPercent: number;
  minReductionRatio: number;
  model: string;
  /** Log the per-call decisions and the hidden-message cleanup; off by default. */
  verbose: boolean;
  baseUrl?: string;
  invalidBaseUrl?: string;
  /** A bigger-context model to retry with when the history does not fit the primary one. */
  fallback?: {
    model: string;
    baseUrl?: string;
    invalidBaseUrl?: string;
    maxStateTokens: number;
    maxRequestTokens: number;
  };
};

/** Defaults for the fallback tier, sized for a 64k-token window (Clef on Workers AI). */
export const FALLBACK_DEFAULTS = { maxStateTokens: 55_000, maxRequestTokens: 62_000 } as const;

/** The errors that mean the history did not fit the primary model's budget. */
export function isTooLarge(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error);
  return /history too large|leaves no room for questions/.test(message);
}

function optionNumber(options: PluginOptions, key: string, fallback: number): number {
  const value = options[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function optionString(options: PluginOptions, key: string): string | undefined {
  const value = options[key];
  return typeof value === 'string' && value.length > 0 ? value : undefined;
}

/** Reads the plugin's `userConfig` values; anything missing takes the defaults. */
export function resolveHookConfig(options: PluginOptions): HookConfig {
  const numbers: Partial<Omit<CompactOptions, 'goal'>> = {};
  for (const key of [
    'keepThreshold',
    'preserveRecentMessages',
    'maxStateTokens',
    'maxRequestTokens',
    'truncateHeadChars',
  ] as const) {
    const value = options[key];
    if (typeof value === 'number' && Number.isFinite(value)) numbers[key] = value;
  }
  const config: HookConfig = {
    ...numbers,
    mode: 'backend',
    compactAtPercent: optionNumber(options, 'compactAtPercent', HOOK_DEFAULTS.compactAtPercent),
    verbose: options.verbose === true || options.verbose === 'true',
    minReductionRatio: optionNumber(
      options,
      'minReductionRatio',
      HOOK_DEFAULTS.minReductionRatio,
    ),
    model: optionString(options, 'model') ?? HOOK_DEFAULTS.model,
  };
  const requestedMode = optionString(options, 'compactionMode')?.trim();
  if (requestedMode === 'rules') config.mode = 'rules';
  else if (requestedMode && requestedMode !== 'backend') config.invalidMode = requestedMode;
  const apiKey = optionString(options, 'apiKey');
  if (apiKey) config.apiKey = apiKey;
  const goal = optionString(options, 'goal');
  if (goal) config.goal = goal;
  Object.assign(config, resolveBaseUrl(optionString(options, 'baseUrl')));
  const fallbackModel = optionString(options, 'fallbackModel')?.trim();
  if (fallbackModel) {
    config.fallback = {
      model: fallbackModel,
      maxStateTokens: optionNumber(options, 'fallbackMaxStateTokens', FALLBACK_DEFAULTS.maxStateTokens),
      maxRequestTokens: optionNumber(
        options,
        'fallbackMaxRequestTokens',
        FALLBACK_DEFAULTS.maxRequestTokens,
      ),
      ...resolveBaseUrl(optionString(options, 'fallbackBaseUrl')),
    };
  }
  return config;
}

/** A `JevAsker` over the engine's `$.http.fetch`. */
export function jevAsker(fetchFn: HookFetch, apiKey: string, model: string, baseUrl?: string): JevAsker {
  return {
    async ask(state, questions) {
      const request = buildJevRequest({ apiKey, model, baseUrl }, state, questions);
      const response = await fetchFn(request.url, {
        method: request.method,
        headers: request.headers,
        body: request.body,
      });
      return parseJevResponse(response.status, response.ok, response.text);
    },
  };
}

function toolUseSummary(tool: ToolUse): ToolUseSummary {
  const summary: ToolUseSummary = {
    tool_use_id: tool.tool_use_id,
    tool: tool.tool,
    input: tool.input,
  };
  if (tool.text !== undefined) summary.text = tool.text;
  if (tool.isError) summary.isError = true;
  return summary;
}

function toolResultSummary(result: ToolResult): ToolResultSummary {
  return {
    tool_use_id: result.tool_use_id,
    text: result.text,
    isError: result.isError ?? false,
  };
}

/**
 * Maps the library's output back onto session messages. Whatever came back
 * unchanged (a message, a tool use, a tool result) is the engine's own object,
 * handle included; anything rebuilt is a fresh message without a handle, so the
 * engine takes the edited content instead of its original.
 */
/**
 * Drops assistant messages that show neither text nor tool calls, outside the
 * newest `preserveRecent`. Such a message holds only blocks a hook cannot see:
 * thinking, or one half of a server tool pair (an advisor call's
 * `server_tool_use`, or its `advisor_tool_result`). Claude Code can lose one
 * half while keeping the other, and every request then fails with a 400
 * ("unexpected tool_use_id found in advisor_tool_result blocks"). Dropping
 * every such message removes both halves together.
 */
export function dropHiddenOnly<T extends SessionMessage>(
  messages: readonly T[],
  preserveRecent: number,
): { messages: T[]; dropped: number } {
  const cutoff = messages.length - Math.max(0, preserveRecent);
  const kept = messages.filter(
    (message, index) =>
      index >= cutoff ||
      message.role !== 'assistant' ||
      message.text.trim().length > 0 ||
      message.toolUses.length > 0 ||
      (message.toolResults?.length ?? 0) > 0,
  );
  return { messages: kept, dropped: messages.length - kept.length };
}

export function toSessionMessages(
  input: readonly SessionMessage[],
  output: readonly Message[],
): SessionMessage[] {
  const messages = new Map<Message, SessionMessage>();
  const uses = new Map<ToolUse, ToolUseSummary>();
  const results = new Map<ToolResult, ToolResultSummary>();
  for (const message of input) {
    messages.set(message, message);
    for (const tool of message.toolUses) uses.set(tool, tool);
    for (const result of message.toolResults ?? []) results.set(result, result);
  }
  return output.map((message) => {
    const own = messages.get(message);
    if (own) return own;
    const rebuilt: SessionMessage = {
      role: message.role,
      text: message.text,
      toolUses: message.toolUses.map((tool) => uses.get(tool) ?? toolUseSummary(tool)),
    };
    if (message.toolResults && message.toolResults.length > 0) {
      rebuilt.toolResults = message.toolResults.map(
        (result) => results.get(result) ?? toolResultSummary(result),
      );
    }
    return rebuilt;
  });
}

export type SessionCompaction = {
  result: CompactResult;
  messages: SessionMessage[];
  /** The model that answered (the fallback model when the primary one was too small). */
  model?: string;
};

/**
 * Runs the library over a session transcript. Throws on an invalid mode, and in
 * backend mode when the key is missing or Jev fails; rules mode needs neither.
 */
export async function compactSession(
  messages: readonly SessionMessage[],
  config: HookConfig,
  fetchFn: HookFetch,
): Promise<SessionCompaction> {
  if (config.invalidMode) {
    throw new Error(`invalid compactionMode: ${config.invalidMode} (use backend or rules)`);
  }
  if (config.mode === 'rules') {
    const result = compactByRules(messages, config);
    return { result, messages: toSessionMessages(messages, result.messages) };
  }
  if (config.invalidBaseUrl) {
    throw new Error(`invalid baseUrl: ${config.invalidBaseUrl}`);
  }
  if (!config.apiKey) {
    throw new Error('System One API key is not configured (set the apiKey option or TYPESAFE_API_KEY)');
  }
  let result: CompactResult;
  let model = config.model;
  try {
    result = await compact(
      messages,
      jevAsker(fetchFn, config.apiKey, config.model, config.baseUrl),
      config,
    );
  } catch (error) {
    const fallback = config.fallback;
    if (!fallback || !isTooLarge(error)) throw error;
    if (fallback.invalidBaseUrl) {
      throw new Error(`invalid fallbackBaseUrl: ${fallback.invalidBaseUrl}`);
    }
    model = fallback.model;
    result = await compact(
      messages,
      jevAsker(fetchFn, config.apiKey, fallback.model, fallback.baseUrl ?? config.baseUrl),
      {
        ...config,
        maxStateTokens: fallback.maxStateTokens,
        maxRequestTokens: fallback.maxRequestTokens,
      },
    );
  }
  return { result, messages: toSessionMessages(messages, result.messages), model };
}

function percent(ratio: number): string {
  return `${Math.round(ratio * 100)}%`;
}

export function summarize(result: CompactResult): string {
  const { stats } = result;
  const parts = [
    stats.kept > 0 ? `${stats.kept} kept` : '',
    stats.resultsDropped > 0 ? `${stats.resultsDropped} results truncated` : '',
    stats.callsDropped > 0 ? `${stats.callsDropped} call_dropped` : '',
    stats.pinned > 0 ? `${stats.pinned} pinned` : '',
  ].filter(Boolean);
  return `${percent(reductionRatio(result))} reduction; ${
    parts.join(', ') || 'no tool calls'
  }; state ~${stats.stateTokens} tokens (${stats.stateStage}) in ${stats.requests} request(s)`;
}

export function summarizeRules(result: CompactResult): string {
  const { stats } = result;
  return `${percent(reductionRatio(result))} reduction; ${stats.resultsDropped} results shortened, ${stats.callsDropped} reads removed`;
}

const UI_LOG_MAX_CHARS = 4096;

export function decisionLog(result: CompactResult): string {
  return result.decisions
    .filter((d) => d.reason !== 'pinned')
    .map(
      (d) =>
        `${d.id}:${d.tool}:${d.action}/call=${d.keepCall.toFixed(2)}/result=${d.keepResult.toFixed(2)}`,
    )
    .join(' ');
}

export function decisionLogLines(
  result: CompactResult,
  maxChars: number = UI_LOG_MAX_CHARS,
): string[] {
  const entries = decisionLog(result).split(' ').filter(Boolean);
  if (entries.length === 0) return ['decisions: (none)'];
  const chunks: string[] = [];
  let current = '';
  for (const entry of entries) {
    const next = current ? `${current} ${entry}` : entry;
    if (current && next.length > maxChars - 24) {
      chunks.push(current);
      current = entry;
    } else current = next;
  }
  chunks.push(current);
  return chunks.map((chunk, index) =>
    chunks.length === 1
      ? `decisions: ${chunk}`
      : `decisions (${index + 1}/${chunks.length}): ${chunk}`,
  );
}

async function getApiKey(
  $: {
    env: { get: (name: string) => Promise<string | undefined> };
    settings: { read: () => Promise<Readonly<Record<string, unknown>>> };
  },
  config: HookConfig,
): Promise<string | undefined> {
  if (config.apiKey) return config.apiKey;
  const fromEnv = await $.env.get('TYPESAFE_API_KEY');
  if (fromEnv) return fromEnv;
  const settings = await $.settings.read();
  const env = settings['env'];
  if (env && typeof env === 'object') {
    const value = (env as Record<string, unknown>)['TYPESAFE_API_KEY'];
    if (typeof value === 'string' && value) return value;
  }
  return undefined;
}

function notify(
  $: {
    ui: {
      log: (text: string) => void;
      toast: (text: string, options?: { timeoutMs?: number }) => void;
    };
  },
  text: string,
): void {
  $.ui.log(text);
  $.ui.toast(text, { timeoutMs: 15_000 });
}

export const register: Register = (on: On, options: PluginOptions) => {
  const configured = resolveHookConfig(options);
  let compacting = false;
  let autoCompactUnavailable = false;
  let loggedInvalidBaseUrl = false;

  const rulesMode = configured.mode === 'rules' && !configured.invalidMode;

  on('session.compact', async ($, event, next) => {
    if (!rulesMode && configured.invalidBaseUrl && !loggedInvalidBaseUrl) {
      loggedInvalidBaseUrl = true;
      $.ui.log(`invalid baseUrl, falling back to the built-in summary: ${configured.invalidBaseUrl}`);
    }
    let marker = rulesMode
      ? 'rules'
      : backendMarker(configured.invalidBaseUrl ?? configured.baseUrl ?? SYSTEM_ONE_URL, configured.model);
    const hidden = dropHiddenOnly(
      event.messages,
      resolveOptions(configured).preserveRecentMessages,
    );
    // The built-in summary gets the cleaned transcript too, so a broken advisor pair
    // cannot reach its request either.
    const builtIn = hidden.dropped > 0 ? { ...event, messages: hidden.messages } : event;
    if (configured.verbose && hidden.dropped > 0) {
      $.ui.log(`dropped ${hidden.dropped} hidden-only message(s) (thinking or advisor blocks)`);
    }
    try {
      const config = rulesMode
        ? configured
        : { ...configured, apiKey: await getApiKey($, configured) };
      const { result, messages, model } = await compactSession(hidden.messages, config, async (url, init) => {
        const response = await $.http.fetch(url, init);
        return { status: response.status, ok: response.ok, text: response.text };
      });
      if (!rulesMode && model && configured.fallback && model === configured.fallback.model && model !== configured.model) {
        marker = backendMarker(
          configured.fallback.baseUrl ?? configured.baseUrl ?? SYSTEM_ONE_URL,
          model,
        );
      }
      if (configured.verbose) for (const line of decisionLogLines(result)) $.ui.log(line);
      const summary = rulesMode ? summarizeRules(result) : summarize(result);
      if (reductionRatio(result) < config.minReductionRatio) {
        notify(
          $,
          `fallback to built-in summary (below ${percent(config.minReductionRatio)} minimum: ${summary}) [${marker}]`,
        );
        return next(builtIn);
      }
      notify(
        $,
        `kept ${messages.length}/${event.messages.length} messages, no summary (${summary}) [${marker}]`,
      );
      return { messages };
    } catch (error) {
      notify(
        $,
        `fallback to built-in summary (${error instanceof Error ? error.message : String(error)}) [${marker}]`,
      );
      return next(builtIn);
    }
  });

  on('turn.complete', async ($, event: TurnCompleteInput, next) => {
    if (!rulesMode && configured.invalidBaseUrl && !loggedInvalidBaseUrl) {
      loggedInvalidBaseUrl = true;
      $.ui.log(`invalid baseUrl, falling back to the built-in summary: ${configured.invalidBaseUrl}`);
    }
    if (compacting || autoCompactUnavailable) return next(event);
    try {
      const { context } = await $.session.usage();
      if ((context.percent ?? 0) < configured.compactAtPercent) return next(event);
      compacting = true;
      await $.session.compact();
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      if (/not available/i.test(message)) {
        // Headless hosts (claude -p, the SDK, the desktop app) cannot compact between
        // turns; stop asking for the rest of the session. Built-in auto-compaction and
        // /compact still run through session.compact.
        autoCompactUnavailable = true;
        $.ui.log(`early auto-compact disabled for this session (${message})`);
      } else {
        $.ui.log(`auto-compact skipped (${message})`);
      }
    } finally {
      compacting = false;
    }
    return next(event);
  });
};

export { resolveOptions };
