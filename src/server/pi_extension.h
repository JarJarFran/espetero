// Espetero's model provider for Pi (the pi coding agent, @earendil-works/pi-coding-agent): a Pi
// extension, written next to the user cache by `espetero harness --harness pi` and
// `espetero serve --harness pi`, that asks the running server which model it serves and registers it
// as provider "espetero" over OpenAI chat completions. Pi keeps its own settings, sessions and keys:
// nothing is written into ~/.pi.
#pragma once

#include <string>

namespace espetero {

// Pi loads it with `pi -e FILE --provider espetero`. ESPETERO_BASE_URL is the server's address with
// /v1, ESPETERO_API_KEY its --api-key (any value when it has none). The compat block names what this
// server takes: system turns (developer turns are mapped to system too), max_completion_tokens,
// stream_options.include_usage, and DeepSeek's thinking {"type"} with reasoning_effort, which reach
// templates with enable_thinking (Qwen) or reasoning_effort (Flash-Next, DeepSeek-V4.1).
inline const char* pi_extension_source() {
  return R"TS(// Espetero's model provider for Pi, written by espetero (espetero harness --harness pi).
// It asks the running server which model it serves and registers it as provider "espetero".
//   ESPETERO_BASE_URL  the server's address with /v1 (default http://127.0.0.1:8080/v1)
//   ESPETERO_API_KEY   the server's --api-key (any value when it has none)
// Load it with: pi -e THIS_FILE --provider espetero
type Listed = { id: string; info?: { max_ctx?: number; vision?: boolean } };

export default async function espetero(pi: { registerProvider(name: string, config: object): void }) {
  const base = (process.env.ESPETERO_BASE_URL || "http://127.0.0.1:8080/v1").replace(/\/+$/, "");
  const key = process.env.ESPETERO_API_KEY || "espetero";
  let listed: Listed[] = [];
  try {
    const res = await fetch(base + "/models", { headers: { Authorization: "Bearer " + key } });
    if (!res.ok) throw new Error("HTTP " + res.status);
    listed = ((await res.json()) as { data?: Listed[] }).data ?? [];
  } catch (err) {
    console.error(`espetero: no model list from ${base}/models (${(err as Error).message}): is espetero serve running there?`);
  }
  pi.registerProvider("espetero", {
    name: "Espetero",
    baseUrl: base,
    // a literal value for Pi: "$" and a leading "!" would be read as a variable or a command
    apiKey: key.replace(/\$/g, "$$$$").replace(/^!/, "$!"),
    api: "openai-completions",
    models: listed.map((m) => {
      const ctx = m.info?.max_ctx && m.info.max_ctx > 0 ? m.info.max_ctx : 32768;
      return {
        id: m.id,
        name: m.id + " (Espetero)",
        reasoning: true,
        input: m.info?.vision ? ["text", "image"] : ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: ctx,
        maxTokens: Math.min(ctx, 32768),
        // per model: a provider-level compat block is not applied to an extension's models (Pi 0.84)
        compat: {
          supportsStore: false,
          supportsDeveloperRole: false,
          supportsReasoningEffort: true,
          supportsUsageInStreaming: true,
          maxTokensField: "max_completion_tokens",
          thinkingFormat: "deepseek",
        },
      };
    }),
  });
}
)TS";
}

}  // namespace espetero
