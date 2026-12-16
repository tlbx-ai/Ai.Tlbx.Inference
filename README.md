# Ai.Tlbx.Inference

[![NuGet](https://img.shields.io/nuget/v/Ai.Tlbx.Inference.svg)](https://www.nuget.org/packages/Ai.Tlbx.Inference)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Dual-targeted .NET 10 / .NET 11 AI inference client for OpenAI, Anthropic, Google, and xAI, built around a single inference facade.

## Features

- **Multi-provider** — OpenAI, Anthropic, Google (AI Studio + Vertex), xAI behind a single interface
- **Streaming** — `IAsyncEnumerable<string>` across all supported providers with integration coverage
- **Document attachments** — provider-aware document attachment support with live coverage for supported models
- **Structured output** — `CompleteAsync(..., JsonTypeInfo<T>)` for trim- and AOT-safe typed results
- **Model registry** — first-class `AiModelCatalog` descriptors with endpoint/capability metadata
- **Tool calling** — unified tool loop with streaming support, lives once in the facade
- **Hosted agents** — OpenAI Agents API sessions with an OpenAI-hosted workspace, live events, web search, and service-side HTTP MCP
- **Embeddings** — OpenAI and Google embedding models with batch support
- **Native decisions** — named predicates, choices and scores over shared evidence with probability distributions and token costs
- **Image generation and editing** — GPT Image 2.5 Sunburst/Flare and Google Nano Banana 2.1, with multiple reference images
- **Token metering** — `TokenUsage` on every response, with reasoning retained as a diagnostic subset of billed output tokens
- **Grounded search** — provider-native web/X/image search with normalized citations, images, search queries, and billable tool usage
- **Resilience** — Polly v8 retry and timeout handling wired into provider HTTP execution
- **Thinking budget** — universal mapping across all providers that support reasoning
- **Diagnostics** — `CompletionDiagnostics` exposes endpoint family, stop reason, and truncation hints
- **AOT/trimming-first** — manual provider JSON construction/parsing where it reduces reflection risk and wire bloat

The included [Inference Playground](playground/README.md) exercises normal chat and hosted agents through the library.

## Native GPT context compaction

Set `CompletionRequest.Compaction = new CompactionPolicy()` to count the active Responses input before every model/tool iteration and compact automatically. The default trigger is the lower of the context budget and the model's pricing boundary, minus 32,768 tokens. For Terra this is 239,232 tokens; automatic compaction also reserves up to 4,096 tokens for compaction-operation overhead. An already oversized input fails closed before a paid model/compaction call. Long-context price boundaries and cache-write lifetimes are maintained in `AiModelCostCatalog`.

`CountInputTokensAsync(request, tools)` counts the actual input including tools and inline document/image data. `CompactAsync` exposes the native `/responses/compact` operation directly. Retain **every** returned `CompactionResponse.Messages` item in order, including retained user messages and opaque compaction data. Supply the returned `CompactionState` on the next request together with the complete append-only transcript; the SDK appends only messages after `SourceMessageCount` and avoids duplicating the original developer prefix. Native checkpoints use `ChatRole.Provider` with unchanged `ProviderContentJson`; they do not replace the caller's journal.

Use `IConversationObserver` for durable complete assistant/tool messages. Assistant callbacks run before tools execute, preserving text, real tool call/item IDs and encrypted reasoning even when a tool subsequently fails. Streaming also emits `ConversationMessageAddedEvent` and `ConversationCompactedEvent`. `ICompactionObserver` reports native compaction usage even if subsequent counting or generation fails. Model usage excludes separately reported compaction usage, so account for both. `ToolIterationRequest.InputTokens` contains the exact active count when automatic compaction is enabled.

Prompt caching remains prefix-dependent; the first request after compaction can miss. Preserve stable tools/instructions and the native checkpoint unchanged. Usage distinguishes cache reads, 30-minute writes and 12-hour writes. The opt-in paid `NativeCompactionAcceptanceTests` exercises six tool turns across native compaction and requires real cache hits on both sides; see the live-test manifest for its separate USD 0.50 budget.

## Accounting inside tool dialogs

Set `CompletionRequest.ToolIterationObserver` to an `IToolIterationObserver` when a tool dialog needs per-call budget reservations and durable usage accounting. `OnStartingAsync` receives the current conversation (including earlier tool results) and tool definitions before each provider call; throwing prevents that call. `OnFinishedAsync` runs before tool execution and reports only that call's usage, so a later provider/tool failure cannot hide an earlier call's reported consumption. Both typed and untyped `CompleteWithToolsAsync`, plus `StreamWithToolsAsync`, support this boundary.

`Usage == null` means consumption was not reported. `ResponseCompleted == false` means failure, cancellation or early stream disposal; any reported usage may be partial. Dispose streaming enumerators to run their final accounting callback. The finished callback is not given an already-canceled request token; consumers must bound their own persistence work. Callback failures stop the loop. Provider-internal HTTP retries remain inside one observed call, and this interface does not turn estimated reservations into an exact provider invoice or a guaranteed token ceiling. Plain completion APIs retain their existing response-based accounting.

Build with a serviced .NET SDK. SourceLink is supplied by the SDK; an explicit old SourceLink package would override it. See [Microsoft's SourceLink guidance](https://github.com/dotnet/sourcelink#using-source-link-in-net-projects) and [the affected build-task advisory](https://github.com/dotnet/sourcelink/issues/1757).

## Design Goals

- One public facade: `IAiInferenceClient`
- Internal provider implementations
- Shared `HttpClient` per client instance
- Explicit model capability metadata instead of implicit provider heuristics
- Sparse provider payloads: omit null/default fields unless the upstream API requires them

## Supported Models

### OpenAI
| Model | Enum | Context |
|-------|------|---------|
| GPT-6 Astra | `AiModel.Gpt6Astra` | 1.05M |
| GPT-6.1 Sol | `AiModel.Gpt61Sol` | 1.05M |
| GPT-6.1 Terra | `AiModel.Gpt61Terra` | 1.05M |
| GPT-6 Sol | `AiModel.Gpt6Sol` | 1.05M |
| GPT-6 Luna | `AiModel.Gpt6Luna` | 1.05M |
| Chat Latest | `AiModel.ChatLatest` | 400k |
| GPT-5.2 | `AiModel.Gpt52` | 400k |
| GPT-5.2 Pro | `AiModel.Gpt52Pro` | 400k |
| GPT-5.2 Chat | `AiModel.Gpt52Chat` | 128k |
| GPT-5.3 Chat | `AiModel.Gpt53Chat` | 128k |
| GPT-5.4 | `AiModel.Gpt54` | 1.05M |
| GPT-5.6 Luna | `AiModel.Gpt56Luna` | 1.05M |

### Anthropic
| Model | Enum | Context |
|-------|------|---------|
| Claude Fable 5.1 | `AiModel.ClaudeFable51` | 1M |
| Claude Opus 5.5 | `AiModel.ClaudeOpus55` | 1M |
| Claude Sonnet 5.5 | `AiModel.ClaudeSonnet55` | 1M |
| Claude Haiku 5.5 | `AiModel.ClaudeHaiku55` | 1M |
| Claude Opus 4.6 | `AiModel.ClaudeOpus46` | 200k |
| Claude Sonnet 4.6 | `AiModel.ClaudeSonnet46` | 200k |
| Claude Haiku 4.5 | `AiModel.ClaudeHaiku45` | 200k |

### Google
| Model | Enum | Context |
|-------|------|---------|
| Gemini 4 Argon | `AiModel.Gemini4Argon` | 1M unified input/output |
| Gemini 3.8 Flash | `AiModel.Gemini38Flash` | 1M |
| Gemini 3.5 Flash-Lite | `AiModel.Gemini35FlashLite` | 1M |
| Gemini 3.1 Flash-Lite | `AiModel.Gemini31FlashLite` | 1M |
| Gemini 3.5 Flash | `AiModel.Gemini35Flash` | 1M |
| Gemini 3 Flash Preview | `AiModel.Gemini3FlashPreview` | 1M |
| Gemini 3.1 Pro Preview | `AiModel.Gemini31ProPreview` | 1M |
| Gemini 3.1 Flash-Lite Preview | `AiModel.Gemini31FlashLitePreview` | 1M |

### xAI
| Model | Enum | Context |
|-------|------|---------|
| Grok 4.7 | `AiModel.Grok47` | 500k |
| Grok 4.6 | `AiModel.Grok46` | 500k |
| Grok 4.3 | `AiModel.Grok43` | 1M |
| Grok 4.1 Fast (retired alias, redirects to 4.3) | `AiModel.Grok41Fast` | 1M |
| Grok 4 | `AiModel.Grok4` | 256k |

### Embeddings
| Model | Enum | Dimensions | Provider |
|-------|------|-----------|----------|
| text-embedding-3-large | `EmbeddingModel.TextEmbedding3Large` | 3072 | OpenAI |
| text-embedding-3-small | `EmbeddingModel.TextEmbedding3Small` | 1536 | OpenAI |
| gemini-embedding-001 | `EmbeddingModel.GeminiEmbedding001` | 3072 | Google |
| gemini-embedding-2 | `EmbeddingModel.GeminiEmbedding2` | 3072 | Google |

Provider catalogs and API contracts reviewed on **2026-10-27** against [OpenAI](https://developers.openai.com/api/docs/models), [Anthropic](https://platform.claude.com/docs/en/models/overview), [Google](https://ai.google.dev/gemini-api/docs/models), and [xAI](https://docs.x.ai/developers/models).

Current Claude models use adaptive thinking and native JSON outputs. Set `ReasoningEffort` for current Claude, Google and Grok models as well as OpenAI; model-specific invalid settings fail before HTTP. Astra and Sol 6.1 also accept `ServiceTier = "ultrafast"`. Tool loops preserve signed/encrypted continuation data. When managing assistant history manually, retain `CompletionResponse.ProviderContentJson` on the corresponding `ChatMessage` unchanged.

Argon long decodes require explicit continuation; this client reports `CONTINUATION` without automatically starting more paid requests. Gemini Embedding 2 vectors are incompatible with `001`: re-embed existing data when switching models. Embedding 2 currently exposes text inputs through this facade.

Image model choices include `GptImage25Sunburst`, `GptImage25Flare`, `GeminiNanoBanana21`, `Gemini31FlashImage`, and `Gemini3ProImage`. Google image generation/editing accepts `Size = "1K"`, `"2K"`, or `"4K"` for the modern image models; `Quality` is an OpenAI-only setting. Existing model enum values and default selections are preserved.

Cost estimates apply the provider's prompt-length pricing to the whole request (Haiku 5.5 above 100k, current Grok from 200k, GPT-6 above 272k), include Ultrafast pricing, and expire the published Argon/3.8 Flash launch discounts automatically. Use per-call usage for tier/context-sensitive accounting; accumulated tool-loop usage cannot reconstruct individual request pricing. These remain estimates of global standard token rates, excluding regional premiums and unsupported billing options.

## Installation

```
dotnet add package Ai.Tlbx.Inference
```

## Quick Start

### Model Registry

```csharp
var descriptor = AiModelCatalog.Get(AiModel.Gpt52Pro);

Console.WriteLine(descriptor.ApiName);
Console.WriteLine(descriptor.PreferredEndpoint);
Console.WriteLine(descriptor.Capabilities.SupportsResponsesApi);
```

### DI Registration

```csharp
services.AddAiInference(options =>
{
    options.AddOpenAi("sk-...");
    options.AddAnthropic("sk-ant-...");
    options.AddGoogle("AIza...");
    options.AddXai("xai-...");
});
```

### Simple Completion

```csharp
var response = await client.CompleteAsync(new CompletionRequest
{
    Model = AiModel.ClaudeOpus46,
    Messages = [new ChatMessage { Role = ChatRole.User, Content = "Hello!" }]
});

Console.WriteLine(response.Content);
Console.WriteLine($"Tokens: {response.Usage.TotalTokens}");
Console.WriteLine(response.Diagnostics?.EndpointFamily);
Console.WriteLine(response.Diagnostics?.Note);
```

### Streaming

```csharp
await foreach (var delta in client.StreamAsync(new CompletionRequest
{
    Model = AiModel.Gpt52,
    Messages = [new ChatMessage { Role = ChatRole.User, Content = "Write a haiku" }]
}))
{
    Console.Write(delta);
}
```

### Grounded web and image search

```csharp
var response = await client.CompleteAsync(new CompletionRequest
{
    Model = AiModel.Gpt56Luna,
    Messages =
    [
        new ChatMessage
        {
            Role = ChatRole.User,
            Content = "Find current Bauhaus references and a suitable lesson image. Cite every source."
        }
    ],
    Grounding = new GroundingOptions
    {
        EnableImageSearch = true,
        MaxSearches = 3,
        AllowedDomains = ["wikipedia.org", "bauhaus-dessau.de"]
    }
});

foreach (var source in response.Grounding?.Sources ?? [])
{
    Console.WriteLine($"{source.Title}: {source.Url}");
}

var cost = response.Usage.EstimateCost(
    response.Grounding?.Usage ?? new GroundingUsage(),
    response.Model);
Console.WriteLine($"Tokens + hosted search: {cost.ProviderCost} {cost.Currency}");
```

`GroundingOptions` enables hosted search as an optional model tool: the model decides whether the request needs it. OpenAI and xAI also support `EnableImageSearch`; xAI supports `EnableXSearch`. Google and Anthropic normalize their cited web results into the same `GroundingResult`. The legacy `EnableWebSearch` and `EnableXSearch` request flags remain supported as simple shorthands.

`GroundingResult` is preserved by ordinary completions, typed completions, tool loops, and the final `CompletedEvent` from tool streaming. `GroundingUsage` contains the provider-reported or protocol-derived billable search counts. The model cost catalog includes current hosted-tool list rates so search costs can be added to token costs without guessing from answer text.

### Native decisions

Use `DecideAsync` to evaluate independent questions in one request. Choose a model explicitly from
`DecisionModelCatalog.All`. No chat completion or tool loop runs.

| Model | Endpoint | Questions | Score levels |
|---|---|---:|---:|
| `DecisionModel.Gpt6Luna` | [OpenAI Decisions](https://developers.openai.com/api/docs/guides/decisions) | 1–400 | 2–10 |
| `DecisionModel.GeminiDecision1` | [Gemini Developer API](https://ai.google.dev/gemini-api/docs/decisions) | 1–1,000 | 2–255 |
| `DecisionModel.GeminiDecision2` | Gemini Developer API or [Vertex AI](https://docs.cloud.google.com/gemini/platform/models/capabilities/decisions) | 1–1,000 | 2–255 |

```csharp
var result = await client.DecideAsync(new DecisionRequest
{
    Model = DecisionModel.GeminiDecision2,
    Input = "I was charged twice for one order.",
    Questions =
    [
        new PredicateQuestion("duplicate", "Does the customer report a duplicate charge?"),
        new ChoiceQuestion("team", "Who should handle the request?", new()
        {
            ["billing"] = "Payments and refunds",
            ["shipping"] = "Delivery and tracking",
            ["other"] = "All other requests"
        }),
        new ScoreQuestion("severity", "How serious is the issue?", ["Minor", "Moderate", "Severe"])
    ]
});

if (result.Answers["team"] is ChoiceAnswer team)
    Console.WriteLine($"{team.Choice} (billing probability {team.Probabilities["billing"]:P1})");
if (result.Answers["duplicate"] is PredicateAnswer duplicate)
    Console.WriteLine($"P(duplicate) = {duplicate.Probability:P1}");
if (result.Answers["severity"] is ScoreAnswer severity)
    Console.WriteLine($"Expected severity = {severity.Score:F2}");
Console.WriteLine(result.Usage.EstimateCost(result.Model).ProviderCost);
```

Each name must be unique. For portability use 1–64 ASCII letters, digits, underscores or hyphens.
Choices take 2–255 named options. Score levels start at zero and the result can be fractional.
`GetPredicate`, `GetChoice` and `GetScore` require the expected answer type. Check `Answers[name]`
for `RefusalAnswer` when handling OpenAI refusals. A refusal applies only to its question.
Confidence is provider-defined and can be absent, including on OpenAI predicates. Gemini Decision 1
uses the largest level probability for score confidence. Decision 2 accounts for the spread of the distribution.

For multimodal input, use `new DecisionInput(new DecisionText("Inspect"), new DecisionMedia("image/png", bytes))`.
Pass a URI with `new DecisionMedia("image/png", Uri: imageUri)`. A `DecisionJson` wraps a `JsonElement`
and sends native JSON on OpenAI or serialized text on Google. Keep the document alive through the call.
Google also accepts PDF, audio and video. Vertex service accounts require Decision 2 and location
`global`, `eu` or `us`. No automatic region or provider fallback occurs.

OpenAI accepts `DecisionInput.FromMessages(messages)` for conversation and function-call history.
Use `Images` on a question for reference images. Set `PromptCacheKey` to partition cache reuse,
`CacheBreakpoint` on shared text or images to mark boundaries, and `ExplicitCacheOnly` to disable
the implicit boundary. Input usage already includes cache reads and writes.

### Structured Output

```csharp
public sealed record WeatherInfo
{
    public required string City { get; init; }
    public required double Temperature { get; init; }
    public required string Condition { get; init; }
}

var response = await client.CompleteAsync(new CompletionRequest
{
    Model = AiModel.Gemini31FlashLitePreview,
    JsonSchema = """{"type":"object","properties":{"city":{"type":"string"},"temperature":{"type":"number"},"condition":{"type":"string"}},"required":["city","temperature","condition"]}""",
    Messages = [new ChatMessage { Role = ChatRole.User, Content = "Weather in Berlin?" }]
}, MyJsonContext.Default.WeatherInfo);

Console.WriteLine($"{response.Content.City}: {response.Content.Temperature}°C, {response.Content.Condition}");
```

`AiModel.Gemini35Flash` maps to Google's `gemini-3.5-flash` Gemini API model and supports text,
PDF/document attachments, streaming, structured output, and function calling through the Google
GenerateContent endpoint.

### Model Validation

```csharp
var validation = AiModelValidator.ValidateForCompletion(
    AiModel.Gpt52Pro,
    streaming: false,
    tools: false,
    structuredOutput: false);

foreach (var warning in validation.Warnings)
{
    Console.WriteLine(warning);
}
```

### Document Attachments

```csharp
var attachment = new DocumentAttachment
{
    FileName = "brief.pdf",
    MimeType = "application/pdf",
    Content = File.ReadAllBytes("brief.pdf")
};

var response = await client.CompleteAsync(new CompletionRequest
{
    Model = AiModel.Gemini31FlashLitePreview,
    Messages =
    [
        new ChatMessage
        {
            Role = ChatRole.User,
            Content = "Read the attached document and summarize it in three bullet points.",
            Attachments = [attachment]
        }
    ]
});

Console.WriteLine(response.Content);
```

### Tool Calling

```csharp
var tools = new List<ToolDefinition>
{
    new()
    {
        Name = "get_weather",
        Description = "Get current weather for a city",
        ParametersSchema = JsonDocument.Parse(
            """{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}""").RootElement
    }
};

var result = await client.CompleteWithToolsAsync(
    new CompletionRequest
    {
        Model = AiModel.ClaudeSonnet46,
        Messages = [new ChatMessage { Role = ChatRole.User, Content = "What's the weather in Tokyo?" }]
    },
    tools,
    toolExecutor: async call =>
    {
        var weather = GetWeather(call.Arguments);
        return new ToolCallResult
        {
            ToolCallId = call.Id,
            Result = JsonSerializer.Serialize(weather)
        };
    });

Console.WriteLine(result.Content);
Console.WriteLine($"Tool iterations: {result.Iterations}, Total tokens: {result.Usage.TotalTokens}");
```

### Embeddings

```csharp
var embedding = await client.EmbedAsync(new EmbeddingRequest
{
    Model = EmbeddingModel.TextEmbedding3Large,
    Input = "The quick brown fox"
});

Console.WriteLine($"Dimensions: {embedding.Embedding.Length}");
```

### Image Generation

```csharp
var imageBytes = await client.GenerateImageAsync(new ImageGenerationRequest
{
    Model = ImageGenerationModel.GptImage2,
    Prompt = "A product photo of a matte black teapot on a concrete counter",
    Size = "1536x1024",
    Quality = "high"
});

await File.WriteAllBytesAsync("teapot.png", imageBytes);
```

`ImageGenerationModel` selects both the provider and the model. OpenAI image generation uses the Image API and
returns the decoded PNG bytes from `data[0].b64_json`; `Size` and `Quality` map directly to the request. Google
image generation remains available through the default `Gemini25FlashImage` model and returns the first inline
image bytes from Gemini's response.

To edit one or more reference images with OpenAI, use the explicit edit operation:

```csharp
var editedBytes = await client.EditImageAsync(new ImageEditRequest
{
    Model = ImageGenerationModel.GptImage2,
    Prompt = "Keep the composition, but make the teapot cobalt blue",
    Images =
    [
        new ImageEditInput
        {
            Content = imageBytes,
            FileName = "teapot.png",
            MimeType = "image/png"
        }
    ],
    Size = "1536x1024",
    Quality = "high"
});
```

OpenAI edits use multipart `image[]` inputs and return decoded PNG bytes. `gpt-image-2` preserves image inputs at
high fidelity automatically.

## Speech APIs (Voxtral 3)

`AddOpenRouter(key)` and `AddMistral(key)` configure audio credentials. Audio operations
use the dedicated speech/transcription endpoints, independently of the text model catalog.

```csharp
var client = new AiInferenceClient(httpClient, new AiInferenceOptions().AddOpenRouter(key));
var mp3 = await client.GenerateSpeechAsync(new SpeechGenerationRequest {
    Text = "Guten Tag!", Voice = "voice_481" // Fiona, German
});
var transcript = await client.TranscribeAudioAsync(new AudioTranscriptionRequest {
    Audio = mp3, Format = "mp3", Language = "de",
    Model = VoxtralModels.MiniTranscribe3 // or SmallTranscribe3
});
```

`StreamSpeechAsync` yields raw audio chunks, with cancellation and response disposal.
The default host is OpenRouter; set `Host = AudioHost.Mistral` for native Mistral requests.
Native credentials are separate. MP3 output carries its actual sample rate; raw PCM
encoding is provider-specific. Native Mistral HTTP shapes are contract-tested; Voxtral 3
OpenRouter speech and both transcription models are live-tested. These APIs do not
implement the separate realtime WebSocket service.

## Configuration

### Logging

```csharp
services.AddAiInference(options =>
{
    options.AddOpenAi("sk-...");
    options.WithLogging((level, message) =>
    {
        Console.WriteLine($"[{level}] {message}");
    });
});
```

### Custom Retry Policy

```csharp
var customPipeline = new ResiliencePipelineBuilder<HttpResponseMessage>()
    .AddRetry(new RetryStrategyOptions<HttpResponseMessage>
    {
        MaxRetryAttempts = 2,
        Delay = TimeSpan.FromSeconds(5)
    })
    .Build();

services.AddAiInference(options =>
{
    options.AddOpenAi("sk-...");
    options.WithRetryPolicy(customPipeline);
});
```

### Google Vertex AI

```csharp
services.AddAiInference(options =>
{
    options.AddGoogle(
        serviceAccountJson: File.ReadAllText("service-account.json"),
        projectId: "my-project",
        location: "us-central1");
});
```

### Thinking Budget

```csharp
var response = await client.CompleteAsync(new CompletionRequest
{
    Model = AiModel.ClaudeOpus46,
    ThinkingBudget = 10000,
    Messages = [new ChatMessage { Role = ChatRole.User, Content = "Solve this complex problem..." }]
});

Console.WriteLine($"Thinking tokens used: {response.Usage.ThinkingTokens}");
```

### Prompt Caching (Anthropic)

```csharp
var response = await client.CompleteAsync(new CompletionRequest
{
    Model = AiModel.ClaudeSonnet46,
    EnableCache = true,
    SystemMessage = longSystemPrompt,
    Messages = [new ChatMessage { Role = ChatRole.User, Content = "Question..." }]
});

Console.WriteLine($"Cache read: {response.Usage.CacheReadTokens}, Cache write: {response.Usage.CacheWriteTokens}");
```

## AOT / Trimming

The library is AOT and trimming compatible (`IsAotCompatible`, `IsTrimmable`).

For structured output and typed tool results, use the `JsonTypeInfo<T>` overloads and provide your schema explicitly:

```csharp
[JsonSerializable(typeof(WeatherInfo))]
internal partial class MyJsonContext : JsonSerializerContext { }

var response = await client.CompleteAsync(
    new CompletionRequest
    {
        Model = AiModel.Gemini31FlashLitePreview,
        JsonSchema = """{"type":"object","properties":{"city":{"type":"string"},"temp":{"type":"number"}},"required":["city","temp"]}""",
        Messages = [new ChatMessage { Role = ChatRole.User, Content = "Weather in Berlin?" }]
    },
    MyJsonContext.Default.WeatherInfo);
```

The non-generic methods (`CompleteAsync`, `StreamAsync`, `EmbedAsync`, etc.) are always AOT-safe.

## Runtime Notes

- The library does not create ad hoc provider `HttpClient` instances. A single shared `HttpClient` is supplied to each `AiInferenceClient` instance and reused by all configured providers for that client.
- Provider request payloads are built manually with `JsonObject`/`JsonArray` so the library can omit unused fields and stay predictable under trimming/AOT.
- A small shared JSON policy is used for serializer-based paths, and source-generated DTOs are used for a few stable internal envelopes such as embedding and upload responses.

## Paid Integration Tests

Live provider integration tests cost money and are intended to run on demand only.

- Command: `dotnet test tests\Ai.Tlbx.Inference.IntegrationTests\Ai.Tlbx.Inference.IntegrationTests.csproj`
- Manifest: [tests/Ai.Tlbx.Inference.IntegrationTests/live-test-manifest.json](/Q:/repos/Ai.Tlbx.Inference/tests/Ai.Tlbx.Inference.IntegrationTests/live-test-manifest.json)
- Source of truth for covered models: [`AiModelCatalog`](/Q:/repos/Ai.Tlbx.Inference/src/Ai.Tlbx.Inference/Models/AiModelCatalog.cs)
- Smoke request helper: [`CompletionRequestProfiles`](/Q:/repos/Ai.Tlbx.Inference/src/Ai.Tlbx.Inference/Models/CompletionRequestProfiles.cs)

Recommended environment variables:

- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`
- `GOOGLE_API_KEY`
- `XAI_API_KEY`

The live suite includes:

- simple prompt smoke tests
- streaming tests that verify multi-chunk output
- document attachment tests for supported models

These tests are intentionally not run automatically.

## License

[MIT](LICENSE)
