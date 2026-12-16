namespace Ai.Tlbx.Inference;

public sealed record TokenCostRates
{
    public required string ProviderId { get; init; }
    public required string ModelApiName { get; init; }
    public string Currency { get; init; } = "USD";
    public required decimal InputPerMillion { get; init; }
    public decimal? CachedInputPerMillion { get; init; }
    public decimal? CacheWriteInputPerMillion { get; init; }
    public decimal? CacheWrite12HourInputPerMillion { get; init; }
    public required decimal OutputPerMillion { get; init; }
    public decimal? WebSearchPerThousand { get; init; }
    public decimal? ImageSearchPerThousand { get; init; }
    public decimal? XSearchPerThousand { get; init; }
    public int? LongContextStartsAtTokens { get; init; }
    public decimal LongContextInputMultiplier { get; init; } = 1m;
    public decimal LongContextOutputMultiplier { get; init; } = 1m;
}

public sealed record TokenCostEstimate
{
    public required string ProviderId { get; init; }
    public required string ModelApiName { get; init; }
    public required string Currency { get; init; }
    public required int InputTokens { get; init; }
    public required int UncachedInputTokens { get; init; }
    public required int CacheReadTokens { get; init; }
    public required int CacheWriteTokens { get; init; }
    public required int OutputTokens { get; init; }
    public required decimal ProviderCost { get; init; }
    public required decimal CustomerCost { get; init; }
    public required decimal MarkupPercent { get; init; }
    public decimal HostedToolCost { get; init; }
    public GroundingUsage GroundingUsage { get; init; }
}

public static class TokenCostCalculator
{
    public static TokenCostEstimate Estimate(
        TokenUsage usage,
        TokenCostRates rates,
        decimal markupPercent = 0m)
        => Estimate(usage, new GroundingUsage(), rates, markupPercent);

    public static TokenCostEstimate Estimate(
        TokenUsage usage,
        GroundingUsage groundingUsage,
        TokenCostRates rates,
        decimal markupPercent = 0m)
    {
        ArgumentNullException.ThrowIfNull(rates);

        if (markupPercent < 0m)
        {
            throw new ArgumentOutOfRangeException(nameof(markupPercent), "Markup percent must not be negative.");
        }

        var cacheReadTokens = Math.Max(0, usage.CacheReadTokens);
        var cacheWriteTokens = Math.Max(0, usage.CacheWriteTokens);
        var uncachedInputTokens = Math.Max(0, usage.InputTokens - cacheReadTokens - cacheWriteTokens);
        var outputTokens = Math.Max(0, usage.OutputTokens);

        var longContext = rates.LongContextStartsAtTokens is int threshold && usage.InputTokens >= threshold;
        var inputMultiplier = longContext ? rates.LongContextInputMultiplier : 1m;
        var outputMultiplier = longContext ? rates.LongContextOutputMultiplier : 1m;
        var tokenCost = inputMultiplier * (
            CostForTokens(uncachedInputTokens, rates.InputPerMillion) +
            CostForTokens(cacheReadTokens, rates.CachedInputPerMillion ?? rates.InputPerMillion) +
            CostForTokens(Math.Max(0, cacheWriteTokens - Math.Max(0, usage.CacheWrite12HourTokens)), rates.CacheWriteInputPerMillion ?? rates.InputPerMillion) +
            CostForTokens(Math.Min(cacheWriteTokens, Math.Max(0, usage.CacheWrite12HourTokens)), rates.CacheWrite12HourInputPerMillion ?? rates.CacheWriteInputPerMillion ?? rates.InputPerMillion)) +
            outputMultiplier * CostForTokens(outputTokens, rates.OutputPerMillion);

        var hostedToolCost =
            CostForCalls(groundingUsage.WebSearchCalls, rates.WebSearchPerThousand) +
            CostForCalls(groundingUsage.ImageSearchCalls, rates.ImageSearchPerThousand ?? rates.WebSearchPerThousand) +
            CostForCalls(groundingUsage.XSearchCalls, rates.XSearchPerThousand);
        var providerCost = tokenCost + hostedToolCost;

        var customerCost = providerCost * (1m + markupPercent / 100m);

        return new TokenCostEstimate
        {
            ProviderId = rates.ProviderId,
            ModelApiName = rates.ModelApiName,
            Currency = rates.Currency,
            InputTokens = Math.Max(0, usage.InputTokens),
            UncachedInputTokens = uncachedInputTokens,
            CacheReadTokens = cacheReadTokens,
            CacheWriteTokens = cacheWriteTokens,
            OutputTokens = outputTokens,
            ProviderCost = providerCost,
            CustomerCost = customerCost,
            MarkupPercent = markupPercent,
            HostedToolCost = hostedToolCost,
            GroundingUsage = groundingUsage
        };
    }

    private static decimal CostForTokens(int tokens, decimal pricePerMillion)
        => tokens <= 0 ? 0m : tokens / 1_000_000m * pricePerMillion;

    private static decimal CostForCalls(int calls, decimal? pricePerThousand)
        => calls <= 0 || !pricePerThousand.HasValue ? 0m : calls / 1_000m * pricePerThousand.Value;
}

public static class AiModelCostCatalog
{
    private static readonly IReadOnlyDictionary<DecisionModel, TokenCostRates> DecisionRates =
        new Dictionary<DecisionModel, TokenCostRates>
        {
            [DecisionModel.Gpt6Luna] = Create("openai", DecisionModel.Gpt6Luna.ToApiName(), 0.10m, 0.01m, 0.125m, 0m),
            [DecisionModel.GeminiDecision1] = Create("google", DecisionModel.GeminiDecision1.ToApiName(), 0.10m, null, null, 0m),
            [DecisionModel.GeminiDecision2] = Create("google", DecisionModel.GeminiDecision2.ToApiName(), 0.10m, null, null, 0m)
        };

    public static bool TryGetRates(DecisionModel model, out TokenCostRates rates)
        => DecisionRates.TryGetValue(model, out rates!);

    public static TokenCostRates GetRates(DecisionModel model)
        => TryGetRates(model, out var rates) ? rates : throw new ArgumentOutOfRangeException(nameof(model));

    public static TokenCostEstimate EstimateCost(this TokenUsage usage, DecisionModel model, decimal markupPercent = 0m)
        => TokenCostCalculator.Estimate(usage, GetRates(model), markupPercent);

    private static readonly IReadOnlyDictionary<AiModel, TokenCostRates> _aiModelRates =
        new Dictionary<AiModel, TokenCostRates>
        {
            [AiModel.Gpt52] = OpenAi("gpt-5.2", input: 1.75m, cachedInput: 0.175m, output: 14m),
            [AiModel.Gpt52Pro] = OpenAi("gpt-5.2-pro", input: 21m, cachedInput: null, output: 168m),
            [AiModel.Gpt52Chat] = OpenAi("gpt-5.2-chat-latest", input: 1.75m, cachedInput: 0.175m, output: 14m),
            [AiModel.Gpt53Chat] = OpenAi("gpt-5.3-chat-latest", input: 1.75m, cachedInput: 0.175m, output: 14m),
            [AiModel.Gpt54] = OpenAi("gpt-5.4", input: 2.5m, cachedInput: 0.25m, output: 15m),
            [AiModel.Gpt56Luna] = OpenAi("gpt-5.6-luna", input: 0.20m, cachedInput: 0.02m, output: 1.20m),
            [AiModel.Gpt6Luna] = OpenAi("gpt-6-luna", input: 0.1m, cachedInput: 0.01m, output: 0.5m) with { CacheWriteInputPerMillion = 0.125m },
            [AiModel.Gpt6Sol] = OpenAi("gpt-6-sol", input: 2m, cachedInput: 0.2m, output: 10m) with { CacheWriteInputPerMillion = 2.5m },
            [AiModel.Gpt61Sol] = OpenAi("gpt-6.1-sol", input: 2m, cachedInput: 0.1m, output: 10m) with { CacheWriteInputPerMillion = 2.5m },
            [AiModel.ClaudeOpus46] = Anthropic("claude-opus-4-6", input: 5m, cacheWrite: 6.25m, cacheRead: 0.5m, output: 25m),
            [AiModel.ClaudeSonnet46] = Anthropic("claude-sonnet-4-6", input: 3m, cacheWrite: 3.75m, cacheRead: 0.3m, output: 15m),
            [AiModel.ClaudeHaiku45] = Anthropic("claude-haiku-4-5-20251001", input: 1m, cacheWrite: 1.25m, cacheRead: 0.1m, output: 5m),
            [AiModel.Gemini35Flash] = Google("gemini-3.5-flash", input: 1.5m, cachedInput: 0.15m, output: 9m),
            [AiModel.Gemini3FlashPreview] = Google("gemini-3-flash-preview", input: 0.5m, cachedInput: 0.05m, output: 3m),
            [AiModel.Gemini31ProPreview] = Google("gemini-3.1-pro-preview", input: 2m, cachedInput: 0.2m, output: 12m),
            [AiModel.Gemini31FlashLitePreview] = Google("gemini-3.1-flash-lite-preview", input: 0.25m, cachedInput: 0.025m, output: 1.5m),
            [AiModel.Grok41Fast] = Xai("grok-4-1-fast-reasoning", input: 1.25m, cachedInput: 0.2m, output: 2.5m),
            [AiModel.Grok41FastNonReasoning] = Xai("grok-4-1-fast-non-reasoning", input: 1.25m, cachedInput: 0.2m, output: 2.5m),
            [AiModel.Grok4] = Xai("grok-4", input: 1.25m, cachedInput: 0.2m, output: 2.5m),
            [AiModel.Gpt6Astra] = OpenAi("gpt-6-astra", 10m, 1m, 50m) with { CacheWriteInputPerMillion = 12.5m, LongContextStartsAtTokens = 272001, LongContextInputMultiplier = 2m, LongContextOutputMultiplier = 1.5m },
            [AiModel.Gpt61Terra] = OpenAi("gpt-6.1-terra", 1m, 0.05m, 5m) with { CacheWriteInputPerMillion = 1.25m, LongContextStartsAtTokens = 272001, LongContextInputMultiplier = 2m, LongContextOutputMultiplier = 1.5m },
            [AiModel.ChatLatest] = OpenAi("chat-latest", 5m, 0.5m, 30m),
            [AiModel.ClaudeFable51] = Anthropic("claude-fable-5-1", 10m, 12.5m, 0.25m, 50m),
            [AiModel.ClaudeOpus55] = Anthropic("claude-opus-5-5", 4m, 5m, 0.20m, 20m),
            [AiModel.ClaudeSonnet55] = Anthropic("claude-sonnet-5-5", 2m, 2.5m, 0.10m, 10m),
            [AiModel.ClaudeHaiku55] = Anthropic("claude-haiku-5-5", 0.1m, 0.125m, 0.01m, 0.5m) with { LongContextStartsAtTokens = 100001, LongContextInputMultiplier = 5m, LongContextOutputMultiplier = 5m },
            [AiModel.Gemini4Argon] = Google("gemini-4-argon", 4m, 0.20m, 20m),
            [AiModel.Gemini4Neon] = Google("gemini-4-neon", 3m, 0.15m, 15m),
            [AiModel.Gemini38Flash] = Google("gemini-3.8-flash", 1.5m, 0.15m, 7.5m),
            [AiModel.Gemini35FlashLite] = Google("gemini-3.5-flash-lite", 0.30m, 0.03m, 2.50m),
            [AiModel.Gemini31FlashLite] = Google("gemini-3.1-flash-lite", 0.25m, 0.025m, 1.50m),
            [AiModel.Grok47] = Xai("grok-4.7", 2m, 0.50m, 6m),
            [AiModel.Grok46] = Xai("grok-4.6", 2m, 0.50m, 6m),
            [AiModel.Grok43] = Xai("grok-4.3", 1.25m, 0.20m, 2.50m),
        };

    private static readonly IReadOnlyDictionary<EmbeddingModel, TokenCostRates> _embeddingModelRates =
        new Dictionary<EmbeddingModel, TokenCostRates>
        {
            [EmbeddingModel.TextEmbedding3Large] = OpenAi("text-embedding-3-large", input: 0.13m, cachedInput: null, output: 0m),
            [EmbeddingModel.TextEmbedding3Small] = OpenAi("text-embedding-3-small", input: 0.02m, cachedInput: null, output: 0m),
            [EmbeddingModel.GeminiEmbedding001] = Google("gemini-embedding-001", input: 0.15m, cachedInput: null, output: 0m),
            [EmbeddingModel.GeminiEmbedding2] = Google("gemini-embedding-2", input: 0.20m, cachedInput: null, output: 0m)
        };

    public static bool TryGetRates(AiModel model, out TokenCostRates rates)
    {
        if (!_aiModelRates.TryGetValue(model, out rates!)) return false;
        rates = ApplyCurrentPromotion(model, rates, DateOnly.FromDateTime(DateTime.UtcNow));
        return true;
    }

    private static TokenCostRates ApplyCurrentPromotion(AiModel model, TokenCostRates rates, DateOnly date)
        => (model == AiModel.Gemini4Argon && date <= new DateOnly(2026, 11, 30))
            || (model == AiModel.Gemini38Flash && date <= new DateOnly(2026, 12, 31))
            ? rates with { InputPerMillion = rates.InputPerMillion / 2m, CachedInputPerMillion = rates.CachedInputPerMillion / 2m, OutputPerMillion = rates.OutputPerMillion / 2m }
            : rates;

    /// <summary>Standard rates on a specific UTC billing date, including dated provider launch promotions.</summary>
    public static TokenCostRates GetRates(AiModel model, DateOnly billingDate)
        => _aiModelRates.TryGetValue(model, out var rates)
            ? ApplyCurrentPromotion(model, rates, billingDate)
            : throw new ArgumentOutOfRangeException(nameof(model));

    public static bool TryGetRates(EmbeddingModel model, out TokenCostRates rates)
        => _embeddingModelRates.TryGetValue(model, out rates!);

    public static TokenCostRates GetRates(AiModel model)
        => TryGetRates(model, out var rates)
            ? rates
            : throw new ArgumentOutOfRangeException(nameof(model), model, "No token cost rates are registered for this model.");

    public static TokenCostRates GetRates(EmbeddingModel model)
        => TryGetRates(model, out var rates)
            ? rates
            : throw new ArgumentOutOfRangeException(nameof(model), model, "No token cost rates are registered for this model.");

    public static TokenCostRates GetRates(AiModel model, string? serviceTier)
    {
        var rates = GetRates(model);
        if (serviceTier is null or "auto" or "default") return rates;
        if (model is not (AiModel.Gpt6Luna or AiModel.Gpt6Sol or AiModel.Gpt61Sol or AiModel.Gpt6Astra or AiModel.Gpt61Terra))
            throw new ArgumentException("Tier pricing is registered for GPT-6 models only.", nameof(model));
        var multiplier = serviceTier switch
        {
            "fast" or "priority" => 2m,
            "flex" => 0.5m,
            "ultrafast" when model is AiModel.Gpt6Astra or AiModel.Gpt61Sol => 6m,
            _ => throw new ArgumentException("Unsupported service tier.", nameof(serviceTier))
        };
        return rates with
        {
            InputPerMillion = rates.InputPerMillion * multiplier,
            CachedInputPerMillion = rates.CachedInputPerMillion * multiplier,
            CacheWriteInputPerMillion = rates.CacheWriteInputPerMillion * multiplier,
            CacheWrite12HourInputPerMillion = rates.CacheWrite12HourInputPerMillion * multiplier,
            OutputPerMillion = rates.OutputPerMillion * multiplier
        };
    }

    public static TokenCostEstimate EstimateCost(this TokenUsage usage, AiModel model, decimal markupPercent = 0m)
        => TokenCostCalculator.Estimate(usage, GetRates(model), markupPercent);

    public static TokenCostEstimate EstimateCost(
        this TokenUsage usage,
        GroundingUsage groundingUsage,
        AiModel model,
        decimal markupPercent = 0m)
        => TokenCostCalculator.Estimate(usage, groundingUsage, GetRates(model), markupPercent);

    public static TokenCostEstimate EstimateCost(this TokenUsage usage, EmbeddingModel model, decimal markupPercent = 0m)
        => TokenCostCalculator.Estimate(usage, GetRates(model), markupPercent);

    private static TokenCostRates OpenAi(string model, decimal input, decimal? cachedInput, decimal output)
        => Create("openai", model, input, cachedInput, cacheWrite: null, output, webSearch: 10m, imageSearch: 10m)
            with { LongContextStartsAtTokens = model.StartsWith("gpt-6", StringComparison.Ordinal) || model is "gpt-5.4" or "gpt-5.6-luna" ? 272001 : null,
                CacheWriteInputPerMillion = model.StartsWith("gpt-6", StringComparison.Ordinal) || model == "gpt-5.6-luna" ? input * 1.25m : null,
                CacheWrite12HourInputPerMillion = model.StartsWith("gpt-6", StringComparison.Ordinal) || model == "gpt-5.6-luna" ? input * 2.5m : null,
                LongContextInputMultiplier = 2m, LongContextOutputMultiplier = 1.5m };

    private static TokenCostRates Anthropic(string model, decimal input, decimal cacheWrite, decimal cacheRead, decimal output)
        => Create("anthropic", model, input, cacheRead, cacheWrite, output, webSearch: 10m);

    private static TokenCostRates Google(string model, decimal input, decimal? cachedInput, decimal output)
        => Create("google", model, input, cachedInput, cacheWrite: null, output, webSearch: 14m);

    private static TokenCostRates Xai(string model, decimal input, decimal? cachedInput, decimal output)
        => Create("xai", model, input, cachedInput, cacheWrite: null, output, webSearch: 5m, imageSearch: 5m, xSearch: 5m)
            with { LongContextStartsAtTokens = 200000, LongContextInputMultiplier = 2m, LongContextOutputMultiplier = 2m };

    private static TokenCostRates Create(
        string providerId,
        string model,
        decimal input,
        decimal? cachedInput,
        decimal? cacheWrite,
        decimal output,
        decimal? webSearch = null,
        decimal? imageSearch = null,
        decimal? xSearch = null)
        => new()
        {
            ProviderId = providerId,
            ModelApiName = model,
            InputPerMillion = input,
            CachedInputPerMillion = cachedInput,
            CacheWriteInputPerMillion = cacheWrite,
            OutputPerMillion = output,
            WebSearchPerThousand = webSearch,
            ImageSearchPerThousand = imageSearch,
            XSearchPerThousand = xSearch
        };
}
