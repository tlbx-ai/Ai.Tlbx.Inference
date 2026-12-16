using System.Text.Json;

namespace Ai.Tlbx.Inference;

public sealed record DecisionRequest
{
    public required DecisionModel Model { get; init; }
    public required DecisionInput Input { get; init; }
    public required IReadOnlyList<DecisionQuestion> Questions { get; init; }
    public string? PromptCacheKey { get; init; }
    /// <summary>OpenAI only. Disable the implicit cache boundary, honoring only explicit part breakpoints.</summary>
    public bool ExplicitCacheOnly { get; init; }
}

/// <summary>Shared evidence. Supply ordered content parts or an OpenAI conversation.</summary>
public sealed record DecisionInput(params IReadOnlyList<DecisionPart> Parts)
{
    public IReadOnlyList<ChatMessage>? Messages { get; private init; }

    public static implicit operator DecisionInput(string text) => new(new DecisionText(text));
    public static DecisionInput FromMessages(IReadOnlyList<ChatMessage> messages) => new() { Messages = messages };
}

public abstract record DecisionPart
{
    private protected DecisionPart() { }
    public bool CacheBreakpoint { get; init; }
}

public sealed record DecisionText(string Text) : DecisionPart;
public sealed record DecisionJson(JsonElement Data) : DecisionPart;

/// <summary>Supply either inline bytes or a provider-accessible URI, with the original MIME type.</summary>
public sealed record DecisionMedia(string MimeType, ReadOnlyMemory<byte> Data = default, Uri? Uri = null) : DecisionPart;

public abstract record DecisionQuestion(string Name, string Instructions)
{
    /// <summary>OpenAI reference images supplied alongside this question's instructions.</summary>
    public IReadOnlyList<DecisionMedia> Images { get; init; } = [];
}

public sealed record PredicateQuestion(string Name, string Instructions) : DecisionQuestion(Name, Instructions);

/// <summary>Each key is a possible result. Values describe when to select it.</summary>
public sealed record ChoiceQuestion(string Name, string Instructions, Dictionary<string, string> Choices)
    : DecisionQuestion(Name, Instructions);

/// <summary>Ordered from the lowest rating (index zero) to the highest.</summary>
public sealed record ScoreQuestion(string Name, string Instructions, IReadOnlyList<string> Levels)
    : DecisionQuestion(Name, Instructions);
