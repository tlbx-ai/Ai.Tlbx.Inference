namespace Ai.Tlbx.Inference;

public enum DecisionModel
{
    Gpt6Luna,
    GeminiDecision1,
    GeminiDecision2
}

public sealed record DecisionModelDescriptor(
    DecisionModel Model, string ApiName, ProviderType Provider,
    int MaxQuestions, int MaxScoreLevels, bool SupportsVertex)
{
    public int MaxChoices => 255;
    public bool SupportsAudio => Provider == ProviderType.Google;
    public bool SupportsVideo => Provider == ProviderType.Google;
    public bool SupportsPdf => Provider == ProviderType.Google;
    public bool SupportsConversation => Provider == ProviderType.OpenAi;
    public bool SupportsPromptCaching => Provider == ProviderType.OpenAi;
    public bool SupportsQuestionImages => Provider == ProviderType.OpenAi;
}

public static class DecisionModelCatalog
{
    public static IReadOnlyList<DecisionModelDescriptor> All { get; } = Array.AsReadOnly<DecisionModelDescriptor>(
    [
        new(DecisionModel.Gpt6Luna, "gpt-6-luna", ProviderType.OpenAi, 400, 10, false),
        new(DecisionModel.GeminiDecision1, "gemini-decision-1", ProviderType.Google, 1000, 255, false),
        new(DecisionModel.GeminiDecision2, "gemini-decision-2", ProviderType.Google, 1000, 255, true)
    ]);

    public static DecisionModelDescriptor Get(DecisionModel model) =>
        All.FirstOrDefault(d => d.Model == model) ?? throw new ArgumentOutOfRangeException(nameof(model));

    public static string ToApiName(this DecisionModel model) => Get(model).ApiName;
    public static ProviderType GetProvider(this DecisionModel model) => Get(model).Provider;
}
