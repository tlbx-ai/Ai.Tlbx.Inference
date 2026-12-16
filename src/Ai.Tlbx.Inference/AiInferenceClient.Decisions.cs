using System.Text;
using Ai.Tlbx.Inference.Providers;

namespace Ai.Tlbx.Inference;

public sealed partial class AiInferenceClient
{
    public Task<DecisionResponse> DecideAsync(DecisionRequest request, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ct.ThrowIfCancellationRequested();
        var model = DecisionModelCatalog.Get(request.Model);
        ArgumentNullException.ThrowIfNull(request.Input);
        ArgumentNullException.ThrowIfNull(request.Questions);
        if (request.Questions.Count < 1 || request.Questions.Count > model.MaxQuestions)
            throw new ArgumentException($"Expected 1 to {model.MaxQuestions} questions.", nameof(request));
        if (request.PromptCacheKey is { Length: > 64 })
            throw new ArgumentException("Prompt cache keys cannot exceed 64 characters.", nameof(request));
        if (!model.SupportsPromptCaching && (request.PromptCacheKey != null || request.ExplicitCacheOnly))
            throw new NotSupportedException("Decisions prompt caching requires OpenAI.");

        var questions = new Dictionary<string, DecisionQuestion>(StringComparer.Ordinal);
        foreach (var question in request.Questions)
        {
            ArgumentNullException.ThrowIfNull(question);
            ArgumentException.ThrowIfNullOrWhiteSpace(question.Name);
            ArgumentException.ThrowIfNullOrWhiteSpace(question.Instructions);
            if (model.Provider == ProviderType.Google && (question.Name.Length > 64 ||
                question.Name.Any(c => !char.IsAsciiLetterOrDigit(c) && c is not ('_' or '-'))))
                throw new ArgumentException("Google question names must match [A-Za-z0-9_-]{1,64}.");
            if (!model.SupportsQuestionImages && question.Images.Count != 0)
                throw new NotSupportedException("Google question instructions must be text.");
            // Snapshot mutable criteria before awaiting HTTP. Responses are checked against the sent options.
            DecisionQuestion snapshot = question switch
            {
                PredicateQuestion => question,
                ChoiceQuestion choice => ValidateChoices(choice, model),
                ScoreQuestion score when score.Levels.Count >= 2 && score.Levels.Count <= model.MaxScoreLevels
                    && !score.Levels.Any(string.IsNullOrWhiteSpace) => score with { Levels = score.Levels.ToArray() },
                ScoreQuestion => throw new ArgumentException($"Expected 2 to {model.MaxScoreLevels} non-empty levels."),
                _ => throw new NotSupportedException("Unknown decision question type.")
            };
            if (!questions.TryAdd(question.Name, snapshot))
                throw new ArgumentException($"Duplicate question name '{question.Name}'.");
        }

        var provider = (IDecisionProvider)GetProvider(model.Provider);
        return provider.DecideAsync(request, questions, ct);
    }

    private static ChoiceQuestion ValidateChoices(ChoiceQuestion question, DecisionModelDescriptor model)
    {
        if (question.Choices.Count < 2 || question.Choices.Count > model.MaxChoices)
            throw new ArgumentException($"Expected 2 to {model.MaxChoices} choices.");
        foreach (var (key, description) in question.Choices)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(key);
            ArgumentNullException.ThrowIfNull(description);
            if (model.Provider == ProviderType.Google &&
                (key.EnumerateRunes().Count() > 128 || Encoding.UTF8.GetByteCount(key) > 512 ||
                 key[0] == ' ' || key[^1] == ' ' || key.Any(c => char.IsControl(c) || (char.IsWhiteSpace(c) && c != ' '))))
                throw new ArgumentException("Invalid Google choice key. Use up to 128 characters with internal ASCII spaces only.");
        }
        return question with { Choices = new(question.Choices, StringComparer.Ordinal) };
    }
}
