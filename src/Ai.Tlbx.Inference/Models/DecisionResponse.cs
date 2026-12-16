namespace Ai.Tlbx.Inference;

public sealed record DecisionResponse(
    DecisionModel Model, IReadOnlyDictionary<string, DecisionAnswer> Answers, TokenUsage Usage)
{
    public PredicateAnswer GetPredicate(string name) => Get<PredicateAnswer>(name);
    public ChoiceAnswer GetChoice(string name) => Get<ChoiceAnswer>(name);
    public ScoreAnswer GetScore(string name) => Get<ScoreAnswer>(name);

    private T Get<T>(string name) where T : DecisionAnswer =>
        Answers[name] is T answer ? answer :
            throw new InvalidOperationException($"Decision '{name}' returned {Answers[name].GetType().Name}, expected {typeof(T).Name}.");
}

/// <summary>Confidence is provider-defined. OpenAI predicates have no separate confidence value.</summary>
public abstract record DecisionAnswer(string Name, double? Confidence);
public sealed record PredicateAnswer(string Name, double Probability, double? Confidence) : DecisionAnswer(Name, Confidence);
public sealed record ChoiceAnswer(string Name, string Choice, IReadOnlyDictionary<string, double> Probabilities,
    double? Confidence) : DecisionAnswer(Name, Confidence);
public sealed record ScoreAnswer(string Name, double Score, IReadOnlyList<double> Probabilities,
    IReadOnlyList<string> Legend, double? Confidence) : DecisionAnswer(Name, Confidence);
public sealed record RefusalAnswer(string Name) : DecisionAnswer(Name, null);
