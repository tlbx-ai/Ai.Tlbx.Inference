namespace Ai.Tlbx.Inference.Providers;

internal interface IDecisionProvider
{
    Task<DecisionResponse> DecideAsync(DecisionRequest request,
        IReadOnlyDictionary<string, DecisionQuestion> questions, CancellationToken ct);
}
