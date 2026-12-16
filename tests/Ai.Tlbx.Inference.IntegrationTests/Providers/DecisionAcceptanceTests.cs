namespace Ai.Tlbx.Inference.IntegrationTests.Providers;

public sealed class DecisionAcceptanceTests
{
    public static IEnumerable<object[]> Models => LiveTestManifest.Decisions.Select(d => new object[] { d.Model });

    [RequiresEnvironmentTheory(LiveTestManifest.DecisionAcceptanceOptIn)]
    [MemberData(nameof(Models))]
    public async Task EvaluatesAllQuestionTypes(DecisionModel model)
    {
        Assert.Equal("1", Environment.GetEnvironmentVariable(LiveTestManifest.DecisionAcceptanceOptIn));

        using var context = IntegrationScenarioHelper.CreateClient(model.GetProvider());
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(45));
        var result = await context.Client.DecideAsync(new DecisionRequest
        {
            Model = model,
            Input = "I was charged twice for the same order. Please refund the duplicate charge.",
            Questions =
            [
                new PredicateQuestion("duplicate", "Does the customer report a duplicate charge?"),
                new ChoiceQuestion("team", "Which team should handle this?", new()
                {
                    ["billing"] = "Payments and refunds", ["shipping"] = "Delivery and tracking"
                }),
                new ScoreQuestion("severity", "How serious is the issue?", ["Minor", "Moderate", "Severe"])
            ]
        }, timeout.Token);
        Assert.True(result.Usage.InputTokens > 0);
        Assert.Equal(0, result.Usage.OutputTokens);
        Assert.True(result.GetPredicate("duplicate").Probability > 0.5);
        Assert.Equal("billing", result.GetChoice("team").Choice);
        Assert.InRange(result.GetScore("severity").Score, 0, 2);
        Assert.Equal(3, result.GetScore("severity").Probabilities.Count);
    }
}
