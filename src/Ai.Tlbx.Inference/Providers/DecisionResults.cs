using System.Globalization;
using System.Text.Json;

namespace Ai.Tlbx.Inference.Providers;

internal static class DecisionResults
{
    internal static async Task<DecisionResponse> ReadAsync(HttpResponseMessage response, DecisionModel model,
        IReadOnlyDictionary<string, DecisionQuestion> questions, CancellationToken ct)
    {
        if (!response.IsSuccessStatusCode)
        {
            var error = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            throw new HttpRequestException($"Decisions API returned {(int)response.StatusCode}: {error}", null, response.StatusCode);
        }

        using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        using var doc = await JsonDocument.ParseAsync(stream, cancellationToken: ct).ConfigureAwait(false);
        var root = doc.RootElement;
        var answers = new Dictionary<string, DecisionAnswer>(StringComparer.Ordinal);
        var openAi = model.GetProvider() == ProviderType.OpenAi;
        var items = root.GetProperty("answers");
        if (openAi)
        {
            foreach (var item in items.EnumerateArray()) Add(item.GetProperty("name").GetString(), item);
        }
        else
        {
            foreach (var item in items.EnumerateObject()) Add(item.Name, item.Value);
        }
        if (answers.Count != questions.Count) throw new JsonException("Decision response is missing answers.");

        var usage = root.GetProperty("usage");
        var tokens = new TokenUsage
        {
            InputTokens = usage.GetProperty(openAi ? "input_tokens" : "total_input_tokens").GetInt32(),
            OutputTokens = usage.TryGetProperty(openAi ? "output_tokens" : "total_output_tokens", out var output) ? output.GetInt32() : 0
        };
        if (openAi && usage.TryGetProperty("input_tokens_details", out var details))
            tokens = tokens with
            {
                CacheReadTokens = details.TryGetProperty("cached_tokens", out var reads) ? reads.GetInt32() : 0,
                CacheWriteTokens = details.TryGetProperty("cache_write_tokens", out var writes) ? writes.GetInt32() : 0
            };
        return new DecisionResponse(model, answers.AsReadOnly(), tokens);

        void Add(string? name, JsonElement item)
        {
            if (name == null || !questions.TryGetValue(name, out var question) || answers.ContainsKey(name))
                throw new JsonException("Unknown or duplicate decision name.");
            var type = item.GetProperty("type").GetString();
            if (openAi && type == "refusal")
            {
                answers.Add(name, new RefusalAnswer(name));
                return;
            }
            double? confidence = item.TryGetProperty("confidence", out var c) ? Probability(c) : null;
            DecisionAnswer answer = question switch
            {
                PredicateQuestion when type == (openAi ? "predicate" : "noul") =>
                    new PredicateAnswer(name, Probability(item.GetProperty(openAi ? "probability" : "noul")), confidence),
                ChoiceQuestion choice when type == "choice" => ReadChoice(item, choice, openAi, confidence),
                ScoreQuestion score when type == "score" => ReadScore(item, score, openAi, confidence),
                _ => throw new JsonException($"Unexpected answer type for '{name}'.")
            };
            answers.Add(name, answer);
        }
    }

    private static double Probability(JsonElement element)
    {
        var value = element.GetDouble();
        return value is >= 0 and <= 1 ? value : throw new JsonException("Probability outside [0,1].");
    }

    private static ChoiceAnswer ReadChoice(JsonElement item, ChoiceQuestion question, bool openAi, double? confidence)
    {
        var winner = item.GetProperty("choice").GetString();
        var values = new Dictionary<string, double>(StringComparer.Ordinal);
        var distribution = item.GetProperty("probabilities");
        if (openAi)
        {
            foreach (var entry in distribution.EnumerateArray())
                Add(entry.GetProperty("value").GetString(), entry.GetProperty("probability"));
        }
        else
        {
            foreach (var entry in distribution.EnumerateObject()) Add(entry.Name, entry.Value);
        }
        if (winner == null || !values.ContainsKey(winner) || values.Count != question.Choices.Count)
            throw new JsonException("Invalid winner or missing choices.");
        return new ChoiceAnswer(question.Name, winner, values.AsReadOnly(), confidence);

        void Add(string? key, JsonElement value)
        {
            if (key == null || !question.Choices.ContainsKey(key) || !values.TryAdd(key, Probability(value)))
                throw new JsonException("Unknown or duplicate choice.");
        }
    }

    private static ScoreAnswer ReadScore(JsonElement item, ScoreQuestion question, bool openAi, double? confidence)
    {
        var score = item.GetProperty("score").GetDouble();
        var probabilities = new double[question.Levels.Count];
        var legend = new string[probabilities.Length];
        var distribution = item.GetProperty("probabilities");
        if (openAi)
        {
            foreach (var entry in distribution.EnumerateArray())
                Add(entry.GetProperty("value").GetInt32(), entry.GetProperty("label"), entry.GetProperty("probability"));
        }
        else
        {
            var labels = item.GetProperty("legend");
            foreach (var entry in distribution.EnumerateObject())
            {
                if (!int.TryParse(entry.Name, NumberStyles.None, CultureInfo.InvariantCulture, out var index))
                    throw new JsonException("Invalid score index.");
                Add(index, labels.GetProperty(entry.Name), entry.Value);
            }
        }
        if (score < 0 || score > probabilities.Length - 1 || legend.Any(label => label == null))
            throw new JsonException("Invalid score or incomplete distribution.");
        return new ScoreAnswer(question.Name, score, Array.AsReadOnly(probabilities), Array.AsReadOnly(legend), confidence);

        void Add(int index, JsonElement label, JsonElement value)
        {
            if ((uint)index >= (uint)legend.Length || legend[index] != null)
                throw new JsonException("Unknown or duplicate score index.");
            legend[index] = label.GetString() ?? throw new JsonException("Missing level label.");
            probabilities[index] = Probability(value);
        }
    }
}
