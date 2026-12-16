using System.Net;
using System.Security.Cryptography;
using System.Text.Json;
using Ai.Tlbx.Inference.Configuration;
using Ai.Tlbx.Inference.Tests.Helpers;

namespace Ai.Tlbx.Inference.Tests.Client;

public sealed class DecisionTests
{
    private static DecisionRequest Request(DecisionModel model) => new()
    {
        Model = model,
        Input = "I was charged twice",
        Questions =
        [
            new PredicateQuestion("duplicate", "Was there a duplicate charge?"),
            new ChoiceQuestion("team", "Which team?", new() { ["billing"] = "Payments", ["support"] = "" }),
            new ScoreQuestion("severity", "How serious?", ["Low", "High"])
        ]
    };

    private const string OpenAi = """
        {"model":"gpt-6-luna","answers":[
          {"type":"score","name":"severity","score":0.65,"confidence":0.38,"probabilities":[
            {"value":1,"label":"High","probability":0.65},{"value":0,"label":"Low","probability":0.35}]},
          {"type":"predicate","name":"duplicate","probability":0.9},
          {"type":"choice","name":"team","choice":"billing","confidence":0.78,"probabilities":[
            {"value":"billing","probability":0.89},{"value":"support","probability":0.11}]}],
         "usage":{"input_tokens":2000,"input_tokens_details":{"cached_tokens":1000,"cache_write_tokens":500},"output_tokens":0}}
        """;
    private const string Google = """
        {"answers":{
          "team":{"type":"choice","choice":"billing","confidence":0.89,"probabilities":{"billing":0.89,"support":0.11}},
          "duplicate":{"type":"noul","noul":0.9,"confidence":0.9},
          "severity":{"type":"score","score":0.65,"confidence":0.38,"probabilities":{"1":0.65,"0":0.35},"legend":{"0":"Low","1":"High"}}},
         "usage":{"total_input_tokens":2000,"total_output_tokens":0,"total_tokens":2000}}
        """;

    private static HttpResponseMessage Reply(string json) => new(HttpStatusCode.OK) { Content = new StringContent(json) };

    private static async Task<DecisionResponse> Send(DecisionRequest request, string json,
        Action<HttpRequestMessage, JsonElement>? inspect = null, CancellationToken ct = default)
    {
        using var http = new HttpClient(new MockHttpHandler(async message =>
        {
            using var doc = JsonDocument.Parse(await message.Content!.ReadAsStringAsync(ct));
            inspect?.Invoke(message, doc.RootElement);
            return Reply(json);
        }));
        IAiInferenceClient client = new AiInferenceClient(http, new AiInferenceOptions().AddGoogle("google-key").AddOpenAi("open-key"));
        return await client.DecideAsync(request, ct);
    }

    [Theory]
    [InlineData(DecisionModel.Gpt6Luna, "gpt-6-luna")]
    [InlineData(DecisionModel.GeminiDecision1, "gemini-decision-1")]
    [InlineData(DecisionModel.GeminiDecision2, "gemini-decision-2")]
    public async Task MapsNativeRequestsAndPreservesIndependentConfidence(DecisionModel model, string apiName)
    {
        var openAi = model == DecisionModel.Gpt6Luna;
        var response = await Send(Request(model), openAi ? OpenAi : Google, (http, body) =>
        {
            Assert.Equal(HttpMethod.Post, http.Method);
            Assert.Equal(apiName, body.GetProperty("model").GetString());
            Assert.Equal("I was charged twice", body.GetProperty("input").GetString());
            var questions = body.GetProperty("questions");
            if (openAi)
            {
                Assert.Equal("https://api.openai.com/v1/decisions", http.RequestUri!.AbsoluteUri);
                Assert.Equal("Bearer open-key", http.Headers.Authorization!.ToString());
                Assert.Equal("predicate", questions[0].GetProperty("type").GetString());
                Assert.Equal("team", questions[1].GetProperty("name").GetString());
                Assert.Equal("Payments", questions[1].GetProperty("choices")[0].GetProperty("description").GetString());
                Assert.Equal("High", questions[2].GetProperty("levels")[1].GetProperty("label").GetString());
            }
            else
            {
                Assert.Equal("https://generativelanguage.googleapis.com/v1beta/decisions", http.RequestUri!.AbsoluteUri);
                Assert.Equal("google-key", http.Headers.GetValues("x-goog-api-key").Single());
                Assert.Equal("noul", questions.GetProperty("duplicate").GetProperty("type").GetString());
                Assert.Equal("Payments", questions.GetProperty("team").GetProperty("criteria").GetProperty("billing").GetString());
                Assert.Equal("Low", questions.GetProperty("severity").GetProperty("criteria")[0].GetString());
            }
        });
        Assert.Equal(model, response.Model);
        Assert.Equal(0.9, response.GetPredicate("duplicate").Probability);
        Assert.Equal(openAi ? null : (double?)0.9, response.GetPredicate("duplicate").Confidence);
        Assert.Equal("billing", response.GetChoice("team").Choice);
        Assert.Equal(0.11, response.GetChoice("team").Probabilities["support"]);
        Assert.Equal(openAi ? 0.78 : 0.89, response.GetChoice("team").Confidence);
        var score = response.GetScore("severity");
        Assert.Equal(0.65, score.Score);
        Assert.Equal(0.38, score.Confidence);
        Assert.Equal(0.35, score.Probabilities[0]);
        Assert.Equal("High", score.Legend[1]);
        Assert.Equal(2000, response.Usage.TotalTokens);
        Assert.Equal(openAi ? 1000 : 0, response.Usage.CacheReadTokens);
        Assert.Equal(openAi ? 500 : 0, response.Usage.CacheWriteTokens);
        Assert.Equal(openAi ? 0.0001225m : 0.0002m, response.Usage.EstimateCost(model).ProviderCost);
    }

    [Fact]
    public async Task OpenAiJsonImagesCacheAndPartialRefusal()
    {
        using var doc = JsonDocument.Parse("""{"role":"system","items":[1,2]}""");
        var request = Request(DecisionModel.Gpt6Luna);
        var result = await Send(request with
        {
            Input = new DecisionInput(new DecisionText("Look") { CacheBreakpoint = true }, new DecisionJson(doc.RootElement),
                new DecisionMedia("image/png", new byte[] { 1, 2, 3 })),
            Questions = [request.Questions[0] with { Images = [new("image/jpeg", Uri: new Uri("https://example.org/ref.jpg"))] },
                request.Questions[1], request.Questions[2]],
            PromptCacheKey = "order", ExplicitCacheOnly = true
        }, OpenAi.Replace("\"predicate\"", "\"refusal\""), (_, body) =>
        {
            var content = body.GetProperty("input")[0].GetProperty("content");
            Assert.Equal("explicit", content[0].GetProperty("prompt_cache_breakpoint").GetProperty("mode").GetString());
            Assert.Equal(2, content[1].GetProperty("data").GetProperty("items")[1].GetInt32());
            Assert.Equal("data:image/png;base64,AQID", content[2].GetProperty("image_url").GetString());
            Assert.Equal("order", body.GetProperty("prompt_cache_key").GetString());
            Assert.Equal("explicit", body.GetProperty("prompt_cache_options").GetProperty("mode").GetString());
            Assert.Equal("https://example.org/ref.jpg", body.GetProperty("questions")[0].GetProperty("instructions")[1].GetProperty("image_url").GetString());
        });
        Assert.IsType<RefusalAnswer>(result.Answers["duplicate"]);
        Assert.Throws<InvalidOperationException>(() => result.GetPredicate("duplicate"));
        Assert.Equal("billing", result.GetChoice("team").Choice);
    }

    [Fact]
    public async Task OpenAiConversationPreservesFunctionHistory()
    {
        var input = DecisionInput.FromMessages([
            new() { Role = ChatRole.System, Content = "Check" },
            new() { Role = ChatRole.User, Content = "Order" },
            new() { Role = ChatRole.Assistant, ToolCalls = [new() { Id = "call1", Name = "lookup", Arguments = "{}" }] },
            new() { Role = ChatRole.Tool, ToolCallId = "call1", Content = "paid" }
        ]);
        await Send(Request(DecisionModel.Gpt6Luna) with { Input = input }, OpenAi, (_, body) =>
        {
            var items = body.GetProperty("input");
            Assert.Equal("system", items[0].GetProperty("role").GetString());
            Assert.Equal("function_call", items[2].GetProperty("type").GetString());
            Assert.Equal("function_call_output", items[3].GetProperty("type").GetString());
            Assert.Equal("call1", items[3].GetProperty("call_id").GetString());
            Assert.Equal("paid", items[3].GetProperty("output").GetString());
        });
    }

    [Fact]
    public async Task GoogleSerializesOrderedMediaAndJsonText()
    {
        using var doc = JsonDocument.Parse("""{"id":42}""");
        var input = new DecisionInput(new DecisionJson(doc.RootElement),
            new DecisionMedia("application/pdf", new byte[] { 1, 2, 3 }),
            new DecisionMedia("audio/wav", Uri: new Uri("https://example.org/test.wav")),
            new DecisionMedia("video/mp4", new byte[] { 2 }), new DecisionMedia("image/jpeg", new byte[] { 3 }));
        await Send(Request(DecisionModel.GeminiDecision2) with { Input = input }, Google, (_, body) =>
        {
            var parts = body.GetProperty("input");
            Assert.Equal(doc.RootElement.GetRawText(), parts[0].GetProperty("text").GetString());
            Assert.Equal("document", parts[1].GetProperty("type").GetString());
            Assert.Equal("AQID", parts[1].GetProperty("data").GetString());
            Assert.Equal("https://example.org/test.wav", parts[2].GetProperty("uri").GetString());
            Assert.Equal("video", parts[3].GetProperty("type").GetString());
            Assert.Equal("image", parts[4].GetProperty("type").GetString());
        });
    }

    [Theory]
    [InlineData("global", "aiplatform.googleapis.com")]
    [InlineData("eu", "aiplatform.eu.rep.googleapis.com")]
    [InlineData("us", "aiplatform.us.rep.googleapis.com")]
    public async Task VertexUsesOAuthAndLocationSpecificRoute(string location, string host)
    {
        using var rsa = RSA.Create(2048);
        var credentials = JsonSerializer.Serialize(new { client_email = "test@example.org", private_key = rsa.ExportPkcs8PrivateKeyPem() });
        var calls = 0;
        using var http = new HttpClient(new MockHttpHandler(message =>
        {
            calls++;
            if (message.RequestUri!.Host == "oauth2.googleapis.com")
                return Task.FromResult(Reply("""{"access_token":"synthetic","expires_in":3600}"""));
            Assert.Equal($"https://{host}/v1/projects/project/locations/{location}/decisions", message.RequestUri.AbsoluteUri);
            Assert.Equal("Bearer synthetic", message.Headers.Authorization!.ToString());
            Assert.False(message.Headers.Contains("x-goog-api-key"));
            return Task.FromResult(Reply(Google));
        }));
        var client = new AiInferenceClient(http, new AiInferenceOptions().AddGoogle(credentials, "project", location));
        await Assert.ThrowsAsync<NotSupportedException>(() => client.DecideAsync(Request(DecisionModel.GeminiDecision1)));
        Assert.Equal(0, calls);
        await client.DecideAsync(Request(DecisionModel.GeminiDecision2));
        Assert.Equal(2, calls);
    }

    [Fact]
    public async Task RejectsInvalidInputsBeforeSending()
    {
        using var http = new HttpClient(new MockHttpHandler(_ => throw new InvalidOperationException("Unexpected HTTP")));
        var client = new AiInferenceClient(http, new AiInferenceOptions().AddOpenAi("key").AddGoogle("key"));
        var openAi = Request(DecisionModel.Gpt6Luna);
        var google = Request(DecisionModel.GeminiDecision1);
        await Assert.ThrowsAsync<ArgumentException>(() => client.DecideAsync(openAi with { Questions = [] }));
        await Assert.ThrowsAsync<ArgumentException>(() => client.DecideAsync(google with { Questions = [google.Questions[0], google.Questions[0]] }));
        await Assert.ThrowsAsync<ArgumentException>(() => client.DecideAsync(google with { Questions = [new PredicateQuestion("bad name", "?")] }));
        await Assert.ThrowsAsync<ArgumentException>(() => client.DecideAsync(google with { Questions = [new ChoiceQuestion("x", "?", new() { ["A"] = "" })] }));
        await Assert.ThrowsAsync<ArgumentException>(() => client.DecideAsync(openAi with { Questions = [new ScoreQuestion("x", "?", Enumerable.Repeat("x", 11).ToArray())] }));
        await Assert.ThrowsAsync<NotSupportedException>(() => client.DecideAsync(openAi with { Input = new DecisionInput(new DecisionMedia("audio/wav", new byte[] { 1 })) }));
        await Assert.ThrowsAsync<NotSupportedException>(() => client.DecideAsync(google with { PromptCacheKey = "x" }));
        await Assert.ThrowsAsync<NotSupportedException>(() => client.DecideAsync(google with { Input = DecisionInput.FromMessages([]) }));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => client.DecideAsync(openAi, new CancellationToken(true)));
    }

    [Theory]
    [InlineData(DecisionModel.Gpt6Luna, 400)]
    [InlineData(DecisionModel.GeminiDecision1, 1000)]
    [InlineData(DecisionModel.GeminiDecision2, 1000)]
    public async Task QuestionLimitAppliesPerModel(DecisionModel model, int limit)
    {
        var questions = Enumerable.Range(0, limit + 1).Select(i => new PredicateQuestion($"q{i}", "?")).ToArray();
        await Assert.ThrowsAsync<ArgumentException>(() => Send(Request(model) with { Questions = questions }, ""));
        var sent = false;
        await Assert.ThrowsAsync<JsonException>(() => Send(Request(model) with { Questions = questions[..limit] },
            model == DecisionModel.Gpt6Luna ? """{"answers":[]}""" : """{"answers":{}}""", (_, _) => sent = true));
        Assert.True(sent);
    }

    [Theory]
    [InlineData("0.89", "1.1")]
    [InlineData("duplicate", "unknown")]
    [InlineData("severity", "team")]
    [InlineData("support", "billing")]
    [InlineData("noul", "score")]
    public async Task MalformedResponsesCannotProduceAnAction(string original, string replacement)
    {
        await Assert.ThrowsAsync<JsonException>(() => Send(Request(DecisionModel.GeminiDecision2), Google.Replace(original, replacement)));
    }
}
