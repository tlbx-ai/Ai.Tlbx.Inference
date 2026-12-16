using System.Text.Json;
using System.Text.Json.Nodes;

namespace Ai.Tlbx.Inference.Providers;

internal sealed partial class GoogleProvider
{
    public async Task<DecisionResponse> DecideAsync(DecisionRequest request,
        IReadOnlyDictionary<string, DecisionQuestion> questions, CancellationToken ct)
    {
        var url = IsVertex ? VertexDecisionsUrl(request.Model, _projectId!, _location!) :
            $"{_context.BaseUrl}/v1beta/decisions";
        var items = new JsonObject();
        foreach (var question in questions.Values)
        {
            var item = new JsonObject { ["instructions"] = question.Instructions };
            switch (question)
            {
                case PredicateQuestion:
                    item["type"] = "noul";
                    break;
                case ChoiceQuestion choice:
                    item["type"] = "choice";
                    var choices = new JsonObject();
                    foreach (var (key, description) in choice.Choices) choices.Add(key, description);
                    item["criteria"] = choices;
                    break;
                case ScoreQuestion score:
                    item["type"] = "score";
                    var levels = new JsonArray();
                    foreach (var level in score.Levels) levels.Add((JsonNode)level);
                    item["criteria"] = levels;
                    break;
            }
            items.Add(question.Name, item);
        }
        var body = new JsonObject
        {
            ["model"] = request.Model.ToApiName(), ["input"] = DecisionEvidence(request.Input), ["questions"] = items
        };
        var bytes = SerializeToUtf8Bytes(body);
        using var response = await _context.SendAsync(async token =>
        {
            var message = await CreateHttpRequestAsync(bytes, url, token).ConfigureAwait(false);
            if (!IsVertex) message.Headers.Add("x-goog-api-key", _context.ApiKey);
            return message;
        }, ct).ConfigureAwait(false);
        return await DecisionResults.ReadAsync(response, request.Model, questions, ct).ConfigureAwait(false);
    }

    internal static string VertexDecisionsUrl(DecisionModel model, string project, string location)
    {
        if (!DecisionModelCatalog.Get(model).SupportsVertex)
            throw new NotSupportedException("Vertex Decisions requires Gemini Decision 2.");
        ArgumentException.ThrowIfNullOrWhiteSpace(project);
        var host = location switch
        {
            "global" => "aiplatform.googleapis.com",
            "us" or "eu" => $"aiplatform.{location}.rep.googleapis.com",
            _ => throw new NotSupportedException("Vertex Decisions supports global, us and eu locations.")
        };
        return $"https://{host}/v1/projects/{Uri.EscapeDataString(project)}/locations/{location}/decisions";
    }

    private JsonNode DecisionEvidence(DecisionInput input)
    {
        if (input.Messages != null) throw new NotSupportedException("Google Decisions requires content parts.");
        if (input.Parts.Count == 0) throw new ArgumentException("Decision input is empty.");
        if (input.Parts.Any(part => part.CacheBreakpoint))
            throw new NotSupportedException("Google Decisions does not support cache breakpoints.");
        if (input.Parts is [DecisionText text])
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(text.Text);
            return JsonValue.Create(text.Text);
        }
        var content = new JsonArray();
        foreach (var part in input.Parts)
        {
            content.Add((JsonNode)(part switch
            {
                DecisionText t when !string.IsNullOrEmpty(t.Text) => new JsonObject { ["type"] = "text", ["text"] = t.Text },
                DecisionJson json when json.Data.ValueKind is JsonValueKind.Array or JsonValueKind.Object =>
                    new JsonObject { ["type"] = "text", ["text"] = json.Data.GetRawText() },
                DecisionMedia media => DecisionMediaPart(media),
                _ => throw new ArgumentException("Expected text, JSON object or array, or a supported media part.")
            }));
        }
        return content;
    }

    private JsonObject DecisionMediaPart(DecisionMedia media)
    {
        if (media.Data.IsEmpty == (media.Uri == null))
            throw new ArgumentException("Supply exactly one media source, either bytes or URI.");
        var type = media.MimeType switch
        {
            "application/pdf" => "document",
            "image/png" or "image/jpeg" or "image/webp" or "image/heic" or "image/heif" => "image",
            "image/gif" or "image/bmp" or "image/tiff" when !IsVertex => "image",
            "audio/wav" or "audio/mp3" or "audio/mpeg" or "audio/aiff" or "audio/aac" or "audio/ogg" or
                "audio/flac" or "audio/m4a" or "audio/opus" or "audio/webm" or "audio/l16" or "audio/alaw" or "audio/mulaw" => "audio",
            "video/mp4" or "video/mpeg" or "video/mov" or "video/avi" or "video/webm" or "video/wmv" or
                "video/x-flv" or "video/3gpp" => "video",
            _ => throw new NotSupportedException($"Unsupported Google Decisions MIME type: {media.MimeType}.")
        };
        var part = new JsonObject { ["type"] = type, ["mime_type"] = media.MimeType };
        if (media.Uri is { } uri)
        {
            if (!uri.IsAbsoluteUri || (uri.Scheme != "https" && !(IsVertex && uri.Scheme is "gs" or "http")))
                throw new ArgumentException("Use an HTTPS URI, or a gs:// or HTTP URI on Vertex.");
            part["uri"] = uri.AbsoluteUri;
        }
        else part["data"] = Convert.ToBase64String(media.Data.Span);
        return part;
    }
}
