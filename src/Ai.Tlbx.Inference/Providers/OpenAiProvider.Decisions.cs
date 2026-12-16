using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Ai.Tlbx.Inference.Providers;

internal sealed partial class OpenAiProvider
{
    public async Task<DecisionResponse> DecideAsync(DecisionRequest request,
        IReadOnlyDictionary<string, DecisionQuestion> questions, CancellationToken ct)
    {
        var items = new JsonArray();
        foreach (var question in questions.Values)
        {
            var item = new JsonObject { ["name"] = question.Name, ["instructions"] = question.Instructions };
            if (question.Images.Count != 0)
            {
                var instructions = new JsonArray(new JsonObject { ["type"] = "input_text", ["text"] = question.Instructions });
                foreach (var image in question.Images)
                {
                    if (image.CacheBreakpoint) throw new ArgumentException("Cannot cache question instructions.");
                    instructions.Add((JsonNode)DecisionImage(image));
                }
                item["instructions"] = instructions;
            }
            switch (question)
            {
                case PredicateQuestion:
                    item["type"] = "predicate";
                    break;
                case ChoiceQuestion choice:
                    item["type"] = "choice";
                    var choices = new JsonArray();
                    foreach (var (value, description) in choice.Choices)
                        choices.Add((JsonNode)new JsonObject { ["value"] = value, ["description"] = description });
                    item["choices"] = choices;
                    break;
                case ScoreQuestion score:
                    item["type"] = "score";
                    var levels = new JsonArray();
                    foreach (var level in score.Levels)
                        levels.Add((JsonNode)new JsonObject { ["label"] = level });
                    item["levels"] = levels;
                    break;
            }
            items.Add((JsonNode)item);
        }

        var body = new JsonObject
        {
            ["model"] = request.Model.ToApiName(), ["input"] = DecisionEvidence(request.Input), ["questions"] = items
        };
        if (request.PromptCacheKey != null) body["prompt_cache_key"] = request.PromptCacheKey;
        if (request.ExplicitCacheOnly) body["prompt_cache_options"] = new JsonObject { ["mode"] = "explicit" };
        var bytes = SerializeToUtf8Bytes(body);
        using var response = await _context.SendAsync(() => CreateHttpRequest(bytes, "/v1/decisions"), ct).ConfigureAwait(false);
        return await DecisionResults.ReadAsync(response, request.Model, questions, ct).ConfigureAwait(false);
    }

    private static JsonNode DecisionEvidence(DecisionInput input)
    {
        if (input.Messages != null)
        {
            if (input.Parts.Count != 0 || input.Messages.Count == 0)
                throw new ArgumentException("Provide either conversation messages or content parts.");
            return DecisionHistory(input.Messages);
        }
        if (input.Parts is [DecisionText { CacheBreakpoint: false } text])
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(text.Text);
            return JsonValue.Create(text.Text);
        }
        if (input.Parts.Count == 0) throw new ArgumentException("Decision input is empty.");
        if (input.Parts.Count(p => p.CacheBreakpoint) > 4)
            throw new ArgumentException("OpenAI supports at most four explicit cache breakpoints.");
        var content = new JsonArray();
        foreach (var part in input.Parts)
        {
            var node = part switch
            {
                DecisionText t when !string.IsNullOrEmpty(t.Text) => new JsonObject { ["type"] = "input_text", ["text"] = t.Text },
                DecisionMedia media => DecisionImage(media),
                DecisionJson json when !json.CacheBreakpoint => DecisionJsonPart(json.Data),
                _ => throw new ArgumentException("Expected text, image or JSON. Cache breakpoints require text or images.")
            };
            if (part.CacheBreakpoint) node["prompt_cache_breakpoint"] = new JsonObject { ["mode"] = "explicit" };
            content.Add((JsonNode)node);
        }
        return new JsonArray(new JsonObject { ["role"] = "user", ["content"] = content });
    }

    private static JsonObject DecisionJsonPart(JsonElement data)
    {
        if (data.ValueKind != JsonValueKind.Object && (data.ValueKind != JsonValueKind.Array ||
            data.EnumerateArray().Any(item => item.ValueKind != JsonValueKind.Object)))
            throw new ArgumentException("OpenAI JSON input must be an object or an array of objects.");

        var count = 0;
        void Validate(JsonElement value, int depth)
        {
            if (++count > 10_000 || (depth > 32 && value.ValueKind is JsonValueKind.Object or JsonValueKind.Array))
                throw new ArgumentException("OpenAI JSON exceeds 10,000 values or 32 container levels.");
            if (value.ValueKind == JsonValueKind.Object)
                foreach (var property in value.EnumerateObject()) Validate(property.Value, depth + 1);
            if (value.ValueKind == JsonValueKind.Array)
                foreach (var child in value.EnumerateArray()) Validate(child, depth + 1);
        }
        Validate(data, 1);
        var node = JsonNode.Parse(data.GetRawText());
        if (Encoding.UTF8.GetByteCount(node!.ToJsonString()) > 256 * 1024)
            throw new ArgumentException("OpenAI JSON input exceeds 256 KiB.");
        return new JsonObject { ["type"] = "input_json", ["data"] = node };
    }

    private static JsonObject DecisionImage(DecisionMedia image)
    {
        if (image.MimeType is not ("image/jpeg" or "image/png" or "image/webp" or "image/gif"))
            throw new NotSupportedException("OpenAI Decisions accepts PNG, JPEG, WebP or GIF images.");
        if (image.Data.IsEmpty == (image.Uri == null) ||
            image.Uri is not null and not { IsAbsoluteUri: true, Scheme: "https" or "http" })
            throw new ArgumentException("Supply image bytes or an absolute HTTP(S) URL.");
        var url = image.Uri?.AbsoluteUri ?? $"data:{image.MimeType};base64,{Convert.ToBase64String(image.Data.Span)}";
        return new JsonObject { ["type"] = "input_image", ["image_url"] = url };
    }

    private static JsonArray DecisionHistory(IReadOnlyList<ChatMessage> messages)
    {
        var items = new JsonArray();
        var calls = new HashSet<string>(StringComparer.Ordinal);
        foreach (var message in messages)
        {
            if (message.Role != ChatRole.Assistant && message.ToolCalls is { Count: > 0 })
                throw new ArgumentException("Only assistant messages may contain function calls.");
            if (message.Role != ChatRole.User && message.Attachments is { Count: > 0 })
                throw new NotSupportedException("Attach history images to user messages.");
            if (message.Role == ChatRole.Tool)
            {
                if (message.ToolCallId == null || !calls.Remove(message.ToolCallId))
                    throw new ArgumentException("A tool output must reference an earlier function call.");
                items.Add((JsonNode)new JsonObject { ["type"] = "function_call_output", ["call_id"] = message.ToolCallId,
                    ["output"] = message.Content ?? "" });
                continue;
            }

            var role = message.Role switch
            {
                ChatRole.User => "user",
                ChatRole.Assistant => "assistant",
                ChatRole.System => "system",
                _ => throw new NotSupportedException("Opaque provider items cannot be evaluated as conversation messages.")
            };
            if (message.Attachments is { Count: > 0 })
            {
                var content = new JsonArray();
                if (message.Content != null) content.Add((JsonNode)new JsonObject { ["type"] = "input_text", ["text"] = message.Content });
                foreach (var image in message.Attachments) content.Add((JsonNode)DecisionImage(new(image.MimeType, image.Content)));
                items.Add((JsonNode)new JsonObject { ["role"] = role, ["content"] = content });
            }
            else if (message.Content != null)
                items.Add((JsonNode)new JsonObject { ["role"] = role, ["content"] = message.Content });
            else if (message.ToolCalls is not { Count: > 0 })
                throw new ArgumentException("Empty history message.");

            foreach (var call in message.ToolCalls ?? [])
            {
                if (string.IsNullOrWhiteSpace(call.Id) || call.Id.Length > 64 || !calls.Add(call.Id))
                    throw new ArgumentException("Invalid or duplicate function call ID.");
                items.Add((JsonNode)new JsonObject { ["type"] = "function_call", ["call_id"] = call.Id,
                    ["name"] = call.Name, ["arguments"] = call.Arguments });
            }
        }
        return items;
    }
}
