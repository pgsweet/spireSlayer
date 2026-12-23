using System.Text.Json;

namespace SpireObserver;

// A pending plan is bound to one uninterrupted, stable decision. Only the
// current capture's native delegates can be invoked, never data from Python.
internal sealed class Pilot(string directory)
{
    private static readonly JsonSerializerOptions Json = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };
    private sealed record Reply(Guid Request, string? ActionId, string? Label, string? Error);
    private byte[]? last;
    private Guid request;
    private Reply? preview;
    private long requestedAt, previewAt, sentAt;
    private bool pending;
    private byte[]? sent;
    private readonly List<string> history = [];

    public IReadOnlyList<string> History => history;
    public bool Running { get; private set; }
    public string Status { get; private set; } = "Ready";
    public string Next { get; private set; } = "";
    public int DelayMs { get; private set; } = 1500;
    public void Adjust(int steps) => DelayMs = Math.Clamp(DelayMs + steps * 250, 250, 5000);

    public void Wait(string reason)
    {
        last = null;
        request = Guid.Empty;
        preview = null;
        Next = "";
        Status = reason;
    }

    public void Pause(string reason)
    {
        Running = false;
        Wait(reason);
    }

    public void Toggle()
    {
        if (Running) Pause("Paused by player");
        else if (!pending)
        {
            Wait("Checking hand");
            Running = true;
        }
    }

    public void NewFight()
    {
        Pause("Ready");
        pending = false;
        sent = null;
        history.Clear();
    }

    public void Completed(string description)
    {
        pending = false;
        history.Add(description);
        if (history.Count > 4) history.RemoveAt(0);
        Wait("Resolving move");
    }

    public void CheckTimeout(long now)
    {
        if (pending && now - sentAt > 15000)
            Pause("Move unconfirmed · manual play required");
    }

    public void Tick(long now, object frame, Dictionary<string, Action> commands)
    {
        if (!Running || pending) return;
        byte[] current = JsonSerializer.SerializeToUtf8Bytes(frame, Json);
        if (sent is not null)
        {
            if (current.AsSpan().SequenceEqual(sent)) return;
            sent = null;
        }
        if (!current.AsSpan().SequenceEqual(last))
        {
            Wait("Checking hand");
            last = current;
            return;
        }
        if (request == Guid.Empty)
        {
            request = Guid.NewGuid();
            requestedAt = now;
            string path = Path.Combine(directory, "request.json");
            File.WriteAllBytes(path + ".tmp", JsonSerializer.SerializeToUtf8Bytes(new { request, frame }, Json));
            File.Move(path + ".tmp", path, true);
            Status = "Waiting for model";
            return;
        }
        if (preview is null)
        {
            if (now - requestedAt > 4000)
            {
                Pause("Model timed out");
                return;
            }
            string path = Path.Combine(directory, "reply.json");
            if (!File.Exists(path)) return;
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
            if (stream.Length > 4096) throw new InvalidDataException("Oversized response");
            var reply = JsonSerializer.Deserialize<Reply>(stream, Json);
            if (reply is null || reply.Request != request) return;
            if (reply.Error != null || string.IsNullOrWhiteSpace(reply.ActionId) ||
                string.IsNullOrWhiteSpace(reply.Label) || !commands.ContainsKey(reply.ActionId))
            {
                Pause("Unsupported decision · play manually");
                return;
            }
            preview = reply;
            previewAt = now;
        }
        long left = DelayMs - (now - previewAt);
        Status = "Next move";
        Next = $"{Math.Max(0, left) / 1000.0:0.0}s · {preview.Label}";
        if (left > 0) return;
        if (!commands.TryGetValue(preview.ActionId!, out var execute))
        {
            Pause("Move unavailable");
            return;
        }
        sent = current;
        sentAt = now;
        pending = true;
        Wait("Resolving move");
        execute();
    }
}
