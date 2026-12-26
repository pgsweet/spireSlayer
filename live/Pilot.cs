using System.Text.Json;

namespace SpireObserver;

// A pending plan is bound to one uninterrupted, stable decision. Only the
// current capture's native delegates can be invoked, never data from Python.
internal sealed class Pilot(string directory, bool audit = false)
{
    private static readonly JsonSerializerOptions Json = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };
    private sealed record Reply(Guid Request, string? ActionId, string? Label, string? Error,
                                JsonElement? Route = null);
    private byte[]? last;
    private Guid request;
    private Reply? preview;
    private long requestedAt, previewAt, sentAt;
    private bool pending;
    private string? menuMove;
    private byte[]? sent;
    private readonly List<string> history = [];

    // The opt-in log lives beside the temporary session. It never supplies
    // commands, and only records a dispatch after its local handler returns.
    private void Record(object entry)
    {
        try
        {
            File.AppendAllText(directory + ".jsonl", JsonSerializer.Serialize(entry, Json) + "\n");
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            audit = false;
            Console.Error.WriteLine("Spire Observer could not continue the decision audit.");
        }
    }

    public IReadOnlyList<string> History => history;
    public RouteGuide? Guide { get; private set; }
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
        if (audit && Running) Record(new { @event = "pause", reason });
        Running = false;
        Wait(reason);
    }

    public void Toggle()
    {
        if (Running) Pause("Paused by player");
        else if (!pending || menuMove != null)
        {
            Wait("Checking decision");
            Running = true;
        }
    }

    public void NewRun()
    {
        Pause("Ready");
        Guide = null;
        pending = false;
        menuMove = null;
        sent = null;
        history.Clear();
    }

    public void Completed(string description)
    {
        pending = false;
        menuMove = null;
        history.Add(description);
        if (history.Count > 4) history.RemoveAt(0);
        Wait("Resolving move");
    }

    public void CheckTimeout(long now)
    {
        if (pending && now - sentAt > 15000)
        {
            pending = false;
            menuMove = null;
            Pause("Move unconfirmed · manual play required");
        }
    }

    public void Tick(long now, object frame, Dictionary<string, Action> commands,
                     bool menu = false, ulong screen = 0, string? mechanical = null,
                     bool handPrompt = false, RouteMap? map = null)
    {
        // A combat action can suspend until its own hand selection is answered.
        // Keep all ordinary actions blocked while the executor is still busy.
        if (!Running || (pending && menuMove == null && !(menu && handPrompt))) return;
        byte[] current = JsonSerializer.SerializeToUtf8Bytes(new { screen, frame }, Json);
        if (sent is not null)
        {
            if (current.AsSpan().SequenceEqual(sent)) return;
            // Noncombat buttons don't produce combat executor events. Wait for
            // a different actionable screen/offer before advancing the history.
            if (menuMove != null) Completed(menuMove);
            sent = null;
        }
        if (!current.AsSpan().SequenceEqual(last))
        {
            Wait("Checking decision");
            last = current;
            return;
        }
        if (mechanical != null && preview == null)
        {
            if (!menu || commands.Count != 1) throw new InvalidOperationException("Ambiguous navigation");
            preview = new Reply(Guid.Empty, commands.Keys.Single(), mechanical, null);
            previewAt = now;
        }
        if (request == Guid.Empty && preview == null)
        {
            if (map != null) Guide = null;
            request = Guid.NewGuid();
            requestedAt = now;
            string path = Path.Combine(directory, "request.json");
            File.WriteAllBytes(path + ".tmp", JsonSerializer.SerializeToUtf8Bytes(new { request, frame }, Json));
            File.Move(path + ".tmp", path, true);
            if (audit) Record(new { @event = "offer", request, frame });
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
            if (map != null) Guide = RouteGuide.Bind(map, reply.ActionId, reply.Route);
            if (audit) Record(new { @event = "preview", request, reply.ActionId, reply.Label,
                                    route = map != null && Guide != null ? reply.Route : null });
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
        menuMove = menu ? preview.Label : null;
        var plan = preview;
        Wait("Resolving move");
        execute();
        if (audit) Record(new { @event = mechanical == null ? "dispatch" : "navigation",
                                plan.Request, plan.ActionId, plan.Label });
    }
}
