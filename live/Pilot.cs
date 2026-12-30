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
    private bool publishing;
    private Reply? preview;
    private long requestedAt, previewAt, sentAt;
    private bool awaitingAction;
    private string? menuMove;
    private string? blockedPrompt;
    private long blockedSince;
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
        publishing = false;
        preview = null;
        Next = "";
        Status = reason;
        blockedPrompt = null;
    }

    public void WaitForPrompt(long now, string screen)
    {
        // Short entry animations are normal. Log a stalled selector once per
        // uninterrupted wait, even if the player resolves it before timeout.
        if (blockedPrompt != screen) blockedSince = now;
        if (audit && now - blockedSince >= 1000)
        {
            Record(new { @event = "waiting_prompt", screen });
            blockedSince = long.MaxValue;
        }
        Wait($"Waiting for controls · {screen}");
        blockedPrompt = screen;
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
        else
        {
            Wait("Checking decision");
            Running = true;
        }
    }

    public void NewRun()
    {
        Pause("Ready");
        Guide = null;
        awaitingAction = false;
        menuMove = null;
        sent = null;
        history.Clear();
    }

    public void Completed(string description)
    {
        awaitingAction = false;
        Remember(description);
    }

    private void Remember(string description)
    {
        menuMove = null;
        history.Add(description);
        if (history.Count > 4) history.RemoveAt(0);
        Wait("Resolving move");
    }

    public void CheckTimeout(long now)
    {
        if ((awaitingAction || menuMove != null) && now - sentAt > 15000)
        {
            awaitingAction = false;
            menuMove = null;
            Pause(blockedPrompt == null ? "Move unconfirmed · manual play required"
                : $"Move unconfirmed · {blockedPrompt} · manual play required");
        }
    }

    public void Tick(long now, object frame, Dictionary<string, Action> commands,
                     bool menu = false, ulong screen = 0, string? mechanical = null,
                     bool combatPrompt = false, RouteMap? map = null, int minimumPreviewMs = 0)
    {
        // A suspended card or potion can require several picks and a confirmation.
        // Only executor completion releases the parent, including after F8 resume.
        if (!Running || (awaitingAction && !(menu && combatPrompt))) return;
        byte[] current = JsonSerializer.SerializeToUtf8Bytes(new { screen, frame }, Json);
        if (sent is not null)
        {
            if (current.AsSpan().SequenceEqual(sent)) return;
            // Noncombat buttons don't produce combat executor events. Wait for
            // a different actionable screen/offer before advancing the history.
            if (menuMove != null) Remember(menuMove);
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
            publishing = true;
        }
        if (publishing)
        {
            // A Windows reader can briefly prevent replacement of request.json.
            // Retry only after the next capture passes the same stability checks.
            if (now - requestedAt >= 1000)
            {
                Pause("Timed out writing request.json · check file access");
                return;
            }
            string path = Path.Combine(directory, "request.json");
            byte[] packet = JsonSerializer.SerializeToUtf8Bytes(new { request, frame }, Json);
            try
            {
                File.WriteAllBytes(path + ".tmp", packet);
                File.Move(path + ".tmp", path, true);
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException)
            {
                Status = "Retrying model request";
                return;
            }
            publishing = false;
            requestedAt = now;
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
        long left = Math.Max(DelayMs, minimumPreviewMs) - (now - previewAt);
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
        if (!menu) awaitingAction = true;
        menuMove = menu ? preview.Label : null;
        var plan = preview;
        Wait("Resolving move");
        execute();
        if (audit) Record(new { @event = mechanical == null ? "dispatch" : "navigation",
                                plan.Request, plan.ActionId, plan.Label });
    }
}
