using System.Text.Json;
using SpireObserver;

static class PilotTests
{
    private static void Check(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }

    private static void RequestRetries(string path)
    {
        Directory.CreateDirectory(path);
        var pilot = new Pilot(path, audit: true);
        pilot.Adjust(-30);
        pilot.Toggle();
        string request = Path.Combine(path, "request.json");
        string reply = Path.Combine(path, "reply.json");
        var calls = new List<long>();
        void Tick(long now, int hand = 4) => pilot.Tick(now, new { hand }, new() { ["strike"] = () => calls.Add(now) });
        int Offers() => File.Exists(path + ".jsonl")
            ? File.ReadLines(path + ".jsonl").Count(line => line.Contains("\"offer\"")) : 0;
        JsonElement Packet(string suffix = "") => JsonSerializer.Deserialize<JsonElement>(File.ReadAllBytes(request + suffix));
        void Answer(Guid id) => File.WriteAllText(reply,
            JsonSerializer.Serialize(new { request = id, action_id = "strike", label = "Strike" }));

        // Simulate the Python reader still holding the previous request across the rename.
        var old = Guid.NewGuid();
        Answer(old);
        if (OperatingSystem.IsWindows()) File.WriteAllText(request, JsonSerializer.Serialize(new { request = old }));
        else Directory.CreateDirectory(request); // POSIX allows replacing a file open for reading.
        using (var reader = OperatingSystem.IsWindows() ? File.OpenRead(request) : null)
        {
            Tick(0);
            Tick(100);
            Tick(200);
            Check(pilot.Running && pilot.Status == "Retrying model request" && pilot.Next == "" && Offers() == 0,
                  "blocked publish must wait without sending");
        }
        if (!OperatingSystem.IsWindows()) Directory.Delete(request);
        Guid pending = Packet(".tmp").GetProperty("request").GetGuid();
        Tick(300);
        Guid current = Packet().GetProperty("request").GetGuid();
        Tick(400);
        Check(current == pending && current != old && pilot.Next == "" && Offers() == 1,
              "ignore stale answer and publish once");
        Answer(current);
        Tick(500);
        Tick(750);
        Tick(850);
        Check(calls.SequenceEqual([750L]) && Offers() == 1, "retry dispatched once with current native callback");
        pilot.Completed("Strike");

        File.Delete(request);
        Directory.CreateDirectory(request);
        Tick(900, 3);
        Tick(1000, 3);
        Guid cancelled = Packet(".tmp").GetProperty("request").GetGuid();
        Directory.Delete(request);
        Tick(1100, 2);
        Check(!File.Exists(request) && Offers() == 1, "changed offer must cancel failed publication");
        Tick(1200, 2);
        var next = Packet();
        Check(next.GetProperty("request").GetGuid() != cancelled &&
              next.GetProperty("frame").GetProperty("hand").GetInt32() == 2 && Offers() == 2,
              "new stable offer did not replace the blocked request");
        Answer(cancelled);
        Tick(1300, 2);
        Check(pilot.Next == "" && calls.Count == 1, "old answer reused after offer change");

        File.Delete(request);
        Directory.CreateDirectory(request);
        Tick(1400, 1);
        Tick(1500, 1);
        pilot.Pause("Focus lost");
        Directory.Delete(request);
        Tick(1600, 1);
        pilot.Toggle();
        Tick(2700, 1);
        Check(!File.Exists(request) && Offers() == 2 && calls.Count == 1, "pause must cancel pending publication");
        Directory.CreateDirectory(request);
        Tick(2800, 1);
        Tick(3799, 1);
        Check(pilot.Running, "retry timer leaked across interruption");
        Tick(3800, 1);
        Directory.Delete(request);
        Tick(3900, 1);
        Check(!pilot.Running && pilot.Status.Contains("request.json") && !File.Exists(request)
              && Offers() == 2 && calls.Count == 1, "persistent request lock must pause with a specific error");
    }

    public static void Run(string path)
    {
        Directory.CreateDirectory(path);
        RequestRetries(Path.Combine(path, "retries"));
        var pilot = new Pilot(path, audit: true);
        int calls = 0;
        var commands = new Dictionary<string, Action> { ["strike"] = () => calls++ };
        void Tick(long now, int hand = 5) => pilot.Tick(now, new { hand }, commands);
        void Answer(string id = "strike")
        {
            using var data = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(path, "request.json")));
            Guid request = data.RootElement.GetProperty("request").GetGuid();
            File.WriteAllText(Path.Combine(path, "reply.json"),
                JsonSerializer.Serialize(new { request, action_id = id, label = "Strike" }));
        }

        Tick(0);
        Check(!pilot.Running && !File.Exists(Path.Combine(path, "request.json")), "paused by default");
        pilot.Toggle();
        Tick(100);
        Tick(200);
        Answer();
        Tick(300);
        Tick(1750);
        Check(calls == 0 && pilot.Next.Contains("Strike"), "preview delay");
        pilot.Adjust(1);
        Tick(1800);
        Check(calls == 0 && pilot.DelayMs == 1750, "slower while counting down");
        pilot.Adjust(-2);
        Tick(1900);
        Tick(2000);
        Check(calls == 1 && !pilot.History.Any(), "exactly one dispatch");
        string[] Records() => File.ReadAllLines(path + ".jsonl");
        var first = Records().Select(line => JsonSerializer.Deserialize<JsonElement>(line)).ToArray();
        Check(first.Length == 3 && first[0].GetProperty("event").GetString() == "offer"
              && first[0].GetProperty("frame").GetProperty("hand").GetInt32() == 5
              && first[1].GetProperty("event").GetString() == "preview"
              && first[2].GetProperty("event").GetString() == "dispatch"
              && first[2].GetProperty("action_id").GetString() == "strike"
              && first[2].GetProperty("request").GetGuid() == first[0].GetProperty("request").GetGuid(),
              "bind actual dispatch to one stable offer");
        pilot.Completed("Strike");
        Tick(2100);
        Tick(2200);
        Check(pilot.History.Single() == "Strike" && calls == 1, "completion only");
        pilot.Adjust(-30);
        Check(pilot.DelayMs == 250, "min delay");
        Tick(2300, 4);
        Tick(2400, 4);
        Tick(2500, 4);
        Check(pilot.Next == "", "reject stale reply");
        Answer();
        Tick(2600, 4);
        Tick(2950, 3);
        Check(calls == 1 && pilot.Next == "", "reject changed state");
        Tick(3050, 3);
        Answer();
        Tick(3100, 3);
        pilot.Toggle();
        Tick(3500, 3);
        Check(calls == 1 && !pilot.Running && pilot.Next == "", "pause cancels preview");
        Check(Records().Count(line => line.Contains("\"dispatch\"")) == 1 &&
              Records().Last().Contains("\"pause\""), "cancelled previews are not dispatches");
        pilot.Toggle();
        Tick(3600);
        Tick(3700);
        Answer("invalid");
        Tick(3800);
        Check(!pilot.Running && calls == 1, "reject unknown actions");
        pilot.Toggle();
        Tick(4000);
        Tick(4200);
        Tick(8300);
        Check(!pilot.Running && calls == 1, "timeout");
        pilot.Adjust(30);
        Check(pilot.DelayMs == 5000, "max delay");
        foreach (string label in new[] { "one", "two", "three", "four" }) pilot.Completed(label);
        Check(pilot.History.Count == 4 && pilot.History[0] == "one", "rolling history");
        pilot.NewRun();
        Check(!pilot.Running && pilot.History.Count == 0 && pilot.DelayMs == 5000, "new run");
        pilot.Adjust(-30);
        pilot.Toggle();
        void Navigate(long now, int line) => pilot.Tick(now, new { line }, commands,
            menu: true, screen: 4, mechanical: "Dialogue");
        Navigate(10000, 1);
        Navigate(10100, 1);
        Navigate(10400, 1);
        Navigate(10500, 1);
        Check(calls == 2 && !pilot.History.Any(), "wait for changed decision");
        Navigate(10600, 2);
        Check(pilot.History.Single() == "Dialogue" && pilot.Running, "dialogue advanced");
        Navigate(10700, 2);
        pilot.Pause("focus lost");
        Navigate(11100, 2);
        Check(calls == 2, "navigation cancelled on pause");
        pilot.Toggle();
        void Menu(long now, ulong screen) => pilot.Tick(now, new { kind = "event" }, commands, true, screen);
        Menu(12000, 5);
        Menu(12100, 5);
        Answer();
        Menu(12200, 5);
        Menu(12500, 6);
        Check(calls == 2, "replaced screen invalidates preview even with identical text");
        Menu(12600, 6);
        Answer();
        Menu(12700, 6);
        Menu(13000, 6);
        Menu(13100, 6);
        Check(calls == 3 && pilot.History.Count == 1, "room button dispatch waits for response");
        Tick(13300);
        Check(pilot.History.Last() == "Strike" && pilot.Running, "combat follows room without reset");
        Tick(13400);
        Answer();
        Tick(13500);
        Tick(13800);
        Tick(13900, 4);
        Check(calls == 4, "combat move pending");
        void Hand(long now, int prompt) => pilot.Tick(now, new { prompt }, commands,
            menu: true, combatPrompt: true);
        Hand(14000, 1);
        Hand(14100, 1);
        Answer();
        Hand(14200, 1);
        Hand(14500, 2);
        Check(calls == 4 && pilot.Next == "", "new hand task cancels preview");
        Hand(14600, 2);
        Answer();
        Hand(14700, 2);
        Hand(15000, 2);
        Hand(15100, 2);
        Check(calls == 5 && pilot.History.Count == 2, "hand pick while combat move awaits completion");
        Tick(15120, 3);
        Tick(15140, 3);
        Answer();
        Tick(15160, 3);
        Tick(15430, 3);
        Check(calls == 5 && pilot.Next == "" && pilot.History.Count == 2,
              "a nested choice cannot release the original combat action lock");
        pilot.Completed("Armaments");
        Check(pilot.History.Last() == "Armaments", "executor confirms original move");

        int dispatched = Records().Count(line => line.Contains("\"dispatch\""));
        Tick(15500, 2);
        Tick(15600, 2);
        Answer();
        Tick(15700, 2);
        commands["strike"] = () => throw new InvalidOperationException("Native rejection");
        try
        {
            Tick(16000, 2);
            throw new Exception("Expected callback rejection");
        }
        catch (InvalidOperationException error) when (error.Message == "Native rejection")
        {
            pilot.Pause("Action rejected");
        }
        Check(Records().Count(line => line.Contains("\"dispatch\"")) == dispatched,
              "failed callback was recorded as a dispatch");

        pilot.NewRun();
        pilot.Toggle();
        calls = 0;
        commands.Clear();
        commands["use_potion:0:none"] = () => calls++;
        Tick(17000);
        Tick(17100);
        Answer("use_potion:0:none");
        Tick(17200);
        Tick(17500);
        int chosen = -1;
        void PotionChoice(long now, ulong screen)
        {
            var picks = new Dictionary<string, Action>();
            var choice = CardMenu.Choice("combat-2", [
                new("SHRUG_IT_OFF", 0, false, () => chosen = 0),
                new("IMPERVIOUS", 0, false, () => chosen = 1)
            ], 1, 1, null, picks);
            pilot.Tick(now, new { choice }, picks, menu: true, screen: screen, combatPrompt: true);
        }
        PotionChoice(17600, 2);
        PotionChoice(17700, 2);
        Answer("cards:0");
        PotionChoice(17800, 2);
        pilot.Toggle();
        PotionChoice(18100, 2);
        pilot.Toggle();
        PotionChoice(18200, 3);
        PotionChoice(18300, 3);
        PotionChoice(18400, 3);
        Check(chosen == -1 && pilot.Next == "", "F8 and new combat overlay reject stale preview");
        Answer("cards:1");
        PotionChoice(18500, 3);
        PotionChoice(18800, 3);
        PotionChoice(18900, 3);
        Check(calls == 1 && chosen == 1 && !pilot.History.Any(), "nested generated skill pick");
        int confirms = 0;
        void Confirm(long now) => pilot.Tick(now, new { confirm = 3 },
            new() { ["confirm"] = () => confirms++ }, menu: true, screen: 3,
            mechanical: "Confirm card selection", combatPrompt: true);
        Confirm(19000);
        Confirm(19100);
        Confirm(19400);
        Confirm(19500);
        Tick(19600);
        Tick(19700);
        Check(confirms == 1 && calls == 1 && pilot.History.Count == 1,
              "nested confirmation keeps combat action pending");
        pilot.Completed("Used potion 1");
        Tick(19800, 6);
        Tick(19900, 6);
        Answer("use_potion:0:none");
        Tick(20000, 6);
        Tick(20300, 6);
        Check(calls == 2 && pilot.History.Last() == "Used potion 1", "resume after executor completion");
        pilot.WaitForPrompt(20400, "UnsupportedSelector");
        pilot.WaitForPrompt(20800, "UnsupportedSelector");
        Check(!Records().Any(line => line.Contains("waiting_prompt")), "short transitions are normal");
        pilot.WaitForPrompt(21400, "UnsupportedSelector");
        pilot.WaitForPrompt(22500, "UnsupportedSelector");
        Check(Records().Count(line => line.Contains("waiting_prompt")) == 1, "one record per stalled selector");
        pilot.CheckTimeout(35301);
        Check(!pilot.Running && pilot.Status.Contains("UnsupportedSelector")
              && Records().Last().Contains("UnsupportedSelector"), "blocked selector timeout diagnostic");

        pilot.NewRun();
        pilot.Toggle();
        int skips = 0;
        void Skip(long now, int picker) => pilot.Tick(now, new { picker },
            new() { ["skip"] = () => skips++ }, menu: true, screen: 7,
            mechanical: "Skip card reward", minimumPreviewMs: 1000);
        Skip(36000, 1);
        Skip(36100, 1);
        Skip(36900, 1);
        Check(skips == 0 && pilot.Next.Contains("Skip card reward"), "skip preview too short");
        Skip(37100, 2);
        Skip(37200, 2);
        Skip(38199, 2);
        Check(skips == 0, "replaced offer inherited an old skip");
        Skip(38200, 2);
        Skip(39400, 2);
        Check(skips == 1 && pilot.DelayMs == 250, "one visible skip without changing normal speed");
    }
}
