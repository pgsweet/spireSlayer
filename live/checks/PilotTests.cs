using System.Text.Json;
using SpireObserver;

static class PilotTests
{
    private static void Check(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }

    public static void Run(string path)
    {
        Directory.CreateDirectory(path);
        var pilot = new Pilot(path);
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
    }
}
