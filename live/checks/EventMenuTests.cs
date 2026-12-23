using System.Text.Json;
using SpireObserver;

static class EventMenuTests
{
    public static void Run(string folder)
    {
        int clicks = 0;
        var commands = new Dictionary<string, Action>();
        var options = new EventMenu.Option[]
        {
            new("LOCKED", true, false, false, () => throw new Exception("Locked")),
            new("OLD", false, true, false, () => throw new Exception("Already chosen")),
            new("NEOW/A +?", false, false, false, () => clicks++),
            new("NEXT", false, false, true, null)
        };
        var visible = new
        {
            floor = 0, current_hp = 70, max_hp = 80, gold = 99, boss = "BOSS",
            deck = new[] { new { model_id = "STRIKE_IRONCLAD", upgrades = 0 } },
            relics = new[] { "BURNING_BLOOD" }, potions = new string?[] { null, null, null }
        };
        object? Capture(Action? leave = null) =>
            EventMenu.Frame(0, 0, 99, visible, "NEOW", options, leave, commands);
        if (Capture() is not null || commands.Count != 0)
            throw new Exception("Partially enabled options became actionable");

        options[3] = options[3] with { Click = () => throw new Exception("Wrong event choice") };
        var frame = JsonSerializer.SerializeToElement(Capture());
        File.WriteAllText(Path.Combine(folder, "event.json"), frame.GetRawText());
        var obs = frame.GetProperty("observation");
        var actions = frame.GetProperty("legal_actions");
        string key = "choose_event:2:NEOW%2FA%20%2B%3F";
        if (commands.Count != 2 || clicks != 0 || actions.GetArrayLength() != 2
            || actions[0].GetProperty("action_id").GetString() != key
            || !actions[1].GetProperty("parameters").GetProperty("is_proceed").GetBoolean()
            || obs.GetProperty("decision").GetProperty("legal_actions").GetRawText() != actions.GetRawText()
            || obs.GetProperty("decision").GetProperty("kind").GetString() != "event_choice"
            || obs.GetProperty("event").GetProperty("options").GetArrayLength() != 4)
            throw new Exception("Event menu does not match training");
        commands[key]();
        if (clicks != 1) throw new Exception("Event choice was not dispatched exactly once");

        commands.Clear();
        var finished = JsonSerializer.SerializeToElement(Capture(() => clicks++));
        File.WriteAllText(Path.Combine(folder, "leave.json"), finished.GetRawText());
        if (finished.GetProperty("observation").GetProperty("decision").GetProperty("kind").GetString()
            != "event_complete" || commands.Count != 1)
            throw new Exception("Finished event exposed extra options");
        commands["leave_event"]();
        if (clicks != 2) throw new Exception("Proceed binding failed");
    }
}
