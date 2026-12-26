using System.Text.Json;
using SpireObserver;

static class CardMenuTests
{
    public static void Run()
    {
        int picked = -1;
        var cards = new CardMenu.Option[]
        {
            new("STRIKE", 0, false, () => picked = 0),
            new("STRIKE", 1, false, () => picked = 1),
            new("DEFEND", 0, false, () => picked = 2)
        };
        var commands = new Dictionary<string, Action>();
        void Done() => picked = 9;
        var single = JsonSerializer.SerializeToElement(CardMenu.Choice("a", cards, 0, 1, Done, commands));
        if (single.GetProperty("purpose").GetString() != "unknown" ||
            single.GetProperty("options")[0].GetProperty("upgrades").GetInt32() != 0 ||
            single.GetProperty("options")[1].GetProperty("upgrades").GetInt32() != 1 ||
            single.TryGetProperty("selected_ids", out _) || picked != -1 ||
            !commands.Keys.SequenceEqual(["cards:done", "cards:0", "cards:1", "cards:2"]))
            throw new Exception("Skip or single-card action order changed");
        commands["cards:1"]();
        if (picked != 1) throw new Exception("Duplicate card identities were conflated");

        commands.Clear();
        cards[1] = cards[1] with { Selected = true, Pick = null };
        var multi = JsonSerializer.SerializeToElement(CardMenu.Choice("b", cards, 1, 2, Done, commands,
            CardMenu.Purpose.Remove));
        if (multi.GetProperty("purpose").GetString() != "remove" ||
            multi.GetProperty("options")[1].GetProperty("upgrades").GetInt32() != 1 ||
            multi.GetProperty("selected_ids")[0].GetString() != "card-1" ||
            !commands.Keys.SequenceEqual(["cards:done", "cards:0", "cards:2"]))
            throw new Exception("Multi-card selection lost its original slots");
        commands["cards:done"]();
        if (picked != 9) throw new Exception("Card confirmation was not dispatched");

        commands.Clear();
        if (CardMenu.Choice("c", cards, 1, 2, null, commands) != null ||
            CardMenu.Choice("d", cards, 2, 3, Done, commands) != null ||
            CardMenu.Choice("e", cards, 1, 1, Done, commands) != null)
            throw new Exception("Invalid confirm action accepted");
        if (CardMenu.Choice("bad", [cards[0] with { Upgrades = -1 }], 0, 1, Done, commands) != null ||
            commands.Count != 0)
            throw new Exception("Invalid upgrade count exposed commands");
        cards[2] = cards[2] with { Pick = null };
        if (CardMenu.Choice("f", cards, 1, 2, Done, commands) != null || commands.Count != 0)
            throw new Exception("Incomplete card picker exposed a partial menu");
    }

    public static void WriteHandAudit(string folder)
    {
        using var opening = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "event.json")));
        var visible = opening.RootElement.GetProperty("observation").GetProperty("visible");
        // Exercise the wire log, including distinct instances with the same name.
        var commands = new Dictionary<string, Action>();
        int picked = -1;
        var choice = CardMenu.Choice("hand-1", [
            new("STRIKE_IRONCLAD", 0, false, () => picked = 0),
            new("STRIKE_IRONCLAD", 1, false, () => picked = 1)
        ], 1, 1, null, commands, CardMenu.Purpose.Upgrade);
        var hand = new
        {
            terminated = false, victory = false, build_menu = true, command_ids = commands.Keys.ToArray(),
            observation = new
            {
                schema_version = 2, terminal = false, victory = false, visible,
                run = new { act_index = 0, ascension = 0, gold = 99 },
                decision = new { kind = "card_choice" }, outstanding_choice = choice
            }
        };
        string path = Directory.CreateDirectory(Path.Combine(folder, Guid.NewGuid().ToString("N"))).FullName;
        var pilot = new Pilot(path, audit: true);
        pilot.Toggle();
        void Tick(long now) => pilot.Tick(now, hand, commands, menu: true, handPrompt: true);
        Tick(0);
        Tick(100);
        var packet = JsonSerializer.Deserialize<JsonElement>(File.ReadAllBytes(Path.Combine(path, "request.json")));
        var reply = new { request = packet.GetProperty("request"), action_id = "cards:1", label = "Second" };
        File.WriteAllText(Path.Combine(path, "reply.json"), JsonSerializer.Serialize(reply));
        Tick(200);
        Tick(1700);
        pilot.Pause("Fixture done");
        if (picked != 1) throw new Exception("Wrong copy selected");
        File.Copy(path + ".jsonl", Path.Combine(folder, "hand.jsonl"), true);
    }
}
