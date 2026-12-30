using System.Text.Json;
using SpireObserver;

internal static class CrystalSphereMenuTests
{
    public static void Run(string folder)
    {
        var menu = new CrystalSphereMenu();
        var commands = new Dictionary<string, Action>();
        string tool = "Big"; // The native screen starts with Big already active.
        int clicks = 0, picked = -1;
        var cells = Enumerable.Range(0, 121).Reverse().Select(i =>
            new CrystalSphereMenu.Cell(i % 11, i / 11, i is 1 or 15 or 120,
                i is 1 or 15 or 120 ? () => picked = i : null)).ToArray();
        object? Bind(int remaining = 3, ulong screen = 1)
        {
            commands.Clear();
            return menu.Bind(screen, remaining, tool, cells,
                () => { clicks++; tool = "Small"; }, () => { clicks++; tool = "Big"; }, commands);
        }
        void Write(string name, object? data)
        {
            var visible = new
            {
                floor = 0, current_hp = 70, max_hp = 80, gold = 99, boss = "BOSS",
                deck = new[] { new { model_id = "STRIKE_IRONCLAD", upgrades = 0 } },
                relics = new[] { "BURNING_BLOOD" }, potions = new string?[] { null, null, null }
            };
            var observation = new
            {
                schema_version = 2, terminal = false, victory = false, visible,
                run = new { act_index = 0, ascension = 0, gold = 99 },
                decision = new { kind = "event_choice" }, @event = data
            };
            var frame = new { observation, build_menu = true, command_ids = commands.Keys.ToArray(),
                              terminated = false, victory = false };
            File.WriteAllText(Path.Combine(folder, name + ".json"), JsonSerializer.Serialize(frame));
        }

        if (Bind(0) != null || Bind(7) != null || commands.Count != 0)
            throw new Exception("Invalid divination count accepted");
        var board = cells;
        cells = board[..^1];
        if (Bind() != null || commands.Count != 0) throw new Exception("Missing cell accepted");
        cells = board.Select(c => c with { Hidden = false, Click = null }).ToArray();
        if (Bind() != null || commands.Count != 0) throw new Exception("Empty fog accepted");
        cells = board;
        var last = cells[0];
        foreach (var bad in new[] { cells[1], last with { X = 11 }, last with { Click = null } })
        {
            cells[0] = bad;
            if (Bind() != null || commands.Count != 0) throw new Exception("Incomplete fog exposed choices");
        }
        cells[0] = last;
        const string small = "choose_event:0:CRYSTAL_SPHERE.Small";
        const string big = "choose_event:1:CRYSTAL_SPHERE.Big";
        const string center = "choose_event:15:CRYSTAL_SPHERE.Cell.4.1";
        Write("sphere-select", Bind());
        if (!commands.Keys.SequenceEqual([small, big]) || clicks != 0 || picked != -1)
            throw new Exception("Native default skipped tool selection");
        commands[big]();
        Write("sphere-big", Bind());
        if (clicks != 1 || !commands.Keys.SequenceEqual(["choose_event:1:CRYSTAL_SPHERE.Cell.1.0",
                center, "choose_event:120:CRYSTAL_SPHERE.Cell.10.10"]))
            throw new Exception("Fog cells lost their spatial bindings");
        commands[center]();
        if (picked != 15 || Bind() != null || Bind(2) != null || commands.Count != 0)
            throw new Exception("Unconfirmed reveal advanced the board");
        cells[105] = cells[105] with { Hidden = false, Click = null };
        var clear = cells[1];
        cells[1] = clear with { Hidden = true, Click = () => throw new Exception("New fog") };
        if (Bind(2) != null || commands.Count != 0) throw new Exception("New fog accepted after a reveal");
        cells[1] = clear;
        if (Bind(1) != null || commands.Count != 0) throw new Exception("Extra divination spent");
        if (Bind(2) == null || !commands.Keys.SequenceEqual([small, big]))
            throw new Exception("Confirmed reveal did not reset tool selection");
        commands[small]();
        if (Bind(2) == null || commands.ContainsKey(center) || commands.Count != 2 || tool != "Small")
            throw new Exception("Revealed cell remained selectable");
        cells[0] = last with { Hidden = false, Click = null };
        if (Bind(2) != null || commands.Count != 0) throw new Exception("Changed board inherited tool");
        cells[0] = last;
        tool = "Big";
        if (Bind(2) != null || commands.Count != 0) throw new Exception("Manual tool change accepted");
        menu.Cancel();
        if (Bind(2) == null || !commands.ContainsKey(small)) throw new Exception("Cancelled tool survived pause");
        commands[small]();
        if (Bind(6, 2) == null || !commands.ContainsKey(big)) throw new Exception("New screen inherited a tool");
    }
}
