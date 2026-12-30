using System.Text.Json;
using SpireObserver;

internal static class MapTests
{
    public static void Run(string folder)
    {
        var left = new RouteCoord(1, 1);
        var right = new RouteCoord(3, 1);
        var boss = new RouteCoord(2, 2);
        RoutePoint[] points = [new(left, "Monster", [boss]), new(right, "Monster", [boss]), new(boss, "Boss", [])];
        var commands = new Dictionary<string, Action>();
        int chosen = 0;
        object Inventory(int floor) => new
        {
            floor, current_hp = 70, max_hp = 80, gold = 99, boss = "BOSS",
            deck = new[] { new { model_id = "STRIKE_IRONCLAD", upgrades = 0 } },
            relics = new[] { "BURNING_BLOOD" }, potions = new string?[] { null, null, null }
        };
        var controls = new Dictionary<RouteCoord, Action> { [right] = () => chosen = 3, [left] = () => chosen = 1 };
        JsonElement Frame(int act, int floor, params RouteCoord[] path)
        {
            commands.Clear();
            var frame = MapProjection.Capture(act, floor, "BOSS", Inventory, points, path, controls, commands);
            return JsonSerializer.SerializeToElement(frame, new JsonSerializerOptions
                { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower });
        }
        var first = Frame(0, 1);
        File.WriteAllText(Path.Combine(folder, "map.json"), first.GetRawText());
        if (first.GetProperty("observation").GetProperty("run").GetProperty("act_floor").GetInt32() != 0 ||
            first.GetProperty("legal_actions")[0].GetProperty("action_id").GetString() != "choose_map:1:1" ||
            commands.Count != 2 || chosen != 0) throw new Exception("Invalid opening");
        CheckRoute(folder, first, points, commands, right, left, boss);
        CheckReplan(folder);
        CheckLaterBoss();
        if (chosen != 0) throw new Exception("Overlay dispatched a cancelled action");
        commands["choose_map:3:1"]();
        if (chosen != 3 || Frame(1, 1).GetProperty("observation").GetProperty("visible")
                .GetProperty("floor").GetInt32() != 1) throw new Exception("Wrong map selection or floor");
        controls.Remove(right);
        if (Frame(0, 1).ValueKind != JsonValueKind.Null || commands.Count != 0)
            throw new Exception("Missing map control was accepted");
        controls.Clear();
        controls[boss] = () => chosen = 2;
        if (Frame(0, 2, right).ValueKind != JsonValueKind.Object || commands.Keys.Single() != "choose_map:2:2")
            throw new Exception("Missing boss destination");
        controls[left] = () => chosen = 1;
        if (Frame(0, 2, right).ValueKind != JsonValueKind.Null || commands.Count != 0)
            throw new Exception("Unexpected map control was accepted");
    }

    private static void CheckReplan(string folder)
    {
        var start = new RouteCoord(3, 1);
        var next = new RouteCoord(3, 2);
        var elite = new RouteCoord(2, 3);
        var rest = new RouteCoord(4, 3);
        var boss = new RouteCoord(3, 4);
        var map = new RouteMap(0, "BOSS", [
            new(start, "Monster", [next]), new(next, "Monster", [elite, rest]),
            new(elite, "Elite", [boss]), new(rest, "RestSite", [boss]), new(boss, "Boss", [])
        ], [start]);
        string path = Directory.CreateDirectory(Path.Combine(folder, Guid.NewGuid().ToString("N"))).FullName;
        var pilot = new Pilot(path);
        int clicks = 0;
        var controls = new Dictionary<RouteCoord, Action> { [next] = () => clicks++ };
        void Tick(long now, int hp)
        {
            var commands = new Dictionary<string, Action>();
            var frame = MapProjection.Capture(map.Act, 2, map.Boss, floor => new { floor, current_hp = hp },
                map.Points, map.Visited, controls, commands) ?? throw new Exception("Missing map frame");
            pilot.Tick(now, frame, commands, menu: true, screen: 9, map: map);
        }
        void Answer(RouteCoord fork)
        {
            var packet = JsonSerializer.Deserialize<JsonElement>(File.ReadAllBytes(Path.Combine(path, "request.json")));
            var route = new[] { next, fork, boss }.Select(c => new { col = c.Col, row = c.Row });
            File.WriteAllText(Path.Combine(path, "reply.json"), JsonSerializer.Serialize(new
                { request = packet.GetProperty("request"), action_id = "choose_map:3:2", label = "Monster", route }));
        }
        pilot.Toggle();
        Tick(0, 70);
        Tick(80, 70);
        Answer(elite);
        Tick(160, 70);
        if (pilot.Guide?.Remaining(map).SequenceEqual([next, elite, boss]) != true)
            throw new Exception("Initial forecast missing");
        // Same screen, first action and label. Only HP and the projected fork differ.
        Tick(240, 20);
        Tick(320, 20);
        Tick(400, 20);
        if (pilot.Guide != null || pilot.Next != "") throw new Exception("Stale forecast survived new request");
        Answer(rest);
        Tick(480, 20);
        Tick(1700, 20);
        if (pilot.Guide?.Remaining(map).SequenceEqual([next, rest, boss]) != true || clicks != 0)
            throw new Exception("New forecast did not replace the suffix and reset the preview delay");
        Tick(2000, 20);
        Tick(2100, 20);
        if (clicks != 1) throw new Exception("Replanned step did not dispatch exactly once");
    }

    private static void CheckLaterBoss()
    {
        var path = Enumerable.Range(1, 17).Select(row => new RouteCoord(3, row)).ToArray();
        var points = path.Select((coord, i) => i == 16
            ? new RoutePoint(coord, "Boss", [])
            : new RoutePoint(coord, "Monster", [path[i + 1]])).ToArray();
        JsonElement Route(int skip) => JsonSerializer.SerializeToElement(
            path.Skip(skip).Select(c => new { col = c.Col, row = c.Row }));
        foreach (var act in new[] { 1, 2 })
        {
            var map = new RouteMap(act, "BOSS", points, []);
            var last = map with { Visited = path[..16] };
            var guide = RouteGuide.Bind(map, "choose_map:3:1", Route(0));
            if (guide == null || !guide.Remaining(last).SequenceEqual([path[^1]]) ||
                RouteGuide.Bind(last, "choose_map:3:17", Route(16)) == null)
                throw new Exception("Later act boss row 17 missing from route");
            if (RouteGuide.Bind(map with { Act = 0 }, "choose_map:3:1", Route(0)) != null ||
                RouteGuide.Bind(last with { Act = 0 }, "choose_map:3:17", Route(16)) != null ||
                RouteGuide.Bind(last with { Points = [.. points, new(new(4, 17), "Boss", [])] },
                    "choose_map:3:17", Route(16)) != null ||
                RouteGuide.Bind(last with { Points = [.. points[..16], points[^1] with { PointType = "Elite" }] },
                    "choose_map:3:17", Route(16)) != null)
                throw new Exception("Invalid row 17 accepted");
        }
    }

    private static void CheckRoute(string folder, JsonElement frame, RoutePoint[] points,
        Dictionary<string, Action> commands, RouteCoord right, RouteCoord left, RouteCoord boss)
    {
        var map = new RouteMap(0, "BOSS", points, []);
        const string action = "choose_map:3:1";
        var route = new[] { new { col = 3, row = 1 }, new { col = 2, row = 2 } };
        var raw = JsonSerializer.SerializeToElement(route);
        var guide = RouteGuide.Bind(map, action, raw) ?? throw new Exception("Missing map guide");
        if (!guide.Remaining(map).SequenceEqual([right, boss]) ||
            !guide.Remaining(map with { Visited = [right] }).SequenceEqual([boss]) ||
            guide.Remaining(map with { Visited = [left] }).Length != 0 ||
            guide.Remaining(map with { Visited = [right, boss] }).Length != 0 ||
            guide.Remaining(map with { Act = 1 }).Length != 0 ||
            guide.Remaining(map with { Boss = "OTHER" }).Length != 0)
            throw new Exception("Route carried over to the wrong map or prefix");
        var disconnected = map with { Points = [points[0], points[1] with { Children = [] }, points[2]] };
        if (RouteGuide.Bind(disconnected, action, raw) != null || guide.Remaining(disconnected).Length != 0 ||
            RouteGuide.Bind(map, "choose_map:1:1", raw) != null || RouteGuide.Bind(map, action, null) != null)
            throw new Exception("Disconnected or inconsistent map preview");
        foreach (object bad in new object[] { true, new[] { route[0] }, new[] { route[1], route[0] },
                     new[] { route[0], route[0] }, new[] { new { col = 3, row = 1 }, new { col = 7, row = 2 } },
                     new object[] { route[0], new { row = 2 } }, new object[] { route[0], new { col = 2, row = true } } })
            if (RouteGuide.Bind(map, action, JsonSerializer.SerializeToElement(bad)) != null)
                throw new Exception("Malformed route accepted");

        string path = Directory.CreateDirectory(Path.Combine(folder, Guid.NewGuid().ToString("N"))).FullName;
        var pilot = new Pilot(path, audit: true);
        void Tick(long now) => pilot.Tick(now, frame, commands, menu: true, screen: 5, map: map);
        pilot.Toggle();
        Tick(0);
        Tick(80);
        var packet = JsonSerializer.Deserialize<JsonElement>(File.ReadAllBytes(Path.Combine(path, "request.json")));
        void Reply(Guid request) => File.WriteAllText(Path.Combine(path, "reply.json"),
            JsonSerializer.Serialize(new { request, action_id = action, label = "Monster", route }));
        Reply(Guid.NewGuid());
        Tick(160);
        if (pilot.Guide != null) throw new Exception("Stale reply painted a route");
        Reply(packet.GetProperty("request").GetGuid());
        Tick(240);
        if (pilot.Guide == null || !pilot.Guide.Remaining(map).SequenceEqual([right, boss]))
            throw new Exception("Stable preview missing its route");
        pilot.Toggle();
        Tick(5000);
        if (pilot.Guide == null || pilot.Next != "") throw new Exception("Pause lost guide or kept move");
        pilot.NewRun();
        if (pilot.Guide != null) throw new Exception("New run kept previous guide");
        File.Copy(path + ".jsonl", Path.Combine(folder, "map.jsonl"), true);
    }
}
