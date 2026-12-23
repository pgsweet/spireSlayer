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
}
