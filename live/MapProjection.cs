namespace SpireObserver;

// These records serialize to the same coordinates as the campaign host. The
// native row-zero Ancient is an entrance, not a trained map destination.
internal readonly record struct RouteCoord(int Col, int Row);
internal sealed record RoutePoint(RouteCoord Coord, string PointType, RouteCoord[] Children);

internal static class MapProjection
{
    public static object? Capture(
        int act, int floor, string boss, Func<int, object> inventory,
        RoutePoint[] points, RouteCoord[] visited,
        IReadOnlyDictionary<RouteCoord, Action> controls, Dictionary<string, Action> commands)
    {
        if (act is < 0 or > 2 || floor != visited.Length + 1 || commands.Count != 0 ||
            visited.Where((c, i) => c.Row != i + 1).Any()) return null;
        var byCoord = points.ToDictionary(p => p.Coord);
        RouteCoord? current = visited.Length == 0 ? null : visited[^1];
        var choices = points.Where(p => p.Coord.Row == 1).Select(p => p.Coord).ToArray();
        foreach (var step in visited)
        {
            if (!choices.Contains(step) || !byCoord.TryGetValue(step, out var node)) return null;
            choices = node.Children;
        }
        // A free-travel effect, missing control or partially refreshed map can
        // disagree with the graph. Never silently mask out the extra options.
        if (choices.Length == 0 || choices.Length != controls.Count ||
            !controls.Keys.ToHashSet().SetEquals(choices) ||
            choices.Any(c => !byCoord.ContainsKey(c))) return null;

        var actions = choices.OrderBy(c => c.Col).Select(c => new
        {
            action_id = $"choose_map:{c.Col}:{c.Row}", kind = "choose_map",
            parameters = new { col = c.Col, row = c.Row, point_type = byCoord[c].PointType }
        }).ToArray();
        // Training starts Neow at floor 0 but subsequent Ancients at floor 1.
        int trainedFloor = act == 0 && current is null ? 0 : floor;
        var observation = new
        {
            schema_version = 2, terminal = false, victory = false,
            run = new { act_index = act, act_floor = trainedFloor, ascension = 0 },
            visible = inventory(trainedFloor), map = new { points, visited, current, boss },
            decision = new { kind = "map_choice", legal_actions = actions }
        };
        foreach (var c in choices) commands.Add($"choose_map:{c.Col}:{c.Row}", controls[c]);
        return new { observation, legal_actions = actions, terminated = false, victory = false };
    }
}
