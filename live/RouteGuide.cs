using System.Text.Json;

namespace SpireObserver;

internal sealed record RouteMap(int Act, string Boss, RoutePoint[] Points, RouteCoord[] Visited);

// Drawing data is independent of dispatch. Only the current verified menu
// can supply an action. Never extract coordinates from the human-readable label.
internal sealed class RouteGuide
{
    private readonly RouteMap origin;
    private readonly RouteCoord[] path;

    private RouteGuide(RouteMap map, RouteCoord[] path)
    {
        origin = map;
        this.path = path;
    }

    public static RouteGuide? Bind(RouteMap map, string action, JsonElement? route)
    {
        // Later acts can place their single boss one row beyond Act 1.
        int rows = map.Act switch { 0 => 16, 1 or 2 => 17, _ => 0 };
        if (route is not { ValueKind: JsonValueKind.Array } items || items.GetArrayLength() < 1 ||
            items.GetArrayLength() > rows - map.Visited.Length || map.Points.Count(p => p.PointType == "Boss") != 1)
            return null;
        var points = map.Points.ToDictionary(p => p.Coord);
        var path = new List<RouteCoord>(map.Visited);
        RoutePoint? previous = path.Count == 0 ? null : points.GetValueOrDefault(path[^1]);
        if (path.Count > 0 && previous == null) return null;
        foreach (var item in items.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object || item.EnumerateObject().Count() != 2 ||
                !item.TryGetProperty("col", out var x) || x.ValueKind != JsonValueKind.Number ||
                !x.TryGetInt32(out int col) || col is < 0 or > 6 ||
                !item.TryGetProperty("row", out var y) || y.ValueKind != JsonValueKind.Number ||
                !y.TryGetInt32(out int row) || row != path.Count + 1) return null;
            var coord = new RouteCoord(col, row);
            if (path.Count == map.Visited.Length && action != $"choose_map:{col}:{row}") return null;
            if (previous != null && (previous.PointType == "Boss" || !previous.Children.Contains(coord)))
                return null;
            if (!points.TryGetValue(coord, out previous)) return null;
            path.Add(coord);
        }
        return previous is { PointType: "Boss", Children.Length: 0 } ? new RouteGuide(map, path.ToArray()) : null;
    }

    public RouteCoord[] Remaining(RouteMap current)
    {
        int count = current.Visited.Length;
        if (origin.Act != current.Act || origin.Boss != current.Boss ||
            count < origin.Visited.Length || count >= path.Length ||
            !path.AsSpan(0, count).SequenceEqual(current.Visited) ||
            origin.Points.Length != current.Points.Length) return [];
        // MapPilot normalizes both point and child ordering on capture.
        for (int i = 0; i < origin.Points.Length; i++)
        {
            var a = origin.Points[i];
            var b = current.Points[i];
            if (a.Coord != b.Coord || a.PointType != b.PointType || !a.Children.SequenceEqual(b.Children))
                return [];
        }
        return path[count..];
    }
}
