using Godot;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Runs;

namespace SpireObserver;

internal static class MapPilot
{
    private static RouteCoord Coord(MapCoord c) => new(c.col, c.row);

    private static Dictionary<MapCoord, NMapPoint> Buttons(NMapScreen screen) =>
        CampaignProjection.Read<Dictionary<MapCoord, NMapPoint>>(screen, "_mapPointDictionary");

    private static bool Ready(NMapScreen? map) =>
        map is { IsOpen: true, IsTravelEnabled: true, IsTraveling: false, IsDebugTravelEnabled: false }
        && map.IsVisibleInTree() && ActiveScreenContext.Instance?.IsCurrent(map) == true
        && !CampaignProjection.Read<bool>(map, "_isInputDisabled")
        && !CampaignProjection.Read<bool>(map, "_isDragging")
        && map.Drawings?.GetLocalDrawingMode(true) == DrawingMode.None;

    private static Dictionary<RouteCoord, Action>? Controls(RunState run)
    {
        var screen = NMapScreen.Instance;
        if (screen is null || !Ready(screen) || run.Map.SecondBossMapPoint != null) return null;
        var result = new Dictionary<RouteCoord, Action>();
        // Use the screen's own travel controls, including the separately
        // rendered Ancient and boss. Do not enumerate decorative map nodes.
        foreach (var (coord, button) in Buttons(screen))
        {
            if (button.State != MapPointState.Travelable) continue;
            var point = button.Point;
            if (!CampaignProjection.Ready(button) || point is null || point.coord != coord ||
                !ReferenceEquals(run.Map.GetPoint(point.coord), point)) return null;
            if (!result.TryAdd(Coord(point.coord), () =>
            {
                // Dispatch the same local selection as a click. Never mutate the
                // route, invoke room entry, or bypass the game's travel checks.
                if (!Ready(screen) || !CampaignProjection.Ready(button) ||
                    button.State != MapPointState.Travelable || !ReferenceEquals(button.Point, point))
                    throw new InvalidOperationException("Map destination unavailable");
                button.ForceClick();
            })) return null;
        }
        return result;
    }

    public static (string Token, Action Execute)? Opening(RunState run)
    {
        if (run.VisitedMapCoords.Count != 0 || run.CurrentMapCoord != null ||
            run.Map.StartingMapPoint is not { PointType: MapPointType.Ancient } start ||
            start.coord.row != 0 || Controls(run) is not { Count: 1 } controls ||
            !controls.TryGetValue(Coord(start.coord), out var click)) return null;
        return ("Enter Ancient", click);
    }

    private static RouteMap? Snapshot(RunState run)
    {
        if (run.VisitedMapCoords.Count == 0 || run.VisitedMapCoords[0] != run.Map.StartingMapPoint.coord ||
            run.CurrentMapCoord != run.VisitedMapCoords[^1] || run.Map.SecondBossMapPoint != null) return null;
        var points = run.Map.GetAllMapPoints().Append(run.Map.BossMapPoint)
            .OrderBy(p => p.coord.row).ThenBy(p => p.coord.col)
            .Select(p => new RoutePoint(Coord(p.coord), p.PointType.ToString(),
                p.Children.Select(c => Coord(c.coord)).OrderBy(c => c.Col).ToArray())).ToArray();
        return new(run.CurrentActIndex, run.Act.BossEncounter.Id.Entry, points,
            run.VisitedMapCoords.Skip(1).Select(Coord).ToArray());
    }

    public static object? Capture(RunState run, Dictionary<string, Action> commands, out RouteMap? map)
    {
        map = Snapshot(run);
        if (map == null || Controls(run) is not { } controls) return null;
        return MapProjection.Capture(map.Act, run.ActFloor, map.Boss,
            floor => CampaignProjection.Visible(run, floor), map.Points, map.Visited, controls, commands);
    }

    // Unlike travel, inspection is allowed while scrolling, paused or in combat.
    public static bool ShowRoute(RunState run, RouteGuide guide, RouteInk ink)
    {
        if (NMapScreen.Instance is not { IsOpen: true, IsTraveling: false } screen ||
            !screen.IsVisibleInTree() || ActiveScreenContext.Instance?.IsCurrent(screen) != true ||
            screen.Drawings?.GetLocalDrawingMode(true) != DrawingMode.None ||
            Snapshot(run) is not { } map) return false;
        var remaining = guide.Remaining(map);
        if (remaining.Length == 0) return false;
        var buttons = Buttons(screen).ToDictionary(pair => Coord(pair.Key), pair => pair.Value);
        var centers = new Vector2[remaining.Length + 1];
        var radii = new float[centers.Length];
        Control? parent = null;
        for (int i = 0; i < centers.Length; i++)
        {
            var c = i == 0 ? Coord(run.VisitedMapCoords[^1]) : remaining[i - 1];
            if (!buttons.TryGetValue(c, out var button) || !GodotObject.IsInstanceValid(button) ||
                button.IsQueuedForDeletion() || !button.IsVisibleInTree() || button.Point is not { } point ||
                Coord(point.coord) != c || !ReferenceEquals(run.Map.GetPoint(point.coord), point) ||
                button.GetParent() is not Control container || container.IsQueuedForDeletion() ||
                (parent != null && parent != container)) return false;
            parent = container;
            // Mirror NMapScreen.GetLineEndpoint. Normal points are centered at their origin.
            bool normal = button is NNormalMapPoint;
            centers[i] = normal ? button.Position : button.Position + button.Size * 0.5f;
            radii[i] = normal ? 42 : Math.Max(42, button.Size.X * 0.5f + 5);
        }
        ink.Show(parent!, centers, radii);
        return true;
    }
}
