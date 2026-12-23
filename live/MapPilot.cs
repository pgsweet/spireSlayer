using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Runs;

namespace SpireObserver;

internal static class MapPilot
{
    private static RouteCoord Coord(MapCoord c) => new(c.col, c.row);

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
        var buttons = CampaignProjection.Read<Dictionary<MapCoord, NMapPoint>>(screen, "_mapPointDictionary");
        foreach (var (coord, button) in buttons)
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

    public static object? Capture(RunState run, Dictionary<string, Action> commands)
    {
        if (run.VisitedMapCoords.Count == 0 || run.VisitedMapCoords[0] != run.Map.StartingMapPoint.coord ||
            run.CurrentMapCoord != run.VisitedMapCoords[^1] || Controls(run) is not { } controls) return null;
        var points = run.Map.GetAllMapPoints().Append(run.Map.BossMapPoint)
            .OrderBy(p => p.coord.row).ThenBy(p => p.coord.col)
            .Select(p => new RoutePoint(Coord(p.coord), p.PointType.ToString(),
                p.Children.Select(c => Coord(c.coord)).OrderBy(c => c.Col).ToArray())).ToArray();
        return MapProjection.Capture(run.CurrentActIndex, run.ActFloor, run.Act.BossEncounter.Id.Entry,
            floor => CampaignProjection.Visible(run, floor), points,
            run.VisitedMapCoords.Skip(1).Select(Coord).ToArray(), controls, commands);
    }
}
