using Godot;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using static SpireObserver.CampaignProjection;

namespace SpireObserver;

internal sealed class CrystalSpherePilot
{
    private readonly CrystalSphereMenu menu = new();
    public void Cancel() => menu.Cancel();

    private static CrystalSphereMinigame? Current(RunState run, NCrystalSphereScreen screen)
    {
        if (run.CurrentRoom is not EventRoom { LocalMutableEvent: { } model }
            || model.Id.Entry != "CRYSTAL_SPHERE" || !ReferenceEquals(model.Owner, run.Players[0])
            || !ReferenceEquals(NOverlayStack.Instance?.Peek(), screen)) return null;
        var board = Read<CrystalSphereMinigame>(screen, "_entity");
        return ReferenceEquals(Read<Player>(board, "_owner"), model.Owner) ? board : null;
    }

    public (string Token, Action Execute)? Proceed(RunState run, NCrystalSphereScreen screen)
    {
        // The last click can open a reward overlay before the game enables Proceed.
        if (Current(run, screen) is not { IsFinished: true }) return null;
        var button = Read<NProceedButton>(screen, "_proceedButton");
        if (!Ready(button)) return null;
        return ($"sphere:proceed:{button.GetInstanceId()}", button.ForceClick);
    }

    public object? Capture(RunState run, NCrystalSphereScreen screen, Dictionary<string, Action> commands)
    {
        const int edge = CrystalSphereMenu.Edge;
        if (Current(run, screen) is not { IsFinished: false } board
            || board.GridSize != new Vector2I(edge, edge) || screen.Modulate.A < 1f) return null;
        var small = Read<NDivinationButton>(screen, "_smallDivinationButton");
        var big = Read<NDivinationButton>(screen, "_bigDivinationButton");
        if (!Ready(small) || !Ready(big)) return null;
        var cells = new List<CrystalSphereMenu.Cell>(edge * edge);
        foreach (var button in Read<Control>(screen, "_cellContainer").GetChildren().OfType<NCrystalSphereCell>())
        {
            // Never inspect rewards underneath the fog. Match the actual
            // button to its native cell before exposing its Released handler.
            var cell = button.Entity;
            if (cell.X is < 0 or >= edge || cell.Y is < 0 or >= edge
                || !ReferenceEquals(board.cells[cell.X, cell.Y], cell)
                || !button.IsVisibleInTree() || button.IsQueuedForDeletion()
                || cell.IsHidden != (button.IsEnabled && button.MouseFilter != Control.MouseFilterEnum.Ignore))
                return null;
            cells.Add(new(cell.X, cell.Y, cell.IsHidden, cell.IsHidden ? button.ForceClick : null));
        }
        var data = menu.Bind(screen.GetInstanceId(), board.DivinationCount, board.CrystalSphereTool.ToString(),
                             cells, small.ForceClick, big.ForceClick, commands);
        return data == null ? null : Menu(run, "event_choice", "event", data, commands);
    }
}
