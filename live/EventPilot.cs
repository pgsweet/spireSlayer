using Godot;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using static SpireObserver.CampaignProjection;

namespace SpireObserver;

internal static class EventPilot
{
    private static NEventLayout? CurrentLayout(RunState run)
    {
        if (run.CurrentRoom is not EventRoom || NEventRoom.Instance is not { Layout: { } layout } room
            || !layout.IsVisibleInTree() || room.CustomEventNode is not null
            || ActiveScreenContext.Instance?.IsCurrent(room) != true) return null;
        return layout;
    }

    public static (string Token, Action Execute)? Dialogue(RunState run)
    {
        if (CurrentLayout(run) is not NAncientEventLayout layout
            || layout.GetNodeOrNull<NAncientDialogueHitbox>("%DialogueHitbox") is not { IsEnabled: true } next
            || !next.IsVisibleInTree() || layout.DefaultFocusedControl is not null) return null;
        // Bind the preview to the game's advancing cursor, even for repeated text.
        int line = Read<int>(layout, "_currentDialogueLine");
        if (line < 0) return null;
        return ($"dialogue:{layout.GetInstanceId()}:{line}", next.ForceClick);
    }

    private static bool Selectable(NEventOptionButton button) =>
        Ready(button) && button.MouseFilter != Control.MouseFilterEnum.Ignore;

    public static object? Capture(RunState run, Dictionary<string, Action> commands)
    {
        if (CurrentLayout(run) is not { } layout || run.CurrentRoom is not EventRoom room
            || room.LocalMutableEvent is not { } model || !ReferenceEquals(model.Owner, run.Players[0])
            || (layout is NAncientEventLayout ancient &&
                ancient.GetNodeOrNull<NAncientDialogueHitbox>("%DialogueHitbox")?.IsVisibleInTree() == true))
            return null;
        var buttons = layout.OptionButtons.ToArray();
        if (buttons.Length == 0 || buttons.Any(b => !ReferenceEquals(b.Event, model))) return null;
        var options = new List<EventMenu.Option>();
        Action? leave = null;
        if (model.IsFinished)
        {
            // NEventRoom replaces CurrentOptions with a generated proceed button.
            if (buttons.Length != 1 || !Selectable(buttons[0])
                || buttons[0].Option is not { IsProceed: true, TextKey: "PROCEED", IsLocked: false, WasChosen: false })
                return null;
            leave = buttons[0].ForceClick;
        }
        else
        {
            var current = model.CurrentOptions.ToArray();
            if (current.Length != buttons.Length) return null;
            for (int i = 0; i < current.Length; i++)
            {
                var option = current[i];
                var button = buttons[i];
                if (option is null || !ReferenceEquals(button.Option, option)) return null;
                options.Add(new(option.TextKey, option.IsLocked, option.WasChosen, option.IsProceed,
                                Selectable(button) ? button.ForceClick : null));
            }
        }
        return EventMenu.Frame(run.CurrentActIndex, run.AscensionLevel, run.Players[0].Gold,
                               Visible(run), model.Id.Entry, options, leave, commands);
    }
}
