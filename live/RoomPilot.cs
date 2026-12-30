using Godot;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Nodes.TreasureRooms;
using MegaCrit.Sts2.Core.Runs;
using static SpireObserver.CampaignProjection;

namespace SpireObserver;

internal sealed class RoomPilot
{
    private readonly MerchantPilot shop = new();
    private readonly RewardPilot rewards = new();
    private readonly CrystalSpherePilot sphere = new();

    public void Cancel()
    {
        CardPilot.Reset();
        rewards.Cancel();
        sphere.Cancel();
    }

    public void Tick(Pilot pilot, long now, RunState run)
    {
        // Never guess through an inspect screen, modal or animation. Rebuild the
        // current button list on the same game-thread tick that dispatches.
        if (ActiveScreenContext.Instance?.GetCurrentScreen() is not Control screen ||
            !screen.IsVisibleInTree() || screen.IsQueuedForDeletion())
        {
            pilot.Wait("Waiting for screen");
            return;
        }
        var commands = new Dictionary<string, Action>();
        object? frame = null;
        RouteMap? map = null;
        (string Token, Action Execute)? navigation = null;
        string? label = null;
        int minimumPreviewMs = 0;
        if (NMapScreen.Instance?.IsOpen == true)
        {
            navigation = MapPilot.Opening(run);
            if (navigation == null) frame = MapPilot.Capture(run, commands, out map);
        }
        else switch (screen)
        {
            case NCrystalSphereScreen board:
                navigation = sphere.Proceed(run, board);
                label = "Leave Crystal Sphere";
                if (navigation == null) frame = sphere.Capture(run, board, commands);
                break;
            case NEventRoom:
                navigation = EventPilot.Dialogue(run);
                label = "Continue dialogue";
                if (navigation == null) frame = EventPilot.Capture(run, commands);
                break;
            case NRewardsScreen offers:
                if (run.CurrentActIndex == 2 && run.CurrentMapPoint?.PointType == MapPointType.Boss)
                {
                    pilot.Pause("Final boss complete");
                    return;
                }
                frame = rewards.Capture(run, offers, commands, out navigation);
                label = navigation?.Token == "leave-reviewed-rewards" ? "Leave rewards" : "Open card reward";
                break;
            case NCardRewardSelectionScreen pick:
                navigation = rewards.Confirm(pick);
                label = rewards.Reviewing ? "Skip card reward" : "Confirm card reward";
                if (rewards.Reviewing) minimumPreviewMs = 1000;
                break;
            case NRestSiteRoom rest:
                frame = Rest(run, rest, commands);
                break;
            case NTreasureRoom chest:
                frame = Treasure(run, chest, commands);
                break;
            case NMerchantRoom merchant:
                navigation = shop.Navigate(merchant);
                break;
            case NMerchantInventory inventory when NMerchantRoom.Instance is { } room &&
                                                     ReferenceEquals(room.Inventory, inventory):
                frame = shop.Capture(run, room, commands);
                break;
            default:
                navigation = CardPilot.Confirm(screen);
                label = "Confirm card selection";
                if (navigation == null) frame = CardPilot.Capture(run, screen, commands);
                break;
        }
        if (navigation is { } step)
        {
            commands.Add(step.Token, step.Execute);
            pilot.Tick(now, new { step.Token }, commands, true, screen.GetInstanceId(), label ?? step.Token,
                minimumPreviewMs: minimumPreviewMs);
        }
        else if (frame != null && commands.Count > 0)
            pilot.Tick(now, frame, commands, true, screen.GetInstanceId(), map: map);
        else
            pilot.WaitForPrompt(now, screen.GetType().Name);
    }

    private static object? Rest(RunState run, NRestSiteRoom room, Dictionary<string, Action> commands)
    {
        if (Read<bool>(room, "_roomExiting")) return null;
        var options = room.Options.OrderBy(o => o.OptionId, StringComparer.Ordinal).ToArray();
        bool selected = Ready(room.ProceedButton);
        if (selected)
            commands.Add("leave_rest", room.ProceedButton.ForceClick);
        else
        {
            foreach (var option in options.Where(o => o.IsEnabled))
            {
                var button = room.GetButtonForOption(option);
                if (button == null || !Ready(button) || !ReferenceEquals(button.Option, option)) return null;
                commands.Add(option.OptionId, button.ForceClick);
            }
        }
        return Menu(run, selected ? "rest_complete" : "rest_choice", "rest_site",
            new { selected, options = options.Select(o => new { option_id = o.OptionId, enabled = o.IsEnabled }) }, commands);
    }

    private static object? Treasure(RunState run, NTreasureRoom room, Dictionary<string, Action> commands)
    {
        object[] options = [];
        bool opened = Read<bool>(room, "_hasChestBeenOpened");
        bool choosing = Read<bool>(room, "_isRelicCollectionOpen");
        bool resolved = false;
        string kind;
        if (!opened)
        {
            var button = Read<NTreasureButton>(room, "_chestButton");
            if (choosing || !Ready(button)) return null;
            commands.Add("open_treasure", button.ForceClick);
            kind = "treasure_open";
        }
        else
        {
            if (!Ready(room.ProceedButton)) return null;
            var collection = Read<NTreasureRoomRelicCollection>(room, "_relicCollection");
            var relics = RunManager.Instance.TreasureRoomRelicSynchronizer.CurrentRelics;
            if (choosing)
            {
                // RelicPickingBegan completes when award animation starts, after the vote.
                if (!room.ProceedButton.IsSkip || !collection.IsVisibleInTree() ||
                    collection.IsQueuedForDeletion() || collection.RelicPickingBegan().IsCompleted ||
                    Time.GetTicksMsec() <= Read<ulong>(collection, "_openedTicks") + 200) return null;
                var holders = Read<List<NTreasureRoomRelicHolder>>(collection, "_holdersInUse");
                var slots = holders.Select(holder =>
                {
                    var icon = holder.Relic;
                    bool ready = Ready(holder) && icon != null && icon.IsVisibleInTree() && !icon.IsQueuedForDeletion();
                    return new TreasureMenu.Holder(holder.Index, icon?.Model, holder.IsVisibleInTree(),
                        ready ? holder.ForceClick : null);
                }).ToArray();
                if (TreasureMenu.Bind(relics, slots, r => r.Id.Entry, room.ProceedButton.ForceClick, commands)
                    is not { } bound) return null;
                options = bound;
                kind = "treasure_relic_choice";
            }
            else
            {
                if (!TreasureMenu.CanLeave(room.ProceedButton.IsSkip,
                    collection.RelicPickingFinished().IsCompletedSuccessfully, relics != null)) return null;
                resolved = true;
                commands.Add("leave_treasure", room.ProceedButton.ForceClick);
                kind = "treasure_complete";
            }
        }
        return Menu(run, kind, "treasure", new { opened, resolved, relic_options = options }, commands);
    }
}
