using Godot;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using static SpireObserver.CampaignProjection;

namespace SpireObserver;

internal static class HandPilot
{
    // One hand node is reused across many prompts. Bind choices to the
    // native task and exact card instances, even for identical copies.
    private static Task? prompt;
    private static CardModel[]? offered;
    private static CardModel[] picked = [];
    public static void Reset()
    {
        prompt = null;
        offered = null;
        picked = [];
    }

    private static NPlayerHand? Waiting(RunState run, CombatState state)
    {
        var room = NCombatRoom.Instance;
        if (!ReferenceEquals(state.RunState, run) || !ReferenceEquals(run.Players.Single(), state.Players.Single())
            || RunManager.Instance.IsPaused
            || CombatManager.Instance is not { IsInProgress: true, IsOverOrEnding: false } manager
            || !ReferenceEquals(manager.DebugOnlyGetState(), state)
            || room is not { Mode: CombatRoomMode.ActiveCombat } || !room.IsVisibleInTree()
            || ActiveScreenContext.Instance?.IsCurrent(room) != true
            || NOverlayStack.Instance?.ScreenCount != 0 || NTargetManager.Instance?.IsInSelection != false
            || room.Ui?.Hand is not { IsInCardSelection: true,
                CurrentMode: NPlayerHand.Mode.SimpleSelect or NPlayerHand.Mode.UpgradeSelect } hand
            || !hand.IsVisibleInTree()
            || hand.PeekButton.IsPeeking || !CombatGate.PotionControlsReady()) return null;
        var task = Read<TaskCompletionSource<IEnumerable<CardModel>>>(hand, "_selectionCompletionSource").Task;
        if (task.IsCompleted) return null;
        if (prompt != task)
        {
            Reset();
            prompt = task;
        }
        if (!picked.SequenceEqual(Read<List<CardModel>>(hand, "_selectedCards"),
            ReferenceEqualityComparer.Instance)) return null;
        // NPlayerHand.UpdateSelectModeCardVisibility treats a null filter as
        // unrestricted. A missing field or changed type must still stop us.
        var filter = ReadNullable<Func<CardModel, bool>>(hand, "_currentSelectionFilter");
        var cards = PileType.Hand.GetPile(state.Players.Single()).Cards;
        var current = filter == null ? cards.ToArray() : cards.Where(filter).ToArray();
        offered ??= current;
        return offered.SequenceEqual(current, ReferenceEqualityComparer.Instance) ? hand : null;
    }

    public static (string Token, Action Execute)? Confirm(RunState run, CombatState state)
    {
        if (Waiting(run, state) is not { } hand || offered == null || picked.Length == 0
            || picked.Length != Math.Min(offered.Length, Read<CardSelectorPrefs>(hand, "_prefs").MaxSelect))
            return null;
        var button = Read<NClickableControl>(hand, "_selectModeConfirmButton");
        return Ready(button) ? ($"Confirm hand:{prompt!.Id}", button.ForceClick) : null;
    }

    public static object? Capture(RunState run, CombatState state, out Dictionary<string, Action> commands)
    {
        commands = new();
        if (Waiting(run, state) is not { } hand || offered is not { } cards) return null;
        var prefs = Read<CardSelectorPrefs>(hand, "_prefs");
        var options = new List<CardMenu.Option>();
        if (picked.Any(c => !cards.Contains(c, ReferenceEqualityComparer.Instance))) return null;
        foreach (var card in cards)
        {
            if (picked.Contains(card, ReferenceEqualityComparer.Instance))
            {
                options.Add(new(card.Id.Entry, card.CurrentUpgradeLevel, true, null));
                continue;
            }
            var holder = hand.ActiveHolders.SingleOrDefault(h => ReferenceEquals(h.CardModel, card));
            if (holder == null || !ReferenceEquals(holder.CardNode?.Model, card)
                || !holder.IsVisibleInTree() || holder.IsQueuedForDeletion()
                || !Ready(holder.Hitbox)) return null;
            options.Add(new(card.Id.Entry, card.CurrentUpgradeLevel, false, () =>
            {
                picked = [.. picked, card];
                if (holder.EmitSignal(NCardHolder.SignalName.Pressed, holder) != Error.Ok)
                    throw new InvalidOperationException("Hand selection was declined");
            }));
        }
        Action? done = null;
        if (picked.Length >= prefs.MinSelect)
        {
            var button = Read<NClickableControl>(hand, "_selectModeConfirmButton");
            if (!Ready(button)) return null;
            done = button.ForceClick;
        }
        var purpose = hand.CurrentMode == NPlayerHand.Mode.UpgradeSelect
            ? CardMenu.Purpose.Upgrade : CardMenu.Purpose.Unknown;
        var choice = CardMenu.Choice($"hand-{prompt!.Id}", options, prefs.MinSelect, prefs.MaxSelect,
            done, commands, purpose);
        return choice == null ? null : Menu(run, "card_choice", "outstanding_choice", choice, commands);
    }
}
