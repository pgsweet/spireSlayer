using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Debug;
using MegaCrit.Sts2.Core.Nodes.Potions;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SpireObserver;

internal static class CombatGate
{
    // On the game thread, both before projection and immediately before dispatch.
    // A snapshot that passed this check earlier is never authority to act now.
    public static string? BlockReason(CombatState state)
    {
        var run = RunManager.Instance;
        var manager = CombatManager.Instance;
        if (run is not { IsInProgress: true, IsCleaningUp: false, IsGameOver: false, IsPaused: false }
            || run.NetService?.Type != NetGameType.Singleplayer || state.Players.Count != 1
            || !ReferenceEquals(run.DebugOnlyGetState(), state.RunState)
            || !ReferenceEquals(manager?.DebugOnlyGetState(), state))
            return "Waiting for live single-player combat";

        var player = state.Players[0];
        if (manager is not { IsInProgress: true, IsPaused: false, IsStarting: false, IsOverOrEnding: false }
            || manager.IsAboutToLose || manager.PlayerActionsDisabled || manager.IsEnemyTurnStarted
            || manager.EndingPlayerTurnPhaseOne || manager.EndingPlayerTurnPhaseTwo
            || state.CurrentSide != CombatSide.Player || !player.Creature.IsAlive
            || player.PlayerCombatState?.Phase != PlayerTurnPhase.Play || manager.IsPlayerReadyToEndTurn(player))
            return "Waiting for player turn";

        if (run.ActionExecutor is not { IsPaused: false, IsRunning: false, CurrentlyRunningAction: null }
            || run.ActionQueueSet is not { IsEmpty: true } || manager.IsExecutingCardOrPotionEffect(player))
            return "Resolving action";

        // The game's screen context accounts for modal, map, inspect and overlay screens.
        var room = NCombatRoom.Instance;
        if (room is not { Mode: CombatRoomMode.ActiveCombat } || !room.IsVisibleInTree()
            || ActiveScreenContext.Instance?.IsCurrent(room) != true
            || NGame.Instance?.Transition?.InTransition != false || NDevConsole.IsConsoleVisible)
            return "Waiting for combat screen";

        var hand = room.Ui?.Hand;
        if (hand is not { CurrentMode: NPlayerHand.Mode.Play, InCardPlay: false, IsInCardSelection: false }
            || !hand.IsVisibleInTree() || NTargetManager.Instance?.IsInSelection != false
            || room.Ui?.EndTurnButton is not { IsEnabled: true } endTurn || !endTurn.IsVisibleInTree())
            return "Waiting for combat controls";

        if (!PotionControlsReady())
            return "Waiting for potion controls";

        var cards = PileType.Hand.GetPile(player).Cards;
        return HandGate.BlockReason(cards, hand.ActiveHolders, holder =>
            holder.IsVisibleInTree() && !holder.IsQueuedForDeletion() && !holder.InSelectMode
            && !hand.IsAwaitingPlay(holder) ? holder.CardModel : null);
    }

    // Diagnostic only. No hidden cards, player identifiers or action callbacks.
    public static string DescribeControls(CombatState state)
    {
        if (state.Players.Single().PlayerCombatState is not { } player ||
            NCombatRoom.Instance?.Ui?.Hand is not { } hand) return "No active hand";
        var holders = hand.ActiveHolders;
        return $"side={state.CurrentSide} phase={player.Phase} energy={player.Energy} mode={hand.CurrentMode} " +
            $"cards={PileType.Hand.GetPile(state.Players[0]).Cards.Count} holders={holders.Count} " +
            $"queued={holders.Count(h => h.IsQueuedForDeletion() || hand.IsAwaitingPlay(h))} " +
            $"selected={holders.Count(h => h.InSelectMode)} hidden={holders.Count(h => !h.IsVisibleInTree())}";
    }

    // Potion popups are children of their holder, outside the screen stack.
    public static bool PotionControlsReady() =>
        NRun.Instance?.GlobalUi?.TopBar?.PotionContainer is { } potions && !HasPotionPopup(potions);

    private static bool HasPotionPopup(Node node)
    {
        for (int i = 0; i < node.GetChildCount(); ++i)
        {
            var child = node.GetChild(i);
            if (child is NPotionPopup || HasPotionPopup(child)) return true;
        }
        return false;
    }
}
