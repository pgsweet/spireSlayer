using Godot;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Relics;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using static SpireObserver.CampaignProjection;

namespace SpireObserver;

internal static class CardPilot
{
    // Never confirm a selection made by the player, or one changed during the delay.
    private sealed record Picks(ulong Screen, HashSet<CardModel> Cards, bool Complete);
    private static Picks? picks;
    private static CardMenu.Prompt<CardModel>? combat;
    private static (ulong Screen, ulong Bundle)? bundlePick;
    public static void Reset()
    {
        picks = null;
        combat = null;
        bundlePick = null;
    }

    public static bool HasCombatOverlay => NOverlayStack.Instance?.ScreenCount > 0;

    // The action executor can be waiting for this very choice. Allow only a
    // verified selection overlay through, never a general room or turn action.
    public static void TickCombat(Pilot pilot, long now, RunState run, CombatState state)
    {
        var current = ActiveScreenContext.Instance?.GetCurrentScreen();
        var stack = NOverlayStack.Instance;
        var room = NCombatRoom.Instance;
        if (current is not Control screen || screen is not (NChooseACardSelectionScreen
                or NSimpleCardSelectScreen or NCombatPileCardSelectScreen)
            || stack?.ScreenCount != 1 || !ReferenceEquals(stack.Peek(), screen)
            || !ReferenceEquals(state.RunState, run) || !ReferenceEquals(run.Players.Single(), state.Players.Single())
            || CombatManager.Instance is not { IsInProgress: true, IsOverOrEnding: false } manager
            || !ReferenceEquals(manager.DebugOnlyGetState(), state)
            || room is not { Mode: CombatRoomMode.ActiveCombat } || !room.IsVisibleInTree()
            || NTargetManager.Instance?.IsInSelection != false || !CombatGate.PotionControlsReady()
            || !Waiting(screen) || Read<NPeekButton>(screen, "_peekButton").IsPeeking)
        {
            pilot.WaitForPrompt(now, current?.GetType().Name ?? "combat overlay");
            return;
        }
        // Combat pile screens keep the inherited _cards empty. Their native
        // UpdatePileContents uses the live pile and its optional selection filter.
        IReadOnlyList<CardModel> cards;
        if (screen is NCombatPileCardSelectScreen)
        {
            var pile = Read<CardPile>(screen, "_pile");
            var player = state.Players.Single().PlayerCombatState;
            if (player == null || !(ReferenceEquals(player.DiscardPile, pile) || ReferenceEquals(player.ExhaustPile, pile)))
            {
                pilot.WaitForPrompt(now, "unsupported combat pile");
                return;
            }
            var filter = ReadNullable<Func<CardModel, bool>>(screen, "_filter");
            cards = filter == null ? pile.Cards : pile.Cards.Where(filter).ToArray();
        }
        else cards = Read<IReadOnlyList<CardModel>>(screen, "_cards");

        ulong id = screen.GetInstanceId();
        var task = Read<TaskCompletionSource<IEnumerable<CardModel>>>(screen, "_completionSource").Task;
        if (combat == null || !combat.IsCurrent(id, task))
        {
            Reset();
            combat = new(id, task, cards);
        }
        if (combat.Matches(cards) && (screen is NChooseACardSelectionScreen ||
            GridMatches(screen, cards)))
        {
            if (Confirm(screen) is { } confirm)
            {
                pilot.Tick(now, new { confirm.Token, task.Id }, new() { ["confirm"] = confirm.Execute },
                    menu: true, screen: id, mechanical: "Confirm card selection", combatPrompt: true);
                return;
            }
            var commands = new Dictionary<string, Action>();
            if (Capture(run, screen, commands, combat) is { } frame)
            {
                pilot.Tick(now, frame, commands, menu: true, screen: id, combatPrompt: true);
                return;
            }
        }
        pilot.WaitForPrompt(now, screen.GetType().Name);
    }

    private static bool GridMatches(Control screen, IReadOnlyList<CardModel> cards)
    {
        var grid = Read<NCardGrid>(screen, "_grid");
        return grid.IsVisibleInTree() && !grid.IsAnimatingOut && !grid.IsShowingUpgrades
            && CardMenu.SameCards(cards, grid.CurrentlyDisplayedCards);
    }

    private static bool IsGrid(Control screen) => screen is NDeckCardSelectScreen
        or NDeckUpgradeSelectScreen or NDeckEnchantSelectScreen or NDeckTransformSelectScreen
        or NSimpleCardSelectScreen or NCombatPileCardSelectScreen;

    private static bool Waiting(Control screen) => screen.IsVisibleInTree() && !screen.IsQueuedForDeletion()
        && ReadNullable<TaskCompletionSource<IEnumerable<CardModel>>>(screen, "_completionSource")
            is { Task.IsCompleted: false };

    private static bool Usable(NGridCardHolder holder) =>
        holder.IsVisibleInTree() && !holder.IsQueuedForDeletion() && Ready(holder.Hitbox)
        && Read<bool>(holder, "_isClickable");

    public static (string Token, Action Execute)? Confirm(Control screen)
    {
        if (screen is NChooseABundleSelectionScreen && bundlePick is { } chosen
            && chosen.Screen == screen.GetInstanceId())
        {
            var confirm = Read<NClickableControl>(screen, "_previewConfirmButton");
            if (!Ready(confirm) || !Read<Control>(screen, "_bundlePreviewContainer").IsVisibleInTree()
                || Read<NCardBundle>(screen, "_selectedBundle").GetInstanceId() != chosen.Bundle) return null;
            return ($"Confirm bundle:{chosen.Screen}:{chosen.Bundle}", () =>
            {
                Reset();
                confirm.ForceClick();
            });
        }
        if (picks is not { Complete: true } plan || plan.Screen != screen.GetInstanceId()
            || !IsGrid(screen) || !Waiting(screen)
            || !plan.Cards.SetEquals(Read<HashSet<CardModel>>(screen, "_selectedCards"))) return null;
        string field = screen switch
        {
            NSimpleCardSelectScreen or NCombatPileCardSelectScreen => "_confirmButton",
            NDeckUpgradeSelectScreen or NDeckEnchantSelectScreen =>
                Read<CardSelectorPrefs>(screen, "_prefs").MaxSelect == 1
                    ? "_singlePreviewConfirmButton" : "_multiPreviewConfirmButton",
            _ => "_previewConfirmButton"
        };
        var button = Read<NClickableControl>(screen, field);
        if (!Ready(button)) return null;
        return ($"Confirm cards:{plan.Screen}:{button.GetInstanceId()}", () =>
        {
            Reset();
            button.ForceClick();
        });
    }

    public static object? Capture(RunState run, Control screen, Dictionary<string, Action> commands,
                                  CardMenu.Prompt<CardModel>? prompt = null)
    {
        if (screen is NCombatPileCardSelectScreen && prompt == null) return null;
        if (screen is NChooseARelicSelection relics) return Relics(run, relics, commands);
        if (screen is NChooseABundleSelectionScreen bundles) return Bundles(run, bundles, commands);
        bool grid = IsGrid(screen);
        if ((!grid && screen is not NChooseACardSelectionScreen) || !Waiting(screen)) return null;
        ulong id = screen.GetInstanceId();
        if (prompt == null && picks?.Screen != id) Reset();
        var cards = prompt?.Cards ?? Read<IReadOnlyList<CardModel>>(screen, "_cards");
        var selected = new HashSet<CardModel>();
        int min, max;
        Action? done = null;
        IEnumerable<NGridCardHolder> holders;
        if (grid)
        {
            var view = Read<NCardGrid>(screen, "_grid");
            if (!view.IsVisibleInTree() || view.IsAnimatingOut || view.IsShowingUpgrades) return null;
            var prefs = Read<CardSelectorPrefs>(screen, "_prefs");
            min = prefs.MinSelect;
            max = Math.Min(prefs.MaxSelect, cards.Count);
            if (screen is NCombatPileCardSelectScreen) min = Math.Min(min, cards.Count);
            selected = Read<HashSet<CardModel>>(screen, "_selectedCards");
            if (picks is null ? selected.Count != 0 : picks.Complete || !picks.Cards.SetEquals(selected)) return null;
            holders = view.CurrentlyDisplayedCardHolders;
            if (selected.Count >= min && selected.Count < max)
            {
                if (screen is NDeckUpgradeSelectScreen) return null;
                var button = Read<NClickableControl>(screen, "_confirmButton");
                if (!Ready(button)) return null;
                done = () =>
                {
                    picks = new(id, new(selected, ReferenceEqualityComparer.Instance), true);
                    button.ForceClick();
                };
            }
        }
        else
        {
            // The native choose-a-card screen ignores clicks during its entry animation.
            if (Read<bool>(screen, "_screenComplete")
                || Time.GetTicksMsec() <= Read<ulong>(screen, "_openedTicks") + 350) return null;
            min = Read<bool>(screen, "_canSkip") ? 0 : 1;
            max = 1;
            holders = Nodes<NGridCardHolder>(screen);
            if (min == 0)
            {
                var skip = Read<NClickableControl>(screen, "_skipButton");
                if (!Ready(skip)) return null;
                done = skip.ForceClick;
            }
        }

        // Match each model instance, not its name or its sorted display position.
        // A virtualized or incomplete grid must never become a partial menu.
        var byCard = new Dictionary<CardModel, NGridCardHolder>(ReferenceEqualityComparer.Instance);
        foreach (var holder in holders)
            if (holder.CardModel is { } model && !byCard.TryAdd(model, holder)) return null;
        if (byCard.Count != cards.Count || !selected.IsSubsetOf(cards)) return null;
        var options = new List<CardMenu.Option>();
        foreach (var card in cards)
        {
            if (!byCard.Remove(card, out var holder)) return null;
            bool picked = selected.Contains(card);
            if (!picked && !Usable(holder)) return null;
            options.Add(new(card.Id.Entry, card.CurrentUpgradeLevel, picked, () =>
            {
                if (grid) picks = new(id, new(selected, ReferenceEqualityComparer.Instance) { card },
                    selected.Count + 1 == max);
                // Card holders subscribe to Pressed rather than the button's Released.
                if (holder.EmitSignal(NCardHolder.SignalName.Pressed, holder) != Error.Ok)
                    throw new InvalidOperationException("Card selection was declined");
            }));
        }
        // The simulator treats combat choose-a-card as unknown because some
        // options represent effects. Only outside combat does it imply a gain.
        var purpose = prompt != null && screen is NChooseACardSelectionScreen
            ? CardMenu.Purpose.Unknown : Operation(screen);
        var choice = CardMenu.Choice(prompt?.ChoiceId ?? $"live-{id}", options, min, max, done, commands, purpose);
        return choice is null ? null : Menu(run, "card_choice", "outstanding_choice", choice, commands);
    }

    // For generic deck and simple grids use the native prompt key or
    // creation results, never card names.
    private static CardMenu.Purpose Operation(Control screen) => screen switch
    {
        NChooseACardSelectionScreen => CardMenu.Purpose.Gain,
        NDeckUpgradeSelectScreen => CardMenu.Purpose.Upgrade,
        NDeckTransformSelectScreen => CardMenu.Purpose.Transform,
        NDeckEnchantSelectScreen => CardMenu.Purpose.Enchant,
        NDeckCardSelectScreen when Read<CardSelectorPrefs>(screen, "_prefs").Prompt
            is { LocTable: "card_selection", LocEntryKey: "TO_REMOVE" } => CardMenu.Purpose.Remove,
        NSimpleCardSelectScreen when ReadNullable<List<CardCreationResult>>(screen, "_cardResults") != null
            => CardMenu.Purpose.Gain,
        _ => CardMenu.Purpose.Unknown
    };

    private static object? Relics(RunState run, NChooseARelicSelection screen, Dictionary<string, Action> commands)
    {
        var relics = Read<IReadOnlyList<RelicModel>>(screen, "_relics");
        var row = Read<Control>(screen, "_relicRow");
        var buttons = row.GetChildren().OfType<NRelicBasicHolder>().ToArray();
        var skip = Read<NClickableControl>(screen, "_skipButton");
        if (!Ready(skip) || Read<bool>(screen, "_screenComplete") || relics.Count == 0
            || buttons.Length != relics.Count || buttons.Where((b, i) =>
                !Ready(b) || !ReferenceEquals(b.Relic?.Model, relics[i])).Any()) return null;
        commands.Add("skip-relic", skip.ForceClick);
        var options = relics.Select((r, i) => new { option_id = $"relic-{i}", model_id = r.Id.Entry }).ToArray();
        for (int i = 0; i < buttons.Length; i++) commands.Add(options[i].option_id, buttons[i].ForceClick);
        return Menu(run, "option_choice", "outstanding_choice", new
        {
            choice_id = $"live-{screen.GetInstanceId()}", kind = "choose_option", min_select = 0, max_select = 1, options
        }, commands);
    }

    private static object? Bundles(RunState run, NChooseABundleSelectionScreen screen, Dictionary<string, Action> commands)
    {
        var bundles = Read<IReadOnlyList<IReadOnlyList<CardModel>>>(screen, "_bundles");
        var row = Read<Control>(screen, "_bundleRow");
        var buttons = row.GetChildren().OfType<NCardBundle>().ToArray();
        if (!row.IsVisibleInTree() || bundles.Count == 0 || buttons.Length != bundles.Count
            || buttons.Where((b, i) => !Ready(b.Hitbox) || !ReferenceEquals(b.Bundle, bundles[i])
                || b.Bundle.Count == 0).Any()) return null;
        bundlePick = null;
        var options = bundles.Select((bundle, i) => new
        {
            option_id = $"bundle-{i}",
            cards = bundle.Select(c => new { model_id = c.Id.Entry, upgrades = c.CurrentUpgradeLevel }).ToArray()
        }).ToArray();
        for (int i = 0; i < buttons.Length; i++)
        {
            var button = buttons[i];
            commands.Add(options[i].option_id, () =>
            {
                bundlePick = (screen.GetInstanceId(), button.GetInstanceId());
                button.Hitbox.ForceClick();
            });
        }
        return Menu(run, "option_choice", "outstanding_choice", new
        {
            choice_id = $"live-{screen.GetInstanceId()}", kind = "choose_option", min_select = 1, max_select = 1, options
        }, commands);
    }
}
