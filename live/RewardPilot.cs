using Godot;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Rewards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using static SpireObserver.CampaignProjection;

namespace SpireObserver;

internal sealed class RewardPilot
{
    private NRewardsScreen? owner;
    private readonly HashSet<Reward> skipped = [];
    private readonly Dictionary<CardReward, RewardReview.Offer> reviewed = [];
    private RewardReview.Offer? pending;
    private RewardReview? review;
    private CardModel? selected;
    public bool Reviewing => review != null;

    public void Cancel()
    {
        selected = null;
        pending = null;
        review = null;
    }

    private static RewardReview.Card[] Copies(IEnumerable<CardModel> cards) =>
        cards.Select(c => new RewardReview.Card(c, c.CurrentUpgradeLevel)).ToArray();

    private static bool VisibleCard(NCardRewardSelectionScreen screen, CardModel card)
    {
        var holder = screen.GetCardHolder(card);
        return holder != null && holder.IsVisibleInTree() && !holder.IsQueuedForDeletion()
            && Read<bool>(holder, "_isClickable") && ReferenceEquals(holder.CardModel, card);
    }

    public (string Token, Action Execute)? Confirm(NCardRewardSelectionScreen screen)
    {
        // The training action includes the exact card. Never choose again by
        // visual position or apply a pick to a rerolled or unrelated offer.
        if (pending is not { Source: CardReward source } offer ||
            !ReferenceEquals(ReadNullable<NCardRewardSelectionScreen>(source, "_currentlyShownScreen"), screen) ||
            ReadNullable<TaskCompletionSource<int?>>(screen, "_completionSource")?.Task is not { IsCompleted: false } task)
            return null;
        var cards = Read<IReadOnlyList<CardCreationResult>>(screen, "_options").Select(c => c.Card).ToArray();
        if (!offer.Matches(offer with { Cards = Copies(cards) }) ||
            !offer.Matches(offer with { Cards = Copies(source.Cards) }) ||
            !cards.All(card => VisibleCard(screen, card))) return null;
        if (review is { Returning: false } plan && plan.Current == offer)
        {
            if (!source.CanSkip || source.ParentRewardSet != null) return null;
            var options = Read<IReadOnlyList<CardRewardAlternative>>(screen, "_extraOptions");
            int index = RewardReview.SkipIndex(options.Select(o => (o.OptionId,
                o.AfterSelected == PostAlternateCardRewardAction.EndSelectionAndDoNotCompleteReward)).ToArray());
            var buttons = Read<Control>(screen, "_rewardAlternativesContainer").GetChildren()
                .OfType<NCardRewardAlternativeButton>().ToArray();
            if (index < 0 || buttons.Length != options.Count || !Ready(buttons[index]) ||
                Read<string>(buttons[index], "_optionName") != options[index].Title.GetFormattedText()) return null;
            var skip = buttons[index];
            return ($"skip:{task.Id}:{skip.GetInstanceId()}", () =>
            {
                pending = null;
                skip.ForceClick();
                plan.Closed();
                if (!plan.Returning)
                {
                    reviewed[source] = offer;
                    Cancel();
                }
            });
        }
        if (selected == null || !cards.Any(card => ReferenceEquals(card, selected))) return null;
        var holder = screen.GetCardHolder(selected);
        return ($"confirm:{task.Id}:{holder.GetInstanceId()}", () =>
        {
            Cancel();
            if (holder.EmitSignal(NCardHolder.SignalName.Pressed, holder) != Error.Ok)
                throw new InvalidOperationException("Card reward selection was declined");
        });
    }

    private static (string Kind, string[] Models) Describe(Reward reward) => reward switch
    {
        GoldReward => ("gold", []),
        CardReward cards => ("card", cards.Cards.Select(c => c.Id.Entry).ToArray()),
        RelicReward { Relic: { } relic } => ("relic", [relic.Id.Entry]),
        PotionReward { Potion: { } potion } => ("potion", [potion.Id.Entry]),
        SpecialCardReward => ("specialcard", []),
        _ => throw new InvalidOperationException("Unsupported reward")
    };

    public object? Capture(RunState run, NRewardsScreen screen, Dictionary<string, Action> commands,
                           out (string Token, Action Execute)? navigation)
    {
        navigation = null;
        if (!ReferenceEquals(owner, screen))
        {
            owner = screen;
            skipped.Clear();
            reviewed.Clear();
            Cancel();
        }
        if (pending != null) return null;
        bool terminal = Read<bool>(screen, "_isTerminal");
        var proceed = Read<NProceedButton>(screen, "_proceedButton");
        bool canSkip = !Read<bool>(screen, "_skipDisallowed");
        if ((terminal || canSkip) && !Ready(proceed)) return null;
        var rewards = new List<object>();
        var offers = new List<RewardReview.Offer>();
        var open = new Dictionary<string, Action>();
        foreach (var control in Read<List<Control>>(screen, "_rewardButtons"))
        {
            int index = rewards.Count;
            var children = new List<object>();
            var linked = control as NLinkedRewardSet;
            if (terminal && linked != null) return null;
            var buttons = linked == null ? [control as NRewardButton] :
                Nodes<NRewardButton>(linked).Cast<NRewardButton?>().ToArray();
            if (buttons.Length == 0 || (linked != null &&
                !buttons.Select(b => b?.Reward).SequenceEqual(linked.LinkedRewardSet.Rewards))) return null;
            foreach (var button in buttons)
            {
                if (button == null || !Ready(button) || button.Reward is not { IsPopulated: true } reward ||
                    !ReferenceEquals(reward.Player, run.Players[0])) return null;
                var (kind, ids) = Describe(reward);
                int? amount = reward is GoldReward gold ? gold.Amount : null;
                var upgrades = (reward as CardReward)?.Cards.Select(c => c.CurrentUpgradeLevel).ToArray();
                bool resolved = skipped.Contains(reward);
                string key = $"reward:{button.GetInstanceId()}";
                if (reward is CardReward cards)
                {
                    var options = cards.Cards.ToArray();
                    if (options.Length == 0) return null;
                    var offer = new RewardReview.Offer(cards, key,
                        linked == null && cards.ParentRewardSet == null && cards.CanSkip, Copies(options));
                    resolved = reviewed.TryGetValue(cards, out var previous) && previous.Matches(offer);
                    if (!resolved)
                    {
                        offers.Add(offer);
                        void Open()
                        {
                            pending = offer;
                            button.ForceClick();
                        }
                        open.Add(key, Open);
                        for (int i = 0; i < options.Length; i++)
                        {
                            var card = options[i];
                            commands.Add($"{key}:{i}", () => { selected = card; Open(); });
                        }
                        if (terminal) commands.Add($"{key}:skip", () =>
                        {
                            if (!offer.Reversible) throw new InvalidOperationException("Cannot preview this card reward");
                            review = new([offer]);
                            Open();
                        });
                    }
                }
                else if (!resolved)
                {
                    commands.Add(key, button.ForceClick);
                    // The game leaves unclaimed rewards visible until Proceed.
                    // Keep the skip local to this offer, never grant or delete it.
                    if (terminal) commands.Add($"{key}:skip", () => skipped.Add(reward));
                }
                if (terminal)
                    rewards.Add(new { reward_index = index, kind, resolved, amount,
                        options = ids.Select((model_id, i) => new { model_id, upgrades = upgrades?[i] }).ToArray() });
                else
                    children.Add(new { kind, selected = false, implementation = reward.GetType().Name, amount, upgrades,
                        cards = ids, model_id = kind == "card" ? null : ids.FirstOrDefault() });
            }
            if (!terminal)
            {
                object top = linked == null ? children.Single() :
                    new { selected = false, implementation = "LinkedRewardSet" };
                rewards.Add(new { reward_index = index, reward = top,
                    children = linked == null ? Array.Empty<object>() : children.ToArray() });
            }
        }
        object? menu = null;
        if (terminal || canSkip) commands.Add("proceed", () =>
        {
            if (offers.Count == 0) { proceed.ForceClick(); return; }
            // A linked reward can consume another option even when backed out of.
            if (!RewardReview.CanReview(offers.ToArray()))
                throw new InvalidOperationException("Cannot safely review this reward set");
            review = new(offers.ToArray(), menu);
            open[offers[0].Key]();
        });
        menu = terminal ? Menu(run, "room_reward_choice", "room_rewards", new { rewards }, commands)
            : Menu(run, "custom_reward_choice", "outstanding_rewards", new { rewards, can_skip = canSkip }, commands);
        if (review is not { Returning: true } plan) return menu;
        // Return from Skip to the exact same offers. Never sample another
        // decision or replay a stale Proceed against a different inventory.
        if (!plan.CanResume(offers, menu))
            throw new InvalidOperationException("Reward menu changed during review");
        commands.Clear();
        if (plan.Current is { } next)
            navigation = ($"review:{next.Key}", () => { plan.OpenNext(); open[next.Key](); });
        else
            navigation = ("leave-reviewed-rewards", () => { Cancel(); proceed.ForceClick(); });
        return null;
    }
}
