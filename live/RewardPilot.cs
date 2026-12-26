using Godot;
using MegaCrit.Sts2.Core.Entities.Cards;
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
    private CardReward? source;
    private CardModel? selected;

    public void Cancel()
    {
        selected = null;
        source = null;
    }

    public (string Token, Action Execute)? Confirm(NCardRewardSelectionScreen screen)
    {
        // The training action includes the exact card. Never choose again by
        // visual position or apply a pick to a rerolled or unrelated offer.
        if (source == null || selected == null ||
            Read<TaskCompletionSource<int?>>(screen, "_completionSource").Task.IsCompleted ||
            !ReferenceEquals(Read<NCardRewardSelectionScreen>(source, "_currentlyShownScreen"), screen) ||
            !Read<IReadOnlyList<CardCreationResult>>(screen, "_options").Any(x => ReferenceEquals(x.Card, selected)))
            return null;
        var holder = screen.GetCardHolder(selected);
        if (holder == null || !holder.IsVisibleInTree() || !Read<bool>(holder, "_isClickable") ||
            !ReferenceEquals(holder.CardModel, selected)) return null;
        return ($"confirm:{holder.GetInstanceId()}", () =>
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

    public object? Capture(RunState run, NRewardsScreen screen, Dictionary<string, Action> commands)
    {
        if (!ReferenceEquals(owner, screen))
        {
            owner = screen;
            skipped.Clear();
            Cancel();
        }
        bool terminal = Read<bool>(screen, "_isTerminal");
        var proceed = Read<NProceedButton>(screen, "_proceedButton");
        bool canSkip = !Read<bool>(screen, "_skipDisallowed");
        if ((terminal || canSkip) && !Ready(proceed)) return null;
        var rewards = new List<object>();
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
                if (!resolved)
                {
                    string key = $"reward:{button.GetInstanceId()}";
                    if (reward is CardReward cards)
                    {
                        var options = cards.Cards.ToArray();
                        if (options.Length == 0) return null;
                        for (int i = 0; i < options.Length; i++)
                        {
                            var card = options[i];
                            commands.Add($"{key}:{i}", () =>
                            {
                                selected = card;
                                source = cards;
                                button.ForceClick();
                            });
                        }
                    }
                    else commands.Add(key, button.ForceClick);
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
        if (terminal || canSkip) commands.Add("proceed", proceed.ForceClick);
        return terminal ? Menu(run, "room_reward_choice", "room_rewards", new { rewards }, commands)
            : Menu(run, "custom_reward_choice", "outstanding_rewards", new { rewards, can_skip = canSkip }, commands);
    }
}
