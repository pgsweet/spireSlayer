using System.Reflection;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Runs;

namespace SpireObserver;

internal sealed class MerchantPilot
{
    // A merchant slot handles mouse release itself. Invoke its normal selection
    // path, including the native card-removal flow, rather than charging gold.
    private static readonly MethodInfo? Select = typeof(NMerchantSlot).GetMethod(
        "OnSelected", BindingFlags.NonPublic | BindingFlags.Instance, Type.EmptyTypes);
    private readonly Dictionary<MerchantEntry, string> identities = new();
    private NMerchantRoom? current;
    private bool leaving;

    private void Track(NMerchantRoom room)
    {
        if (ReferenceEquals(current, room)) return;
        current = room;
        leaving = false;
        identities.Clear();
    }

    public (string Token, Action Execute)? Navigate(NMerchantRoom room)
    {
        Track(room);
        if (room.Inventory is not { IsOpen: false } || !room.IsVisibleInTree() ||
            ActiveScreenContext.Instance?.IsCurrent(room) != true) return null;
        if (leaving)
            return CampaignProjection.Ready(room.ProceedButton)
                ? ("Leave merchant", room.ProceedButton.ForceClick) : null;
        return CampaignProjection.Ready(room.MerchantButton) && !room.MerchantButton.IsLocalPlayerDead
            ? ("Open merchant", room.MerchantButton.ForceClick) : null;
    }

    private static bool Ready(NMerchantInventory ui) =>
        ui.IsOpen && ui.IsVisibleInTree() && !ui.IsQueuedForDeletion() &&
        ActiveScreenContext.Instance?.IsCurrent(ui) == true &&
        !CampaignProjection.Read<bool>(ui, "_isInputBlocked");

    public object? Capture(RunState run, NMerchantRoom room, Dictionary<string, Action> commands)
    {
        Track(room);
        if (leaving || !ReferenceEquals(room.Room, run.CurrentRoom) || room.Inventory is not { } ui ||
            !Ready(ui) || ui.Inventory is not { } inventory || !ReferenceEquals(inventory.Player, run.Players[0]) ||
            Select?.ReturnType != typeof(Task)) return null;
        var back = CampaignProjection.Read<NBackButton>(ui, "_backButton");
        if (!CampaignProjection.Ready(back)) return null;
        var slots = ui.GetAllSlots().ToArray();
        var entries = new List<object>();
        var pending = new Dictionary<string, Action>();
        foreach (var entry in inventory.AllEntries)
        {
            if (entry == null) continue;
            (string kind, string? id) = entry switch
            {
                MerchantCardEntry card => ("card", card.CreationResult?.Card.Id.Entry),
                MerchantRelicEntry relic => ("relic", relic.Model?.Id.Entry),
                MerchantPotionEntry potion => ("potion", potion.Model?.Id.Entry),
                MerchantCardRemovalEntry => ("card_removal", null),
                _ => throw new InvalidOperationException("Unknown shop entry")
            };
            // Sold entries can lose their model. Only reuse an identity observed
            // on this exact entry in this room, as in the training host.
            if (id != null) identities[entry] = id;
            else if (kind != "card_removal" && (entry.IsStocked || !identities.TryGetValue(entry, out id)))
                return null;
            int index = entries.Count;
            int cost = entry.Cost;
            int? upgrades = entry is MerchantCardEntry { IsStocked: true } offer
                ? offer.CreationResult!.Card.CurrentUpgradeLevel : null;
            entries.Add(new { entry_index = index, kind, model_id = id, cost, upgrades,
                              stocked = entry.IsStocked, enough_gold = entry.EnoughGold });
            if (!entry.IsStocked || !entry.EnoughGold) continue;
            var slot = slots.SingleOrDefault(s => ReferenceEquals(s.Entry, entry));
            if (slot is null || !CampaignProjection.Ready(slot.Hitbox)) return null;
            pending.Add($"buy_shop:{index}:{kind}:{id ?? "none"}", () =>
            {
                if (!Ready(ui) || !CampaignProjection.Ready(slot.Hitbox) || !ReferenceEquals(slot.Entry, entry) ||
                    !entry.IsStocked || !entry.EnoughGold || entry.Cost != cost ||
                    Select.Invoke(slot, null) is not Task purchase)
                    throw new InvalidOperationException("Shop selection unavailable");
                _ = TaskHelper.RunSafely(purchase);
            });
        }
        if (entries.Count == 0) return null;
        foreach (var (key, execute) in pending) commands.Add(key, execute);
        commands.Add("leave_shop", () =>
        {
            if (!Ready(ui) || !CampaignProjection.Ready(back))
                throw new InvalidOperationException("Shop exit unavailable");
            leaving = true;
            back.ForceClick();
        });
        return CampaignProjection.Menu(run, "shop_choice", "shop", new { entries }, commands);
    }
}
