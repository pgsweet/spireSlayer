namespace SpireObserver;

internal static class HandGate
{
    // Normal animations settle quickly. Keep a single diagnostic per
    // uninterrupted wait, even without an opt-in decision audit.
    internal sealed class WaitTimer
    {
        private string? reason;
        private long since;
        private bool reported;

        public bool Due(long now, string? current)
        {
            if (reason != current)
            {
                reason = current;
                since = now;
                reported = false;
            }
            if (current == null || reported || now - since < 2500) return false;
            reported = true;
            return true;
        }
    }

    public static string? BlockReason<TCard, THolder>(IReadOnlyList<TCard> cards,
        IReadOnlyList<THolder> holders, Func<THolder, TCard?> readyCard) where TCard : class
    {
        if (cards.Count != holders.Count) return "Waiting for hand · card count";
        if (cards.Count == 0) return null; // End Turn can still be legal.

        // NPlayerHand restores an upgraded card by appending a new holder.
        // CombatProjection enumerates and plays native cards in pile order,
        // so require a bijection of card instances, not a matching UI order.
        var displayed = new TCard[holders.Count];
        for (int i = 0; i < cards.Count; ++i)
        {
            if (readyCard(holders[i]) is not { } card) return "Waiting for hand · busy card";
            displayed[i] = card;
        }
        return CardMenu.SameCards(cards, displayed) ? null : "Waiting for hand · card mismatch";
    }
}
