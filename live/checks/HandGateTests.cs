using SpireObserver;

internal static class HandGateTests
{
    private sealed record Copy(string Id);
    private sealed record Holder(Copy Card, bool Ready = true);

    public static void Run()
    {
        var wait = new HandGate.WaitTimer();
        const string busy = "Waiting for hand · busy card";
        const string controls = "Waiting for combat controls";
        if (wait.Due(0, busy) || wait.Due(2499, busy) || !wait.Due(2500, busy)
            || wait.Due(5000, busy) || wait.Due(5010, controls) || wait.Due(7000, null)
            || wait.Due(8000, controls) || !wait.Due(10500, controls))
            throw new Exception("A prolonged control wait should be logged once, with a fresh timer after recovery");

        static bool Ready(Copy[] hand, params Holder[] controls) =>
            HandGate.BlockReason(hand, controls, h => h.Ready ? h.Card : null) == null;

        var bash = new Copy("BASH");
        var first = new Copy("STRIKE");
        var second = new Copy("STRIKE");
        Copy[] hand = [first, bash, second];
        if (!Ready(hand, new(first), new(bash), new(second)) || !Ready([]))
            throw new Exception("A complete hand, including an empty hand, must allow a decision");

        // Armaments removes the chosen holder and restores it at the end.
        // Playing a different card can leave the remaining controls out of order.
        if (!Ready(hand, new(first), new(second), new(bash)) ||
            !Ready([bash, second], new(second), new(bash)) ||
            !Ready([first, second], new(second), new(first)) ||
            !hand.SequenceEqual(new[] { first, bash, second }, ReferenceEqualityComparer.Instance))
            throw new Exception("A restored upgrade blocked the same turn or reordered the model hand");

        if (Ready(hand, new(first), new(second)) || Ready(hand, new(first), new(second), new(bash, false)) ||
            Ready(hand, new(first), new(first), new(bash)) ||
            Ready(hand, new(first), new(new Copy("STRIKE")), new(bash)) ||
            Ready(hand, new(first), new(second), new(bash), new(second)) ||
            Ready([first, first], new(first), new(first)) || Ready([], new Holder(first)))
            throw new Exception("An incomplete, stale, busy or duplicate hand became actionable");
    }
}
