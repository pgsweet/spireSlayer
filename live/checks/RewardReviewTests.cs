using SpireObserver;

static class RewardReviewTests
{
    private static void Check(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }

    public static void Run()
    {
        var first = new RewardReview.Offer(new object(), "reward:1", true,
            [new(new object(), 0), new(new object(), 1), new(new object(), 0)]);
        var second = new RewardReview.Offer(new object(), "reward:2", true, [new(new object(), 0)]);
        var menu = new { gold = 100 };
        var leave = new RewardReview([first, second], menu);
        Check(leave.Current == first && !leave.Returning, "Proceed must open the first picker");
        Check(!first.Matches(first with { Source = new object() }) &&
              !first.Matches(first with { Cards = [.. first.Cards.Reverse()] }) &&
              !first.Matches(first with { Cards = [.. first.Cards.Skip(1)] }) &&
              !second.Matches(second with { Cards = [new(second.Cards[0].Model, 1)] }) &&
              !second.Matches(second with { Cards = [new(new object(), 0)] }), "replaced offer accepted");
        Check(!RewardReview.CanReview([first, second with { Reversible = false }]),
              "unsafe offer allowed partial review");
        Check(RewardReview.SkipIndex([("REROLL", false), ("Skip", true)]) == 1 &&
              RewardReview.SkipIndex([("Skip", false)]) == -1 &&
              RewardReview.SkipIndex([("Skip", true), ("Skip", true)]) == -1 &&
              RewardReview.SkipIndex([("SACRIFICE", true)]) == -1, "unsafe Skip mapping");
        leave.Closed();
        Check(leave.Returning && leave.Current == second, "multiple offers were not reviewed in order");
        Check(!leave.CanResume([first, second], new { gold = 101 }) &&
              !leave.CanResume([second, first], menu) && !leave.CanResume([first], menu) &&
              leave.CanResume([first, second], menu), "stale return to rewards");
        leave.OpenNext();
        Check(!leave.Returning && leave.Current == second, "next picker");
        leave.Closed();
        Check(leave.Current == null && leave.CanResume([first, second], menu), "leave only after last picker");
        var single = new RewardReview([first]);
        single.Closed();
        Check(!single.Returning && single.Current == null, "explicit skip must not leave the room");
    }
}
