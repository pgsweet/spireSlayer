namespace SpireObserver;

internal static class CardMenu
{
    public enum Purpose { Unknown, Gain, Remove, Upgrade, Transform, Enchant }
    public sealed record Option(string Model, int Upgrades, bool Selected, Action? Pick);

    // The same-looking replacement of a task or even one copy of a card must
    // not inherit a previous preview. IDs are local bindings, never features.
    public sealed class Prompt<T>(ulong screen, Task task, IReadOnlyList<T> cards) where T : class
    {
        public string ChoiceId => $"combat-{screen}-{task.Id}";
        public IReadOnlyList<T> Cards { get; } = cards.ToArray();
        public bool IsCurrent(ulong id, Task pending) => id == screen && pending == task && !task.IsCompleted;
        public bool Matches(IReadOnlyList<T> offered) =>
            !task.IsCompleted && Cards.SequenceEqual(offered, ReferenceEqualityComparer.Instance);
    }

    public static bool SameCards<T>(IReadOnlyList<T> cards, IEnumerable<T> displayed) where T : class
    {
        var remaining = new HashSet<T>(cards, ReferenceEqualityComparer.Instance);
        return cards.Count > 0 && remaining.Count == cards.Count && displayed.All(remaining.Remove)
            && remaining.Count == 0;
    }

    // The grid sorts the draw pile before assigning its recycled holders.
    // Use the filtered pile only to verify membership. No draw order is exposed.
    public static IReadOnlyList<T>? PileOffer<T>(IReadOnlyList<T> pile, Func<T, bool>? filter,
        IReadOnlyList<T> backing, IReadOnlyList<T> displayed, int start, int columns, int rows) where T : class
    {
        var eligible = filter == null ? pile : pile.Where(filter).ToArray();
        return WindowMatches(eligible, backing, displayed, start, columns, rows) ? backing.ToArray() : null;
    }

    // Scrolling and pressing are separate ticks. Bind both to the initial
    // prompt, card versions, legal counts and previously selected copies.
    public sealed class GridPrompt<T>(ulong screen, Task task, IReadOnlyList<T> cards,
        Func<T, int> upgrade, IEnumerable<T> selected, int min, int max) where T : class
    {
        private readonly Prompt<T> prompt = new(screen, task, cards);
        private readonly int[] upgrades = cards.Select(upgrade).ToArray();
        private readonly HashSet<T> chosen = new(selected, ReferenceEqualityComparer.Instance);
        public IReadOnlyList<T> Cards => prompt.Cards;
        public bool Current(ulong id, Task current, IReadOnlyList<T> offered,
            IEnumerable<T> picks, int minimum, int maximum) =>
            prompt.IsCurrent(id, current) && prompt.Matches(offered)
            && upgrades.SequenceEqual(offered.Select(upgrade))
            && minimum == min && maximum == max && chosen.SetEquals(picks) && chosen.IsSubsetOf(offered);
        public bool Selected(T card) => chosen.Contains(card);
        public HashSet<T> With(T card) => new(chosen, ReferenceEqualityComparer.Instance) { card };
    }

    // A scrolling grid has one complete backing list but only a sliding
    // window of holders. Do not infer missing choices from the player's deck.
    public static bool WindowMatches<T>(IReadOnlyList<T> cards, IReadOnlyList<T> backing,
        IReadOnlyList<T> displayed, int start, int columns, int rows) where T : class =>
        columns > 0 && rows > 0 && start >= 0 && start < backing.Count && start % columns == 0
        && displayed.Count == Math.Min((long)columns * rows, backing.Count - start)
        && SameCards(cards, backing)
        && displayed.SequenceEqual(backing.Skip(start).Take(displayed.Count), ReferenceEqualityComparer.Instance);

    public static float ScrollPosition(int index, int start, int columns, float firstCenter, float pitch,
                                       float height, float contentHeight)
    {
        float center = firstCenter + (index / columns - start / columns) * pitch;
        return Math.Clamp(height / 2 - center, height - contentHeight, 0);
    }

    // Command order mirrors act_prompts.card_picks/_selections: optional
    // finish first, followed by the remaining cards in original slot order.
    public static object? Choice(string choiceId, IReadOnlyList<Option> cards, int min, int max,
                                 Action? done, Dictionary<string, Action> commands,
                                 Purpose purpose = Purpose.Unknown)
    {
        max = Math.Min(max, cards.Count);
        int count = cards.Count(c => c.Selected);
        if (min < 0 || max < min || count >= max || (count >= min) != (done is not null)
            || cards.Any(c => string.IsNullOrWhiteSpace(c.Model) || c.Upgrades < 0 || !c.Selected && c.Pick is null))
            return null;
        if (done is not null) commands.Add("cards:done", done);
        var selected = new List<string>();
        var options = new List<object>();
        for (int i = 0; i < cards.Count; i++)
        {
            string slot = $"card-{i}";
            options.Add(new { option_id = slot, model_id = cards[i].Model, upgrades = cards[i].Upgrades });
            if (cards[i].Selected) selected.Add(slot);
            else commands.Add($"cards:{i}", cards[i].Pick!);
        }
        var choice = new Dictionary<string, object>
        {
            ["choice_id"] = choiceId, ["kind"] = "choose_cards",
            ["purpose"] = purpose.ToString().ToLowerInvariant(),
            ["min_select"] = min, ["max_select"] = max, ["options"] = options
        };
        if (max > 1) choice.Add("selected_ids", selected);
        return choice;
    }
}
