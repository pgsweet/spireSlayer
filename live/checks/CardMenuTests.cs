using System.Text.Json;
using SpireObserver;

static class CardMenuTests
{
    private sealed record Copy(string Model);

    public static void Run()
    {
        CheckDeckWindow();
        CheckDrawOffer();
        CheckScrollingPile();
        var task = new TaskCompletionSource();
        var first = new Copy("STRIKE");
        var second = new Copy("STRIKE");
        var pile = new[] { first, second };
        var prompt = new CardMenu.Prompt<Copy>(7, task.Task, pile);
        var replacement = new TaskCompletionSource();
        if (!prompt.IsCurrent(7, task.Task) || !prompt.Matches(pile) ||
            prompt.IsCurrent(8, task.Task) || prompt.IsCurrent(7, replacement.Task) ||
            prompt.ChoiceId == new CardMenu.Prompt<Copy>(7, replacement.Task, pile).ChoiceId ||
            prompt.Matches([second, first]) || prompt.Matches([first]) ||
            !CardMenu.SameCards(pile, [second, first]) || CardMenu.SameCards(pile, [first]) ||
            CardMenu.SameCards(pile, [first, first]) || CardMenu.SameCards(pile, [first, new Copy("STRIKE")]))
            throw new Exception("Combat selector failed exact task or grid identity checks");
        pile[1] = new Copy("STRIKE");
        if (prompt.Matches(pile)) throw new Exception("Changed pile inherited a preview");
        task.SetResult();
        if (prompt.IsCurrent(7, task.Task) || prompt.Matches([first, second]))
            throw new Exception("Closed combat selector still actionable");

        int picked = -1;
        var cards = new CardMenu.Option[]
        {
            new("STRIKE", 0, false, () => picked = 0),
            new("STRIKE", 1, false, () => picked = 1),
            new("DEFEND", 0, false, () => picked = 2)
        };
        var commands = new Dictionary<string, Action>();
        void Done() => picked = 9;
        var single = JsonSerializer.SerializeToElement(CardMenu.Choice("a", cards, 0, 1, Done, commands));
        if (single.GetProperty("purpose").GetString() != "unknown" ||
            single.GetProperty("options")[0].GetProperty("upgrades").GetInt32() != 0 ||
            single.GetProperty("options")[1].GetProperty("upgrades").GetInt32() != 1 ||
            single.TryGetProperty("selected_ids", out _) || picked != -1 ||
            !commands.Keys.SequenceEqual(["cards:done", "cards:0", "cards:1", "cards:2"]))
            throw new Exception("Skip or single-card action order changed");
        commands["cards:1"]();
        if (picked != 1) throw new Exception("Duplicate card identities were conflated");

        commands.Clear();
        cards[1] = cards[1] with { Selected = true, Pick = null };
        var multi = JsonSerializer.SerializeToElement(CardMenu.Choice("b", cards, 1, 2, Done, commands,
            CardMenu.Purpose.Remove));
        if (multi.GetProperty("purpose").GetString() != "remove" ||
            multi.GetProperty("options")[1].GetProperty("upgrades").GetInt32() != 1 ||
            multi.GetProperty("selected_ids")[0].GetString() != "card-1" ||
            !commands.Keys.SequenceEqual(["cards:done", "cards:0", "cards:2"]))
            throw new Exception("Multi-card selection lost its original slots");
        commands["cards:done"]();
        if (picked != 9) throw new Exception("Card confirmation was not dispatched");

        commands.Clear();
        if (CardMenu.Choice("c", cards, 1, 2, null, commands) != null ||
            CardMenu.Choice("d", cards, 2, 3, Done, commands) != null ||
            CardMenu.Choice("e", cards, 1, 1, Done, commands) != null)
            throw new Exception("Invalid confirm action accepted");
        if (CardMenu.Choice("bad", [cards[0] with { Upgrades = -1 }], 0, 1, Done, commands) != null ||
            commands.Count != 0)
            throw new Exception("Invalid upgrade count exposed commands");
        cards[2] = cards[2] with { Pick = null };
        if (CardMenu.Choice("f", cards, 1, 2, Done, commands) != null || commands.Count != 0)
            throw new Exception("Incomplete card picker exposed a partial menu");
    }

    private static void CheckDrawOffer()
    {
        static IReadOnlyList<Copy>? Offer(Copy[] pile, Func<Copy, bool>? filter, Copy[] visible) =>
            CardMenu.PileOffer(pile, filter, visible, visible, 0, visible.Length, 1);
        var first = new Copy("STRIKE");
        var second = new Copy("STRIKE");
        var rage = new Copy("RAGE");
        var visible = new[] { second, first, rage };
        var pile = new[] { rage, first, second };
        var offered = Offer(pile, null, visible);
        var shuffled = Offer([first, second, rage], null, visible);
        if (offered == null || shuffled == null ||
            !offered.SequenceEqual(visible, ReferenceEqualityComparer.Instance) ||
            !shuffled.SequenceEqual(visible, ReferenceEqualityComparer.Instance))
            throw new Exception("Hidden draw order leaked into a combat offer");

        bool Strike(Copy card) => card.Model == "STRIKE";
        var filtered = Offer(pile, Strike, visible[..2]);
        if (filtered == null || !filtered.SequenceEqual(visible[..2], ReferenceEqualityComparer.Instance) ||
            Offer(pile, Strike, visible) != null ||
            Offer(pile, null, visible[..2]) != null ||
            Offer(pile, null, [second, second, rage]) != null ||
            Offer(pile, null, [second, new Copy("STRIKE"), rage]) != null ||
            Offer(pile, _ => false, []) != null)
            throw new Exception("Draw selector accepted an incomplete, stale or unfiltered grid");
    }

    private static void CheckScrollingPile()
    {
        var sorted = Enumerable.Range(0, 31).Select(_ => new Copy("STRIKE")).ToArray();
        var pile = sorted.Reverse().Append(new Copy("RAGE")).ToArray();
        var top = sorted[..25];
        bool Strike(Copy card) => card.Model == "STRIKE";
        var offer = CardMenu.PileOffer(pile, Strike, sorted, top, 0, 5, 5);
        var bottom = CardMenu.PileOffer(pile.Reverse().ToArray(), Strike, sorted, sorted[10..], 10, 5, 5);
        if (offer == null || bottom == null || !offer.SequenceEqual(sorted, ReferenceEqualityComparer.Instance) ||
            !bottom.SequenceEqual(offer, ReferenceEqualityComparer.Instance))
            throw new Exception("A recycled grid prevented a complete, sorted 31-card draw choice");
        if (CardMenu.PileOffer(pile, Strike, sorted, top, 5, 5, 5) != null ||
            CardMenu.PileOffer(pile, Strike, sorted, top[..24], 0, 5, 5) != null ||
            CardMenu.PileOffer(pile, Strike, sorted[..30], top, 0, 5, 5) != null ||
            CardMenu.PileOffer(pile, null, sorted, top, 0, 5, 5) != null)
            throw new Exception("An incomplete or stale combat window became actionable");

        var task = new TaskCompletionSource();
        int upgrade = 0;
        var previous = sorted[0];
        var target = sorted[^1];
        var prompt = new CardMenu.GridPrompt<Copy>(7, task.Task, offer,
            c => ReferenceEquals(c, target) ? upgrade : 0, [previous], 1, 2);
        if (!prompt.Current(7, task.Task, bottom, [previous], 1, 2) ||
            !prompt.Selected(previous) || prompt.Selected(target) ||
            prompt.Current(7, task.Task, bottom, [sorted[1]], 1, 2) ||
            prompt.Current(7, task.Task, bottom, [previous], 1, 3) ||
            prompt.Current(7, task.Task, bottom, [previous], 0, 2) ||
            prompt.Current(7, task.Task, sorted.Reverse().ToArray(), [previous], 1, 2) ||
            prompt.Current(7, new TaskCompletionSource().Task, bottom, [previous], 1, 2))
            throw new Exception("A changed selection inherited the scrolled target");
        var picked = prompt.With(target);
        if (picked.Count != 2 || !picked.Contains(previous) || !picked.Contains(target) || prompt.Selected(target))
            throw new Exception("A multi-pick lost the original copy or changed the pending selection");
        upgrade++;
        if (prompt.Current(7, task.Task, bottom, [previous], 1, 2))
            throw new Exception("A changed upgrade inherited the scrolled target");
        upgrade--;
        task.SetResult();
        if (prompt.Current(7, task.Task, bottom, [previous], 1, 2))
            throw new Exception("A completed task inherited the scrolled target");
    }

    private static void CheckDeckWindow()
    {
        foreach (int count in new[] { 26, 27, 29, 55 })
        {
            // All copies have the same name. A recycled holder can only
            // represent the instance now occupying its native grid position.
            var cards = Enumerable.Range(0, count).Select(_ => new Copy("STRIKE")).ToArray();
            var top = cards[..25];
            int start = (count - 1) / 5 * 5 - 20;
            if (!CardMenu.WindowMatches(cards, cards, top, 0, 5, 5) ||
                !CardMenu.WindowMatches(cards, cards, cards[start..], start, 5, 5) ||
                CardMenu.WindowMatches(cards, cards[..^1], top, 0, 5, 5) ||
                CardMenu.WindowMatches(cards, cards, top[..24], 0, 5, 5) ||
                CardMenu.WindowMatches(cards, cards, top, 5, 5, 5) ||
                CardMenu.WindowMatches(cards, cards, cards[1..26], 1, 5, 5))
                throw new Exception("Bad deck window boundaries");
            top[1] = new Copy("STRIKE");
            if (CardMenu.WindowMatches(cards, cards, top, 0, 5, 5))
                throw new Exception("Replaced holder accepted");
            cards[^1] = cards[0];
            if (CardMenu.WindowMatches(cards, cards, cards[..25], 0, 5, 5))
                throw new Exception("Duplicate backing reference accepted");
        }
        if (CardMenu.ScrollPosition(25, 0, 5, 200, 380, 1000, 2500) != -1500 ||
            CardMenu.ScrollPosition(0, 5, 5, 580, 380, 1000, 2500) != 0 ||
            CardMenu.ScrollPosition(11, 5, 5, 580, 380, 1000, 2500) != -460)
            throw new Exception("Scroll must center the target row within native limits");
    }

    public static void WriteHandAudit(string folder)
    {
        using var opening = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "event.json")));
        var visible = opening.RootElement.GetProperty("observation").GetProperty("visible");
        // Exercise the wire log, including distinct instances with the same name.
        var commands = new Dictionary<string, Action>();
        int picked = -1;
        var choice = CardMenu.Choice("hand-1", [
            new("STRIKE_IRONCLAD", 0, false, () => picked = 0),
            new("STRIKE_IRONCLAD", 1, false, () => picked = 1)
        ], 1, 1, null, commands, CardMenu.Purpose.Upgrade);
        object Frame(object? selection) => new
        {
            terminated = false, victory = false, build_menu = true, command_ids = commands.Keys.ToArray(),
            observation = new
            {
                schema_version = 2, terminal = false, victory = false, visible,
                run = new { act_index = 0, ascension = 0, gold = 99 },
                decision = new { kind = "card_choice" }, outstanding_choice = selection
            }
        };
        var hand = Frame(choice);
        string path = Directory.CreateDirectory(Path.Combine(folder, Guid.NewGuid().ToString("N"))).FullName;
        var pilot = new Pilot(path, audit: true);
        pilot.Toggle();
        void Tick(long now) => pilot.Tick(now, hand, commands, menu: true, combatPrompt: true);
        Tick(0);
        Tick(100);
        var packet = JsonSerializer.Deserialize<JsonElement>(File.ReadAllBytes(Path.Combine(path, "request.json")));
        var reply = new { request = packet.GetProperty("request"), action_id = "cards:1", label = "Second" };
        File.WriteAllText(Path.Combine(path, "reply.json"), JsonSerializer.Serialize(reply));
        Tick(200);
        Tick(1700);
        pilot.Pause("Fixture done");
        if (picked != 1) throw new Exception("Wrong copy selected");
        File.Copy(path + ".jsonl", Path.Combine(folder, "hand.jsonl"), true);

        commands.Clear();
        var skill = CardMenu.Choice("combat-12-4", [
            new("IMPERVIOUS", 0, false, () => picked = 0),
            new("SHRUG_IT_OFF", 0, false, () => picked = 1)
        ], 1, 1, null, commands);
        File.WriteAllBytes(Path.Combine(folder, "skill.json"), JsonSerializer.SerializeToUtf8Bytes(Frame(skill)));
        commands.Clear();
        var pile = CardMenu.Choice("combat-18-8", [
            new("STRIKE_IRONCLAD", 0, true, null),
            new("STRIKE_IRONCLAD", 1, false, () => picked = 1),
            new("DEFEND_IRONCLAD", 0, false, () => picked = 2)
        ], 1, 2, () => picked = -1, commands);
        File.WriteAllBytes(Path.Combine(folder, "pile.json"), JsonSerializer.SerializeToUtf8Bytes(Frame(pile)));
    }
}
