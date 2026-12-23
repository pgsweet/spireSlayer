using System.Text.Json;
using SpireObserver;

static class CardMenuTests
{
    public static void Run()
    {
        int picked = -1;
        var cards = new CardMenu.Option[]
        {
            new("STRIKE", false, () => picked = 0),
            new("STRIKE", false, () => picked = 1),
            new("DEFEND", false, () => picked = 2)
        };
        var commands = new Dictionary<string, Action>();
        void Done() => picked = 9;
        var single = JsonSerializer.SerializeToElement(CardMenu.Choice("a", cards, 0, 1, Done, commands));
        if (single.TryGetProperty("selected_ids", out _) || picked != -1 ||
            !commands.Keys.SequenceEqual(["cards:done", "cards:0", "cards:1", "cards:2"]))
            throw new Exception("Skip or single-card action order changed");
        commands["cards:1"]();
        if (picked != 1) throw new Exception("Duplicate card identities were conflated");

        commands.Clear();
        cards[1] = cards[1] with { Selected = true, Pick = null };
        var multi = JsonSerializer.SerializeToElement(CardMenu.Choice("b", cards, 1, 2, Done, commands));
        if (multi.GetProperty("selected_ids")[0].GetString() != "card-1" ||
            !commands.Keys.SequenceEqual(["cards:done", "cards:0", "cards:2"]))
            throw new Exception("Multi-card selection lost its original slots");
        commands["cards:done"]();
        if (picked != 9) throw new Exception("Card confirmation was not dispatched");

        commands.Clear();
        if (CardMenu.Choice("c", cards, 1, 2, null, commands) != null ||
            CardMenu.Choice("d", cards, 2, 3, Done, commands) != null ||
            CardMenu.Choice("e", cards, 1, 1, Done, commands) != null)
            throw new Exception("Invalid confirm action accepted");
        cards[2] = cards[2] with { Pick = null };
        if (CardMenu.Choice("f", cards, 1, 2, Done, commands) != null || commands.Count != 0)
            throw new Exception("Incomplete card picker exposed a partial menu");
    }
}
