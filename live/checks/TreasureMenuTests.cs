using System.Text.Json;
using SpireObserver;

static class TreasureMenuTests
{
    public static void Run()
    {
        object[] relics = [new(), new()];
        int picked = -1;
        var commands = new Dictionary<string, Action>();
        var first = new TreasureMenu.Holder(0, relics[0], true, () => picked = 0);
        var second = new TreasureMenu.Holder(1, relics[1], true, () => picked = 1);
        var unused = new TreasureMenu.Holder(2, null, false, null);
        object[]? Bind(params TreasureMenu.Holder[] slots) => TreasureMenu.Bind(relics, slots,
            r => r == relics[0] ? "A" : "B", () => picked = 2, commands);
        if (Bind(first) != null || Bind(first, second with { Index = 0 }) != null ||
            Bind(first, second with { Model = new object() }) != null ||
            Bind(first, second with { Visible = false }) != null ||
            Bind(first, second with { Pick = null }) != null ||
            Bind(first, second, unused with { Visible = true }) != null || commands.Count != 0)
            throw new InvalidOperationException("Incomplete treasure menu exposed actions");
        var offers = JsonSerializer.SerializeToElement(Bind(first, second, unused));
        if (offers.GetArrayLength() != 2 || offers[1].GetProperty("model_id").GetString() != "B" ||
            offers[1].GetProperty("option_index").GetInt32() != 1 ||
            !commands.Keys.SequenceEqual(["take:0", "take:1", "skip"]) || picked != -1)
            throw new InvalidOperationException("Treasure menu order");
        commands["take:1"]();
        if (picked != 1) throw new InvalidOperationException("Wrong relic");
        commands["skip"]();
        if (picked != 2) throw new InvalidOperationException("Wrong skip");
        if (TreasureMenu.CanLeave(false, false, false) || TreasureMenu.CanLeave(true, true, false) ||
            TreasureMenu.CanLeave(false, true, true) || !TreasureMenu.CanLeave(false, true, false))
            throw new InvalidOperationException("Treasure transition");
    }
}
