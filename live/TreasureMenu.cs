namespace SpireObserver;

internal static class TreasureMenu
{
    public sealed record Holder(int Index, object? Model, bool Visible, Action? Pick);

    public static bool CanLeave(bool skip, bool finished, bool voting) => !skip && finished && !voting;

    public static object[]? Bind<T>(IReadOnlyList<T>? relics, IReadOnlyList<Holder> holders,
        Func<T, string> id, Action skip, Dictionary<string, Action> commands) where T : class
    {
        if (relics is not { Count: > 0 } || holders.Count < relics.Count) return null;
        var options = new object[relics.Count];
        // InitializeRelics keeps unused holders hidden at the end of multi-slot layouts.
        for (int i = 0; i < holders.Count; i++)
        {
            var holder = holders[i];
            if (holder.Index != i || holder.Visible != (i < relics.Count)) return null;
            if (!holder.Visible) continue;
            if (holder.Pick == null || relics[i] == null || !ReferenceEquals(holder.Model, relics[i]))
                return null;
            string model = id(relics[i]);
            if (string.IsNullOrWhiteSpace(model)) return null;
            options[i] = new { option_index = i, model_id = model };
        }
        for (int i = 0; i < options.Length; i++) commands.Add($"take:{i}", holders[i].Pick!);
        commands.Add("skip", skip);
        return options;
    }
}
