namespace SpireObserver;

// The game keeps the last tool active. Training asks for a fresh tool before
// each divination, even when the chosen button is already active.
internal sealed class CrystalSphereMenu
{
    public const int Edge = 11;
    public readonly record struct Cell(int X, int Y, bool Hidden, Action? Click);
    private sealed record Selection(ulong Screen, int Remaining, bool[] Hidden, string Tool, int? Target);
    private Selection? selection;

    public void Cancel() => selection = null;

    public object? Bind(ulong screen, int remaining, string active, IReadOnlyList<Cell> cells,
                        Action small, Action big, Dictionary<string, Action> commands)
    {
        if (remaining is < 1 or > 6 || active is not ("Small" or "Big") || cells.Count != Edge * Edge)
            return null;
        var seen = new bool[cells.Count];
        var hidden = new bool[cells.Count];
        var clicks = new Action?[cells.Count];
        foreach (var cell in cells)
        {
            if (cell.X is < 0 or >= Edge || cell.Y is < 0 or >= Edge) return null;
            int i = cell.Y * Edge + cell.X;
            if (seen[i] || cell.Hidden != (cell.Click != null)) return null;
            seen[i] = true;
            hidden[i] = cell.Hidden;
            clicks[i] = cell.Click;
        }
        if (!hidden.Contains(true)) return null;
        if (selection?.Screen != screen) Cancel();
        if (selection is { Target: int target } previous)
        {
            // The count drops before the reveal animation. Big clears the
            // clicked cell last, so wait for both pieces of evidence.
            if (remaining != previous.Remaining - 1 || hidden[target]
                || hidden.Where((fog, i) => fog && !previous.Hidden[i]).Any()) return null;
            Cancel();
        }
        if (selection is { } selected)
        {
            if (remaining != selected.Remaining || active != selected.Tool
                || !hidden.SequenceEqual(selected.Hidden)) return null;
            for (int i = 0; i < cells.Count; i++)
            {
                if (clicks[i] is not { } click) continue;
                int index = i;
                commands.Add($"choose_event:{i}:CRYSTAL_SPHERE.Cell.{i % Edge}.{i / Edge}", () =>
                {
                    selection = selected with { Target = index };
                    click();
                });
            }
        }
        else
        {
            void Choose(string tool, Action click)
            {
                selection = new(screen, remaining, hidden, tool, null);
                click();
            }
            commands.Add("choose_event:0:CRYSTAL_SPHERE.Small", () => Choose("Small", small));
            commands.Add("choose_event:1:CRYSTAL_SPHERE.Big", () => Choose("Big", big));
        }
        var sphere = new { hidden, remaining, tool = selection?.Tool ?? "Select" };
        return new { model_id = "CRYSTAL_SPHERE", finished = false, sphere };
    }
}
