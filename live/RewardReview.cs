using System.Text.Json;

namespace SpireObserver;

// A single policy decision may require several visits to native card pickers.
// Store identities only. Every step binds fresh controls on the active screen.
internal sealed class RewardReview(RewardReview.Offer[] offers, object? menu = null)
{
    public sealed record Card(object Model, int Upgrades);
    public sealed record Offer(object Source, string Key, bool Reversible, Card[] Cards)
    {
        public bool Matches(Offer other) => ReferenceEquals(Source, other.Source) && Key == other.Key
            && Reversible == other.Reversible && Cards.Length == other.Cards.Length
            && Cards.Zip(other.Cards).All(pair => ReferenceEquals(pair.First.Model, pair.Second.Model)
                && pair.First.Upgrades == pair.Second.Upgrades);
    }

    private readonly string? original = menu == null ? null : JsonSerializer.Serialize(menu);
    private int index;
    public Offer? Current => index < offers.Length ? offers[index] : null;
    public bool Returning { get; private set; }

    public static bool CanReview(Offer[] items) =>
        items.Length > 0 && items.All(o => o.Reversible && o.Cards.Length > 0);

    public static int SkipIndex((string Id, bool Returns)[] options)
    {
        int i = Array.FindIndex(options, o => o.Id == "Skip");
        return i >= 0 && options[i].Returns && Array.FindLastIndex(options, o => o.Id == "Skip") == i ? i : -1;
    }

    public void Closed()
    {
        if (Returning || Current == null) throw new InvalidOperationException("Unexpected picker close");
        index++;
        Returning = original != null;
    }

    public bool CanResume(IReadOnlyList<Offer> current, object menu) =>
        Returning && offers.Length == current.Count && offers.Zip(current).All(p => p.First.Matches(p.Second))
        && original == JsonSerializer.Serialize(menu);

    public void OpenNext()
    {
        if (!Returning || Current == null) throw new InvalidOperationException("Unexpected picker open");
        Returning = false;
    }
}
