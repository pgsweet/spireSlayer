using System.Collections;

namespace DefeatProbe;

// Attach on the combat thread before the first action. Finish before room teardown.
public sealed class DeathProbe : IDisposable
{
    public sealed record Result(int combat_id, string model_id, string outcome);
    public sealed record Summon(int combat_id, string model_id);
    private sealed record Identity(int Id, string Model, string Side);
    private sealed class Member(Identity identity)
    {
        public Identity Initial { get; } = identity;
        public bool Dead;
        public bool Escaped;
    }

    private readonly object state;
    private readonly Dictionary<object, Member> roster = new(ReferenceEqualityComparer.Instance);
    private readonly List<Action> detach = [];
    private Exception? failure;
    private bool disposed;
    private readonly bool trackSummons;
    private readonly HashSet<int> ids = [];
    private readonly List<Summon> summons = [];

    public DeathProbe(object combatState, bool trackSummons = false)
    {
        this.trackSummons = trackSummons;
        state = combatState ?? throw new ArgumentNullException(nameof(combatState));
        try
        {
            foreach (var creature in ReadSet("Creatures"))
                Attach(creature);
            if (!roster.Values.Any(m => m.Initial.Side == "Enemy") || ReadSet("EscapedCreatures").Count != 0)
                throw new InvalidOperationException("Expected a fresh enemy roster");
            Hook(state, "CreaturesChanged", () => Inspect(settled: false));
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private void Attach(object creature, bool summoned = false)
    {
        var identity = Identify(creature);
        if (!ids.Add(identity.Id)) throw new InvalidOperationException("duplicate combat ID");
        var member = new Member(identity);
        CheckLife(creature, member);
        roster.Add(creature, member);
        Hook(creature, "Died", () => Transition(creature, member, true));
        Hook(creature, "Revived", () => Transition(creature, member, false));
        if (summoned && identity.Side == "Enemy")
            summons.Add(new(identity.Id, identity.Model));
    }

    // A summon may die and leave the room before the next decision frame.
    public Summon[]? TakeEnemySummons()
    {
        if (summons.Count == 0) return null;
        var batch = summons.OrderBy(s => s.combat_id).ToArray();
        summons.Clear();
        return batch;
    }

    private static object Read(object target, string name) =>
        target.GetType().GetProperty(name)?.GetValue(target)
        ?? target.GetType().GetField(name)?.GetValue(target)
        ?? throw new InvalidOperationException($"Missing {name}");

    private static Identity Identify(object creature)
    {
        var side = Read(creature, "Side").ToString();
        if (Read(creature, "CombatId") is not uint id || id > int.MaxValue ||
            Read(Read(creature, "ModelId"), "Entry") is not string model || string.IsNullOrWhiteSpace(model) ||
            side is not ("Player" or "Enemy"))
            throw new InvalidOperationException("Invalid creature identity");
        return new((int)id, model, side);
    }

    private HashSet<object> ReadSet(string name)
    {
        if (Read(state, name) is not IEnumerable items || items is string)
            throw new InvalidOperationException($"Invalid {name}");
        var set = new HashSet<object>(ReferenceEqualityComparer.Instance);
        foreach (var item in items)
            if (item == null || !set.Add(item)) throw new InvalidOperationException($"Null or duplicate in {name}");
        return set;
    }

    private void Hook(object source, string name, Action onEvent)
    {
        var info = source.GetType().GetEvent(name);
        if (info?.EventHandlerType is not { IsGenericType: true } type ||
            type.GetGenericTypeDefinition() != typeof(Action<>) || !type.GenericTypeArguments[0].IsInstanceOfType(source))
            throw new InvalidOperationException($"Missing or invalid event {name}");

        // Keep a bad event fatal to this sample, not to the publisher.
        void Observe(object sender)
        {
            if (disposed || failure != null) return;
            try
            {
                if (!ReferenceEquals(source, sender)) throw new InvalidOperationException($"Wrong {name} sender");
                onEvent();
            }
            catch (Exception ex) { failure = ex; }
        }
        Action<object> callback = Observe;
        var handler = callback.Method.CreateDelegate(type, callback.Target);
        info.AddEventHandler(source, handler);
        detach.Add(() => info.RemoveEventHandler(source, handler));
    }

    private static void CheckLife(object creature, Member member, bool settled = true)
    {
        if (Identify(creature) != member.Initial) throw new InvalidOperationException("Changed creature identity");
        if (Read(creature, "IsAlive") is not bool alive || Read(creature, "IsDead") is not bool dead ||
            alive == dead || (settled && dead != member.Dead))
            throw new InvalidOperationException("Unconfirmed death or revival");
    }

    private static void Transition(object creature, Member member, bool dead)
    {
        if (member.Escaped) throw new InvalidOperationException("Life event after escape");
        if (member.Dead == dead) throw new InvalidOperationException("Invalid death/revival sequence");
        member.Dead = dead;
        CheckLife(creature, member);
    }

    private HashSet<object> Inspect(bool settled)
    {
        var present = ReadSet("Creatures");
        var escaped = ReadSet("EscapedCreatures");
        // Track allied summons too, but Finish emits only enemy outcomes.
        if (trackSummons && !settled)
            foreach (var creature in present)
                if (!roster.ContainsKey(creature))
                    Attach(creature, summoned: true);
        if (present.Concat(escaped).Any(c => !roster.ContainsKey(c)))
            throw new InvalidOperationException("Encountered unknown creature or reused ID");
        foreach (var (creature, member) in roster)
        {
            // A roster notification can occur between two deaths from one action.
            CheckLife(creature, member, settled);
            bool fled = escaped.Contains(creature);
            if ((member.Escaped && !fled) || (fled && member.Dead))
                throw new InvalidOperationException("Conflicting escape evidence");
            member.Escaped = fled;
        }
        return present;
    }

    public Result[] Finish()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        try
        {
            if (failure != null) throw new InvalidOperationException(failure.Message, failure);
            var present = Inspect(settled: true);
            var results = new List<Result>();
            foreach (var (creature, member) in roster)
            {
                var identity = member.Initial;
                if (identity.Side != "Enemy") continue;
                if (member.Escaped && present.Contains(creature))
                    throw new InvalidOperationException("Conflicting escape and roster");
                if (!member.Escaped && !member.Dead && !present.Contains(creature))
                    throw new InvalidOperationException("Enemy disappeared without evidence");
                results.Add(new(identity.Id, identity.Model, member.Escaped ? "escaped" : member.Dead ? "defeated" : "alive"));
            }
            return results.OrderBy(r => r.combat_id).ToArray();
        }
        finally { Dispose(); }
    }

    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        foreach (var remove in detach) remove();
        detach.Clear();
    }
}
