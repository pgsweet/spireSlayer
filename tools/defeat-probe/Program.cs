using DefeatProbe;

static void Check(bool ok, string message)
{
    if (!ok) throw new Exception(message);
}

static void Reject(Action action, string reason)
{
    try { action(); }
    catch (InvalidOperationException e) when (e.Message.Contains(reason)) { return; }
    throw new Exception($"Expected rejection: {reason}");
}

var player = new Creature(0, "IRONCLAD", Side.Player);
var killed = new Creature(7, "A");
var escaped = new Creature(3, "A");
var survivor = new Creature(1, "B");
var state = new State(player, killed, escaped, survivor);
DeathProbe.Result[] results;
using (var probe = new DeathProbe(state))
{
    Check(state.Hooked && killed.Hooked && survivor.Hooked && escaped.Hooked, "late hook");
    player.Die();
    killed.Die();
    killed.Revive();
    killed.Die();
    survivor.Die();
    survivor.Revive();
    state.Creatures.Remove(killed);
    state.Creatures.Remove(escaped);
    state.EscapedCreatures.Add(escaped);
    state.Changed();
    results = probe.Finish();
    Check(results.SequenceEqual([
        new DeathProbe.Result(1, "B", "alive"),
        new DeathProbe.Result(3, "A", "escaped"),
        new DeathProbe.Result(7, "A", "defeated")
    ]), "wrong final roster");
}
Check(!state.Hooked && !new[] { player, killed, escaped, survivor }.Any(c => c.Hooked), "leak");

// Damage can reach zero HP for both enemies before Kill processes either one.
var left = new Creature(1, "A");
var right = new Creature(2, "A");
var simultaneous = new State(left, right);
using (var probe = new DeathProbe(simultaneous))
{
    left.IsDead = right.IsDead = true;
    left.Die();
    simultaneous.Creatures.Remove(left);
    simultaneous.Changed();
    right.Die();
    simultaneous.Creatures.Remove(right);
    simultaneous.Changed();
    Check(probe.Finish().SequenceEqual([
        new DeathProbe.Result(1, "A", "defeated"),
        new DeathProbe.Result(2, "A", "defeated")
    ]), "simultaneous defeats");
}

static void Invalid(string reason, Action<State, Creature> mutate)
{
    var enemy = new Creature(2, "A");
    var state = new State(enemy);
    using var probe = new DeathProbe(state);
    mutate(state, enemy);
    Reject(() => probe.Finish(), reason);
    Check(!state.Hooked && !enemy.Hooked, "failed finish leaked");
}

Invalid("death", (_, enemy) => enemy.IsDead = true);
Invalid("death", (s, enemy) =>
{
    enemy.IsDead = true;
    s.Creatures.Remove(enemy);
    s.Changed();
});
Invalid("death", (_, enemy) => { enemy.Die(); enemy.IsDead = false; });
Invalid("death", (s, enemy) =>
{
    enemy.InTransition = true;
    s.Changed();
    enemy.InTransition = false;
});
Invalid("escape", (s, enemy) =>
{
    s.EscapedCreatures.Add(enemy);
    s.Changed();
    s.EscapedCreatures.Clear();
    enemy.Die();
});
Invalid("escape", (s, enemy) => { enemy.Die(); s.EscapedCreatures.Add(enemy); });
Invalid("disappeared", (s, _) => s.Creatures.Clear());
Invalid("identity", (s, c) =>
{
    c.ModelId = new("PHASE_TWO");
    s.Changed();
    c.ModelId = new("A");
});
Invalid("identity", (_, c) => c.CombatId++);
Invalid("unknown", (s, _) => s.Creatures[0] = new Creature(2, "A"));
Invalid("unknown", (s, _) =>
{
    s.Creatures.Add(new Creature(4, "SPAWN"));
    s.Changed();
    s.Creatures.RemoveAt(1);
});
Invalid("unknown", (s, _) => s.EscapedCreatures.Add(new Creature(2, "A")));
Invalid("sequence", (_, c) => c.Revive());
Invalid("sequence", (_, c) => { c.Die(); c.Die(); });
#if UNDERDOCKS
// One observed terminal state can generate two notifications, never two kills.
const string giant = "WATERFALL_GIANT";
var boss = new Creature(1, giant);
using (var probe = new DeathProbe(new State(boss)))
{
    boss.SetHp(0);
    boss.Die();
    boss.Die();
    Check(probe.Finish().SequenceEqual([new DeathProbe.Result(1, giant, "defeated")]), "duplicate boss kill");
}
Check(!boss.Hooked, "duplicate callback leaked");
foreach (string error in new[] { "hp", "third", "revival", "summon", "identity", "other" })
{
    var enemy = new Creature(2, error == "other" ? "OTHER" : giant);
    var battle = new State(new Creature(1, "A"));
    if (error != "summon") battle.Creatures.Add(enemy);
    using var probe = new DeathProbe(battle, trackSummons: true);
    if (error == "summon") { battle.Creatures.Add(enemy); battle.Changed(); }
    if (error != "hp") enemy.SetHp(0);
    enemy.Die();
    if (error == "identity") enemy.CombatId++;
    enemy.Die();
    if (error == "third") enemy.Die();
    if (error == "revival") enemy.Revive();
    Reject(() => probe.Finish(), error == "identity" ? "identity" : "sequence");
    Check(!enemy.Hooked && !battle.Hooked, "invalid duplicate leaked");
}
#if GIANT_RESET
// The Giant resets after lethal thorns, then its attack kills Ironclad.
foreach (string scenario in new[] { "loss", "room", "hp", "max", "order", "ally", "other", "no player death" })
{
    const int reset = 999_999_999;
    var hero = new Creature(1, "IRONCLAD", Side.Player);
    var enemy = new Creature(2, scenario == "other" ? "OTHER" : giant);
    var battle = new State(hero, enemy);
    if (scenario == "ally") battle.Creatures.Add(new Creature(3, "OTHER"));
    using var probe = new DeathProbe(battle, trackSummons: true);
    void Lose() { hero.SetHp(0); hero.Die(); }
    if (scenario == "order") Lose();
    enemy.SetHp(0);
    enemy.Die();
    if (scenario != "max") enemy.MaxHp = reset;
    enemy.SetHp(scenario == "hp" ? 1 : reset);
    if (scenario != "order" && scenario != "no player death") Lose();
    if (scenario == "loss")
        Check(probe.Finish(true).SequenceEqual([new DeathProbe.Result(2, giant, "alive")]) &&
              enemy.IsAlive && enemy.CurrentHp == reset, "Giant reset credited or changed");
    else Reject(() => probe.Finish(scenario != "room"), "death");
    Check(!hero.Hooked && !enemy.Hooked && !battle.Hooked, "Giant reset callback leaked");
}
#endif
#if RECOVERY
// A summoned Gas Bomb can die twice while Living Fog is dying in the same action.
foreach (string scenario in new[] { "duplicate", "opening", "other fight", "ally", "hp", "third", "revival", "identity" })
{
    var fog = new Creature(1, scenario == "other fight" ? "OTHER" : "LIVING_FOG");
    var bomb = new Creature(3, "GAS_BOMB", scenario == "ally" ? Side.Player : Side.Enemy);
    var battle = new State(fog);
    if (scenario == "opening") battle.Creatures.Add(bomb);
    using var probe = new DeathProbe(battle, trackSummons: true);
    if (scenario != "opening") { battle.Creatures.Add(bomb); battle.Changed(); }
    fog.SetHp(0);
    fog.Die();
    if (scenario != "hp") bomb.SetHp(0);
    bomb.Die();
    if (scenario == "identity") bomb.CombatId++;
    bomb.Die();
    if (scenario == "third") bomb.Die();
    if (scenario == "revival") bomb.Revive();
    if (scenario == "duplicate")
    {
        Check(probe.TakeEnemySummons() is [ { combat_id: 3, model_id: "GAS_BOMB" } ], "gas bomb summon count");
        Check(probe.Finish().SequenceEqual([
            new DeathProbe.Result(1, "LIVING_FOG", "defeated"),
            new DeathProbe.Result(3, "GAS_BOMB", "defeated")
        ]), "duplicate gas bomb kill");
    }
    else Reject(() => probe.Finish(), scenario == "identity" ? "identity" : "sequence");
    Check(!bomb.Hooked && !fog.Hooked && !battle.Hooked, "gas bomb callback leaked");
}
#endif
#endif
Reject(() => new DeathProbe(new State(new Creature(1, "A"), new Creature(1, "B"))), "duplicate");
Reject(() => new DeathProbe(new State(new Creature(uint.MaxValue, "A"))), "identity");
Reject(() => new DeathProbe(new State(new Creature(2, " "))), "identity");

var summonState = new State(new Creature(1, "A"));
using (var probe = new DeathProbe(summonState, trackSummons: true))
{
    var ally = new Creature(3, "ALLY", Side.Player);
    summonState.Creatures.Add(ally);
    summonState.Changed();
    Check(ally.Hooked, "ally not tracked");
    Check(probe.TakeEnemySummons() is null, "unexpected initial or allied enemy summon");
    ally.Die();
    summonState.Creatures.Remove(ally);
    summonState.Changed();
    Check(probe.Finish().SequenceEqual([new DeathProbe.Result(1, "A", "alive")]), "ally counted as kill");
    Check(!ally.Hooked, "ally leak");
}
using (var probe = new DeathProbe(summonState, trackSummons: true))
{
    var spawn = new Creature(2, "B");
    summonState.Creatures.Add(spawn);
    summonState.Changed();
    Check(spawn.Hooked, "summon not tracked");
    spawn.Die();
    summonState.Creatures.Remove(spawn);
    summonState.Changed();
    Check(probe.TakeEnemySummons() is [ { combat_id: 2, model_id: "B" } ], "lost short-lived summon");
    Check(probe.TakeEnemySummons() is null, "repeated summon");
#if CAMPAIGN
    Check(probe.OpeningEnemies() is [ { combat_id: 1, model_id: "A" } ], "summon in opening roster");
#endif
    Check(probe.Finish().SequenceEqual([
        new DeathProbe.Result(1, "A", "alive"),
        new DeathProbe.Result(2, "B", "defeated")
    ]), "summon defeat");
    Check(!spawn.Hooked, "summon leak");
}
using (var probe = new DeathProbe(summonState, trackSummons: true))
{
    summonState.Creatures.Add(new Creature(2, "B") { IsDead = true });
    summonState.Changed();
    Check(probe.TakeEnemySummons() is null, "dead on arrival");
    Reject(() => probe.Finish(), "death");
    summonState.Creatures.RemoveAt(1);
}
using (var probe = new DeathProbe(summonState, trackSummons: true))
{
    summonState.Creatures[0] = new Creature(1, "A");
    summonState.Changed();
    Reject(() => probe.Finish(), "duplicate");
}
using (var probe = new DeathProbe(summonState, trackSummons: true))
{
    summonState.Creatures.Add(new Creature(2, "B"));
    summonState.Changed();
    summonState.Creatures.RemoveAt(1);
    Reject(() => probe.Finish(), "disappeared");
}

var first = new Creature(1, "A");
#if CAMPAIGN
var initial = new Creature(7, "FOE");
var instant = new State(initial);
using (var probe = new DeathProbe(instant, trackSummons: true))
{
    initial.Die();
    instant.Creatures.Remove(initial);
    instant.Changed();
    Check(probe.OpeningEnemies() is [ { combat_id: 7, model_id: "FOE" } ], "lost opening roster");
    Check(probe.Finish() is [ { combat_id: 7, outcome: "defeated" } ], "lost opening defeat");
}
// A death-preventing effect restores HP and emits Revived without Died.
foreach (var scenario in new[] { "saved", "enemy", "duplicate", "missing", "no damage" })
{
    var subject = new Creature(0, "IRONCLAD", scenario == "enemy" ? Side.Enemy : Side.Player);
    using var probe = new DeathProbe(new State(first, subject), trackSummons: true);
    if (scenario != "no damage")
    {
        subject.SetHp(0);
        subject.SetHp(24);
    }
    if (scenario != "missing") subject.Revive();
    if (scenario == "duplicate") subject.Revive();
    if (scenario == "saved")
        Check(probe.Finish().SequenceEqual([new DeathProbe.Result(1, "A", "alive")]), "saved player scored");
    else
        Reject(() => probe.Finish(), "death");
    Check(!subject.Hooked, "HP hook leaked");
}
#endif
var broken = new State(first, new MissingRevived(2, "B"));
Reject(() => new DeathProbe(broken), "Revived");
Check(!broken.Hooked && !broken.Creatures.Any(c => c.Hooked), "partial setup leaked");
var clean = new State(first);
var cancelled = new DeathProbe(clean);
cancelled.Dispose();
cancelled.Dispose();
Check(!clean.Hooked && !first.Hooked, "cancel leaked");
Console.WriteLine(args is ["--json"]
    ? System.Text.Json.JsonSerializer.Serialize(results)
    : "DeathProbe offline checks passed.");

interface ICombatState { }
sealed class State(params MissingRevived[] initial) : ICombatState
{
    public List<MissingRevived> Creatures { get; } = [.. initial];
    public List<MissingRevived> EscapedCreatures { get; } = [];
    public event Action<ICombatState>? CreaturesChanged;
    public void Changed() => CreaturesChanged?.Invoke(this);
    public bool Hooked => CreaturesChanged != null;
}

enum Side { Player, Enemy }
record Model(string Entry);
class MissingRevived(uint id, string model, Side side = Side.Enemy)
{
    public uint CombatId { get; set; } = id;
    public Model ModelId { get; set; } = new(model);
    public Side Side { get; } = side;
    public bool IsDead { get; set; }
    public bool InTransition { get; set; }
    public bool IsAlive => !IsDead && !InTransition;
    public event Action<MissingRevived>? Died;
    public void Die() { IsDead = true; Died?.Invoke(this); }
    public virtual bool Hooked => Died != null;
}

sealed class Creature(uint id, string model, Side side = Side.Enemy) : MissingRevived(id, model, side)
{
    public bool IsPlayer => Side == Side.Player && ModelId.Entry == "IRONCLAD";
    public event Action<int,int>? CurrentHpChanged;
    public int CurrentHp { get; private set; } = 80;
    public int MaxHp { get; set; } = 80;
    public void SetHp(int value)
    {
        var before = CurrentHp;
        CurrentHp = value;
        IsDead = value == 0;
        CurrentHpChanged?.Invoke(before, value);
    }
    public event Action<Creature>? Revived;
    public void Revive() { IsDead = false; Revived?.Invoke(this); }
    public override bool Hooked => base.Hooked || Revived != null || CurrentHpChanged != null;
}
