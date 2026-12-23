using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Modding;

namespace SpireObserver;

[ModInitializer(nameof(Initialize))]
public static class Observer
{
    private static bool attached;
    private static TurnLog? log;

    public static void Initialize()
    {
        if (attached || Environment.GetEnvironmentVariable("SPIRE_OBSERVER") != "1") return;
        try
        {
            var root = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            if (!Path.IsPathFullyQualified(root)) return;
            log = new TurnLog(Path.Combine(root, "SpireSlayer", "observer"));
            CombatManager.Instance.TurnStarted += Observe;
            attached = true;
            if (Guid.TryParseExact(Environment.GetEnvironmentVariable("SPIRE_PILOT"), "N", out var session)
                && Godot.Engine.GetMainLoop() is Godot.SceneTree tree)
            {
                string folder = Path.Combine(root, "SpireSlayer", "observer", session.ToString("N"));
                if (!Directory.Exists(folder)) return;
                tree.ProcessFrame += new CombatSession(tree, folder).Process;
                Godot.GD.Print("Spire Observer campaign pilot loaded (paused)");
            }
        }
        catch (Exception error)
        {
            Disable(error);
        }
    }

    private static void Observe(CombatState state)
    {
        if (log is null) return;
        try
        {
            if (state.CurrentSide != CombatSide.Player || state.Players.Count != 1) return;
            var player = state.Players[0];
            if (player.PlayerCombatState is not { } combat) return;
            var hero = player.Creature;
            var hand = PileType.Hand.GetPile(player).Cards
                .Select(c => new Card(c.Id.Entry, c.CurrentUpgradeLevel)).ToArray();
            var enemies = state.Enemies
                .Select(e => new Enemy(e.ModelId.Entry, e.CurrentHp, e.MaxHp, e.Block)).ToArray();
            log.Write(new Turn(hero.CurrentHp, hero.MaxHp, hero.Block, combat.Energy,
                               hand, enemies, player.Relics.Select(r => r.Id.Entry).ToArray()));
        }
        catch (Exception error)
        {
            Disable(error);
        }
    }

    private static void Disable(Exception error)
    {
        log = null;
        Console.Error.WriteLine($"Spire Observer disabled ({error.GetType().Name})");
    }
}
