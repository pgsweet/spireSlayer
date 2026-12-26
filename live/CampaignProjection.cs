using Godot;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Runs;
using System.Reflection;

namespace SpireObserver;

internal static class CampaignProjection
{
    public static object Visible(RunState run, int? floor = null, bool showRoute = false)
    {
        var player = run.Players.Single();
        return new
        {
            current_hp = player.Creature.CurrentHp, max_hp = player.Creature.MaxHp, gold = player.Gold,
            floor = floor ?? (run.CurrentActIndex == 0 && run.VisitedMapCoords.All(c => c.row == 0)
                ? 0 : run.ActFloor),
            boss = run.Act.BossEncounter.Id.Entry,
            deck = player.Deck.Cards.Select(c => new { model_id = c.Id.Entry, upgrades = c.CurrentUpgradeLevel }).ToArray(),
            relics = player.Relics.Select(r => r.Id.Entry).ToArray(),
            potions = player.PotionSlots.Select(p => p?.Id.Entry).ToArray(),
            // Project only the map symbols. Unknown points stay unknown.
            upcoming = showRoute ? run.CurrentMapPoint?.Children
                .OrderBy(p => p.coord.col).ThenBy(p => p.coord.row)
                .Select(p => p.PointType.ToString()).ToArray() : null
        };
    }

    // Command ids bind model slots to the current native controls. They never
    // serve as policy features, and Python cannot supply a game command.
    public static object Menu(RunState run, string kind, string room, object data,
                              Dictionary<string, Action> commands)
    {
        var observation = new Dictionary<string, object>
        {
            ["schema_version"] = 2, ["terminal"] = false, ["victory"] = false,
            ["run"] = new { act_index = run.CurrentActIndex, ascension = run.AscensionLevel, gold = run.Players[0].Gold },
            ["visible"] = Visible(run, showRoute: room is "rest_site" or "room_rewards" or "outstanding_rewards"),
            ["decision"] = new { kind }, [room] = data
        };
        return new { observation, build_menu = true, command_ids = commands.Keys.ToArray(),
                     terminated = false, victory = false };
    }

    public static bool Ready(NClickableControl? button) =>
        button is { IsEnabled: true } && button.IsVisibleInTree() && !button.IsQueuedForDeletion();

    public static IEnumerable<T> Nodes<T>(Node root) where T : Node
    {
        foreach (var child in root.GetChildren())
        {
            if (child is T typed) yield return typed;
            foreach (var node in Nodes<T>(child)) yield return node;
        }
    }

    // The launcher's assembly pin is required. Some selection state has no
    // public accessor. Read only known UI fields, failing closed on a mismatch.
    private static FieldInfo Field(object owner, string name)
    {
        for (var type = owner.GetType(); type != null; type = type.BaseType)
        {
            var field = type.GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.DeclaredOnly);
            if (field != null) return field;
        }
        throw new InvalidOperationException($"Missing {owner.GetType().Name}.{name}");
    }

    public static T Read<T>(object owner, string name) =>
        Field(owner, name).GetValue(owner) is T value ? value :
            throw new InvalidOperationException($"Invalid {owner.GetType().Name}.{name}");

    public static T? ReadNullable<T>(object owner, string name) where T : class
    {
        var field = Field(owner, name);
        if (field.FieldType != typeof(T))
            throw new InvalidOperationException($"Invalid {owner.GetType().Name}.{name}");
        return (T?)field.GetValue(owner);
    }
}
