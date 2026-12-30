using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models.Monsters;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Runs;

namespace SpireObserver;

// The caller checks the UI and queue on the game thread. Delegates are valid
// only within that same callback, after matching a fresh frame to the request.
internal static class CombatProjection
{
    // Match the campaign host's TestSubjectReviving exception. Zero HP
    // alone is never evidence that a fight is still playable.
    private static bool TestSubjectReviving(RunState run, CombatState state)
    {
        if (run.CurrentActIndex != 2 || run.CurrentMapPoint?.PointType != MapPointType.Boss ||
            run.Act.BossEncounter.Id.Entry != "TEST_SUBJECT_BOSS" ||
            CombatManager.Instance is not { IsInProgress: true, IsOverOrEnding: false } ||
            state.Enemies is not [{ Monster: TestSubject, CurrentHp: 0, IsDead: true } enemy])
            return false;
        var power = enemy.Powers.OfType<AdaptablePower>().SingleOrDefault();
        return power != null && ReferenceEquals(power.Owner, enemy) &&
            typeof(AdaptablePower).GetProperty("IsReviving", System.Reflection.BindingFlags.Instance |
                System.Reflection.BindingFlags.NonPublic)?.GetValue(power) is true;
    }

    private static object Describe(Creature creature, CombatState state)
    {
        var move = creature.Monster?.NextMove;
        var intents = move?.Intents.Select(intent =>
        {
            var attack = intent as AttackIntent;
            return new
            {
                intent_type = intent.IntentType.ToString(),
                damage = attack?.GetSingleDamage(state.Allies, creature),
                repeats = attack?.Repeats
            };
        }).ToArray();
        if (creature.IsEnemy && creature.IsAlive && intents is not { Length: > 0 })
            throw new InvalidOperationException("Missing enemy intents");
        return new
        {
            combat_id = creature.CombatId ?? throw new InvalidOperationException("Missing combat ID"),
            model_id = creature.ModelId.Entry, side = creature.Side.ToString(),
            hp = creature.CurrentHp, max_hp = creature.MaxHp, block = creature.Block,
            alive = creature.IsAlive, next_move = move is null ? null : new { intents },
            powers = creature.Powers.Select(p => new { model_id = p.Id.Entry, amount = p.Amount }).ToArray()
        };
    }

    public static object Capture(CombatState state, Dictionary<string, Action>? commands = null)
    {
        var manager = RunManager.Instance;
        var run = manager.DebugOnlyGetState();
        if (state.Players.Count != 1 || run is null || run.Players.Count != 1 ||
            run.AscensionLevel != 0 || state.CurrentSide != CombatSide.Player)
            throw new InvalidOperationException("Expected a solo A0 player turn");
        var player = state.Players[0];
        bool reviving = !state.Enemies.Any(e => e.IsAlive);
        if (player != run.Players[0] || player.Character.Id.Entry != "IRONCLAD" ||
            player.PlayerCombatState is not { Phase: PlayerTurnPhase.Play } pcs ||
            !player.Creature.IsAlive || (reviving && !TestSubjectReviving(run, state)))
            throw new InvalidOperationException("Expected active Ironclad combat");

        var actions = new List<object>();
        var pending = new Dictionary<string, Action>();
        void Offer(string id, string kind, object parameters, Action execute)
        {
            actions.Add(new { action_id = id, kind, parameters });
            pending.Add(id, execute);
        }

        // These IDs refer to hand positions in this snapshot only. Never use
        // them as keyboard slots or submit them to the game's network API.
        var targets = new List<uint[]?>();
        var hand = pcs.Hand.Cards.Select((card, index) =>
        {
            string instance = $"hand-{index}";
            void Play(Creature? target)
            {
                var args = new { card_id = index, instance_id = instance, target_id = target?.CombatId };
                Offer($"play:{index}:{target?.CombatId?.ToString() ?? "none"}", "play_card", args, () =>
                {
                    if (!card.TryManualPlay(target))
                        throw new InvalidOperationException("Game declined card play");
                });
            }
            if (card.TargetType is not (TargetType.AnyEnemy or TargetType.Self or TargetType.None
                                        or TargetType.RandomEnemy or TargetType.AllEnemies))
                throw new InvalidOperationException("Unsupported card target type");
            if (!card.CanPlay()) targets.Add(null);
            else if (card.TargetType == TargetType.AnyEnemy)
            {
                var valid = state.HittableEnemies.Where(e => card.CanPlayTargeting(e)).ToArray();
                targets.Add(valid.Length == 0 ? null : valid.Select(e => e.CombatId!.Value).ToArray());
                foreach (var enemy in valid) Play(enemy);
            }
            else
            {
                if (!card.CanPlayTargeting(null)) throw new InvalidOperationException("Unclear card target");
                targets.Add([]);
                Play(null);
            }
            return new
            {
                instance_id = instance, net_id = index, model_id = card.Id.Entry,
                upgrades = card.CurrentUpgradeLevel, target_type = card.TargetType.ToString(),
                energy_cost = card.EnergyCost.GetResolved(), costs_x = card.EnergyCost.CostsX
            };
        }).ToArray();

        var bottles = player.PotionSlots;
        for (int i = 0; i < bottles.Count; i++)
        {
            int slot = i;
            var potion = bottles[slot];
            if (potion is null) continue;
            if (potion.IsQueued || potion.HasBeenRemovedFromState)
                throw new InvalidOperationException("Potion transition in progress");
            if (!player.CanUseOrRemovePotions) continue;
            string model_id = potion.Id.Entry;
            if (potion.Usage is PotionUsage.CombatOnly or PotionUsage.AnyTime && potion.PassesCustomUsabilityCheck)
            {
                foreach (var target in state.Creatures.Cast<Creature?>().Append(null))
                {
                    if (!potion.IsValidTarget(target)) continue;
                    Offer($"use_potion:{slot}:{target?.CombatId?.ToString() ?? "none"}", "use_potion",
                          new { slot, model_id, target_id = target?.CombatId },
                          () => potion.EnqueueManualUse(target));
                }
            }
            Offer($"discard_potion:{slot}", "discard_potion", new { slot, model_id },
                  () => manager.ActionQueueSynchronizer.RequestEnqueue(
                      new DiscardPotionGameAction(player, (uint)slot, true)));
        }
        int turn = pcs.TurnNumber;
        Offer("end_turn", "end_turn", new { },
              () => manager.ActionQueueSynchronizer.RequestEnqueue(new EndPlayerTurnAction(player, turn)));

        var combat = new Dictionary<string, object>
        {
            ["phase"] = pcs.Phase.ToString(), ["turn"] = turn, ["energy"] = pcs.Energy, ["max_energy"] = pcs.MaxEnergy,
            ["creatures"] = state.Creatures.Select(c => Describe(c, state)).ToArray(),
            ["piles"] = new[] { new { name = "Hand", cards = hand } }, ["playable_targets"] = targets
        };
        if (reviving) combat.Add("reviving", true);
        var visible = new
        {
            current_hp = player.Creature.CurrentHp, max_hp = player.Creature.MaxHp, gold = player.Gold,
            floor = run.ActFloor, boss = run.Act.BossEncounter.Id.Entry,
            deck = player.Deck.Cards.Select(c => new { model_id = c.Id.Entry, upgrades = c.CurrentUpgradeLevel }).ToArray(),
            relics = player.Relics.Select(r => r.Id.Entry).ToArray(),
            potions = bottles.Select(p => p?.Id.Entry).ToArray()
        };
        var observation = new
        {
            schema_version = 2, terminal = false, victory = false, visible, combat,
            run = new { act_index = run.CurrentActIndex, ascension = run.AscensionLevel, gold = player.Gold },
            decision = new { kind = "combat_action", legal_actions = actions }
        };
        if (commands is not null)
            foreach (var (id, execute) in pending) commands.Add(id, execute);
        return new { observation, legal_actions = actions, terminated = false, victory = false };
    }
}
