using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Runs;
using Environment = System.Environment;

namespace SpireObserver;

internal sealed class CombatSession(SceneTree tree, string directory)
{
    private readonly Pilot pilot = new(directory);
    private CombatHud? hud;
    private CombatState? fight;
    private ActionExecutor? executor;
    private bool f7, f8, f9;
    private long nextCheck;
    private long lastTick;
    private string lastStatus = "";

    private static bool Pressed(Key key, ref bool held)
    {
        bool down = Input.IsPhysicalKeyPressed(key);
        bool pressed = down && !held;
        held = down;
        return pressed;
    }

    public void Process()
    {
        try
        {
            long now = Environment.TickCount64;
            bool toggle = Pressed(Key.F8, ref f8);
            bool faster = Pressed(Key.F7, ref f7);
            bool slower = Pressed(Key.F9, ref f9);
            bool focused = tree.Root.HasFocus();
            if (pilot.Running && (!focused || Input.IsPhysicalKeyPressed(Key.Escape) || now - lastTick > 750))
                pilot.Pause("Focus lost or game interrupted");
            lastTick = now;
            if (now < nextCheck && !toggle && !faster && !slower) return;
            nextCheck = now + 80;
            var manager = CombatManager.Instance;
            var state = manager?.IsInProgress == true ? manager.DebugOnlyGetState() : null;
            if (state?.Players.Count != 1) state = null;
            if (!ReferenceEquals(fight, state))
            {
                if (executor != null) executor.AfterActionExecuted -= Completed;
                fight = state;
                executor = null;
                pilot.NewFight();
                if (state != null)
                {
                    executor = RunManager.Instance.ActionExecutor;
                    executor.AfterActionExecuted += Completed;
                }
            }
            if (state == null)
            {
                hud?.Render(false, false, "", "", pilot.History, pilot.DelayMs / 1000d);
                return;
            }
            hud ??= new CombatHud(tree);
            if (focused)
            {
                pilot.Adjust((slower ? 1 : 0) - (faster ? 1 : 0));
                if (toggle && !Input.IsPhysicalKeyPressed(Key.Escape)) pilot.Toggle();
            }
            pilot.CheckTimeout(now);
            if (pilot.Running)
            {
                string? reason = CombatGate.BlockReason(state);
                if (reason != null) pilot.Wait(reason);
                else
                {
                    var commands = new Dictionary<string, Action>();
                    var frame = CombatProjection.Capture(state, commands);
                    pilot.Tick(now, frame, commands);
                }
            }
            hud.Render(true, pilot.Running, pilot.Status, pilot.Next, pilot.History, pilot.DelayMs / 1000d);
            string status = $"{(pilot.Running ? "Auto" : "Paused")} · {pilot.DelayMs} ms · {pilot.Status}";
            if (lastStatus != status)
            {
                GD.Print($"Spire Observer: {status}");
                lastStatus = status;
            }
        }
        catch (Exception e)
        {
            pilot.Pause("Observation failed · manual play required");
            GD.PrintErr($"Spire Observer paused: {e}");
        }
    }

    private void Completed(GameAction action)
    {
        try
        {
            if (fight == null) return;
            string? move = action switch
            {
                PlayCardAction card => card.CardModelId.Entry.Replace("_IRONCLAD", "").Replace('_', ' ')
                    + (card.Target is { } target ? " → " + target.ModelId.Entry.Replace('_', ' ') : ""),
                EndPlayerTurnAction => "End turn",
                UsePotionAction potion => $"Used potion {potion.PotionIndex + 1}",
                DiscardPotionGameAction => "Discarded potion",
                _ => null
            };
            if (move == null) return;
            if (action.Exception != null || action.State != GameActionState.Finished)
                pilot.Pause("Action did not finish");
            else
            {
                pilot.Completed(move);
                GD.Print($"Spire Observer completed: {move}");
            }
        }
        catch (Exception e)
        {
            pilot.Pause("Could not verify action");
            GD.PrintErr(e.ToString());
        }
    }
}
