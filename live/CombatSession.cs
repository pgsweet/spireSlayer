using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Debug;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Runs;
using Environment = System.Environment;

namespace SpireObserver;

internal sealed class CombatSession(SceneTree tree, string directory)
{
    private readonly Pilot pilot = new(directory, Environment.GetEnvironmentVariable("SPIRE_PILOT_AUDIT") == "1");
    private CombatHud? hud;
    private readonly RouteInk routeInk = new();
    private CombatState? fight;
    private RunState? active;
    private RoomPilot rooms = new();
    private ActionExecutor? executor;
    private readonly PilotKeys keys = new(tree.Root);
    private readonly HandGate.WaitTimer controlWait = new();
    private long nextCheck;
    private long lastTick;
    private string lastStatus = "";

    public void Process()
    {
        try
        {
            long now = Environment.TickCount64;
            bool focused = tree.Root.HasFocus();
            var (pause, toggle, adjust) = keys.Consume(!focused || Input.IsPhysicalKeyPressed(Key.Escape)
                                                    || now - lastTick > 750);
            if (pilot.Running && pause)
                pilot.Pause("Focus lost or game interrupted");
            lastTick = now;
            if (now < nextCheck && !toggle && adjust == 0) return;
            nextCheck = now + 80;
            var manager = CombatManager.Instance;
            var owner = RunManager.Instance;
            var run = owner is { IsInProgress: true, IsCleaningUp: false, IsGameOver: false }
                && owner.NetService?.Type == NetGameType.Singleplayer ? owner.DebugOnlyGetState() : null;
            if (run is not { AscensionLevel: 0, Players.Count: 1, CurrentActIndex: >= 0 and <= 2 }
                || run.Players[0].Character.Id.Entry != "IRONCLAD") run = null;
            if (!ReferenceEquals(active, run))
            {
                active = run;
                pilot.NewRun();
                toggle = false;
                rooms = new();
                CardPilot.Reset();
            }
            var state = run != null && manager?.IsInProgress == true ? manager.DebugOnlyGetState() : null;
            if (state?.Players.Count != 1) state = null;
            if (!ReferenceEquals(fight, state))
            {
                if (executor != null) executor.AfterActionExecuted -= Completed;
                fight = state;
                HandPilot.Reset();
                CardPilot.Reset();
                executor = null;
                pilot.Wait("Changing rooms");
                if (state != null)
                {
                    executor = RunManager.Instance.ActionExecutor;
                    executor.AfterActionExecuted += Completed;
                }
            }
            if (run == null)
            {
                routeInk.Hide();
                hud?.Render(false, false, "", "", pilot.History, pilot.DelayMs / 1000d);
                return;
            }
            hud ??= new CombatHud(tree);
            if (adjust != 0) pilot.Adjust(adjust);
            if (toggle) pilot.Toggle();
            pilot.CheckTimeout(now);
            string? blocked = null;
            if (pilot.Running)
            {
                if (!focused || owner.IsPaused || NDevConsole.IsConsoleVisible ||
                    NGame.Instance?.Transition?.InTransition != false || !run.Players[0].Creature.IsAlive)
                    pilot.Wait("Waiting for game");
                else if (state == null)
                    rooms.Tick(pilot, now, run);
                else if (CardPilot.HasCombatOverlay)
                    CardPilot.TickCombat(pilot, now, run, state);
                else if (HandPilot.Confirm(run, state) is { } confirm)
                    pilot.Tick(now, new { confirm.Token }, new() { ["confirm"] = confirm.Execute },
                        menu: true, mechanical: "Confirm hand selection", combatPrompt: true);
                else if (HandPilot.Capture(run, state, out var picks) is { } choice)
                    pilot.Tick(now, choice, picks, menu: true, combatPrompt: true);
                else if (NCombatRoom.Instance?.Ui?.Hand is { IsInCardSelection: true } hand)
                    pilot.WaitForPrompt(now, $"NPlayerHand.{hand.CurrentMode}");
                else if (CombatGate.BlockReason(state) is { } reason)
                {
                    pilot.Wait(reason);
                    if (reason.StartsWith("Waiting for hand", StringComparison.Ordinal) ||
                        reason is "Waiting for combat controls" or "Waiting for potion controls")
                        blocked = reason;
                }
                else
                {
                    var commands = new Dictionary<string, Action>();
                    var frame = CombatProjection.Capture(state, commands);
                    pilot.Tick(now, frame, commands);
                }
            }
            if (controlWait.Due(now, blocked) && state != null)
                GD.Print($"Spire Observer: prolonged wait · {blocked} · {CombatGate.DescribeControls(state)}");
            if (!pilot.Running) CancelSelections();
            if (pilot.Guide is not { } guide || !MapPilot.ShowRoute(run, guide, routeInk))
                routeInk.Hide();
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
            routeInk.Hide();
            CancelSelections();
            pilot.Pause("Observation failed · manual play required");
            GD.PrintErr($"Spire Observer paused: {e}");
        }
    }

    private void CancelSelections()
    {
        rooms.Cancel();
        HandPilot.Reset();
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
