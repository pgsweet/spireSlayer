using Godot;

namespace SpireObserver;

// Key down and up can both arrive between ProcessFrame callbacks. Keep
// the edges until the pilot checks focus and run ownership on the next frame.
internal sealed class PilotKeys
{
    private bool toggle, faster, slower, interrupted;

    public PilotKeys(Window root)
    {
        root.WindowInput += Receive;
        root.FocusExited += Interrupt;
    }

    private void Interrupt() => interrupted = true;

    private void Receive(InputEvent input)
    {
        if (input is not InputEventKey { Pressed: true, Echo: false } key) return;
        switch (key.Keycode == Key.None ? key.PhysicalKeycode : key.Keycode)
        {
            case Key.F8: toggle = !toggle; break;
            case Key.F7: faster = true; break;
            case Key.F9: slower = true; break;
            case Key.Escape: Interrupt(); break;
        }
    }

    public (bool Pause, bool Toggle, int Adjust) Consume(bool blocked)
    {
        bool pause = blocked || interrupted;
        int steps = (slower ? 1 : 0) - (faster ? 1 : 0);
        bool startOrStop = !pause && toggle;
        toggle = faster = slower = interrupted = false;
        return (pause, startOrStop, pause ? 0 : steps);
    }
}
