using Godot;

namespace SpireObserver;

/// <summary>Projection only. The game keeps mouse and keyboard focus.</summary>
internal sealed class CombatHud
{
    private const float Width = 490;
    private readonly Window root;
    private readonly CanvasLayer layer = new() { Layer = 90, Visible = false };
    private readonly Panel panel = new() { MouseFilter = Control.MouseFilterEnum.Ignore };
    private readonly Label mode, speed, statusLine, upcoming, recent;
    private readonly Label[] moves = new Label[4];
    private bool? lastRunning;

    internal CombatHud(SceneTree tree)
    {
        root = tree.Root;
        root.AddChild(layer);
        layer.AddChild(panel);
        var style = new StyleBoxFlat
        {
            BgColor = new Color("101a25ee"),
            BorderColor = new Color("526372"),
            ShadowColor = new Color("02091060"),
            ShadowSize = 6,
        };
        style.SetCornerRadiusAll(12);
        style.SetBorderWidthAll(1);
        panel.AddThemeStyleboxOverride("panel", style);
        mode = Line(18, 10, 212, 19, "ffe6a3");
        speed = Line(230, 10, 242, 18, "d6e2ef");
        speed.HorizontalAlignment = HorizontalAlignment.Right;
        statusLine = Line(18, 41, 454, 17, "bed0e1", 2);
        upcoming = Line(18, 91, 454, 20, "ffffff", 2);
        recent = Line(18, 151, 454, 15, "91b4c6");
        recent.Text = "RECENT MOVES";
        for (int i = 0; i < moves.Length; i++)
            moves[i] = Line(18, 176 + i * 24, 454, 17, i == 0 ? "eff6fa" : "bdcdda");
    }

    private Label Line(int x, int y, int width, int size, string color, int lines = 1)
    {
        var label = new Label
        {
            Position = new Vector2(x, y),
            Size = new Vector2(width, (size + 8) * lines),
            MouseFilter = Control.MouseFilterEnum.Ignore,
            AutowrapMode = lines == 1 ? TextServer.AutowrapMode.Off : TextServer.AutowrapMode.WordSmart,
            MaxLinesVisible = lines,
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
        };
        label.AddThemeFontSizeOverride("font_size", size);
        label.AddThemeColorOverride("font_color", new Color(color));
        panel.AddChild(label);
        return label;
    }

    internal void Render(bool visible, bool running, string status, string next,
                         IReadOnlyList<string> history, double delaySeconds)
    {
        layer.Visible = visible;
        if (!visible) return;

        // Use logical viewport coordinates so Godot's own stretch isn't applied twice.
        Vector2 viewport = root.GetVisibleRect().Size;
        float scale = Math.Min(viewport.X / 1920f, viewport.Y / 1080f);
        layer.Scale = Vector2.One * scale;
        layer.Offset = new Vector2(viewport.X - (Width + 18) * scale, viewport.Y * 0.12f).Round();
        if (lastRunning != running)
        {
            mode.Text = running ? "AUTO    F8 Pause" : "PAUSED    F8 Start";
            mode.AddThemeColorOverride("font_color", new Color(running ? "8cf4c9" : "ffe6a3"));
            lastRunning = running;
        }
        speed.Text = $"F7 −    {delaySeconds:0.00}s    F9 +";
        statusLine.Text = status;
        upcoming.Text = next;

        int count = Math.Min(history.Count, moves.Length);
        int shift = string.IsNullOrWhiteSpace(next) ? 60 : 0;
        recent.Visible = count > 0;
        recent.Position = new Vector2(18, 151 - shift);
        for (int i = 0; i < moves.Length; i++)
        {
            moves[i].Visible = i < count;
            if (i >= count) continue;
            moves[i].Position = new Vector2(18, 176 + i * 24 - shift);
            moves[i].Text = history[history.Count - i - 1];
        }
        panel.Size = new Vector2(Width, (count == 0 ? 155 : 190 + count * 24) - shift);
    }
}
