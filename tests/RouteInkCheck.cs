using Godot;
using SpireObserver;

// Standalone scene, with no game assembly or assets.
public partial class RouteInkCheck : Node
{
    public override void _Ready()
    {
        try
        {
            var map = new Control();
            AddChild(map);
            var room = new Control { Position = new(150, 300), Size = new(56, 56), PivotOffset = new(28, 28) };
            var boss = new Control { Position = new(250, 40), Size = new(150, 130) };
            map.AddChild(room);
            map.AddChild(boss);
            var ink = new RouteInk();
            foreach (float scale in new[] { 4f / 3, 1f, 0.75f, 2f })
            {
                map.Scale = Vector2.One * scale;
                map.Position = new Vector2(43, -112 * scale);
                Vector2[] points = [RouteInk.Center(room, true), RouteInk.Center(boss, false)];
                ink.Show(map, points, [42, 80]);
                var layer = map.GetChild<Node2D>(0, true);
                if (map.GetChildCount() != 2 || !layer.IsVisibleInTree())
                    throw new Exception("Unexpected map children or hidden layer");
                void Check(int index, Control control, Vector2 iconCenter)
                {
                    var ring = layer.GetGlobalTransformWithCanvas() * points[index];
                    var icon = control.GetGlobalTransformWithCanvas() * iconCenter;
                    if (!ring.IsEqualApprox(icon))
                        throw new Exception($"At scale {scale}, ring {index} is offset by {ring - icon}");
                }
                Check(0, room, room.PivotOffset);
                Check(1, boss, boss.Size * 0.5f);
                // Change size, pivot and local transform independently for subsequent passes.
                room.Size = new(90, 72);
                room.PivotOffset = new(32, 26);
                room.Rotation = 0.12f;
                room.Scale = new(1.2f, 0.9f);
            }
            GD.Print("Route centers aligned");
            GetTree().Quit();
        }
        catch (Exception error)
        {
            GD.PrintErr(error.Message);
            GetTree().Quit(1);
        }
    }
}
