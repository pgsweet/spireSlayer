using Godot;

namespace SpireObserver;

// A sibling behind the room icons. It inherits the map's scroll and scale.
// No Control, input handlers, native drawing strokes or persistent game data.
internal sealed class RouteInk
{
    private static readonly Color Outline = new("102534ed");
    private static readonly Color Route = new("52f3de");
    private static readonly Color Next = new("ffcf58");
    private Node2D? layer;
    private Vector2[] centers = [];
    private float[] radii = [];

    // NNormalMapPoint.ShowCircleVfx anchors its circle at the room's pivot.
    // Transform once into the shared parent. The layer inherits map zoom and scroll.
    public static Vector2 Center(Control button, bool normal) =>
        button.GetTransform() * (normal ? button.PivotOffset : button.Size * 0.5f);

    public void Show(Control parent, Vector2[] points, float[] sizes)
    {
        if (points.Length < 2 || sizes.Length != points.Length)
        {
            Hide();
            return;
        }
        if (!GodotObject.IsInstanceValid(layer) || layer!.IsQueuedForDeletion() || layer.GetParent() != parent)
        {
            if (GodotObject.IsInstanceValid(layer) && !layer!.IsQueuedForDeletion())
            {
                layer.Hide();
                layer.QueueFree();
            }
            layer = new Node2D { Name = "SpireRoute" };
            layer.Draw += Paint;
            parent.AddChild(layer, false, Node.InternalMode.Front);
        }
        if (!centers.SequenceEqual(points) || !radii.SequenceEqual(sizes))
        {
            centers = points;
            radii = sizes;
            layer.QueueRedraw();
        }
        layer.Show();
    }

    public void Hide()
    {
        if (GodotObject.IsInstanceValid(layer) && !layer!.IsQueuedForDeletion()) layer.Hide();
    }

    private void Paint()
    {
        if (layer is not { } ink) return;
        for (int i = 1; i < centers.Length; i++)
        {
            var color = i == 1 ? Next : Route;
            var from = centers[i - 1];
            var to = centers[i];
            var direction = from.DirectionTo(to);
            var start = from + direction * radii[i - 1];
            var end = to - direction * radii[i];
            if ((end - start).Dot(direction) > 0)
            {
                ink.DrawLine(start, end, Outline, 13, true);
                ink.DrawLine(start, end, color, 7, true);
            }
            ink.DrawArc(to, radii[i], 0, Mathf.Tau, 64, Outline, i == 1 ? 13 : 8, true);
            ink.DrawArc(to, radii[i], 0, Mathf.Tau, 64, color, i == 1 ? 7 : 4, true);
        }
    }
}
