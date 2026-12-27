using System.Reflection;
using Sts2.NativeSim.Core;

static void Check(object target, string name, object? expected)
{
    if (!Equals(ReflectionTools.Get(target, name), expected))
        throw new Exception($"Unexpected {target.GetType()}.{name}");
}

var first = new First { Count = 1 };
var second = new Second { Count = 2 };
Check(first, "Value", 1);
Check(second, "Value", 2);
first.Count = 3;
Check(first, "Value", 3);
Check(first, "Count", 3);
Check(second, "Count", 2);
Check(first, "Missing", null);
// Distinct subclasses must actually share the two inherited readers.
var cache = typeof(ReflectionTools).GetField("Readers", BindingFlags.NonPublic | BindingFlags.Static)!;
if (((System.Collections.IDictionary)cache.GetValue(null)!).Count != 2)
    throw new Exception("Recompiled an inherited reader or cached an absent member");
Check(new Override { Count = 4 }, "Value", 8);
Check(new Hidden(), "Count", "separate");
Check(new Hidden(), "Value", 0);
Check(new Box(11), "Value", 11);
Check(new Generic<int>(42), "Value", 42);
Check(new Generic<string>("text"), "Value", "text");
Check(first, "Value", 3);
Console.WriteLine("Shared campaign readers passed.");

class Parent
{
    public int Count;
    public virtual int Value => Count;
}
class First : Parent { }
class Second : Parent { }
class Override : Parent { public override int Value => Count * 2; }
class Hidden : Parent { public new string Count = "separate"; }
readonly record struct Box(int Value);
record Generic<T>(T Value);
