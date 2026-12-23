namespace SpireObserver;

// Separate the native button bindings from the training menu's wire format.
internal static class EventMenu
{
    internal sealed record Option(string Key, bool Locked, bool Chosen, bool Proceed, Action? Click);

    public static object? Frame(int act, int ascension, int gold, object visible, string modelId,
                                IReadOnlyList<Option> options, Action? leave,
                                Dictionary<string, Action> commands)
    {
        bool finished = leave is not null;
        var offered = new List<object>();
        var actions = new List<object>();
        var pending = new Dictionary<string, Action>();
        for (int i = 0; i < options.Count; i++)
        {
            var option = options[i];
            if (string.IsNullOrWhiteSpace(option.Key)) return null;
            offered.Add(new { option_index = i, text_key = option.Key, locked = option.Locked,
                              chosen = option.Chosen, is_proceed = option.Proceed });
            if (finished || option.Locked || option.Chosen) continue;
            // Never let an animating button shrink the policy's legal action set.
            if (option.Click is null) return null;
            string id = $"choose_event:{i}:{Uri.EscapeDataString(option.Key)}";
            var args = new { option_index = i, text_key = option.Key, is_proceed = option.Proceed };
            actions.Add(new { action_id = id, kind = "choose_event", parameters = args });
            pending.Add(id, option.Click);
        }
        if (leave is not null)
        {
            actions.Add(new { action_id = "leave_event", kind = "leave_event", parameters = new { } });
            pending.Add("leave_event", leave);
        }
        if (actions.Count == 0) return null;
        foreach (var (id, click) in pending) commands.Add(id, click);
        var observation = new
        {
            schema_version = 2, terminal = false, victory = false, visible,
            run = new { act_index = act, ascension, gold },
            @event = new { model_id = modelId, options = offered, finished },
            decision = new { kind = finished ? "event_complete" : "event_choice", legal_actions = actions }
        };
        return new { observation, legal_actions = actions, terminated = false, victory = false };
    }
}
