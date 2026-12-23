using System.Text.Json;

namespace SpireObserver;

internal record Card(string Id, int Upgrades);
internal record Enemy(string Id, int Hp, int MaxHp, int Block);
internal record Turn(int Hp, int MaxHp, int Block, int Energy, Card[] Hand, Enemy[] Enemies, string[] Relics);

internal sealed class TurnLog(string directory)
{
    private readonly Guid session = Guid.NewGuid();
    private int sequence;
    private static readonly JsonSerializerOptions Options = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    // One historical observation per process. A reader never sees a partial turn.
    public void Write(Turn turn)
    {
        Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, $"turn-{Environment.ProcessId}.json");
        var payload = new { schema = 1, kind = "player_turn_started", session,
            sequence = sequence + 1, captured_at = DateTimeOffset.UtcNow, turn };
        File.WriteAllBytes(path + ".tmp", JsonSerializer.SerializeToUtf8Bytes(payload, Options));
        File.Move(path + ".tmp", path, overwrite: true);
        sequence++;
    }
}
