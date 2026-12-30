using SpireObserver;

var log = new TurnLog(args.Single());
var turn = new Turn(55, 80, 0, 3, [new Card("A", 1), new Card("A", 0)],
                    [new Enemy("B", 7, 10, 0)], ["C"]);
log.Write(turn);
log.Write(turn with { Hp = 51, Block = 3 });
PilotTests.Run(Path.Combine(args.Single(), Guid.NewGuid().ToString("N")));
EventMenuTests.Run(args.Single());
CardMenuTests.Run();
HandGateTests.Run();
CardMenuTests.WriteHandAudit(args.Single());
TreasureMenuTests.Run();
RewardReviewTests.Run();
CrystalSphereMenuTests.Run(args.Single());
MapTests.Run(args.Single());
