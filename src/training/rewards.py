"""Outcome evidence for genetic selection, never an input to the policy."""


class ActOneTrial:
    """One continuous run. The caller must verify final enemy deaths and act history."""

    def __init__(self):
        self._defeats: dict[tuple[int, int], bool] = {}
        self._boss_fight: int | None = None
        self._cleared: bool | None = None

    @property
    def cleared(self) -> bool | None:
        return self._cleared

    @property
    def enemy_points(self) -> int:
        return len(self._defeats)

    def confirm_enemy_defeat(self, *, fight: int, combat_id: int, boss: bool = False) -> int:
        """Credit a final defeat once. Combat IDs are local to a fight, not a run."""
        if self.cleared is not None:
            raise ValueError("Trial already finished")
        if any(type(x) is not int or x < 0 for x in (fight, combat_id)):
            raise ValueError("Expected nonnegative fight ordinal and enemy combat ID")
        if type(boss) is not bool:
            raise ValueError("Expected a verified boss flag")
        key = (fight, combat_id)
        if key in self._defeats:
            if self._defeats[key] != boss:
                raise ValueError("Conflicting enemy identity")
            return 0
        if self._boss_fight is not None and fight != self._boss_fight:
            raise ValueError("Unexpected fight after the boss")
        if boss:
            if any(earlier > fight for earlier, _ in self._defeats):
                raise ValueError("Boss must be in the last fight")
            self._boss_fight = fight
        self._defeats[key] = boss
        return 1

    def finish(self, *, cleared: bool) -> None:
        """Close on a verified Act 1 clear or player death, never on interruption."""
        if self.cleared is not None or type(cleared) is not bool:
            raise ValueError("Expected one confirmed Act 1 result")
        if cleared and self._boss_fight is None:
            raise ValueError("A clear requires a confirmed boss defeat")
        self._cleared = cleared


def act_scores(trials: list[dict[str, ActOneTrial]], size: int) -> list[tuple[int, int]]:
    """Aggregate (clears, enemy points) across the same scenarios for every policy."""
    if not isinstance(trials, list) or len(trials) != size or not trials:
        raise ValueError("Expected one row of Act 1 trials per policy")
    scores = []
    seen = set()
    for row in trials:
        if (not isinstance(row, dict) or not row or row.keys() != trials[0].keys()
                or any(not isinstance(key, str) or not key.strip() for key in row)):
            raise ValueError("Expected the same nonempty scenario IDs for every policy")
        clears = points = 0
        for trial in row.values():
            if not isinstance(trial, ActOneTrial) or trial.cleared is None or trial in seen:
                raise ValueError("Expected an independent completed run for each trial")
            seen.add(trial)
            clears += int(trial.cleared)
            points += trial.enemy_points
        scores.append((clears, points))
    return scores
