from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable, Generic, Hashable, Iterable, TypeVar


State = TypeVar("State", bound=Hashable)
Action = TypeVar("Action", bound=Hashable)
Player = TypeVar("Player", bound=Hashable)


def _validate_hashable(value: object, name: str) -> None:
    """Ensure a value can safely be used as a dictionary key."""

    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be hashable.") from exc


@dataclass(frozen=True)
class TreeSearchProblem(Generic[State, Action, Player]):
    """Defines a single-agent or two-player zero-sum search problem.

    The utility function returns the value of a state from the
    perspective of the specified player.

    For two-player games, utilities are assumed to be zero-sum:
    one player's gain is the other player's loss.
    """

    initial_state: State
    players: tuple[Player, ...]
    legal_actions: Callable[[State], Iterable[Action]]
    transition: Callable[[State, Action], State]
    terminal_test: Callable[[State], bool]
    utility_function: Callable[[State, Player], int | float]
    current_player: Callable[[State], Player]

    def __post_init__(self) -> None:
        _validate_hashable(self.initial_state, "initial_state")

        if not isinstance(self.players, tuple):
            raise TypeError("players must be a tuple.")

        if len(self.players) not in (1, 2):
            raise ValueError(
                "Tree search supports exactly one or two players."
            )

        for player in self.players:
            _validate_hashable(player, "player")

        if len(set(self.players)) != len(self.players):
            raise ValueError("players must contain distinct values.")

        for name, function in (
            ("legal_actions", self.legal_actions),
            ("transition", self.transition),
            ("terminal_test", self.terminal_test),
            ("utility_function", self.utility_function),
            ("current_player", self.current_player),
        ):
            if not callable(function):
                raise TypeError(f"{name} must be callable.")

    def is_terminal(self, state: State) -> bool:
        """Determine whether a state is terminal."""

        _validate_hashable(state, "state")
        result = self.terminal_test(state)

        if not isinstance(result, bool):
            raise TypeError("terminal_test must return a boolean.")

        return result

    def actions(self, state: State) -> tuple[Action, ...]:
        """Return validated legal actions for a nonterminal state."""

        _validate_hashable(state, "state")

        if self.is_terminal(state):
            return ()

        raw_actions = self.legal_actions(state)

        try:
            iterator = iter(raw_actions)
        except TypeError as exc:
            raise TypeError(
                "legal_actions must return an iterable."
            ) from exc

        validated = []

        for action in iterator:
            _validate_hashable(action, "action")
            validated.append(action)

        if not validated:
            raise ValueError(
                "A nonterminal state must have at least one legal action."
            )

        if len(set(validated)) != len(validated):
            raise ValueError("Legal actions must not contain duplicates.")

        return tuple(validated)

    def apply_action(self, state: State, action: Action) -> State:
        """Apply a legal action and validate the resulting state."""

        available_actions = self.actions(state)

        if action not in available_actions:
            raise ValueError("The requested action is not legal.")

        next_state = self.transition(state, action)
        _validate_hashable(next_state, "transition result")

        return next_state

    def player_to_move(self, state: State) -> Player:
        """Return the player responsible for the next decision."""

        _validate_hashable(state, "state")
        player = self.current_player(state)
        _validate_hashable(player, "current player")

        if player not in self.players:
            raise ValueError(
                "current_player returned a player not defined in players."
            )

        return player

    def utility(self, state: State, player: Player) -> float:
        """Return a finite utility value from a player's perspective."""

        _validate_hashable(state, "state")
        _validate_hashable(player, "player")

        if player not in self.players:
            raise ValueError("player is not defined in players.")

        value = self.utility_function(state, player)

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Utility values must be real numbers.")

        if not isfinite(value):
            raise ValueError("Utility values must be finite.")

        return float(value)


__all__ = [
    "TreeSearchProblem",
]
