from enum import Enum
class TrackingState(Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


class StateMachine:
    ALLOWED_TRANSITIONS = {
        TrackingState.SEARCH: {
            TrackingState.LOCK,
        },
        TrackingState.LOCK: {
            TrackingState.READ,
            TrackingState.SEARCH,
            TrackingState.LOST,
        },
        TrackingState.READ: {
            TrackingState.TRACK,
            TrackingState.LOCK,
            TrackingState.LOST,
        },
        TrackingState.TRACK: {
            TrackingState.LOCK,
            TrackingState.READ,
            TrackingState.LOST,
        },
        TrackingState.LOST: {
            TrackingState.SEARCH,
        },
    }

    def __init__(self):
        self.state = TrackingState.SEARCH
        self.history = [self.state]

    def transition(self, new_state):
        if not isinstance(new_state, TrackingState):
            raise TypeError("new_state must be a TrackingState.")

        if new_state == self.state:
            return False

        allowed = self.ALLOWED_TRANSITIONS[self.state]

        if new_state not in allowed:
            raise ValueError(
                f"Invalid transition: "
                f"{self.state.value} -> {new_state.value}"
            )

        self.state = new_state
        self.history.append(new_state)

        return True

    def reset(self):
        self.state = TrackingState.SEARCH
        self.history.append(self.state)

    def get_state(self):
        return self.state.value

    def get_history(self):
        return [state.value for state in self.history]
