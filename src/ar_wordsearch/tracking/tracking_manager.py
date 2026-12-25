
from state_machine import StateMachine, TrackingState
from tracker import BoardTracker


class TrackingManager:
    def __init__(self, min_matches=8, max_error=3.0):
        self.state_machine = StateMachine()
        self.tracker = BoardTracker(
            min_matches=min_matches,
            max_error=max_error
        )

        self.board_locked = False
        self.last_tracking_info = None

    @property
    def state(self):
        return self.state_machine.get_state()

    def on_board_detected(self, frame, board_corners):
        current_state = self.state_machine.state

        if current_state not in {
            TrackingState.SEARCH,
            TrackingState.LOST
        }:
            return False
        if current_state == TrackingState.LOST:
            self.state_machine.transition(TrackingState.SEARCH)

        points_count = self.tracker.initialize(
            frame,
            board_corners
        )

        if not self.tracker.is_initialized:
            self.last_tracking_info = {
                "success": False,
                "reason": "Not enough feature points",
                "points": points_count
            }
            return False

        self.state_machine.transition(TrackingState.LOCK)
        self.board_locked = True

        self.last_tracking_info = {
            "success": True,
            "reason": "Board locked",
            "points": points_count
        }

        return True

    def confirm_read(self):
        if self.state_machine.state != TrackingState.LOCK:
            return False

        self.state_machine.transition(TrackingState.READ)
        return True

    def start_tracking(self):
        if self.state_machine.state != TrackingState.READ:
            return False

        self.state_machine.transition(TrackingState.TRACK)
        return True

    def update(self, frame):
        if self.state_machine.state != TrackingState.TRACK:
            return None, {
                "success": False,
                "reason": f"Cannot track in {self.state} state"
            }

        corners, info = self.tracker.update(frame)
        self.last_tracking_info = info

        if corners is None:
            self.tracker.reset()
            self.board_locked = False

            self.state_machine.transition(TrackingState.LOST)

            return None, info

        return corners, info

    def on_board_lost(self):
        current_state = self.state_machine.state

        if current_state in {
            TrackingState.LOCK,
            TrackingState.READ,
            TrackingState.TRACK
        }:
            self.tracker.reset()
            self.board_locked = False

            self.state_machine.transition(TrackingState.LOST)
            return True

        return False

    def reset(self):
        self.tracker.reset()
        self.board_locked = False
        self.last_tracking_info = None

        self.state_machine.reset()

    def get_status(self):
        return {
            "state": self.state,
            "board_locked": self.board_locked,
            "tracking_info": self.last_tracking_info
        }
