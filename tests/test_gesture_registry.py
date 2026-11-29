from types import SimpleNamespace

from gestures import load_gestures
from gestures.base import GestureContext


class DummyFilter:
    def reset(self):
        pass


def make_context() -> GestureContext:
    return GestureContext(
        mouse=None,
        system_bridge=None,
        one_euro_filter=DummyFilter(),
        on_emergency_stop=lambda: None,
    )


def test_all_gesture_plugins_load_and_are_priority_sorted():
    loaded = load_gestures(make_context())

    assert {type(item).__name__ for item in loaded} == {
        "FistFloatingGesture",
        "KineticScrollGesture",
        "PointerClicksGesture",
        "RipAndDragGesture",
        "TwoHandGrabGesture",
        "TwoHandOverviewGesture",
    }
    priorities = [item.priority for item in loaded]
    assert priorities == sorted(priorities, reverse=True)


def test_workspace_mapping_uses_center_and_clamps_to_bounds():
    context = make_context()

    assert context.map_to_screen(0.5, 0.5) == (1280, 800)
    assert context.map_to_screen(-10.0, -10.0) == (2560, 0)
    assert context.map_to_screen(10.0, 10.0) == (0, 1600)


def test_dist2d_returns_euclidean_distance():
    left = SimpleNamespace(nx=0.0, ny=0.0)
    right = SimpleNamespace(nx=3.0, ny=4.0)

    assert GestureContext.dist2d(left, right) == 5.0
