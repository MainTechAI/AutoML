"""The desktop window opens where it was closed: what is restored, and what is remembered while it is used."""
import json
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from automl_studio import desktop  # noqa: E402
from automl_studio.desktop import WindowMemory, restore_window  # noqa: E402

LAPTOP = SimpleNamespace(x=0, y=0, width=1920, height=1080)
SECOND = SimpleNamespace(x=1920, y=-200, width=2560, height=1440)   # to the right, a little higher
DEFAULT = dict(width=desktop.WINDOW_SIZE[0], height=desktop.WINDOW_SIZE[1])


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))


def test_the_first_start_and_an_unreadable_file_give_the_default_window():
    for saved in (None, {}, [], "x", dict(width="wide", height=900), dict(x=5, y=5)):
        assert restore_window(saved, [LAPTOP]) == DEFAULT, saved


def test_position_size_and_maximised_come_back():
    saved = dict(x=200, y=120, width=1500, height=900, maximized=False)
    assert restore_window(saved, [LAPTOP]) == dict(x=200, y=120, width=1500, height=900)
    assert restore_window(dict(saved, maximized=True), [LAPTOP]) == dict(x=200, y=120, width=1500, height=900, maximized=True)
    on_second = dict(x=2400, y=-100, width=2000, height=1200)
    assert restore_window(on_second, [LAPTOP, SECOND]) == on_second
    snapped_left = dict(x=-7, y=0, width=967, height=1047)  # Windows: a snapped window starts under the edge
    assert restore_window(snapped_left, [LAPTOP]) == snapped_left


def test_a_window_on_a_screen_that_is_gone_opens_centred_with_its_size():
    saved = dict(x=2400, y=-100, width=1500, height=900, maximized=True)
    assert restore_window(saved, [LAPTOP]) == dict(width=1500, height=900, maximized=True)  # no x, y: centred
    assert restore_window(saved, None) == dict(width=1500, height=900, maximized=True)      # screens unknown
    assert restore_window(dict(saved, x=100, y=1060), [LAPTOP]) == dict(width=1500, height=900, maximized=True)
    assert restore_window(dict(saved, x=-1450, y=10), [LAPTOP]) == dict(width=1500, height=900, maximized=True)


def test_the_window_is_never_smaller_than_the_minimum_or_larger_than_its_screen():
    assert restore_window(dict(x=10, y=10, width=300, height=200), [LAPTOP]) == dict(x=10, y=10, width=960, height=640)
    assert restore_window(dict(x=10, y=10, width=3000, height=2000), [LAPTOP]) == dict(x=10, y=10, width=1920, height=1080)


def memory(tmp_path, initial=None):
    return WindowMemory(tmp_path / "window.json", initial or dict(DEFAULT), delay=30)  # settle() is called by hand


def saved(tmp_path):
    return json.loads((tmp_path / "window.json").read_text())


def test_moves_and_resizes_are_saved_once_things_are_quiet(tmp_path):
    m = memory(tmp_path)
    m.on_moved(100, 80)
    m.on_resized(1400, 900)
    m.on_moved(140, 90)
    assert not (tmp_path / "window.json").exists()  # still dragging
    m.settle()
    assert saved(tmp_path) == dict(x=140, y=90, width=1400, height=900, maximized=False)


def test_maximising_keeps_the_normal_window_for_later(tmp_path):
    m = memory(tmp_path, dict(x=140, y=90, width=1400, height=900))
    m.on_moved(-8, -8)            # Windows reports the maximised window's place and size, in any order with the event
    m.on_maximized()
    m.on_resized(1936, 1056)
    m.settle()
    assert saved(tmp_path) == dict(x=140, y=90, width=1400, height=900, maximized=True)
    assert restore_window(saved(tmp_path), [LAPTOP]) == dict(x=140, y=90, width=1400, height=900, maximized=True)
    m.on_restored()
    m.on_moved(140, 90)
    m.on_resized(1400, 900)
    m.settle()
    assert saved(tmp_path) == dict(x=140, y=90, width=1400, height=900, maximized=False)


def test_a_minimised_window_does_not_overwrite_its_place(tmp_path):
    m = memory(tmp_path, dict(x=140, y=90, width=1400, height=900))
    m.on_moved(-32000, -32000)
    m.on_minimized()
    m.on_resized(160, 28)
    m.settle()
    m.on_moved(-32000, -32000)    # also without the event (its handler may run after the move's)
    m.minimized = False
    m.settle()
    assert m.bounds == dict(x=140, y=90, width=1400, height=900)
    m.on_minimized()
    m.on_maximized()              # brought back from the taskbar to a maximised window
    assert saved(tmp_path)["maximized"] is True and m.minimized is False


def test_the_window_opens_with_what_was_saved(tmp_path, monkeypatch):
    """_in_window: the saved place goes to create_window, the handlers are attached, and closing saves once more."""
    from automl_studio import runner, storage, tray
    storage.write_json(storage.home() / "window.json", dict(x=300, y=200, width=1600, height=1000, maximized=True,
                                                            theme="dark"))
    created = {}

    class Event(list):
        def __iadd__(self, handler):
            self.append(handler)
            return self

    class Window:
        events = SimpleNamespace(**{name: Event() for name in ("moved", "resized", "maximized", "minimized",
                                                                "restored", "closing", "loaded")})

        def destroy(self):
            pass

        def evaluate_js(self, script):
            assert "studio.theme" in script
            return "light"

    def create_window(title, url, **kwargs):
        created.update(kwargs)
        return Window()

    def start(**kwargs):  # the page loads, the user un-maximises, drags the window, and closes it
        Window.events.loaded[0]()
        Window.events.restored[0]()
        Window.events.moved[0](420, 260)
        assert Window.events.closing[0]() is True

    webview = SimpleNamespace(settings={}, create_window=create_window, start=start, screens=[LAPTOP])
    monkeypatch.setattr(tray, "start", lambda *a, **k: None)
    monkeypatch.setattr(runner, "cancel_all", lambda: None)
    monkeypatch.setattr(sys, "platform", "linux")
    assert desktop._in_window(webview, "http://127.0.0.1:1/", "https://example.org", False) == 0
    assert created == dict(min_size=desktop.MIN_SIZE, text_select=True, x=300, y=200, width=1600, height=1000,
                           maximized=True, background_color=desktop.BACKGROUND["dark"])
    assert storage.read_json(storage.home() / "window.json") == dict(x=420, y=260, width=1600, height=1000,
                                                                      maximized=False, theme="light")


def test_the_background_is_the_pages_theme_else_the_systems(monkeypatch):
    """The window's background shows while the page loads and while it catches up with a resize (maximising):
    it must be the page's own colour, never a white flash on a dark page."""
    monkeypatch.setattr(desktop, "system_theme", lambda: "dark")
    assert desktop.window_background(None) == desktop.window_background({}) == desktop.BACKGROUND["dark"]
    assert desktop.window_background(dict(theme="light")) == desktop.BACKGROUND["light"]
    assert desktop.window_background(dict(theme="#fff; drop")) == desktop.BACKGROUND["dark"]  # never passed on
    for colour in desktop.BACKGROUND.values():  # pywebview refuses anything but #rrggbb
        assert len(colour) == 7 and int(colour[1:], 16) >= 0


def test_the_system_theme_is_dark_or_light():
    assert desktop.system_theme() in ("dark", "light")


def test_the_pages_theme_is_remembered_with_the_window(tmp_path):
    m = memory(tmp_path, dict(DEFAULT, theme="dark"))
    assert m.page_theme("dark") is False and not (tmp_path / "window.json").exists()  # nothing new
    assert m.page_theme(None) is False and m.page_theme("sepia") is False
    assert m.page_theme("light") is True
    assert saved(tmp_path)["theme"] == "light"
    m.on_moved(100, 80)
    m.settle()
    assert saved(tmp_path) == dict(DEFAULT, x=100, y=80, maximized=False, theme="light")


def test_show_from_the_tray_keeps_a_maximised_window_maximised(monkeypatch):
    """Closing the window while runs go on hides it; "Show" in the tray brings it back as it was. pywebview's
    restore() means "normal size", so it is only for a window that was minimised from normal size."""
    from automl_studio import runner, tray
    calls, shown = [], {}

    class Event(list):
        def __iadd__(self, handler):
            self.append(handler)
            return self

    class Window:
        events = SimpleNamespace(**{name: Event() for name in ("moved", "resized", "maximized", "minimized",
                                                                "restored", "closing", "loaded")})

        def __getattr__(self, name):  # show, hide, maximize, restore, destroy
            return lambda *a: calls.append(name)

    def start(func, **kwargs):
        func()                               # the tray starts
        w = Window
        w.events.maximized[0]()
        shown["show"]()                      # hidden while maximised: shown, still maximised
        w.events.minimized[0]()
        shown["show"]()                      # minimised from maximised: back to maximised
        w.events.restored[0]()               # the user un-maximises
        w.events.minimized[0]()
        shown["show"]()                      # minimised from normal: back to normal

    webview = SimpleNamespace(settings={}, create_window=lambda *a, **k: Window(), start=start, screens=[LAPTOP])
    monkeypatch.setattr(tray, "start", lambda *a, show=None, **k: shown.update(show=show))
    monkeypatch.setattr(runner, "cancel_all", lambda: None)
    monkeypatch.setattr(sys, "platform", "linux")
    desktop._in_window(webview, "http://127.0.0.1:1/", "https://example.org", False)
    assert calls == ["show", "maximize", "show", "maximize", "show", "restore"]
