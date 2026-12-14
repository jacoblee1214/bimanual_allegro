"""Drive real Qt approval buttons against a pseudo-terminal; substitute all hardware processes."""
import sys
import time
from pathlib import Path

import pytest

try:
    from show import demo_panel_v3 as panel
except ImportError:
    panel = None

pytestmark = pytest.mark.skipif(panel is None, reason="requires ROS and PyQt")


@pytest.mark.parametrize("profile,tokens", [
    ("audience", ["raise left", "raise right", "yes"]), ("follow", ["release hands", "home", "yes"]),
    ("wrist", ["release hands", "home", "yes"]), ("home", ["home"])])
def test_buttons_send_one_current_approval(profile, tokens, monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = panel.W.QApplication.instance() or panel.W.QApplication([])
    window = panel.Console()
    window.show()
    seen = tmp_path / "responses"
    fake = tmp_path / "prompt.py"
    fake.write_text("""import sys
for token in sys.argv[2:]:
    reply = input(f"Type '{token}' to move: ")
    with open(sys.argv[1], "a") as out: print(reply, file=out)
    if reply != token: sys.exit(2)
""")
    spawn = panel.subprocess.Popen
    def rehearsal(command, **kwargs):
        assert Path(command[0]).name == "run_demo_panel_v3.sh"
        assert command[1:] == [profile, "real"]
        return spawn([sys.executable, str(fake), str(seen), *tokens], **kwargs)
    monkeypatch.setattr(panel.subprocess, "Popen", rehearsal)
    # No production domain traffic; this test exercises only the UI transport.
    init = panel.rclpy.init
    monkeypatch.setattr(panel.rclpy, "init", lambda **kw: init(context=kw["context"], domain_id=95))
    window.mode.setCurrentIndex(window.mode.findData("real"))
    if profile != "home":
        window.pose.setCurrentIndex(window.pose.findData(profile))
        window.start.click()
    else:
        window.home.click()
    def wait(predicate):
        limit = time.monotonic() + 5
        while not predicate():
            app.processEvents()
            time.sleep(.01)
            assert time.monotonic() < limit
    try:
        for token in tokens:
            wait(lambda: window.pending == token and window.submit.isEnabled())
            window.submit.click()
            assert not window.submit.isEnabled()
        wait(lambda: window.proc is None)
        assert seen.read_text().splitlines() == tokens
        assert window.home.isEnabled()
        assert not window.findChildren(panel.W.QLineEdit)
    finally:
        window.close()
