import pytest
from streamlit.testing.v1 import AppTest

from noshow.data import ROOT


@pytest.mark.parametrize("language", ["English", "Português"])
@pytest.mark.parametrize("step", range(6))
def test_every_screen_opens(step, language):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state["step"] = step
    app.session_state["pick"] = "A"
    app.run()
    app.segmented_control[0].set_value(language).run()
    assert not app.exception
