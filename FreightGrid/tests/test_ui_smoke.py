import pytest
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from dsa_lab.ui import SECTIONS


def _app(section):
    import streamlit as st
    from dsa_lab import render_dsa_lab
    render_dsa_lab(default_section=section)


@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_renders_without_exception(section):
    at = AppTest.from_function(_app, args=(section,), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
