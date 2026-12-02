import pytest
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


@pytest.fixture(autouse=True)
def _fork_for_apptest(monkeypatch):
    # AppTest runs the app from a temporary script that spawned workers cannot re-import.
    monkeypatch.setenv("DSA_LAB_MP_CONTEXT", "fork")


def _app(section):
    from dsa_lab import render_dsa_lab
    render_dsa_lab(default_section=section)


def _run(section):
    at = AppTest.from_function(_app, args=(section,), default_timeout=120)
    at.run()
    assert not at.exception
    return at


@pytest.mark.parametrize("section,key", [
    ("Advanced Data Structures", "dsa_ds_perf_btn"), ("Parallel Processing", "dsa_par_btn"), ("MapReduce", "dsa_mr_btn"),
    ("Complexity Analysis", None), ("Cache-aware Algorithms", "dsa_ca_btn"),
])
def test_buttons_run_without_exception(section, key):
    at = _run(section)
    if key:
        at.button(key=key).click().run()
        assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("name", ["Trie", "B-Tree", "B+ Tree", "Skip List", "Splay Tree", "Binomial Heap", "Fibonacci Heap"])
def test_each_structure_renders_search_and_delete(name):
    at = _run("Advanced Data Structures")
    at.selectbox(key="dsa_ds_name").select(name).run()
    assert not at.exception
    probe = "car" if name == "Trie" else "50"
    if name in ("Skip List",):
        probe = "7"
    at.text_input(key=f"dsa_ds_search_{name}").set_value(probe).run()
    at.text_input(key=f"dsa_ds_delete_{name}").set_value(probe).run()
    assert not at.exception, [e.value for e in at.exception]


def test_benchmark_dashboard_run_and_charts():
    at = _run("Benchmark Dashboard")
    at.text_input(key="dsa_bd_sizes").set_value("200, 400, 800").run()
    at.slider(key="dsa_bd_rep").set_value(1).run()
    at.button(key="dsa_bd_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.dataframe) >= 2


def test_complexity_measure_button():
    at = _run("Complexity Analysis")
    at.tabs  # tabs render all content; the button lives in the last tab
    at.button(key="dsa_tm_btn").click().run()
    assert not at.exception, [e.value for e in at.exception]
