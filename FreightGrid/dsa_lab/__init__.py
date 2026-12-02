"""dsa_lab - FreightGrid Module 3: Advanced DSA Laboratory (standalone, integration-ready).

Usage inside the host Streamlit app::

    from dsa_lab import render_dsa_lab
    render_dsa_lab()

Every algorithm is importable on its own and has no Streamlit dependency; Streamlit is only
imported when render_dsa_lab() is called.
"""
__version__ = "1.0.0"


def render_dsa_lab(default_section=None):
    """Render the complete DSA Laboratory inside the current Streamlit page.

    default_section: optional section name to open first (see dsa_lab.ui.SECTIONS)."""
    from .ui import render_dsa_lab as _render
    return _render(default_section)


def render_dsa_lab_section(section, shipments=None):
    """Render a single named section (see dsa_lab.ui.SECTIONS) without the built-in selector."""
    from .ui import render_dsa_lab_section as _render
    return _render(section, shipments)


__all__ = ["render_dsa_lab", "render_dsa_lab_section", "__version__"]
