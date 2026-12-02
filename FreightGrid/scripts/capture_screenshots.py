"""Capture a screenshot of every Freight Operations page (needs Playwright + Chromium).

    pip install playwright && playwright install chromium
    python scripts/capture_screenshots.py            # writes docs/screenshots/*.png

It starts the module's own UI with ``streamlit run freight_operations/ui.py`` on a
temporary data folder, so your working data is not touched.
"""
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
PORT = 8599
PAGES = [
    "Main Dashboard", "Company Management", "Shipment Management", "Shipment Upload",
    "Sorting Laboratory", "Searching Laboratory", "Shipment Consolidation",
    "Vehicle Capacity & Packing", "Consolidated Manifest",
]


def wait_for_server(timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/_stcore/health", timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Streamlit did not start")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, FREIGHTGRID_DATA_DIR=tempfile.mkdtemp(prefix="freightgrid_"))
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "freight_operations" / "ui.py"),
         "--server.headless", "true", "--server.port", str(PORT), "--browser.gatherUsageStats", "false"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_server()
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
            page.goto(f"http://localhost:{PORT}")
            page.wait_for_selector("text=Freight Operations Dashboard", timeout=60000)
            for index, name in enumerate(PAGES, start=1):
                page.get_by_text(name, exact=True).first.click()
                page.wait_for_timeout(2500)
                if name == "Shipment Consolidation":
                    page.get_by_role("tab", name="Compatible groups").click()
                    page.wait_for_timeout(1500)
                if name == "Consolidated Manifest":
                    page.get_by_role("button", name="Generate consolidated manifests").click()
                    page.wait_for_timeout(3000)
                target = OUT / f"{index:02d}_{name.lower().replace(' & ', '_and_').replace(' ', '_')}.png"
                page.screenshot(path=str(target), full_page=True)
                print("saved", target.relative_to(ROOT))
            browser.close()
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
