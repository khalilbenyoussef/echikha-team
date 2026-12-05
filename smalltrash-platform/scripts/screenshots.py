"""Capture docs/screenshots/*.png through the UI (Playwright + Edge/Chrome).

    pip install playwright            # no browser download needed with an installed Edge/Chrome
    python scripts/screenshots.py --url http://127.0.0.1:8080 [--channel msedge|chrome] [--only-new]

Signs in with ADMIN_EMAIL / ADMIN_PASSWORD (environment or ../.env). First the account / fleet / battery /
agenda pages (10-15, about 30 s), then, unless --only-new, a real simulated mission (01-09, about 4 min).
The scheduled mission created for the agenda shot is cancelled right after.
"""
from __future__ import annotations

import argparse
import os
import re
import time

from playwright.sync_api import expect, sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default=os.getenv("UI_URL", "http://127.0.0.1:8080"))
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "docs", "screenshots"))
ap.add_argument("--channel", default="msedge")
ap.add_argument("--fly", type=int, default=50, help="seconds of flight before the first live screenshot")
ap.add_argument("--only-new", action="store_true", help="only the account / fleet / battery / agenda pages")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)


def setting(name: str, default: str = "") -> str:
    if os.getenv(name):
        return os.environ[name]
    env = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(env):
        for line in open(env, encoding="utf-8"):
            k, _, v = line.strip().partition("=")
            if k == name and v:
                return v
    return default


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 900}, locale="en-GB")

        def shot(name: str) -> None:
            path = os.path.join(args.out, name)
            page.screenshot(path=path)
            print("saved", os.path.normpath(path))

        # 10. sign-in
        page.goto(args.url + "/login")
        page.get_by_label("E-mail").fill(setting("ADMIN_EMAIL", "admin@smalltrash.local"))
        page.wait_for_timeout(800)
        shot("10-login.png")
        page.get_by_label("Password").fill(setting("ADMIN_PASSWORD"))
        page.get_by_label("Password").press("Enter")
        page.wait_for_url(re.compile(r"/$"))
        page.wait_for_timeout(1500)

        # 11. my drones
        page.goto(args.url + "/drones")
        page.wait_for_timeout(2500)
        shot("11-my-drones.png")

        # 12. plan + live battery feasibility + schedule option, 13. agenda
        page.goto(args.url + "/")
        page.get_by_text("Load demo zone").click()
        page.get_by_text("Feasible", exact=True).first.wait_for(timeout=20000)
        page.get_by_role("button", name="Plan mission").click()
        page.get_by_text("Estimate").wait_for()
        page.get_by_label("Mission name").fill("Mahdia beach - daily sweep")
        page.get_by_role("button", name="Schedule", exact=True).click()
        page.wait_for_timeout(2500)
        shot("12-plan-feasibility-schedule.png")
        page.get_by_label("Repeat").select_option("daily")
        page.get_by_role("button", name="Schedule mission").click()
        page.wait_for_url(re.compile(r"/agenda$"))
        page.wait_for_timeout(2000)
        shot("13-agenda.png")
        page.get_by_role("button", name=re.compile("^Cancel")).first.click()      # do not leave it booked
        page.wait_for_timeout(1000)

        # 14. drone models + energy calibration, 15. fleet administration
        page.goto(args.url + "/admin/models")
        page.get_by_role("button", name=re.compile("SmallTrash S1")).click()
        page.get_by_text("Energy calibration").scroll_into_view_if_needed()
        page.wait_for_timeout(2000)
        shot("14-admin-models-calibration.png")
        page.goto(args.url + "/admin/drones")
        page.wait_for_timeout(2500)
        shot("15-admin-drones.png")
        if args.only_new:
            browser.close()
            return

        # 1. plan
        page.goto(args.url + "/")
        page.get_by_text("Load demo zone").click()
        page.wait_for_timeout(1500)
        page.get_by_role("button", name="Plan mission").click()
        page.get_by_text("Estimate").wait_for()
        page.get_by_label("Mission name").fill("Mahdia beach - morning scan")
        page.wait_for_timeout(2500)  # satellite tiles
        shot("01-plan-mission.png")

        # 2. send + start, fly
        page.get_by_role("button", name="Send to drone").click()
        page.wait_for_url(re.compile(r"/live/[0-9a-f-]+$"))
        mission_id = page.url.rsplit("/", 1)[1]
        start = page.get_by_role("button", name="Start", exact=True)
        expect(start).to_be_enabled(timeout=30000)
        start.click()
        page.wait_for_timeout(args.fly * 1000)
        shot("02-live-mission.png")

        # 3. kill switch -> offline badge, drone keeps flying
        page.get_by_role("button", name=re.compile("Simulate connection loss")).click()
        page.wait_for_timeout(7000)
        shot("03-connection-lost.png")

        # 4. reconnect -> late detections + amber offline track
        expect(page.get_by_text("ONLINE", exact=True).first).to_be_visible(timeout=90000)
        page.wait_for_timeout(6000)
        shot("04-reconnected-late-data.png")

        # 5. popup of a detection (a late one if any)
        late = page.locator('path.leaflet-interactive[stroke="#f59e0b"]:not([fill="none"])')
        anyd = page.locator('path.leaflet-interactive[stroke="#ffffff"]')
        target = late.first if late.count() else anyd.first
        box = target.bounding_box()
        if box:
            page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            page.wait_for_timeout(2000)
            shot("05-detection-popup.png")
            page.keyboard.press("Escape")

        # 6. heatmap
        page.get_by_role("button", name="Heatmap").click()
        page.wait_for_timeout(1500)
        shot("06-heatmap.png")
        page.get_by_role("button", name="Markers").click()

        # 7. mission done
        expect(page.locator("aside").get_by_text("done", exact=True).first).to_be_visible(timeout=400000)
        page.wait_for_timeout(4000)
        shot("07-mission-done.png")

        # 8. history, 9. detections table
        page.goto(args.url + "/history")
        page.wait_for_timeout(2500)
        shot("08-history.png")
        page.goto(f"{args.url}/detections?mission={mission_id}")
        page.wait_for_timeout(4000)
        shot("09-detections-table.png")
        browser.close()


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"done in {time.time() - t0:.0f} s")
