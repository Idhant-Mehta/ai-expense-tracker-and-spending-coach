"""Exercise the presentation flow in a real browser against a running container."""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    screenshots = Path("screenshots")
    screenshots.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.goto("http://127.0.0.1:8501")
        expect(page.get_by_role("heading", name="Spending overview")).to_be_visible(timeout=60000)
        expect(page.get_by_text("Spending by category", exact=True)).to_be_visible()
        expect(page.get_by_role("tabpanel", name="Overview").get_by_role("img").first).to_be_visible(timeout=30000)
        page.screenshot(path=screenshots / "overview-desktop.png")
        page.get_by_role("tab", name="Transaction ledger").click()
        search = page.get_by_role("textbox", name="Find a transaction")
        search.fill("swiggy")
        search.press("Enter")
        expect(page.get_by_text("2 matching transactions", exact=False)).to_be_visible()
        page.get_by_role("tab", name="Spending coach").click()
        budget = page.get_by_role("spinbutton", name="Spending limit", exact=False)
        budget.fill("35000")
        budget.press("Enter")
        expect(page.get_by_text("remaining ·", exact=False)).to_be_visible()
        page.screenshot(path=screenshots / "spending-coach.png")
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True)
        mobile.goto("http://127.0.0.1:8501")
        expect(mobile.get_by_role("heading", name="Spending overview")).to_be_visible(timeout=60000)
        assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        mobile.screenshot(path=screenshots / "overview-mobile.png", full_page=True)
        browser.close()


if __name__ == "__main__":
    main()
