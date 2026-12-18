import sys
from playwright.sync_api import sync_playwright

URL = "https://home-credit-risk-sagar.streamlit.app/"
WAKE_TEXT = "Yes, get this app back up!"
APP_TEXT = "Credit Default Risk Lab"


def app_is_up(page):
    # Streamlit Community Cloud renders the app inside an iframe
    return any(f.get_by_text(APP_TEXT).count() > 0 for f in page.frames)


with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, timeout=90_000)
    page.wait_for_timeout(8_000)

    button = page.get_by_text(WAKE_TEXT)
    if button.count() > 0 and button.first.is_visible():
        print("App was asleep: clicking the wake-up button")
        button.first.click()

    for _ in range(36):  # wait up to 3 minutes
        if app_is_up(page):
            print("App is up")
            browser.close()
            sys.exit(0)
        page.wait_for_timeout(5_000)

    page.screenshot(path="failure.png", full_page=True)
    browser.close()
    sys.exit("App did not come up within 3 minutes")
