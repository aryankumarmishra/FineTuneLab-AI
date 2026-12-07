"""Run against a started live or recorded full-stack service. Optional Chromium binary override."""

import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

url = os.getenv("TEST_URL", "http://127.0.0.1:3000").rstrip("/")
out = Path("docs/screenshots")
out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.getenv("CHROMIUM_PATH") or None, args=["--no-sandbox"]
    )
    page = browser.new_page(
        viewport={"width": 1440, "height": 1000}, reduced_motion="reduce"
    )
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url)
    expect(page.get_by_role("heading", name="Workspace overview")).to_be_visible()
    expect(page.get_by_role("heading", name="Experiment pipeline")).to_be_visible()
    page.screenshot(path=str(out / "overview.png"))
    page.get_by_role("link", name="Dataset Explorer", exact=True).click()
    page.get_by_label("Dataset collection").select_option("expanded")
    expect(page.get_by_text("2540", exact=True)).to_be_visible()
    page.get_by_label("Dataset collection").select_option("smoke")
    page.get_by_role("textbox", name="Search samples").fill("tuple")
    expect(page.locator(".sample").first).to_be_visible()
    page.locator(".sample button").first.click()
    expect(page.locator(".sample-answer")).to_be_visible()
    page.get_by_role("textbox", name="Search samples").fill("zzzz-not-a-sample")
    expect(page.get_by_text("No samples match these filters.")).to_be_visible()
    page.get_by_role("link", name="Training Dashboard", exact=True).click()
    expect(page.get_by_role("heading", name="Loss over training steps")).to_be_visible()
    page.get_by_role("link", name="Evaluation", exact=True).click()
    page.get_by_label("Comparison metric").select_option("9")
    expect(page.get_by_text("No GPU measurement for these CPU runs.")).to_be_visible()
    with page.expect_download() as download:
        page.get_by_role("link", name="CSV", exact=True).click()
    assert download.value.suggested_filename.endswith(".csv")
    page.get_by_role("link", name="Architecture", exact=True).click()
    page.get_by_role("button", name="Cleaning", exact=True).click()
    expect(page.locator(".arch-detail h2")).to_have_text("Cleaning")
    page.get_by_role("link", name="Model Documentation", exact=True).click()
    page.get_by_role("button", name="QLoRA", exact=True).click()
    expect(page.locator(".formula")).to_contain_text("NF4")
    page.get_by_role("link", name="About Project", exact=True).click()
    expect(page.get_by_role("heading", name="Aryan Kumar Mishra")).to_be_visible()
    page.get_by_role("link", name="AI Playground", exact=True).click()
    page.get_by_role("button", name="Recorded results", exact=True).click()
    page.get_by_label("Recorded task").select_option("spaces")
    expect(page.locator(".response .markdown").first).to_be_visible()
    page.get_by_label("Expand base response").click()
    expect(page.get_by_role("dialog")).to_be_visible()
    page.keyboard.press("Escape")
    if os.getenv("TEST_LIVE"):
        page.get_by_role("button", name="Live comparison").click()
        page.get_by_label("Example prompts").select_option(index=1)
        page.get_by_label("Max tokens").fill("8")
        page.get_by_role("button", name="Compare models").click()
        expect(page.get_by_role("status")).to_have_text(
            "Generation finished", timeout=240000
        )
        assert all(
            "tok/s" in t for t in page.locator(".response-foot").all_inner_texts()
        )
        page.get_by_role("button", name="Code editor", exact=True).click()
        expect(page.locator(".monaco-editor").first).to_be_visible(timeout=20000)
        page.get_by_role("button", name="Text editor", exact=True).click()
        page.get_by_role("button", name="Clear", exact=True).click()
        expect(page.get_by_label("Prompt", exact=True)).to_have_value("")
    page.get_by_role("button", name="Switch to light mode").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "light")
    page.get_by_role("button", name="Switch to dark mode").click()
    page.set_viewport_size({"width": 390, "height": 844})
    page.get_by_role("button", name="Toggle navigation").click()
    page.get_by_role("link", name="Overview", exact=True).click()
    expect(page.get_by_role("heading", name="Workspace overview")).to_be_visible()
    expect(page.get_by_role("heading", name="Experiment pipeline")).to_be_visible()
    page.locator(".hero").evaluate(
        "(e) => e.getAnimations({subtree:true}).forEach(a => {if(a.effect?.getTiming().iterations!==Infinity)a.finish()})"
    )
    page.wait_for_timeout(250)
    page.screenshot(path=str(out / "mobile.png"))
    for path in [
        "/",
        "/playground",
        "/dataset",
        "/training",
        "/evaluation",
        "/architecture",
        "/documentation",
        "/about",
    ]:
        page.goto(url + path)
        expect(page.locator("main .panel").first).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
            "Mobile overflow " + path
        )
    assert not errors, errors
    browser.close()
print(
    "Desktop, mobile, navigation, reports, filters, theme, and playground checks passed."
)
