import os
import re
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest
import requests
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
HEADINGS = {
    "Dashboard": "Weather Operations Dashboard",
    "Rainfall Predictor": "Rainfall Predictor",
    "Scenario Simulator": "Scenario Simulator",
    "Weather Analytics": "Weather Analytics",
    "Profile Comparison": "Profile Comparison",
    "Model Intelligence": "Model Intelligence",
}
SCREENSHOTS = ROOT / "docs/screenshots"


def available_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@contextmanager
def server(command, url, log_path, env=None):
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env={**os.environ, **(env or {})},
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    if requests.get(url, timeout=0.7).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.15)
            else:
                raise AssertionError(
                    f"RainSight server did not start at {url}\n{log_path.read_text(errors='replace')}"
                )
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


@pytest.fixture(scope="module")
def urls(tmp_path_factory):
    logs = tmp_path_factory.mktemp("rainsight-e2e")
    backend_port, vite_port, host_port = [available_port() for _ in range(3)]
    backend, vite, host = (
        f"http://127.0.0.1:{port}" for port in (backend_port, vite_port, host_port)
    )
    env = {"API_BASE_URL": backend, "PYTHONUTF8": "1"}
    with ExitStack() as services:
        services.enter_context(
            server(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "backend.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(backend_port),
                ],
                backend + "/health",
                logs / "api.log",
                env,
            )
        )
        services.enter_context(
            server(
                [
                    "node",
                    "node_modules/vite/bin/vite.js",
                    "preview",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(vite_port),
                    "--strictPort",
                ],
                vite,
                logs / "vite.log",
                env,
            )
        )
        services.enter_context(
            server(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "frontend/app.py",
                    "--server.address",
                    "127.0.0.1",
                    "--server.port",
                    str(host_port),
                    "--server.headless",
                    "true",
                    "--browser.gatherUsageStats",
                    "false",
                    "--server.fileWatcherType",
                    "none",
                ],
                host + "/_stcore/health",
                logs / "host.log",
                env,
            )
        )
        yield {"vite": vite, "host": host, "api": backend}


@pytest.fixture(scope="module")
def browser():
    expect.set_options(timeout=12_000)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=os.getenv("RAIN_BROWSER_CHANNEL") or None, headless=True
        )
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    context = browser.new_context(viewport={"width": 1440, "height": 1000})
    page = context.new_page()
    page.set_default_timeout(12_000)
    yield page
    context.close()


def navigate(view, name, mobile=False):
    if mobile:
        view.get_by_role("button", name="Open navigation").click()
    view.get_by_role("navigation", name="Primary navigation").get_by_role(
        "button", name=re.compile(name)
    ).click()
    expect(view.get_by_role("heading", name=HEADINGS[name], exact=True)).to_be_visible()


def capture(page, name):
    if os.getenv("RAIN_CAPTURE_SCREENSHOTS") == "1":
        SCREENSHOTS.mkdir(parents=True, exist_ok=True)
        page.evaluate(
            "document.fonts.ready.then(() => { document.activeElement.blur(); window.scrollTo(0, 0); })"
        )
        path = SCREENSHOTS / name
        page.screenshot(
            path=path,
            full_page=page.viewport_size["width"] >= 820,
            animations="disabled",
        )


def test_dashboard_predictor_and_gauges(page, urls):
    page.goto(urls["vite"], wait_until="domcontentloaded")
    expect(page).to_have_title(re.compile("RainSight"))
    expect(page.get_by_text("99.80%", exact=True)).to_be_visible()
    expect(page.get_by_text("2,186", exact=True)).to_be_visible()
    expect(page.get_by_text("Review model intelligence")).to_be_visible()
    expect(page.get_by_text("Awaiting input", exact=True)).to_be_visible()
    assert page.request.get(urls["vite"] + "/rainsight-mark.svg").ok
    page.get_by_role("button", name="Run example prediction").click()
    expect(page.get_by_text("Last submitted profile", exact=True).first).to_be_visible()
    capture(page, "01-dashboard.png")
    page.get_by_role("button", name="Open Predictor").click()
    expect(page.get_by_role("heading", name="Rainfall Predictor")).to_be_visible()
    field = page.get_by_role("spinbutton", name="Humidity", exact=True)
    gauge = page.locator(".content :visible > .predictor-grid").get_by_role(
        "img", name=re.compile("^Humidity,")
    )
    needle = gauge.locator(".gauge-needle-svg")
    before = needle.get_attribute("style")
    field.fill("")
    expect(page.get_by_role("button", name="Predict Rainfall")).to_be_disabled()
    expect(field).to_have_attribute("aria-invalid", "true")
    field.fill("96")
    assert needle.get_attribute("style") != before
    expect(gauge).to_have_accessible_name(re.compile("96 %"))
    assert (
        needle.evaluate("(node) => getComputedStyle(node).transitionDuration")
        == "0.35s"
    )
    page.emulate_media(reduced_motion="reduce")
    assert (
        needle.evaluate(
            "(node) => parseFloat(getComputedStyle(node).transitionDuration)"
        )
        < 0.01
    )
    page.emulate_media(reduced_motion="no-preference")
    with page.expect_response(
        lambda response: response.url.endswith("/api/predict")
    ) as submitted:
        page.get_by_role("button", name="Predict Rainfall").click()
    assert submitted.value.json()["submitted_conditions"]["Humidity"] == 96
    expect(page.get_by_role("heading", name="Rain", exact=True)).to_be_visible()
    expect(page.get_by_label("Submitted conditions")).to_contain_text("96 %")
    capture(page, "02-rainfall-predictor.png")
    field.fill("100")
    page.get_by_role("button", name="Predict Rainfall").click()
    expect(page.get_by_text("Outside the observed dataset range.")).to_be_visible()
    page.get_by_role("button", name="Reset", exact=True).click()
    expect(field).to_have_value("86")
    expect(page.get_by_text("No prediction yet")).to_be_visible()


def test_scenarios_and_profile_comparison(page, urls):
    page.goto(urls["vite"])
    navigate(page, "Scenario Simulator")
    page.get_by_role("tab", name=re.compile("Scenario A")).click()
    page.get_by_role("button", name="Copy Baseline").click()
    expect(page.get_by_role("spinbutton", name="Humidity", exact=True)).to_have_value(
        "58"
    )
    page.get_by_role("spinbutton", name="Humidity", exact=True).fill("")
    expect(page.get_by_role("button", name="Run Scenarios")).to_be_disabled()
    page.get_by_role("spinbutton", name="Humidity", exact=True).fill("85")
    page.get_by_role("spinbutton", name="Temperature", exact=True).fill("23")
    page.get_by_role("spinbutton", name="Cloud Cover", exact=True).fill("92")
    with page.expect_response(
        lambda response: response.url.endswith("/api/scenarios")
    ) as submitted:
        page.get_by_role("button", name="Run Scenarios").click()
    result = submitted.value.json()
    assert result["scenario_a"]["submitted_conditions"]["Humidity"] == 85
    expect(
        page.locator(".scenario-bars").get_by_text("Rain estimate", exact=True)
    ).to_have_count(3)
    expect(page.get_by_text("Difference from baseline")).to_be_visible()
    capture(page, "03-scenario-simulator.png")
    navigate(page, "Profile Comparison")
    page.get_by_role("spinbutton", name="Humidity", exact=True).last.fill("")
    expect(page.get_by_role("button", name="Compare Profiles")).to_be_disabled()
    page.get_by_role("spinbutton", name="Humidity", exact=True).last.fill("91")
    with page.expect_response(
        lambda response: response.url.endswith("/api/compare")
    ) as compared:
        page.get_by_role("button", name="Compare Profiles").click()
    assert compared.value.json()["profile_b"]["predicted_label"] == "Rain"
    expect(page.get_by_text("B − A", exact=True)).to_be_visible()
    expect(page.get_by_text("+33", exact=True)).to_be_visible()
    capture(page, "05-profile-comparison.png")
    navigate(page, "Scenario Simulator")
    expect(page.get_by_role("spinbutton", name="Humidity", exact=True)).to_have_value(
        "85"
    )


def test_analytics_filters_tooltip_and_download(page, urls):
    page.goto(urls["vite"])
    navigate(page, "Weather Analytics")
    expect(page.get_by_text("Showing 2,500 observations")).to_be_visible()
    humidity = page.get_by_role("group", name="Humidity observations by band")
    first_band = humidity.locator("[data-tooltip]").first
    first_band.focus()
    expect(first_band).to_be_focused()
    assert "No Rain" in first_band.get_attribute("data-tooltip")
    capture(page, "04-weather-analytics.png")
    page.get_by_role("combobox", name="Rain status").select_option("rain")
    page.get_by_role("spinbutton", name="Humidity min").fill("95")
    with page.expect_response(
        lambda response: "/api/analytics?" in response.url
    ) as filtered:
        page.get_by_role("button", name="Apply Filters").click()
    total = filtered.value.json()["total_observations"]
    assert 0 < total < 314
    expect(page.get_by_text(f"Showing {total} observations")).to_be_visible()
    with page.expect_download() as download:
        page.get_by_role("button", name="Export view").click()
    assert download.value.suggested_filename == "rainsight-analytics.csv"
    assert "Rain rate (%)" in download.value.path().read_text(encoding="utf-8")
    page.get_by_role("spinbutton", name="Pressure min").fill("1100")
    page.get_by_role("button", name="Apply Filters").click()
    expect(page.get_by_text("No matching observations")).to_be_visible()
    expect(page.get_by_role("button", name="Export view")).to_be_disabled()
    page.get_by_role("button", name="Reset filters").click()
    expect(page.get_by_text("Showing 2,500 observations")).to_be_visible()


def test_model_intelligence_uses_real_tree(page, urls):
    page.goto(urls["vite"])
    navigate(page, "Model Intelligence")
    expect(page.get_by_text("99.80%", exact=True)).to_be_visible()
    expect(
        page.get_by_role("table", name=re.compile("Confusion matrix"))
    ).to_contain_text("436")
    expect(page.get_by_text(re.compile("^100 trees · 5 features"))).to_be_visible()
    page.get_by_role("combobox", name="Select estimator").select_option("7")
    expect(page.get_by_text(re.compile("^Tree 8 · depth"))).to_be_visible()
    node = page.get_by_role("button", name=re.compile("^Inspect node")).first
    expect(node).to_be_visible()
    node.click()
    expect(page.get_by_text("Viewing from depth 2.", exact=False)).to_be_visible()
    page.get_by_role("button", name="Previous view").click()
    expect(page.get_by_text("Viewing from depth 0.", exact=False)).to_be_visible()
    capture(page, "06-model-intelligence.png")


def test_offline_loading_malformed_retry_and_cancel(page, urls):
    page.route("**/api/health", lambda route: route.abort())
    page.goto(urls["vite"])
    expect(page.get_by_text("Model unavailable", exact=True).first).to_be_visible()
    expect(page.get_by_text("99.80%", exact=True)).to_have_count(0)
    page.unroute("**/api/health")
    page.get_by_role("button", name="Retry", exact=True).click()
    expect(page.get_by_text("99.80%", exact=True)).to_be_visible()
    navigate(page, "Rainfall Predictor")
    request_url = "**/api/predict"
    held = []
    page.route(request_url, lambda route: held.append(route))
    page.get_by_role("button", name="Predict Rainfall").click()
    expect(page.get_by_text("Evaluating your weather profile…")).to_be_visible()
    assert held
    page.get_by_role("button", name="Reset", exact=True).click()
    held[0].abort()
    expect(page.get_by_text("No prediction yet")).to_be_visible()
    page.unroute(request_url)
    page.route(
        request_url,
        lambda route: route.fulfill(
            status=200,
            headers={
                "Content-Type": "application/json",
                "X-Request-ID": route.request.headers["x-request-id"],
            },
            body='{"unexpected":true}',
        ),
    )
    page.get_by_role("button", name="Predict Rainfall").click()
    expect(
        page.get_by_role("alert").get_by_text(re.compile("unreadable response"))
    ).to_be_visible()
    page.unroute(request_url)
    page.get_by_role("button", name="Retry", exact=True).click()
    expect(page.get_by_role("heading", name="Rain", exact=True)).to_be_visible()


@pytest.mark.parametrize("width", [320, 375, 390, 430, 768, 1024, 1366, 1440, 1920])
def test_responsive_layout(page, urls, width):
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(urls["vite"])
    expect(page.get_by_text("99.80%", exact=True)).to_be_visible()
    if width == 390:
        capture(page, "07-mobile-view.png")
    for name in HEADINGS:
        navigate(page, name, mobile=width <= 820)
        if name == "Weather Analytics":
            expect(page.get_by_text("Showing 2,500 observations")).to_be_visible()
        elif name == "Model Intelligence":
            expect(
                page.get_by_text(re.compile("^100 trees · 5 features"))
            ).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth"), (
            f"Horizontal overflow at {width}px on {name}"
        )
    if width <= 820:
        menu = page.get_by_role("button", name="Open navigation")
        menu.click()
        expect(page.get_by_role("button", name="Close navigation")).to_be_focused()
        page.keyboard.press("Escape")
        expect(menu).to_be_focused()


@pytest.mark.parametrize("width", [390, 1440])
def test_streamlit_bridge_and_scrolling(page, urls, width):
    page.set_viewport_size({"width": width, "height": 800})
    browser_api_requests = []
    page.on(
        "request",
        lambda request: (
            browser_api_requests.append(request.url)
            if "/api/" in request.url or request.url.startswith(urls["api"])
            else None
        ),
    )
    page.goto(urls["host"])
    iframe = page.locator('iframe[title$=".rainsight"]')
    expect(iframe).to_be_visible()
    view = iframe.content_frame
    expect(view.get_by_text("99.80%", exact=True)).to_be_visible()
    assert iframe.evaluate(
        "(element) => Math.abs(element.getBoundingClientRect().height - innerHeight) <= 2"
    )
    assert page.evaluate("document.documentElement.scrollHeight <= innerHeight + 2")
    footer = view.locator("footer")
    footer.scroll_into_view_if_needed()
    expect(footer).to_be_in_viewport()
    navigate(view, "Rainfall Predictor", mobile=width <= 820)
    humidity = view.get_by_role("spinbutton", name="Humidity", exact=True)
    humidity.fill("95")
    view.get_by_role("button", name="Predict Rainfall").click()
    expect(view.get_by_role("heading", name="Rain", exact=True)).to_be_visible()
    expect(humidity).to_have_value("95")
    navigate(view, "Weather Analytics", mobile=width <= 820)
    expect(view.get_by_text("Showing 2,500 observations")).to_be_visible()
    view.get_by_role("combobox", name="Rain status").select_option("no rain")
    view.get_by_role("button", name="Apply Filters").click()
    expect(view.get_by_text("Showing 2,186 observations")).to_be_visible()
    with page.expect_download() as download:
        view.get_by_role("button", name="Export view").click()
    assert download.value.suggested_filename == "rainsight-analytics.csv"
    navigate(view, "Rainfall Predictor", mobile=width <= 820)
    expect(humidity).to_have_value("95")
    assert browser_api_requests == []


@pytest.mark.parametrize(
    ("width", "height"),
    [(width, 680) for width in (320, 375, 390, 430, 768, 1024, 1366, 1440, 1920)]
    + [(1152, 544), (960, 453)],
)
def test_streamlit_workspace_scrollport(page, urls, width, height):
    # The last two viewports reproduce the CSS space at 125% and 150% on 1440×680.
    page.set_viewport_size({"width": width, "height": height})
    page.goto(urls["host"])
    view = page.frame_locator('iframe[title$=".rainsight"]')
    expect(view.get_by_text("99.80%", exact=True)).to_be_visible()
    workspace = view.get_by_role("main")
    workspace.hover(position={"x": 25, "y": 160})
    page.mouse.wheel(0, 580)
    view.locator("main").evaluate(
        "(node) => new Promise((resolve, reject) => {"
        "const expire = setTimeout(() => reject(Error('Wheel did not scroll main')), 2500);"
        "const check = () => node.scrollTop > 0 ? (clearTimeout(expire), resolve()) : requestAnimationFrame(check);"
        "check(); })"
    )
    for name in HEADINGS:
        navigate(view, name, mobile=width <= 820)
        if name == "Weather Analytics":
            expect(view.get_by_text("Showing 2,500 observations")).to_be_visible()
        if name == "Model Intelligence":
            expect(view.get_by_text(re.compile("^100 trees"))).to_be_visible()
        assert workspace.evaluate("(node) => node.scrollTop === 0")
        workspace.focus()
        page.keyboard.press("End")
        expect(view.locator("footer")).to_be_in_viewport()
        assert workspace.evaluate(
            "(node) => node.scrollWidth <= node.clientWidth + 1 && window.scrollY === 0"
        )
        if width in (390, 1440) and os.getenv("RAIN_SCROLL_SCREENSHOTS") == "1":
            output = ROOT / "test-results"
            output.mkdir(exist_ok=True)
            page.screenshot(
                path=output / f"{width}-{name.lower().replace(' ', '-')}.png"
            )


def test_streamlit_request_ids_and_session_isolation(page, browser, urls):
    def open_predictor(tab):
        tab.goto(urls["host"])
        view = tab.frame_locator('iframe[title$=".rainsight"]')
        expect(view.get_by_text("99.80%", exact=True)).to_be_visible()
        navigate(view, "Rainfall Predictor")
        return view

    first = open_predictor(page)
    second_page = browser.new_page(viewport={"width": 1440, "height": 1000})
    try:
        second = open_predictor(second_page)
        field = first.get_by_role("spinbutton", name="Humidity", exact=True)
        field.fill("94")
        first.get_by_role("button", name="Predict Rainfall").click()
        first.get_by_role("button", name="Reset", exact=True).click()
        field.fill("30")
        first.get_by_role("button", name="Predict Rainfall").click()
        second.get_by_role("button", name="Predict Rainfall").click()
        expect(first.get_by_role("heading", name="No Rain", exact=True)).to_be_visible()
        expect(first.get_by_label("Submitted conditions")).to_contain_text("30 %")
        expect(second.get_by_role("heading", name="Rain", exact=True)).to_be_visible()
        expect(second.get_by_label("Submitted conditions")).to_contain_text("86 %")
    finally:
        second_page.context.close()
