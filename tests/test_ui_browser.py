"""UI A and UI B in a real browser, against the real local server.

Needs ``pip install playwright`` and Google Chrome or ``playwright install chromium``.
Skipped when either is missing. Supabase is replaced by a small double, because
these tests must not sign in to the live project.
"""

import re
import threading

import cv2
import numpy as np
import pytest

from tests.test_server import ROOT, Client, _stop
from replay.server.app import create_server

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect

SUPABASE = """
window.supabase = { createClient() {
  const profile = { id: 'u1', email: 'admin@example.test', full_name: 'Test Admin', role: 'admin', status: 'approved', club_id: null, language: 'en' };
  const query = table => { const q = {
    select: () => q, eq: () => q, order: () => q, update: () => q, insert: () => q,
    limit: () => Promise.resolve({ data: [] }), maybeSingle: () => Promise.resolve({ data: table === 'profiles' ? profile : null }),
    then: resolve => Promise.resolve({ data: table === 'profiles' ? [profile] : [], error: null }).then(resolve) }; return q; };
  let session = null;
  return { from: query, auth: {
    getSession: async () => ({ data: { session } }),
    signInWithPassword: async ({ password }) => password === 'right' ? { data: { user: { id: 'u1' }, session: (session = { user: { id: 'u1' } }) }, error: null } : { data: {}, error: { message: 'Invalid login credentials' } },
    signOut: async () => { session = null; return {}; }, updateUser: async () => ({ error: null }) } };
} };
"""


@pytest.fixture(scope="module")
def chrome():
    with playwright.sync_playwright() as runner:
        for options in ({}, {"channel": "chrome"}):
            try:
                browser = runner.chromium.launch(**options)
                break
            except playwright.Error:
                continue
        else:
            pytest.skip("no Chromium or Chrome for Playwright")
        yield browser
        browser.close()


@pytest.fixture()
def server(tmp_path):
    running = create_server(ROOT, tmp_path / "app", port=0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield running
    _stop(running)


@pytest.fixture()
def api(server):
    return Client(server)


@pytest.fixture()
def visit(chrome, server):
    """Open pages in one browser profile and fail on any script error."""
    context = chrome.new_context(viewport={"width": 1440, "height": 900})
    context.route("**/supabase-js@2", lambda route: route.fulfill(body=SUPABASE, content_type="text/javascript"))
    context.route(re.compile(r"^https?://(?!127\.0\.0\.1|cdn\.jsdelivr)"), lambda route: route.abort())
    problems = []

    def go(path, page=None, size=None):
        if page is None:
            page = context.new_page()
            page.on("pageerror", lambda error: problems.append(str(error)))
        if size:
            page.set_viewport_size({"width": size[0], "height": size[1]})
        page.goto(f"http://127.0.0.1:{server.server_address[1]}{path}")
        return page

    go.context = context
    yield go
    context.close()
    assert not problems


def enter_a(visit):
    page = visit("/ui-a/")
    page.get_by_role("button", name="Continue without an account").click()
    expect(page.locator(".pitch-card canvas")).to_be_visible()
    return page


def enter_b(visit, route="home"):
    page = visit(f"/ui-b/web.html#{route}")
    page.get_by_role("button", name="Continue without an account").click()
    page.locator("body[data-backend=ready]").wait_for()
    if route != "home":
        page.locator(f".wnav nav a[data-page={route}]").click()
    return page


@pytest.fixture()
def clip(tmp_path):
    path = tmp_path / "friendly.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    for index in range(25):
        frame = np.full((180, 320, 3), (40, 140, 40), np.uint8)
        cv2.line(frame, (0, 90), (320, 90 + index), (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


def only_session(api):
    sessions = api("GET", "/api/sessions?status=active")[1]["sessions"]
    assert len(sessions) == 1
    return api("GET", f"/api/sessions/{sessions[0]['id']}")[1]


def test_ui_a_every_screen_opens(visit):
    page = enter_a(visit)
    for route in ("teams", "add-club", "team/u18", "matches", "all-matches", "sessions", "analysis", "more", "alerts",
                  "settings", "audit", "users", "billing", "profile", "help", "review/sample_match"):
        page.goto(page.url.split("#")[0] + f"#{route}")
        expect(page.locator(f"body[data-route={route.split('/')[0]}] .page h1").first).to_be_visible()
        expect(page.get_by_text("This screen could not load")).to_have_count(0)


@pytest.mark.parametrize("size", [(1440, 900), (820, 1180), (390, 844)])
def test_no_sideways_scrolling(visit, size):
    page = enter_a(visit)
    page.set_viewport_size({"width": size[0], "height": size[1]})
    for route in ("home", "teams", "add-club", "team/u18", "matches", "analysis", "more", "settings", "review/sample_match"):
        page.goto(page.url.split("#")[0] + f"#{route}")
        page.locator(f"body[data-route={route.split('/')[0]}] .page h1").first.wait_for()
        assert page.evaluate("document.documentElement.scrollWidth") <= size[0], route
    b = visit("/ui-b/" + ("mobile.html" if size[0] < 900 else "web.html"), size=size)
    b.get_by_role("button", name="Continue without an account").click()
    for route in ("teams", "matches", "analysis", "more", "home"):
        b.locator(f"nav a[data-page={route}], .mtabs a[data-page={route}]").first.click()
        assert b.evaluate("document.documentElement.scrollWidth") <= size[0], route


def test_place_is_kept_after_refresh_and_in_the_other_interface(visit, api):
    a = enter_a(visit)
    a.locator("[data-open]").click()
    expect(a.locator(".rv")).to_be_visible()
    a.locator(".rv [data-event]", has_text="P088 pass").click()
    a.get_by_role("button", name="Third person").click()
    a.get_by_label("Note at").fill("Look up before the pass")
    a.get_by_role("button", name="Add note").click()
    expect(a.locator(".rv-notes")).to_contain_text("Look up before the pass")
    expect(a.locator(".status-session")).to_contain_text("saved")
    saved = only_session(api)["state"]
    assert (saved["timestamp_ms"], saved["camera"]) == (12000, "third")

    a.reload()
    expect(a.locator(".rv-clock")).to_contain_text("12.00 s")
    expect(a.get_by_role("button", name="Third person")).to_have_attribute("aria-pressed", "true")

    b = enter_b(visit, "matches")
    expect(b.locator("[data-comparison-time]")).to_contain_text("12 s")
    expect(b.locator("[data-camera=third]")).to_have_attribute("aria-pressed", "true")
    expect(b.locator(".rv-notes")).to_contain_text("Look up before the pass")
    b.locator("[data-review-time]").last.click()
    expect(b.locator("[data-saved]")).to_contain_text("saved")
    expect(b.locator("[data-comparison-time]")).to_contain_text("0.880 s")

    expect(a.locator(".rv-clock")).to_contain_text("0.88 s")  # the open UI A tab follows
    assert only_session(api)["interface"] == "ui-b"


def test_coach_verdict_is_shared(visit, api):
    a = enter_a(visit)
    a.locator("[data-open]").click()
    expect(a.locator(".rv-reason")).to_contain_text("Chose option 17 of 18")
    a.get_by_role("button", name="Not a mistake").click()
    expect(a.locator(".rv-decision-head")).to_contain_text("Not a mistake")
    b = enter_b(visit, "matches")
    expect(b.locator(".rv-moments [data-event]").first).to_contain_text("Not a mistake")
    flagged = [e for e in api("GET", "/api/matches/sample_match/events")[1]["events"] if e["flagged"]]
    assert flagged[0]["assessment"] == "MISTAKE"  # the pipeline answer is untouched


@pytest.mark.parametrize("interface", ["a", "b"])
def test_upload_shows_real_progress_and_never_claims_analysis(visit, clip, interface):
    page = enter_a(visit) if interface == "a" else enter_b(visit, "matches")
    if interface == "a":
        page.locator(".tabs a[href='#matches']").click()
    page.locator("input[type=file]").set_input_files(clip)
    page.get_by_label("Match name").fill("Friendly")
    page.locator("form select[name=team]").select_option("U18")
    page.locator("form [data-send]").click()
    row = page.locator("[data-match], [data-bk-match]").filter(has_text="Friendly")
    expect(row).to_contain_text("Video only", timeout=60000)
    expect(row).to_contain_text("Player tracking has not been run")
    expect(row).to_contain_text("U18")
    (row.get_by_role("link") if interface == "a" else row.get_by_text("Open in review")).click()
    review = page.locator(".rv-video-only")
    expect(review).to_be_visible()
    expect(review.locator(".rv-moments [data-event]")).to_have_count(0)


def test_wrong_file_is_refused_before_upload(visit, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("not a video")
    page = enter_a(visit)
    page.locator(".tabs a[href='#matches']").click()
    page.locator("input[type=file]").set_input_files(notes)
    expect(page.locator(".form-error")).to_contain_text("Choose a video file")
    expect(page.locator("[data-send]")).to_be_disabled()


def test_teams_are_one_list(visit):
    a = enter_a(visit)
    a.goto(a.url.split("#")[0] + "#add-club")
    a.get_by_label("Club name").fill("Harbour FC")
    a.locator(".check", has_text="First team").click()
    a.locator(".summary .btn").click()
    expect(a.locator(".table")).to_contain_text("Harbour FC U18")
    b = enter_b(visit, "teams")
    expect(b.locator(".club-list")).to_contain_text("Harbour FC U18")
    b.locator("[data-add-club]").click()
    b.get_by_label("Club name").fill("Lagoon SC")
    b.locator(".club-dialog").get_by_role("button", name="Save").click()
    expect(b.locator(".club-list")).to_contain_text("Lagoon SC")
    b.wait_for_timeout(300)
    a.reload()
    expect(a.locator(".table")).to_contain_text("Lagoon SC")
    expect(a.locator(".table")).to_contain_text("Harbour FC U18")


def test_clubs_saved_in_the_browser_before_the_server_are_kept(visit, api):
    a = enter_a(visit)  # seeds the shared list first
    old = {"clubs": [{"id": "club-1", "name": "Old Town FC", "level": "Youth", "players": 12, "color": "g", "activity": {}}], "selectedId": "club-1"}
    seeded = api("GET", "/api/workspace/teams")[1]["value"]["clubs"]
    old["clubs"] = seeded + old["clubs"]
    a.evaluate("value => localStorage.setItem('replay-ui-b-teams-v1', JSON.stringify(value))", old)
    b = enter_b(visit, "teams")
    expect(b.locator(".club-list")).to_contain_text("Old Town FC")
    names = [club["name"] for club in api("GET", "/api/workspace/teams")[1]["value"]["clubs"]]
    assert names.count("Old Town FC") == 1 and len(names) == len(seeded) + 1


def test_filters_use_the_real_episodes(visit, api):
    page = enter_a(visit)
    page.goto(page.url.split("#")[0] + "#analysis")
    rows = page.locator("[data-episodes] tbody tr")
    # the count comes from the run, not from a number written in the test: the
    # positioning list is players only, so it moves when the pipeline's input does
    every = api("GET", "/api/matches/sample_match/positioning?status=MISTAKE")[1]["episodes"]
    expect(rows).to_have_count(len(every))
    page.locator("[data-context]").select_option("LANE_OBSTRUCTION")
    expected = api("GET", "/api/matches/sample_match/positioning?status=MISTAKE&context=LANE_OBSTRUCTION")[1]["episodes"]
    expect(rows).to_have_count(len(expected))
    page.locator("[data-player]").select_option(index=1)
    expect(page.locator("[data-episodes]")).to_contain_text("No episodes match")


def test_sign_in_uses_the_existing_accounts(visit):
    page = visit("/ui-a/")
    page.get_by_label("Email").fill("admin@example.test")
    page.get_by_label("Password").fill("wrong")
    page.get_by_role("button", name="Sign in").click()
    expect(page.locator(".form-error")).to_contain_text("Email or password is wrong")
    page.get_by_label("Password").fill("right")
    page.get_by_role("button", name="Sign in").click()
    expect(page.locator(".pitch-card canvas")).to_be_visible()
    page.goto(page.url.split("#")[0] + "#users")
    expect(page.locator(".rows")).to_contain_text("admin@example.test")


def test_server_going_away_is_reported_and_work_is_kept(visit, api):
    page = enter_a(visit)
    page.locator("[data-open]").click()
    expect(page.locator(".rv")).to_be_visible()
    expect(page.locator(".status-session")).to_contain_text(", saved")
    page.route("**/api/sessions/*", lambda route: route.abort())
    page.locator(".rv [data-event]", has_text="P088 pass").click()
    expect(page.locator(".status-session")).to_contain_text("not saved, retrying")
    page.unroute("**/api/sessions/*")
    expect(page.locator(".status-session")).to_contain_text(", saved", timeout=8000)
    assert only_session(api)["state"]["timestamp_ms"] == 12000


def test_ui_b_still_works_without_the_server(chrome, tmp_path):
    """GitHub Pages publishes viewer/ui-b on its own."""
    import functools
    import http.server

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    static = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT / "viewer/ui-b")))
    threading.Thread(target=static.serve_forever, daemon=True).start()
    page = chrome.new_page(viewport={"width": 1440, "height": 900})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.route("**/supabase-js@2", lambda route: route.abort())
    try:
        page.goto(f"http://127.0.0.1:{static.server_address[1]}/web.html#matches")
        expect(page.locator("[data-play-both]")).to_be_visible()
        expect(page.locator(".bk")).to_have_count(0)
        page.locator("[data-camera=first]").click()
        expect(page.locator("[data-recording-title]")).to_contain_text("First person")
    finally:
        page.close()
        static.shutdown()
        static.server_close()
    assert all("createClient" in error for error in errors), errors


@pytest.mark.parametrize("width", [1440, 1280, 1024])
def test_ui_b_has_one_navigation_bar(visit, width):
    """Same shape, size, type and position for every role and theme. Only colours differ."""
    page = enter_b(visit)
    page.set_viewport_size({"width": width, "height": 900})
    measure = """() => {
      const box = q => { const r = document.querySelector(q).getBoundingClientRect(); return [r.x, r.y, r.width, r.height].map(Math.round); };
      const active = document.querySelector('.wnav nav a.on'), tab = getComputedStyle(active, '::before'), text = getComputedStyle(active);
      const lum = c => { const v = c.match(/[\\d.]+/g).slice(0, 3).map(n => { n /= 255; return n <= .04045 ? n / 12.92 : ((n + .055) / 1.055) ** 2.4; }); return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]; };
      const [a, b] = [lum(tab.backgroundColor), lum(text.color)].sort((x, y) => y - x);
      const nav = document.querySelector('.wnav nav').getBoundingClientRect(), last = document.querySelector('.wnav nav a:last-child').getBoundingClientRect(), right = document.querySelector('.wnav .right').getBoundingClientRect();
      return { shape: { header: box('.site-header'), logo: box('.logo'), home: box('.wnav nav a:first-child'), font: text.font, spacing: text.letterSpacing, tilt: tab.transform, role: box('.role-select').slice(2), avatar: box('.avatar') },
               contrast: (a + .05) / (b + .05), fits: last.right <= right.left && document.documentElement.scrollWidth <= innerWidth };
    }"""
    seen = {}
    for skin in ("figma", "editorial"):
        page.evaluate("name => window.replaySkin.set(name)", skin)
        for theme in ("light", "dark"):
            for role in ("admin", "club", "coach", "player", "support", "maint"):
                page.locator(".role-select").select_option(role)
                if not page.locator(f"body.{theme}").count():
                    page.evaluate("document.activeElement.blur()")
                    page.keyboard.press("t")
                result = page.evaluate(measure)
                assert result["fits"], (skin, theme, role)
                assert result["contrast"] >= 4.5, (skin, theme, role, result["contrast"])
                seen[skin, theme, role] = result["shape"]
    first = next(iter(seen.values()))
    for key, shape in seen.items():
        assert shape == first, key


@pytest.mark.parametrize("size", [(1536, 730), (1920, 950), (1280, 650), (1024, 768)])
def test_ui_b_role_pages_fill_the_window(visit, size):
    """No empty strip under the bar, no narrow column, footer line at the bottom."""
    page = enter_b(visit)
    page.set_viewport_size({"width": size[0], "height": size[1]})
    for role in ("club", "coach", "player", "support", "maint"):
        page.locator(".role-select").select_option(role)
        for tab in page.locator(".wnav nav a").all():
            tab.click()
            box = page.evaluate("""() => { const r = q => { const e = document.querySelector(q); return e && e.getBoundingClientRect(); };
              const first = document.querySelector('#role-stage').firstElementChild.getBoundingClientRect(), foot = r('#role-stage .statusbar'), y = scrollY;
              return { gap: Math.round(first.y + y - r('.site-header').bottom - y), left: first.x, width: Math.round(first.width), foot: foot ? foot.y - first.bottom : 0, wide: document.documentElement.scrollWidth }; }""")
            where = (role, tab.get_attribute("data-page"))
            assert box["gap"] <= 1 and box["left"] == 0 and box["foot"] >= -1, (where, box)
            assert box["width"] >= page.evaluate("document.documentElement.clientWidth") - 1 and box["wide"] <= size[0], (where, box)
        page.locator(".wnav nav a").first.click()


def test_ui_b_address_bar_forgets_the_sign_in_page(visit):
    page = enter_b(visit, "teams")
    assert page.url.endswith("/ui-b/web.html#teams")
    page.reload()
    page.locator("body[data-backend=ready]").wait_for()
    expect(page.locator(".wnav nav a.on")).to_have_text("TEAMS")
