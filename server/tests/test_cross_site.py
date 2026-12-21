"""Another site's page cannot frame the lab, cannot use the lab's API through the
browser, and cannot make the lab connect out (security review 5, P1-1, P1-2, P2-3)."""

import pytest

from modellab.hosts import CONTENT_SECURITY_POLICY, PAGE_HEADER

PAGE = {PAGE_HEADER: "1"}


def _framing_refused(response) -> None:
    assert response.headers["x-frame-options"] == "DENY"
    policy = response.headers["content-security-policy"]
    assert policy == CONTENT_SECURITY_POLICY
    assert "frame-ancestors 'none'" in policy


@pytest.mark.parametrize("path", ["/", "/storage", "/coding-lab.html", "/api/system", "/api/nothing-here", "/v1/models"])
def test_every_response_forbids_framing(lab, path):
    _framing_refused(lab.client.get(path))


def test_refusals_and_static_files_forbid_framing_too(tmp_path):
    from fastapi.testclient import TestClient

    from modellab.app import create_app

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>Model lab</title>")
    (dist / "assets" / "app.js").write_text("export {}")
    with TestClient(create_app(tmp_path / "data", web_dist=dist, allowed_hosts=["testserver"])) as client:
        for response in (client.get("/"), client.get("/assets/app.js"), client.get("/assets/gone.js"),
                         client.get("/api/system", headers={"Host": "evil.example"}),
                         client.get("/api/system", headers={"Origin": "http://evil.example"})):
            _framing_refused(response)


def test_the_policy_allows_nothing_from_elsewhere():
    directives = dict(part.strip().split(" ", 1) for part in CONTENT_SECURITY_POLICY.split(";") if part.strip())
    assert directives["default-src"] == "'self'"
    assert directives["script-src"] == "'self'"
    assert directives["object-src"] == "'none'"
    assert directives["base-uri"] == "'none'"
    assert directives["frame-ancestors"] == "'none'"
    for sources in directives.values():
        assert "http:" not in sources and "https:" not in sources and "*" not in sources
        assert "'unsafe-eval'" not in sources


@pytest.mark.parametrize("site", ["cross-site", "same-site", "CROSS-SITE"])
@pytest.mark.parametrize("path", ["/api/system", "/api/datasets", "/v1/models"])
def test_a_request_from_another_site_is_refused(lab, site, path):
    response = lab.client.get(path, headers={"Sec-Fetch-Site": site})
    assert (response.status_code, response.json()["error"]["code"]) == (403, "cross_site_request")


@pytest.mark.parametrize("site", ["same-origin", "none"])
def test_the_labs_own_pages_and_the_address_bar_pass(lab, site):
    assert lab.client.get("/api/system", headers={"Sec-Fetch-Site": site}).status_code == 200


def test_a_cross_site_post_changes_nothing(lab):
    response = lab.client.post("/api/datasets", json={"name": "Sample"}, headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 403
    assert lab.client.get("/api/datasets").json() == []


def test_a_page_from_another_site_may_still_link_to_the_lab(lab):
    # Following a link opens the lab's page; only the API is closed to other sites.
    assert lab.client.get("/", headers={"Sec-Fetch-Site": "cross-site"}).status_code in (200, 503)


def test_an_image_request_from_another_site_makes_no_hub_lookup(lab, monkeypatch):
    from modellab.datasets import hub

    calls = []
    monkeypatch.setattr(hub, "search", lambda *args: calls.append(args) or {"results": [], "filtered": 0})
    monkeypatch.setattr(hub, "dataset_detail", lambda *args: calls.append(args) or {})
    # What an <img src> on another site sends: a GET with no Origin.
    image = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors", "Sec-Fetch-Dest": "image",
             "Referer": "https://evil.example/"}
    for path in ("/api/hub/datasets?search=poems", "/api/hub/datasets/lab/stories"):
        response = lab.client.get(path, headers=image)
        assert (response.status_code, response.json()["error"]["code"]) == (403, "cross_site_request")
    assert calls == []


@pytest.mark.parametrize("path", ["/api/hub/datasets?search=poems", "/api/hub/datasets/lab/stories",
                                  "/api/outpost-chat/models", "/api/coding-runner/status"])
def test_a_lookup_that_connects_out_needs_the_labs_own_page(lab, monkeypatch, path):
    """An old browser sends no Sec-Fetch-Site; a GET with no Origin and without the
    header only the lab's own script sets (a cross-site page cannot set one without a
    preflight, which the Origin check refuses) connects nowhere."""
    from modellab.datasets import hub
    from modellab.outpost_chat.replay import OutpostChat

    calls = []
    monkeypatch.setattr(hub, "search", lambda *args: calls.append(args) or {"results": [], "filtered": 0})
    monkeypatch.setattr(hub, "dataset_detail", lambda *args: calls.append(args) or {})
    monkeypatch.setattr(OutpostChat, "installed", lambda self: calls.append("ollama") or {"models": []})
    response = lab.client.get(path)
    assert (response.status_code, response.json()["error"]["code"]) == (403, "page_request_required")
    assert calls == []
    allowed = lab.client.get(path, headers=PAGE)
    assert allowed.status_code == 200
    assert len(calls) == (0 if "coding-runner" in path else 1)


def test_an_unexpected_server_error_forbids_framing_too(tmp_path):
    # Starlette renders an unhandled exception outside every added middleware, so the
    # headers are added around the whole stack (`app.create_app`).
    from fastapi.testclient import TestClient

    from modellab.app import create_app

    app = create_app(tmp_path / "data", allowed_hosts=["testserver"])

    @app.get("/api/test-unexpected-failure")
    def failure():
        raise RuntimeError("an unexpected failure")

    app.router.routes.insert(0, app.router.routes.pop())
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/test-unexpected-failure")
    assert response.status_code == 500
    _framing_refused(response)


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_the_machine_api_is_refused_from_another_site_too(tmp_path, monkeypatch, site):
    """With fleet access on, a page on another site cannot reach the machine API through
    the browser either: refused before the signature is looked at (lab-166)."""
    from fastapi.testclient import TestClient

    from conftest import TEST_HOSTS
    from modellab.app import create_app

    monkeypatch.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    with TestClient(create_app(data, allowed_hosts=TEST_HOSTS)) as client:
        for method, path in (("GET", "/api/fleet/peer/v1/status"), ("POST", "/api/fleet/peer/v1/hello")):
            response = client.request(method, path, headers={"Sec-Fetch-Site": site})
            assert (response.status_code, response.json()["error"]["code"]) == (403, "cross_site_request")
            response = client.request(method, path, headers={"Origin": "http://evil.example"})
            assert (response.status_code, response.json()["error"]["code"]) == (403, "bad_origin")
