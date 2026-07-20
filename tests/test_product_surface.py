from __future__ import annotations

from fastapi.testclient import TestClient

try:
    from . import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # type: ignore  # noqa: F401

from main import create_app


def test_product_home_and_static_assets_are_served() -> None:
    app = create_app()
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "text/html" in home.headers["content-type"]
    for label in ("声纹登记", "单声纹", "单识别", "联合识别", "实时麦克风"):
        assert label in home.text

    script = client.get("/product-assets/app.js")
    stylesheet = client.get("/product-assets/app.css")
    assert script.status_code == 200
    assert stylesheet.status_code == 200
    assert "/avs/audio/v1/realtime" in script.text
    assert "/avs/audio/v1/recognition/identified" in script.text


def test_product_composition_routes_and_version_are_registered() -> None:
    app = create_app()
    route_paths = {route.path for route in app.routes}
    assert app.version == "0.4.0"
    assert "/avs/audio/v1/recognition" in route_paths
    assert "/avs/audio/v1/recognition/identified" in route_paths
    assert "/avs/audio/v1/realtime" in route_paths
    assert "/avs/audio/v1/speaker/enroll" in route_paths
    assert "/docs" in route_paths, "developer Swagger must remain available"
