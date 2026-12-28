from fastapi.testclient import TestClient

from operations.main import create_app


def test_no_business_data_and_no_fine_tuning_in_capabilities(store):
    with TestClient(create_app(store=store)) as client:
        capabilities = client.get("/api/capabilities").json()
        assert capabilities["business"] == "not_connected"
        assert capabilities["data_status"] == "not_imported"
        assert capabilities["business_writes_enabled"] is False
        assert capabilities["model_parse_enabled"] is False
        assert capabilities["fine_tuning"] == "deferred"
        assert client.get("/health/ready").json()["scope"] == "generic_platform_only"
