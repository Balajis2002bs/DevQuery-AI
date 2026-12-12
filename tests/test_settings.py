from devquery_ai.config.settings import Settings


def test_default_settings() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_name == "DevQuery AI"
    assert settings.app_env == "development"
    assert settings.api_port == 8000
