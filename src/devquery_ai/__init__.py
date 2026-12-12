import uvicorn

from devquery_ai.config.settings import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "devquery_ai.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.app_env == "development",
    )
