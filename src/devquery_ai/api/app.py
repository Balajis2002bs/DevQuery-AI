from fastapi import FastAPI

from devquery_ai.api.routes import router
from devquery_ai.config.logging import configure_logging
from devquery_ai.config.settings import get_settings

settings = get_settings()
configure_logging(settings.log_level)

app = FastAPI(
    title=settings.app_name,
    description="Source-grounded technical documentation assistant",
    version="0.1.0",
)

app.include_router(router)
