from .api import asr_api
from .api import common_api
from .api import identified_asr_api
from .api import realtime_api
from .api import speaker_api


def init_routes(app):
    # Keep the original HTTP contracts and add product-facing composition APIs.
    app.include_router(asr_api.router)
    app.include_router(common_api.router)
    app.include_router(speaker_api.router)
    app.include_router(identified_asr_api.router)
    app.include_router(realtime_api.router)
