import uvicorn
from src.api import app
from src.config import get_settings

def main() -> None:
    # Entrypoint for launching the FastAPI server
    settings = get_settings()
    uvicorn.run(
        "src.api:app" if settings.debug_mode else app,
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug_mode,
        log_level=settings.log_level.lower(),
    )

if __name__ == "__main__":
    main()
