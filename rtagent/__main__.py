"""``python -m rtagent`` - start the server with settings from RTA_* env vars."""
import uvicorn

from .config import Settings


def main() -> None:
    s = Settings.from_env()
    uvicorn.run("rtagent.server:app", host=s.host, port=s.port, ws="websockets",
                ws_per_message_deflate=False, ws_max_size=4 * 1024 * 1024,
                log_level=s.log_level.lower())


if __name__ == "__main__":
    main()
