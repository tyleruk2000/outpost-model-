"""`python -m modellab`: serve the lab on 127.0.0.1:8321."""

import uvicorn

from modellab.app import create_app
from modellab.config import HOST, PORT, default_data_dir


def main() -> None:
    uvicorn.run(create_app(default_data_dir()), host=HOST, port=PORT)


if __name__ == "__main__":
    main()
