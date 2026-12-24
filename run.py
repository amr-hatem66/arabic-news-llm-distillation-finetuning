import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import uvicorn
from dotenv import load_dotenv

load_dotenv()

from app.config import HOST, PORT  # noqa: E402

if __name__ == "__main__":
    print(f"Starting Arabic News Intelligence UI & API at http://{HOST}:{PORT}")
    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=False)
