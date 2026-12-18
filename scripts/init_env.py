"""Create a local .env without overwriting an existing configuration."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def initialize(root=ROOT):
    template = (root / "example.env").read_bytes()
    try:
        with open(root / ".env", "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            stream.write(template)
    except FileExistsError:
        return False
    return True


if __name__ == "__main__":
    if initialize():
        print("Created .env. Set API_KEY, API_BASE and MODEL_NAME before starting the agent.")
    else:
        print("Keeping the existing .env.")
