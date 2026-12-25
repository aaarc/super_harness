"""Validate the local configuration without connecting to the model."""

import sys

from pydantic import ValidationError
from pydantic_settings import SettingsError

from . import Settings


def main() -> int:
    try:
        Settings()
    except ValidationError as exc:
        for error in exc.errors(include_input=False):
            field = ".".join(map(str, error["loc"])).upper()
            print(f"{field}: {error['msg']}", file=sys.stderr)
        return 1
    except SettingsError as exc:
        print(f"Cannot read settings: {exc}", file=sys.stderr)
        return 1
    print("Configuration valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
