"""让 `python -m liverag ...` 可用。"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
