"""
main.py — Prof Annotate launcher shim.

All startup logic lives in `profannotate.app`; this file only exists so
`python main.py` and the Nuitka build entry point keep working.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from profannotate.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
