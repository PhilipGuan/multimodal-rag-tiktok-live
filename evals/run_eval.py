#!/usr/bin/env python
"""评测入口（薄封装）：完整实现见 `liverag/evalkit.py`。

用法（在项目根目录执行）：
    python evals/run_eval.py                     # 跑 E1/E2/E3，不启用 LLM 裁判
    python evals/run_eval.py --judge             # 额外做 faithfulness / citation 裁判
    python evals/run_eval.py --limit 5           # 只跑前 5 条（快速冒烟）
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from liverag.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["eval", *sys.argv[1:]]))
