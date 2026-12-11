from datetime import datetime, timezone
from pathlib import Path
import re


def output_argument(parser, filename):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parser.add_argument(
        "--output", type=Path,
        default=Path("evaluation/local_runs") / stamp / filename,
        help="New output file. An existing file is never overwritten.",
    )


def output_path(parser, args):
    output = args.output
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def matching_rank(results, required):
    remaining = {
        re.compile(rf"(?<![\d.]){re.escape(str(value))}(?![\d.])")
        for value in required
    }
    for rank, document in enumerate(results, 1):
        text = document["text"].replace(",", "")
        remaining = {pattern for pattern in remaining if not pattern.search(text)}
        if not remaining:
            return rank
    return 0
