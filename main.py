import json
import os
from pathlib import Path

from classifier import classify_series


def main() -> None:
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    for in_path in sorted(input_dir.glob("*.in")):
        with in_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset_time = classify_series(data["timestamps"], data["values"])
        out_path = output_dir / f"{in_path.stem}.out"
        with out_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset_time}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
