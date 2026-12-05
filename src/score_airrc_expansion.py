"""Replay the fixed AirRC scorer on the three prepared anatomy controls."""
import os
from pathlib import Path

from src import validate_airrc as airrc
from src.target_cycle import read


def main():
    raw = airrc.RAW
    plans = read(Path("reports/anatomy-expansion/airrc-plan.local.json"))
    for number in range(1, len(plans)+1):
        case = f"case-{number:02}"
        airrc.OUT = Path("reports/selective-branch/airrc") / case
        airrc.OUT.mkdir(parents=True, exist_ok=True)
        if (airrc.OUT / "result.json").exists():
            continue
        airrc.RAW = raw / "expansion" / case
        # Use the original downloaded data without copying large files.
        for part in raw.glob("labelsTr.z*"):
            dest = airrc.RAW / part.name
            if not dest.exists():
                os.link(part, dest)
        if not (airrc.RAW / "pilot-ct").exists():
            (airrc.RAW / "pilot-ct").mkdir()
        for dcm in (airrc.RAW / "ct").glob("*.dcm"):
            dest = airrc.RAW / "pilot-ct" / dcm.name
            if not dest.exists():
                os.link(dcm, dest)
        from src.target_cycle import save
        save(airrc.OUT / "plan.local.json", plans[number-1])
        airrc.score()


if __name__ == "__main__":
    main()
