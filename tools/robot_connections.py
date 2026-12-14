"""Check locally owned connections before granting a second hardware controller access."""
import subprocess
from pathlib import Path

import yaml


def connected_peers():
    rows = subprocess.check_output(["ss", "-Htn"], text=True, timeout=3).splitlines()
    closing = {"FIN-WAIT-1", "FIN-WAIT-2", "TIME-WAIT", "LAST-ACK", "CLOSING"}
    return {fields[4] for row in rows if len(fields := row.split()) >= 5 and fields[0] not in closing}


def require_free_arms():
    config = Path(__file__).resolve().parents[1] / "config/robots.local.yaml"
    arms = yaml.safe_load(config.read_text())["xarm"]
    peers = connected_peers()
    for side, address in arms.items():
        if f"{address}:502" in peers:
            raise SystemExit(f"{side} xArm is connected to another process. Stop that run locally before teleoperation.")


if __name__ == "__main__":
    require_free_arms()
