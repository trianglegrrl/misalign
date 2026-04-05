"""SSH helpers and logging for stats collection."""

import subprocess
import sys

__all__ = ["ssh_run"]

SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=accept-new"]


def _log(msg: str) -> None:
    print(f"[generate_stats] {msg}", file=sys.stderr)


def ssh_run(host: str, remote_cmd: str) -> tuple[int, str, str]:
    """Run a command on a remote host via SSH. Returns (returncode, stdout, stderr)."""
    cmd = ["ssh"] + SSH_OPTS + [host, remote_cmd]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return 1, "", "SSH timeout"
    except Exception as exc:  # noqa: BLE001
        return 1, "", str(exc)
