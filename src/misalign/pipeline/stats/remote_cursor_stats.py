"""Remote script for collecting Cursor conversation stats.

This script is sent to a remote host via SSH to extract Cursor IDE
conversation and message counts from workspace storage databases.
"""

import glob
import json
import os
import sqlite3


def main() -> None:
    path = os.path.expanduser(
        "~/Library/Application Support/Cursor/User/workspaceStorage"
    )
    dbs = glob.glob(path + "/*/state.vscdb")
    full_convos = 0
    header_convos = 0
    total_msgs = 0
    total_bytes = 0

    for db in dbs:
        try:
            total_bytes += os.path.getsize(db)
            con = sqlite3.connect(db)
            cur = con.cursor()
            for key in [
                "composer.composerData",
                "workbench.panel.aichat.view.aichat.chatdata",
            ]:
                cur.execute("SELECT value FROM ItemTable WHERE key=?", (key,))
                row = cur.fetchone()
                if not row:
                    continue
                try:
                    data = json.loads(row[0])
                except (json.JSONDecodeError, TypeError):
                    continue
                if key == "composer.composerData":
                    full_convos += len(data.get("allComposers", []))
                    for c in data.get("allComposers", []):
                        total_msgs += len(c.get("conversation", []))
                elif key == "workbench.panel.aichat.view.aichat.chatdata":
                    tabs = data.get("tabs", [])
                    header_convos += len(tabs)
                    for t in tabs:
                        total_msgs += len(t.get("bubbles", []))
            con.close()
        except (sqlite3.Error, OSError) as exc:
            import sys
            print(f"WARNING: skipping {db}: {exc}", file=sys.stderr)

    size_mb = round(total_bytes / (1024 * 1024), 2)
    print(full_convos, header_convos, total_msgs, size_mb)


if __name__ == "__main__":
    main()
