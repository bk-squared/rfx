"""Use the original run creation time so retries and late shards choose the same wheels."""

import json
import os
import time
from datetime import datetime, timedelta, timezone
from urllib.request import urlopen

FIRST_NEWEST = datetime(2027, 1, 4, 6, tzinfo=timezone.utc)


def mode() -> str:
    event = os.environ["GITHUB_EVENT_NAME"]
    if event == "workflow_dispatch":
        return "newest"
    if event != "schedule":
        raise ValueError(f"Unexpected workflow event: {event}")
    api = os.environ["GITHUB_API_URL"]
    repo = os.environ["GITHUB_REPOSITORY"]
    run = os.environ["GITHUB_RUN_ID"]
    for attempt in range(3):
        try:
            with urlopen(f"{api}/repos/{repo}/actions/runs/{run}", timeout=20) as response:
                created = datetime.fromisoformat(json.load(response)["created_at"])
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    weeks = (created - FIRST_NEWEST) // timedelta(weeks=1)
    return "newest" if weeks % 2 == 0 else "supported"


if __name__ == "__main__":
    print(f"mode={mode()}")
