"""Explicit checkpoint-A PR operations; never creates issues, comments or merges."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import urllib.error
import urllib.parse
import urllib.request

SUB = Path(__file__).resolve().parents[1]
REPOSITORY = "kongwoang/Intro2DS"
BRANCH = "sub/05-bindclip"


def request(path, method="GET", body=None):
    credentials = subprocess.run(["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n", capture_output=True, text=True,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), timeout=30, check=True)
    values = dict(line.split("=", 1) for line in credentials.stdout.splitlines() if "=" in line)
    headers = {"User-Agent": "BindCLIP-checkpoint-A", "Accept": "application/vnd.github+json",
               "Authorization": "Bearer " + values["password"]}
    data = json.dumps(body).encode() if body is not None else None
    query = urllib.request.Request("https://api.github.com" + path, method=method, data=data, headers=headers)
    try:
        with urllib.request.urlopen(query, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        payload = json.loads(error.read())
        raise RuntimeError(f"GitHub HTTP {error.code}: {payload.get('message')}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "create", "checks"))
    parser.add_argument("--pr", type=int)
    options = parser.parse_args()
    base = "/repos/" + REPOSITORY
    if options.action == "inspect":
        user, repository = request("/user"), request(base)
        pulls = request(base + "/pulls?state=all&head=" + urllib.parse.quote("kongwoang:" + BRANCH, safe=""))
        print(json.dumps({"login": user["login"], "permissions": repository.get("permissions"),
            "pulls": [{key: p.get(key) for key in ("number", "state", "html_url", "merged_at", "draft")} for p in pulls]}, indent=2))
    elif options.action == "create":
        pulls = request(base + "/pulls?state=open&head=" + urllib.parse.quote("kongwoang:" + BRANCH, safe=""))
        if pulls:
            value = pulls[0]
            print("Existing PR:", value["html_url"])
        else:
            text = (SUB / "preflight/PR_CHECKPOINT_A_DRAFT.md").read_text(encoding="utf-8")
            title, body = text.split("\n", 1)
            value = request(base + "/pulls", method="POST", body={"title": title.removeprefix("# "),
                "body": body.strip(), "head": BRANCH, "base": "main", "draft": False})
            print("Created PR:", value["html_url"])
        (SUB / "preflight/checkpoint-a-pr.json").write_text(json.dumps({key: value.get(key) for key in
            ("number", "html_url", "state", "draft", "created_at")}, indent=2) + "\n")
    else:
        if not options.pr:
            parser.error("checks requires --pr")
        pull = request(base + f"/pulls/{options.pr}")
        head = pull["head"]["sha"]
        runs = request(base + "/commits/" + head + "/check-runs")["check_runs"]
        workflow_runs = request(base + "/actions/runs?head_sha=" + head)["workflow_runs"]
        print(json.dumps({"pr": pull["html_url"], "head": head, "merged": pull["merged"],
            "checks": [{key: row.get(key) for key in ("name", "status", "conclusion", "details_url")} for row in runs],
            "workflow_runs": [{key: row.get(key) for key in ("id", "name", "status", "conclusion", "html_url")} for row in workflow_runs]}, indent=2))


if __name__ == "__main__":
    main()
