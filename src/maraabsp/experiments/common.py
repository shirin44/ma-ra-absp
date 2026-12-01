import json
import pathlib
import subprocess

import yaml


def load_cfg(path="configs/default.yaml"):
    return yaml.safe_load(open(path))


def load_data(name):
    return [json.loads(l) for l in open(f"data/{name}.jsonl")]


def write_jsonl(path, rows):
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def git_rev():
    def run(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "HEAD") + (" (uncommitted changes)" if run("status", "--porcelain", "--", ".", ":(exclude)results") else "")
