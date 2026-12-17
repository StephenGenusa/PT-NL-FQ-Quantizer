"""Run the pi agent on Harbor tasks (harness-hub/scale800-harbor) against a local llama-server, logging every model
call through calibgen/proxy.py. Agent containers sit on an internal Docker network: they reach only the proxy.

  run_tasks.py fetch --out tasks.jsonl            # task names, images and instructions from the dataset
  run_tasks.py run --tasks tasks.jsonl --logs DIR --upstream http://172.17.0.1:8080 --workers 2 --limit 200

Results append to DIR/done.jsonl; a rerun skips finished tasks. --limit takes an equal share of each repository; the
run goes repository by repository (task images share a per-repository base) and removes task images when / runs low.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import shutil
import subprocess
import time
import tomllib
import urllib.request
from collections import defaultdict
from pathlib import Path

DATASET = "harness-hub/scale800-harbor"
NET = "nariq-int"
PROXY = "nariq-proxy"
PROXY_IMAGE = "python:3.12-slim"
NODE_BIN = "/opt/agents/nvm/versions/node/*/bin"
HERE = Path(__file__).resolve().parent


def sh(*args, check=True, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), check=check, text=True, capture_output=True, **kw)


def fetch(out: Path, revision: str = "main"):
    api = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{DATASET}/revision/{revision}"))
    names = sorted({s["rfilename"].split("/")[1] for s in api["siblings"] if s["rfilename"].startswith("tasks/")})
    sha = api["sha"]
    base = f"https://huggingface.co/datasets/{DATASET}/resolve/{sha}/tasks"
    with out.open("w") as f:
        for i, n in enumerate(names):
            toml = tomllib.loads(urllib.request.urlopen(f"{base}/{n}/task.toml").read().decode())
            instr = urllib.request.urlopen(f"{base}/{n}/instruction.md").read().decode()
            f.write(json.dumps({"name": n, "image": toml["environment"]["docker_image"], "instruction": instr,
                                "timeout": toml.get("agent", {}).get("timeout_sec", 1800), "revision": sha}) + "\n")
            print(f"{i + 1}/{len(names)} {n}", flush=True)


def repo_of(name: str) -> str:
    return name.split(".")[0]


def setup(logs: Path, upstream: str):
    (logs / "sessions").mkdir(parents=True, exist_ok=True)
    if sh("docker", "network", "inspect", NET, check=False).returncode:
        sh("docker", "network", "create", "--internal", NET)
    sh("docker", "rm", "-f", PROXY, check=False)
    sh("docker", "run", "-d", "--name", PROXY, "--add-host", "host.docker.internal:host-gateway",
       "-v", f"{HERE / 'proxy.py'}:/proxy.py:ro", "-v", f"{logs.resolve()}:/logs",
       "-e", f"UPSTREAM={upstream}", "-e", "LOG_DIR=/logs", "--user", f"{_uid()}",
       PROXY_IMAGE, "python", "/proxy.py", "8000")
    sh("docker", "network", "connect", NET, PROXY)


def _uid() -> str:
    import os
    return f"{os.getuid()}:{os.getgid()}"


MODELS_JSON = {"providers": {"local": {"baseUrl": f"http://{PROXY}:8000/v1", "api": "openai-completions",
                                       "apiKey": "SESSION", "models": [{"id": "qwen3.8-pi"}]}}}


def run_task(t: dict, logs: Path) -> dict:
    session = hashlib.sha1(t["name"].encode()).hexdigest()[:16]
    cname = f"nariq-t-{session}"
    start = time.time()
    sh("docker", "rm", "-f", cname, check=False)
    sh("docker", "run", "-d", "--name", cname, "--network", NET, "--cpus", "1", "--memory", "2g",
       "--entrypoint", "sleep", t["image"], "infinity")
    try:
        cfg = json.dumps(MODELS_JSON).replace("SESSION", session)
        sh("docker", "exec", "-i", cname, "bash", "-c", f"mkdir -p /root/.pi/agent && cat > /root/.pi/agent/models.json",
           input=cfg)
        sh("docker", "exec", "-i", cname, "bash", "-c", "cat > /tmp/instruction.md", input=t["instruction"])
        cmd = (f"export PATH=$(echo {NODE_BIN}):$PATH; cd /testbed && "
               f"timeout {int(t['timeout'])} pi --provider local --model qwen3.8-pi --thinking off --offline "
               f"--print \"$(cat /tmp/instruction.md)\" > /tmp/pi.out 2>&1; echo $?")
        r = sh("docker", "exec", cname, "bash", "-c", cmd, check=False)
        rc = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else str(r.returncode)
        tail = sh("docker", "exec", cname, "bash", "-c", "tail -c 2000 /tmp/pi.out", check=False).stdout
    finally:
        sh("docker", "rm", "-f", cname, check=False)
    return {"name": t["name"], "session": session, "rc": rc, "seconds": round(time.time() - start),
            "calls": _count(logs / "sessions" / f"{session}.jsonl"), "tail": tail[-500:]}


def _count(p: Path) -> int:
    return sum(1 for _ in p.open()) if p.exists() else 0


def run(tasks_path: Path, logs: Path, upstream: str, workers: int, limit: int | None, min_free_gb: float):
    logs.mkdir(parents=True, exist_ok=True)
    done_path = logs / "done.jsonl"
    done = {json.loads(l)["name"] for l in done_path.open()} if done_path.exists() else set()
    tasks = [json.loads(l) for l in tasks_path.open()]
    by_repo = defaultdict(list)
    for t in tasks:
        by_repo[repo_of(t["name"])].append(t)
    per_repo = None if limit is None else -(-limit // len(by_repo))
    order = [t for r in sorted(by_repo) for t in by_repo[r][:per_repo] if t["name"] not in done]
    print(f"{len(done)} done, {len(order)} to run", flush=True)
    setup(logs, upstream)
    with cf.ThreadPoolExecutor(workers) as pool, done_path.open("a") as out:
        futs = {}
        for t in order:
            if shutil.disk_usage("/").free < min_free_gb * 2 ** 30:
                remove_task_images()  # images still used by running containers stay
            futs[pool.submit(run_task, t, logs)] = t
            if len(futs) >= workers:
                fin, _ = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
                for f in fin:
                    _record(f, futs.pop(f), out)
        for f in cf.as_completed(list(futs)):
            _record(f, futs.pop(f), out)


def remove_task_images():
    """Remove the task images this runner pulled (never other images on the machine)."""
    repo = "ghcr.io/younesbelkada/scale800"
    ids = sh("docker", "images", repo, "--format", "{{.Repository}}:{{.Tag}}", check=False).stdout.split()
    for ref in ids:
        sh("docker", "rmi", ref, check=False)


def _record(f, t, out):
    try:
        res = f.result()
    except Exception as e:  # noqa: BLE001 - one broken task must not stop the run
        res = {"name": t["name"], "error": repr(e)[:500]}
    out.write(json.dumps(res) + "\n")
    out.flush()
    print(json.dumps({k: res.get(k) for k in ("name", "rc", "seconds", "calls", "error")}), flush=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--tasks", type=Path, required=True)
    r.add_argument("--logs", type=Path, required=True)
    r.add_argument("--upstream", default="http://host.docker.internal:8080")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--limit", type=int)
    r.add_argument("--min-free-gb", type=float, default=15)
    return ap


def main():
    a = parser().parse_args()
    if a.cmd == "fetch":
        fetch(a.out)
    else:
        run(a.tasks, a.logs, a.upstream, a.workers, a.limit, a.min_free_gb)


if __name__ == "__main__":
    main()
