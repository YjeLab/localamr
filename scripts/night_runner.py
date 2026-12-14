"""Night runner: a watchdog-style persistent job queue executor.

Reads job JSON files from results/queue/pending/, executes them one at a time
(sequential = safe for the 6GB GPU), moves them to done/ or failed/ and keeps
going no matter what. New jobs can be enqueued at any time by dropping JSON
files into pending/. Create results/queue/STOP to shut down cleanly.

Job JSON format:
{
  "id": "01_diag_explore",           # unique, ordering is alphabetical
  "script": "E:\\...\\scripts\\x.py",
  "args": ["--foo", "bar"],          # optional
  "timeout": 14400                    # optional seconds, default 4h
}

Crash recovery: on startup, anything left in running/ is moved back to
pending/ so an interrupted job is re-run from scratch.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QDIR = os.path.join(ROOT, "results", "queue")
PENDING = os.path.join(QDIR, "pending")
RUNNING = os.path.join(QDIR, "running")
DONE = os.path.join(QDIR, "done")
FAILED = os.path.join(QDIR, "failed")
LOGS = os.path.join(QDIR, "logs")
STOP_FILE = os.path.join(QDIR, "STOP")
STATUS_FILE = os.path.join(QDIR, "status.json")

for d in (PENDING, RUNNING, DONE, FAILED, LOGS):
    os.makedirs(d, exist_ok=True)


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(QDIR, "runner.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_status(state: str, job_id: str | None = None) -> None:
    pending = sorted(os.listdir(PENDING))
    try:
        with open(STATUS_FILE, "w", encoding="utf-8") as f:
            json.dump({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "state": state,
                "current_job": job_id,
                "pending": pending,
                "n_done": len(os.listdir(DONE)),
                "n_failed": len(os.listdir(FAILED)),
            }, f, indent=2)
    except OSError:
        pass


def recover_interrupted() -> None:
    for fn in sorted(os.listdir(RUNNING)):
        if fn.endswith(".json"):
            shutil.move(os.path.join(RUNNING, fn), os.path.join(PENDING, fn))
            log(f"recovered interrupted job {fn} back to pending")


def next_job() -> str | None:
    files = sorted(f for f in os.listdir(PENDING) if f.endswith(".json"))
    return files[0] if files else None


def run_job(path: str) -> None:
    try:
        with open(path, encoding="utf-8") as f:
            job = json.load(f)
    except Exception:
        shutil.move(path, os.path.join(FAILED, os.path.basename(path)))
        log(f"FAILED to parse job file {os.path.basename(path)}: {traceback.format_exc(limit=1)}")
        return
    try:
        jid = job["id"]
        script = job["script"]
        args = job.get("args", [])
    except (KeyError, TypeError):
        shutil.move(path, os.path.join(FAILED, os.path.basename(path)))
        log(f"FAILED malformed job file {os.path.basename(path)}: missing id/script keys")
        return
    timeout = job.get("timeout", 4 * 3600)
    log_path = os.path.join(LOGS, f"{jid}.log")
    cmd = [sys.executable, script, *args]
    log(f"START {jid}: {' '.join(cmd)}")
    write_status("running", jid)
    t0 = time.time()
    try:
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd, stdout=lf, stderr=subprocess.STDOUT,
                cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"},
            )
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                rc = -9
                log(f"TIMEOUT {jid} after {timeout}s, killed")
        dt = time.time() - t0
        if rc == 0:
            shutil.move(path, os.path.join(DONE, os.path.basename(path)))
            log(f"DONE {jid} in {dt/60:.1f} min")
        else:
            shutil.move(path, os.path.join(FAILED, os.path.basename(path)))
            log(f"FAILED {jid} rc={rc} in {dt/60:.1f} min (see {log_path})")
    except Exception:
        shutil.move(path, os.path.join(FAILED, os.path.basename(path)))
        log(f"ERROR {jid}: {traceback.format_exc()}")
    write_status("idle")


def main() -> None:
    lock = os.path.join(QDIR, "runner.lock")
    if os.path.exists(lock):
        try:
            with open(lock) as f:
                old_pid = int(f.read().strip())
            os.kill(old_pid, 0)
            print(f"another runner already alive (pid {old_pid}), exiting", flush=True)
            return
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            pass
    with open(lock, "w") as f:
        f.write(str(os.getpid()))
    log(f"night_runner starting, python={sys.executable}, pid={os.getpid()}")
    recover_interrupted()
    while True:
        if os.path.exists(STOP_FILE):
            log("STOP file found, exiting")
            break
        try:
            fn = next_job()
            if fn is None:
                write_status("idle")
                time.sleep(15)
                continue
            src = os.path.join(PENDING, fn)
            dst = os.path.join(RUNNING, fn)
            try:
                shutil.move(src, dst)
            except OSError:
                time.sleep(5)
                continue
            run_job(dst)
        except Exception:
            log(f"runner loop error: {traceback.format_exc()}")
            time.sleep(30)
    write_status("stopped")


if __name__ == "__main__":
    main()
