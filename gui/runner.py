"""
Safe Process & Execution Manager for GUI Experiment Runner.

Executes:
- run_r0_baseline.py
- run_r1_baseline.py
- run_r2_baseline.py
- run_r3_baseline.py

Ensures:
- Non-blocking asynchronous execution using threading.
- Thread-safe Mutex lock preventing concurrent duplicate runs.
- Real-time capturing and streaming of stdout and stderr.
- Local log persistence and persistent execution history.
- Protection against arbitrary command injection.
"""

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "results" / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = LOGS_DIR / "execution_history.json"

ALLOWED_EXPERIMENTS = {
    "r0": {
        "name": "R0: Random-Split Baseline",
        "script": "run_r0_baseline.py",
    },
    "r1": {
        "name": "R1: Source-Disjoint Baseline",
        "script": "run_r1_baseline.py",
    },
    "r2": {
        "name": "R2: Event-Disjoint Baseline",
        "script": "run_r2_baseline.py",
    },
    "r3": {
        "name": "R3: Temporal Forward-Chaining Baseline",
        "script": "run_r3_baseline.py",
    },
}


class ExperimentRunnerManager:
    """Thread-safe background process manager for experiment executions."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active_experiment: Optional[str] = None
        self._active_thread: Optional[threading.Thread] = None
        self._active_process: Optional[subprocess.Popen] = None
        self._log_buffers: Dict[str, List[str]] = {k: [] for k in ALLOWED_EXPERIMENTS}
        self._experiment_status: Dict[str, str] = {k: "IDLE" for k in ALLOWED_EXPERIMENTS}
        self._start_times: Dict[str, float] = {}

    def is_running(self, exp_id: Optional[str] = None) -> bool:
        with self._lock:
            if exp_id is None:
                return self._active_experiment is not None
            return self._active_experiment == exp_id

    def get_status(self, exp_id: str) -> Dict[str, Any]:
        with self._lock:
            status = self._experiment_status.get(exp_id, "IDLE")
            is_active = (self._active_experiment == exp_id)
            buffer = self._log_buffers.get(exp_id, [])
            recent_logs = "".join(buffer[-200:]) if buffer else ""
            return {
                "experiment_id": exp_id,
                "status": status,
                "is_active": is_active,
                "active_job": self._active_experiment,
                "log_preview": recent_logs,
            }

    def get_all_statuses(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active_job": self._active_experiment,
                "statuses": dict(self._experiment_status),
            }

    def start_experiment(self, exp_id: str) -> Tuple[bool, str]:
        """
        Launches an experiment runner script asynchronously in a background worker thread.
        """
        if exp_id not in ALLOWED_EXPERIMENTS:
            return False, f"Invalid experiment ID '{exp_id}'. Must be one of {list(ALLOWED_EXPERIMENTS.keys())}."

        with self._lock:
            if self._active_experiment is not None:
                return False, f"Cannot start '{exp_id}': Job '{self._active_experiment}' is currently running."

            self._active_experiment = exp_id
            self._experiment_status[exp_id] = "RUNNING"
            self._log_buffers[exp_id] = []
            self._start_times[exp_id] = time.time()

        # Launch worker thread
        thread = threading.Thread(target=self._run_process_worker, args=(exp_id,), daemon=True)
        self._active_thread = thread
        thread.start()

        return True, f"Started execution of '{ALLOWED_EXPERIMENTS[exp_id]['name']}'."

    def _run_process_worker(self, exp_id: str):
        script_name = ALLOWED_EXPERIMENTS[exp_id]["script"]
        script_path = PROJECT_ROOT / script_name

        if not script_path.exists():
            error_msg = f"[ERROR] Script not found: {script_path}\n"
            with self._lock:
                self._log_buffers[exp_id].append(error_msg)
                self._experiment_status[exp_id] = "FAILED"
                self._active_experiment = None
            return

        start_dt = datetime.now(timezone.utc)
        timestamp_str = start_dt.strftime("%Y%m%d_%H%M%S")
        log_filename = f"{exp_id}_{timestamp_str}.log"
        log_file_path = LOGS_DIR / log_filename

        # Python interpreter path
        py_exe = sys.executable
        alt_py = Path(r"C:\Users\Hp\AppData\Local\Python\pythoncore-3.14-64\python.exe")
        if alt_py.exists():
            py_exe = str(alt_py)

        cmd = [py_exe, "-u", str(script_path)]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(PROJECT_ROOT)

        log_lines = []
        header = (
            f"================================================================================\n"
            f" GUI RUNNER: Starting {ALLOWED_EXPERIMENTS[exp_id]['name']}\n"
            f" Script: {script_path.name} | Timestamp: {start_dt.isoformat()}\n"
            f" Command: {' '.join(cmd)}\n"
            f"================================================================================\n\n"
        )
        log_lines.append(header)
        with self._lock:
            self._log_buffers[exp_id].append(header)

        return_code = -1
        try:
            process = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
                env=env,
            )
            self._active_process = process

            for line in process.stdout:
                log_lines.append(line)
                with self._lock:
                    self._log_buffers[exp_id].append(line)

            process.wait()
            return_code = process.returncode

        except Exception as e:
            err_msg = f"\n[CRITICAL RUNNER EXCEPTION]: {str(e)}\n"
            log_lines.append(err_msg)
            with self._lock:
                self._log_buffers[exp_id].append(err_msg)
            return_code = -999

        end_dt = datetime.now(timezone.utc)
        runtime = (end_dt - start_dt).total_seconds()
        final_status = "COMPLETED" if return_code == 0 else "FAILED"

        footer = (
            f"\n================================================================================\n"
            f" EXECUTION FINISHED: Status={final_status} | ExitCode={return_code} | Runtime={runtime:.2f}s\n"
            f"================================================================================\n"
        )
        log_lines.append(footer)
        with self._lock:
            self._log_buffers[exp_id].append(footer)

        # Write log to disk
        try:
            with open(log_file_path, "w", encoding="utf-8") as f:
                f.writelines(log_lines)
        except Exception:
            pass

        # Update execution history
        self._record_history_entry({
            "experiment_id": exp_id,
            "experiment_name": ALLOWED_EXPERIMENTS[exp_id]["name"],
            "start_time": start_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "end_time": end_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "status": final_status,
            "runtime_seconds": round(runtime, 2),
            "return_code": return_code,
            "log_file": log_filename,
        })

        with self._lock:
            self._experiment_status[exp_id] = final_status
            self._active_experiment = None
            self._active_process = None

    def _record_history_entry(self, entry: Dict[str, Any]):
        try:
            history = []
            if HISTORY_FILE.exists():
                with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                    history = json.load(f)
            history.insert(0, entry)
            # Keep top 100 entries
            history = history[:100]
            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
        except Exception:
            pass


# Global singleton manager
runner_manager = ExperimentRunnerManager()
