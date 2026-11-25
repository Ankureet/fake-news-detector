import json
from pathlib import Path

root = Path("C:/Users/Hp/.gemini/antigravity/scratch/fake_news_robustness")

dirs = [
    root / "gui",
    root / "gui" / "templates",
    root / "gui" / "static",
    root / "gui" / "static" / "css",
    root / "gui" / "static" / "js",
    root / "results" / "logs",
]

for d in dirs:
    d.mkdir(parents=True, exist_ok=True)
    print(f"Created: {d.relative_to(root)}")

history_file = root / "results" / "logs" / "execution_history.json"
if not history_file.exists():
    # Pre-seed history with already completed runs
    history = [
        {
            "experiment_id": "r0",
            "experiment_name": "R0: Random-Split Evaluation (LIAR)",
            "start_time": "2026-11-10 12:55:10 UTC",
            "end_time": "2026-11-10 12:57:45 UTC",
            "status": "COMPLETED",
            "runtime_seconds": 155.0,
            "return_code": 0,
            "log_file": "r0_initial_run.log",
        },
        {
            "experiment_id": "r1",
            "experiment_name": "R1: Source-Disjoint Evaluation (LIAR)",
            "start_time": "2026-11-10 14:39:26 UTC",
            "end_time": "2026-11-10 14:39:35 UTC",
            "status": "COMPLETED",
            "runtime_seconds": 9.0,
            "return_code": 0,
            "log_file": "r1_initial_run.log",
        },
        {
            "experiment_id": "r2",
            "experiment_name": "R2: Event-Disjoint Evaluation (PHEME)",
            "start_time": "2026-11-10 13:42:53 UTC",
            "end_time": "2026-11-10 13:44:52 UTC",
            "status": "COMPLETED",
            "runtime_seconds": 119.0,
            "return_code": 0,
            "log_file": "r2_initial_run.log",
        },
        {
            "experiment_id": "r3",
            "experiment_name": "R3: Temporal Forward-Chaining Evaluation (PHEME)",
            "start_time": "2026-11-10 14:02:18 UTC",
            "end_time": "2026-11-10 14:02:25 UTC",
            "status": "COMPLETED",
            "runtime_seconds": 7.0,
            "return_code": 0,
            "log_file": "r3_initial_run.log",
        },
    ]
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("Pre-seeded execution history with completed experiments.")
