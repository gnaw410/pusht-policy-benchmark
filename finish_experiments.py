"""Continue this local experiment after the already-running baseline completes.

No scheduling service or future automation: this process executes the current task.
"""
import json
from pathlib import Path
import subprocess
import sys
import time


def main() -> None:
    baseline = Path("outputs/ddpm100_30/episodes.jsonl")
    deadline = time.monotonic() + 3600
    while True:
        rows = [json.loads(x) for x in baseline.read_text().splitlines() if x.strip()] if baseline.exists() else []
        if len(rows) == 30:
            break
        if time.monotonic() > deadline:
            raise TimeoutError("100-step baseline has not completed; inspect process/logs")
        time.sleep(10)
    time.sleep(2)
    stages = [
        ["benchmark.py", "--episodes", "30", "--denoise-steps", "20", "--videos", "2", "--output", "outputs/ddpm20_30"],
        ["summarize.py", "outputs/random_30", "outputs/ddpm100_30", "outputs/ddpm20_30"],
        ["analyze_failures.py", "outputs/ddpm100_30", "outputs/ddpm20_30"],
        ["train_probe.py", "--data", "D:/llm/datasets/lerobot/pusht", "--steps", "50"],
        ["benchmark.py", "--episodes", "3", "--denoise-steps", "20", "--videos", "1", "--head", "outputs/training_probe/action_head.pt", "--output", "outputs/adapted_head_probe_3"],
    ]
    for command in stages:
        print("STAGE", " ".join(command), flush=True)
        subprocess.run([sys.executable,"-u","-X","utf8",*command],check=True)
    Path("outputs/pipeline_complete.json").write_text(json.dumps({"completed":True,"stages":stages},indent=2))


if __name__ == "__main__":
    main()
