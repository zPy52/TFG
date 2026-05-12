import os
import json
from datetime import datetime
from typing import Any, Dict, Optional
from transformers import TrainerCallback, TrainerState, TrainerControl

class JSONLMetricsCallback(TrainerCallback):
  """Appends each training log (loss, rewards, etc.) as one JSON line to a file in real time."""

  def __init__(self, jsonl_path: str):
    self.jsonl_path = jsonl_path
    os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)

  def on_log(
    self,
    args,
    state: TrainerState,
    control: TrainerControl,
    logs: Optional[Dict[str, Any]] = None,
    **kwargs,
  ):
    if not logs:
      return
    # Normalize values to strings to match logged format (e.g. '1.996e-05', '0.001852')
    record = {k: str(v) for k, v in logs.items()}
    record["recorded_at"] = datetime.now().isoformat()
    with open(self.jsonl_path, "a", encoding="utf-8") as file:
      file.write(json.dumps(record, ensure_ascii=False) + "\n")
      file.flush()

