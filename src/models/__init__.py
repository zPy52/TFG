__all__ = [
  "HRM",
  "HRMTrainer",
  "TRM",
  "TRMTrainer",
  "QwenTrainer",
  "QwenUnslothTrainer",
]


def __getattr__(name):
  if name in {"HRM", "HRMTrainer"}:
    from .hrm import HRM, HRMTrainer
    return {"HRM": HRM, "HRMTrainer": HRMTrainer}[name]
  if name in {"TRM", "TRMTrainer"}:
    from .trm import TRM, TRMTrainer
    return {"TRM": TRM, "TRMTrainer": TRMTrainer}[name]
  if name == "QwenTrainer":
    from .qwen import QwenTrainer
    return QwenTrainer
  if name == "QwenUnslothTrainer":
    from .qwen_unsloth import QwenUnslothTrainer
    return QwenUnslothTrainer
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
