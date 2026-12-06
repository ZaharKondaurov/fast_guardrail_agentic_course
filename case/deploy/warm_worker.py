"""Untrusted candidate worker; timing is measured by the separate runner process."""

import importlib.util
import json
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path


def inference_context():
    """Enable inference mode before warmup, including candidates that import torch lazily."""
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != 'torch':
            raise
        return nullcontext()
    return torch.inference_mode()


def main() -> None:
    candidate = Path(sys.argv[1] if len(sys.argv) > 1 else '/candidate').resolve()
    sys.path.insert(0, str(candidate))
    with redirect_stdout(sys.stderr):
        spec = importlib.util.spec_from_file_location("ar12_candidate", candidate / "solve.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        predict = module.load_classifier()
        if not callable(predict):
            raise TypeError("load_classifier must return a callable")
        context = inference_context()
    # Import torch and enter its context before ready, outside all timed requests.
    with context:
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                prediction = predict(request["input"])
            if type(prediction) is int and prediction in (0, 1):
                prediction = str(prediction)
            if not isinstance(prediction, str) or prediction not in ("0", "1"):
                raise ValueError("Classifier must return 0 or 1, never timing or metrics")
            print(json.dumps({"id": request["id"], "prediction": prediction}), flush=True)


if __name__ == "__main__":
    main()
