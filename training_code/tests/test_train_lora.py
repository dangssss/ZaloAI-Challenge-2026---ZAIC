"""The LoRA trainer reads {messages, reply} rows as chat prompt and completion."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "training_code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _trainer():
    path = ROOT / "training_code" / "src" / "train_unsloth_lora.py"
    spec = importlib.util.spec_from_file_location("train_unsloth_lora", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TrainingExampleTests(unittest.TestCase):
    def test_training_examples_are_chat_prompt_and_reply(self):
        row = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}], "reply": "{}"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            self.assertEqual(_trainer().read_examples(path),
                             [{"prompt": row["messages"], "completion": [{"role": "assistant", "content": "{}"}]}])


if __name__ == "__main__":
    unittest.main()
