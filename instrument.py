"""Install one version-checked observation hook in the image at build time."""
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from settings import ENGINE

if version("vllm").split("+")[0] != ENGINE:
    raise RuntimeError("unexpected vLLM version")
root = Path(find_spec("vllm").origin).parent
module = root / "v1/spec_decode/metrics.py"
text = module.read_text()
anchor = "    def observe_draft(self, num_draft_tokens: int, num_accepted_tokens: int):\n"
if text.count(anchor) != 1:
    raise RuntimeError("vLLM verification observation hook changed")
hook = anchor + "        from counters import record\n        record(num_draft_tokens, num_accepted_tokens)\n"
if hook not in text:
    module.write_text(text.replace(anchor, hook))
