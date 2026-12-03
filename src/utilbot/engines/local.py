"""Run a small chat model with tool calling on your own machine.

No token, no account and no cost. The model is downloaded once into the Hugging Face cache
(about 3 GB for Qwen/Qwen2.5-1.5B-Instruct) and then works offline. It uses the Apple
Silicon GPU (mps) or CUDA when available, otherwise the CPU.

Qwen2.5 instruct models were trained for tool calling: their chat template lists the tools
in the prompt, and the model answers with ``<tool_call>{"name": ..., "arguments": ...}</tool_call>``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import warnings
from typing import Any

from utilbot.engines.base import MAX_TOOL_ROUNDS, SYSTEM_PROMPT, Engine, EngineError, ToolRunner, clean_reply
from utilbot.memory import ChatMemory
from utilbot.tools import tool_schemas

INSTALL_HINT = 'Local mode needs extra packages. Install them with: pip install -e ".[local]"'
# Only what is needed to run the model: configs, tokenizer, chat template and safetensors weights.
MODEL_FILES = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken"]

TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


class LocalEngine(Engine):
    name = "local"
    label = "Local model (free)"
    model_env = "LOCAL_MODEL"
    default_model = "Qwen/Qwen2.5-1.5B-Instruct"
    requires_api_key = False

    def __init__(self, api_key: str = "", model: str | None = None, timeout: float = 60.0) -> None:
        super().__init__(api_key, model, timeout)
        self._tokenizer: Any = None
        self._model: Any = None
        self._device = "cpu"

    def respond(self, memory: ChatMemory, run_tool: ToolRunner) -> str:
        self._load()
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, *memory.as_chat()]
        for _ in range(MAX_TOOL_ROUNDS):
            text = self._generate(messages, tools=tool_schemas())
            calls = parse_tool_calls(text)
            if not calls:
                return clean_reply(TOOL_CALL_TAG.sub("", text)) or "Sorry, I have no answer to that."
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": call} for call in calls],
                }
            )
            for call in calls:
                result = run_tool(call["name"], call["arguments"])
                messages.append(
                    {"role": "tool", "name": call["name"], "content": json.dumps(result.to_message_content())}
                )
        # Still calling helpers after several rounds: answer without tools.
        return clean_reply(TOOL_CALL_TAG.sub("", self._generate(messages, tools=None))) or "Sorry, I got stuck."

    def _generate(self, messages: list[dict], tools: list[dict] | None) -> str:
        import torch

        try:
            prompt = self._tokenizer.apply_chat_template(
                messages, tools=tools, add_generation_prompt=True, tokenize=False
            )
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)
            with torch.no_grad(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                output = self._model.generate(
                    **inputs,
                    max_new_tokens=400,
                    do_sample=False,  # greedy: the same question gives the same answer
                    pad_token_id=self._tokenizer.eos_token_id,
                )
        except Exception as exc:
            raise EngineError(f"Local model failed to answer: {exc}") from exc
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from transformers.utils import logging as hf_logging
        except ImportError as exc:
            raise EngineError(INSTALL_HINT) from exc

        # transformers and huggingface_hub print warnings that do not matter here. Only show them with -v.
        if not logging.getLogger("utilbot").isEnabledFor(logging.DEBUG):
            hf_logging.set_verbosity_error()
            logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        if torch.cuda.is_available():
            self._device, dtype = "cuda", torch.bfloat16
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self._device, dtype = "mps", torch.float16  # Apple Silicon GPU
        else:
            self._device, dtype = "cpu", torch.float32
        # transformers 4.56 renamed torch_dtype to dtype.
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        dtype_arg = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"

        print(f"Loading local model {self.model} on {self._device}.", file=sys.stderr)
        path = self._download()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._tokenizer = AutoTokenizer.from_pretrained(path)
                model = AutoModelForCausalLM.from_pretrained(path, **{dtype_arg: dtype})
        except Exception as exc:
            raise EngineError(
                f"Could not load local model '{self.model}': {exc}\n\n"
                "Hint: use a chat model with tool calling, such as Qwen/Qwen2.5-1.5B-Instruct "
                "(set LOCAL_MODEL or pass -m)."
            ) from exc
        # Sampling settings shipped with the model trigger warnings when decoding greedily.
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
        self._model = model.to(self._device)
        self._model.eval()

    def _download(self) -> str:
        """Download the model files (or reuse the cache) and return the local folder.

        Files that finished downloading stay in the cache, so running again resumes.
        """
        if os.path.isdir(self.model):
            return self.model
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")  # the default 10 s gives up on slow networks
        from huggingface_hub import snapshot_download, try_to_load_from_cache

        if not isinstance(try_to_load_from_cache(self.model, "config.json"), str):
            print("The first run downloads the model, which can take a few minutes.", file=sys.stderr)
            if not os.getenv("HF_TOKEN"):
                print("Tip: set HF_TOKEN in .env for faster downloads.", file=sys.stderr)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return snapshot_download(self.model, allow_patterns=MODEL_FILES)
        except Exception as exc:
            raise EngineError(f"Could not download local model '{self.model}': {exc}{download_hint(exc)}") from exc


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Find tool calls in the model's output.

    Accepts the ``<tool_call>{...}</tool_call>`` format of Qwen models, and a bare JSON object
    with "name" and "arguments" that small models sometimes write instead.
    """
    blocks = TOOL_CALL_TAG.findall(text)
    if not blocks:
        stripped = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        if stripped.startswith("{") and '"name"' in stripped:
            blocks = [stripped]
    calls = []
    for block in blocks:
        try:
            data = json.loads(block)
        except ValueError:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("name"), str):
            continue
        arguments = data.get("arguments") or data.get("parameters") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {}
        calls.append({"name": data["name"], "arguments": arguments if isinstance(arguments, dict) else {}})
    return calls


def download_hint(exc: Exception) -> str:
    """Return a short, actionable hint for a failed model download."""
    name = type(exc).__name__
    message = str(exc).lower()
    if name in ("RepositoryNotFoundError", "RevisionNotFoundError") or "404" in message:
        return "\n\nHint: this model does not exist on Hugging Face. Check the name, e.g. Qwen/Qwen2.5-1.5B-Instruct."
    if name == "GatedRepoError" or "gated" in message:
        return "\n\nHint: this model is gated. Accept its license on huggingface.co and set HF_TOKEN in .env."
    return (
        "\n\nHint: the download did not finish, usually because the connection was slow or dropped.\n"
        "  - Run the same command again. Finished files are kept, so it picks up where it stopped.\n"
        "  - Or use the smaller model (about 1 GB): -m Qwen/Qwen2.5-0.5B-Instruct\n"
        "  - Setting HF_TOKEN in .env gives faster downloads. Any token works, a Read token is enough."
    )
