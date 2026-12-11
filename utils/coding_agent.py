import base64
import io
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from PIL import Image

from utils.lm_inference import InferenceModel
from utils.log_handling import log_warn
from utils.parameter_handling import load_parameters


class CodingAgentModel(InferenceModel):
    TIMEOUT_SECONDS = 150
    MAX_TRIES = 10
    MAX_PARALLEL = 4
    PROBE_HOST = None

    def __init__(self, model: str, parameters: dict[str, Any] = None) -> None:
        self.model = model
        self.parameters = load_parameters(parameters)
        self._warned = False

    @abstractmethod
    def call(self, text: str, images: list[Image.Image], max_new_tokens: int) -> tuple[str, Optional[int], Optional[int]]:
        pass

    def _reachable(self) -> str:
        if self.PROBE_HOST is None:
            return "unchecked"
        try:
            socket.create_connection((self.PROBE_HOST, 443), timeout=5).close()
            return "reachable"
        except OSError as e:
            return f"unreachable ({e})"

    def _record(self, started, text, images, input_tokens, output_tokens, error):
        path = os.environ.get("CODING_AGENT_CALL_LOG")
        if not path:
            return
        with open(path, "a") as f:
            f.write(json.dumps({"t": started, "seconds": round(time.time() - started, 2), "chars": len(text),
                                "images": len(images), "input_tokens": input_tokens,
                                "output_tokens": output_tokens, "error": error}) + "\n")

    def _call_with_retries(self, text, images, max_new_tokens):
        last_error = None
        for attempt in range(self.MAX_TRIES):
            started = time.time()
            try:
                result = self.call(text, images, max_new_tokens)
                self._record(started, text, images, result[1], result[2], None)
                return result
            except Exception as e:
                self._record(started, text, images, None, None, str(e)[-300:])
                last_error = e
                log_warn(f"{type(self).__name__} call failed on attempt {attempt + 1}/{self.MAX_TRIES}; "
                         f"{self.PROBE_HOST} is {self._reachable()}: {str(e)[-300:]}")
                time.sleep(min(30 * (attempt + 1), 180))
        raise RuntimeError(
            f"{type(self).__name__} call failed after {self.MAX_TRIES} attempts. Last error: {last_error}"
        ) from last_error

    def do_infer(self, texts, images, max_new_tokens, temperature=None, stop_strings=None, num_return_sequences=1):
        if num_return_sequences != 1:
            raise ValueError("a coding-agent model returns one output per input; num_return_sequences must be 1")
        if not self._warned:
            log_warn("a coding-agent model cannot set the temperature or cap the output tokens; "
                     "temperature and max_new_tokens are ignored", parameters=self.parameters)
            self._warned = True
        with ThreadPoolExecutor(max_workers=max(1, min(len(texts), self.MAX_PARALLEL))) as pool:
            results = list(pool.map(lambda pair: self._call_with_retries(pair[0], pair[1], max_new_tokens),
                                    zip(texts, images)))
        outputs = [[self.get_output_final(text)] for text, _, _ in results]
        usages = [[(input_tokens, output_tokens)] for _, input_tokens, output_tokens in results]
        return {"output": outputs, "meta": self._build_meta(usages=usages)}

    def infer_messages(self, messages, max_new_tokens, temperature=None, stop_strings=None, num_return_sequences=1):
        raise NotImplementedError("a coding-agent model takes one prompt with its images, not a message list")


def png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


class ClaudeCodeModel(CodingAgentModel):
    SYSTEM_PROMPT = "You are a helpful assistant."
    PROBE_HOST = "api.anthropic.com"

    def __init__(self, model: str, parameters: dict[str, Any] = None) -> None:
        super().__init__(model=model, parameters=parameters)
        self._binary = shutil.which("claude")
        if self._binary is None:
            raise RuntimeError("the claude command is not on PATH; install Claude Code to use the claude_code kind")
        self._api_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_BASE_URL")) \
            and os.environ.get("CLAUDE_CODE_AUTH", "login") == "api_key"
        self._env = dict(os.environ) if self._api_key else {
            key: value for key, value in os.environ.items() if not key.startswith("ANTHROPIC_")}
        self._env.update(CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", DISABLE_AUTOUPDATER="1")
        self._cwd = os.path.join(os.path.expanduser("~"), ".cache", "claude_code_vlm")
        os.makedirs(self._cwd, exist_ok=True)
        self.MAX_PARALLEL = int(os.environ.get("CLAUDE_CODE_MAX_PARALLEL", self.MAX_PARALLEL))

    def call(self, text, images, max_new_tokens):
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_base64(image)}}
                   for image in images]
        content.append({"type": "text", "text": text})
        message = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
        isolation = ["--bare"] if self._api_key else ["--setting-sources", "", "--strict-mcp-config",
                                                     "--disable-slash-commands"]
        command = [self._binary, "-p", *isolation, "--tools", "", "--input-format", "stream-json",
                   "--output-format", "stream-json", "--verbose", "--no-session-persistence",
                   "--model", self.model, "--system-prompt", self.SYSTEM_PROMPT]
        out = subprocess.run(command, input=message, capture_output=True, text=True, timeout=self.TIMEOUT_SECONDS,
                             cwd=self._cwd, env=self._env)
        result = None
        for line in out.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "result":
                result = event
        if result is None:
            raise RuntimeError(f"claude exited {out.returncode} without a result: {out.stderr.strip()[-500:]}")
        if result.get("is_error") or not isinstance(result.get("result"), str):
            raise RuntimeError(f"claude reported an error: {str(result.get('result'))[:500]}")
        usage = result.get("usage") or {}
        input_tokens = sum(usage.get(key) or 0 for key in
                           ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        return result["result"], input_tokens if usage else None, usage.get("output_tokens")


class FileImageAgentModel(CodingAgentModel):
    CACHE_NAME = "coding_agent_vlm"

    def __init__(self, model: str, parameters: dict[str, Any] = None) -> None:
        super().__init__(model=model, parameters=parameters)
        self._binary = shutil.which(self.BINARY)
        if self._binary is None:
            raise RuntimeError(f"the {self.BINARY} command is not on PATH")
        self._root = os.path.join(os.path.expanduser("~"), ".cache", self.CACHE_NAME)
        os.makedirs(self._root, exist_ok=True)
        self._env = {key: value for key, value in os.environ.items() if key not in self.DROPPED_ENV}
        self.MAX_PARALLEL = int(os.environ.get("CODING_AGENT_MAX_PARALLEL", self.MAX_PARALLEL))

    @abstractmethod
    def run(self, text: str, names: list[str], directory: str) -> tuple[str, Optional[int], Optional[int]]:
        pass

    def call(self, text, images, max_new_tokens):
        directory = tempfile.mkdtemp(dir=self._root)
        try:
            names = []
            for index, image in enumerate(images):
                names.append(f"image_{index + 1}.png")
                image.save(os.path.join(directory, names[-1]), format="PNG")
            return self.run(text, names, directory)
        finally:
            shutil.rmtree(directory, ignore_errors=True)


def json_lines(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


class CodexModel(FileImageAgentModel):
    BINARY = "codex"
    PROBE_HOST = "chatgpt.com"
    CACHE_NAME = "codex_vlm"
    DROPPED_ENV = ("OPENAI_API_KEY", "CODEX_API_KEY")
    INSTRUCTIONS = "You are a helpful assistant. Answer the user's request directly. Do not use tools.\n"
    DISABLED_FEATURES = ("apps", "browser_use_external", "browser_use_full_cdp_access", "goals", "image_generation",
                         "multi_agent", "plugins", "remote_plugin", "shell_tool", "sleep_tool", "unified_exec",
                         "view_image", "tool_suggest", "collaboration_modes", "hooks", "worktrees",
                         "workspace_dependencies", "shell_snapshot", "realtime_conversation", "in_app_local_automation")

    def run(self, text, names, directory):
        instructions = os.path.join(self._root, "instructions.md")
        if not os.path.exists(instructions):
            with open(instructions, "w") as f:
                f.write(self.INSTRUCTIONS)
        command = [self._binary, "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
                   "--ignore-rules", "-s", "read-only", "-c", f'model_instructions_file="{instructions}"',
                   "-c", f'model_reasoning_effort="{os.environ.get("CODEX_REASONING_EFFORT", "low")}"']
        for feature in self.DISABLED_FEATURES:
            command += ["--disable", feature]
        if self.model != "default":
            command += ["-m", self.model]
        for name in names:
            command += ["-i", name]
        command += ["--", text]
        out = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                             timeout=self.TIMEOUT_SECONDS, cwd=directory, env=self._env)
        answer, usage = None, {}
        for event in json_lines(out.stdout):
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                answer = item.get("text")
            if event.get("type") == "turn.completed":
                usage = event.get("usage") or {}
        if not isinstance(answer, str):
            raise RuntimeError(f"codex exited {out.returncode} without an answer: "
                               f"{(out.stdout.strip()[-300:] + ' ' + out.stderr.strip()[-300:]).strip()}")
        return answer, usage.get("input_tokens"), usage.get("output_tokens")


class AntigravityModel(FileImageAgentModel):
    BINARY = "agy"
    PROBE_HOST = "generativelanguage.googleapis.com"
    CACHE_NAME = "antigravity_vlm"
    DROPPED_ENV = ()

    def __init__(self, model: str, parameters: dict[str, Any] = None) -> None:
        super().__init__(model=model, parameters=parameters)
        self._api_key = os.environ.get("ANTIGRAVITY_AUTH", "login") == "api_key"
        if not self._api_key:
            self._env = {key: value for key, value in self._env.items()
                         if key not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}

    def run(self, text, names, directory):
        prompt = text
        if names:
            prompt = (f"First read these image files in the current directory, in this order: {', '.join(names)}. "
                      f"They are the images the request below refers to. Use no other tool. Then answer the request "
                      f"and output nothing else.\n\n{text}")
        command = [self._binary, "-p", prompt, "--output-format", "json", "--print-timeout",
                   f"{self.TIMEOUT_SECONDS - 20}s"]
        if self.model != "default":
            command += ["--model", self.model]
        if self._api_key:
            command += ["--settings", json.dumps({"modelProvider": "gemini"})]
        out = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                             timeout=self.TIMEOUT_SECONDS, cwd=directory, env=self._env)
        results = [event for event in json_lines(out.stdout) if "response" in event]
        if not results or results[-1].get("status") != "SUCCESS" or not isinstance(results[-1]["response"], str):
            raise RuntimeError(f"agy exited {out.returncode} without an answer: "
                               f"{(out.stdout.strip()[-300:] + ' ' + out.stderr.strip()[-300:]).strip()}")
        usage = results[-1].get("usage") or {}
        return results[-1]["response"], usage.get("input_tokens"), usage.get("output_tokens")
