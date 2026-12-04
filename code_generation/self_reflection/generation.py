import re
import time
from string import Formatter
from typing import Any, List, Optional, Tuple
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

try:
    from langchain_openai import AzureChatOpenAI
except ImportError:
    try:
        from langchain.chat_models import AzureChatOpenAI
    except ImportError:
        AzureChatOpenAI = None  # type: ignore

from code_generation.post_process.post_process import RewardFunctionConverter
from code_generation.self_reflection.utils import print_with_color
from key_manager import get_xai_key_manager, is_xai_model

AZURE_MODELS = ["gpt-3.5-turbo", "gpt-35-turbo-1106", "gpt-4", "gpt-4-0314", "gpt-4-0613", "gpt-4-1106-preview", "gemini-1.5-pro-preview-0409"]
XAI_MAX_TOKENS = 16384
DEFAULT_XAI_REASONING_EFFORT = "high"
_CHAT_ROLES = {"system": "system", "human": "user", "ai": "assistant"}
_PYTHON_FENCE = re.compile(r"^[ \t]*```python[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$", re.I | re.M | re.S)


# ---------------------------------------------------------------------------
# Minimal chat message / prompt helpers (no langchain / transformers required)
# ---------------------------------------------------------------------------

class BaseMessage:
    type: str = "human"

    def __init__(self, content: str = "", **_: Any) -> None:
        self.content = content


class HumanMessage(BaseMessage):
    type = "human"


class AIMessage(BaseMessage):
    type = "ai"


class SystemMessage(BaseMessage):
    type = "system"


def _format_template(template: str, **kwargs: Any) -> str:
    """str.format with LangChain-style {{ / }} escaping; leftover braces stay literal."""
    if not kwargs:
        return template
    unused = {
        name: "{" + name + "}"
        for _, name, _, _ in Formatter().parse(template)
        if name and name not in kwargs
    }
    return template.format(**kwargs, **unused)


class _PromptTemplate:
    def __init__(self, template: str, message_cls):
        self.template = template
        self.message_cls = message_cls

    @classmethod
    def from_template(cls, template: str):
        raise NotImplementedError

    def format(self, **kwargs: Any):
        return self.message_cls(content=_format_template(self.template, **kwargs))


class SystemMessagePromptTemplate(_PromptTemplate):
    def __init__(self, template: str):
        super().__init__(template, SystemMessage)

    @classmethod
    def from_template(cls, template: str):
        return cls(template)


class HumanMessagePromptTemplate(_PromptTemplate):
    def __init__(self, template: str):
        super().__init__(template, HumanMessage)

    @classmethod
    def from_template(cls, template: str):
        return cls(template)


class _FormattedPrompt:
    def __init__(self, messages: List[BaseMessage]):
        self._messages = messages

    def to_messages(self) -> List[BaseMessage]:
        return list(self._messages)


class ChatPromptTemplate:
    def __init__(self, messages: List[BaseMessage]):
        self._messages = list(messages)

    @classmethod
    def from_messages(cls, messages: List[BaseMessage]):
        return cls(messages)

    def format_prompt(self, **_: Any) -> _FormattedPrompt:
        return _FormattedPrompt(self._messages)


def _strip_think_tags(content: str) -> str:
    return re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()


class XAIChatModel:
    """Chat model backed by xAI (Grok); no langchain dependency."""

    def __init__(self, model_name: str, temperature: float, reasoning_effort: Optional[str] = DEFAULT_XAI_REASONING_EFFORT) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.key_manager = get_xai_key_manager()

    def invoke(self, messages: List[BaseMessage]) -> AIMessage:
        kwargs: dict = dict(
            model=self.model_name,
            messages=[{"role": _CHAT_ROLES[message.type], "content": message.content} for message in messages],
            temperature=self.temperature,
            max_completion_tokens=XAI_MAX_TOKENS,
        )
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        response = self.key_manager.chat_completion(**kwargs)
        return AIMessage(content=_strip_think_tags(response.choices[0].message.content))


class ZeroShotGenerator:
    def __init__(self, log_path: str, model_name="gpt-4", temperature=0.7, benchmark_name="metaworld",
                 validation_function=None,
                 max_try_num: int = 3,
                 args=None,
                 **kwargs) -> None:
        self.temperature = temperature
        if is_xai_model(model_name):
            reasoning_effort = getattr(args, "reasoning_effort", None) if args is not None else None
            if reasoning_effort is None:
                reasoning_effort = DEFAULT_XAI_REASONING_EFFORT
            self.llm = XAIChatModel(
                model_name=model_name,
                temperature=self.temperature,
                reasoning_effort=reasoning_effort,
            )
        elif model_name in AZURE_MODELS:
            if AzureChatOpenAI is None:
                raise ImportError(
                    "AzureChatOpenAI is unavailable. Install langchain-openai "
                    "or use a grok-* / xai/* model."
                )
            self.llm = AzureChatOpenAI(
                deployment_name=model_name,
                openai_api_type="azure",
                temperature=self.temperature,
                **kwargs)
        else:
            raise ValueError(
                f"Model name {model_name} not supported! "
                "Use a grok-* / xai/* model (needs XAI_API_KEY) or an Azure model."
            )
        self.benchmark_name = benchmark_name
        self.log_path = log_path
        self.validation_function = validation_function
        self.max_try_num = max_try_num
        self.args = args
        self.model_name = model_name
        self.message_history = []

    def generate_code(self, chat_message, map_dict: dict, step, generate_type, *, max_tries=None):
        try_num = 0
        try_limit = self.max_try_num if max_tries is None else min(self.max_try_num, max_tries)
        last_error = ""
        converter = RewardFunctionConverter(map_dict)
        # Local copy so validation retries do not pollute CARD message_history.
        messages = list(chat_message)
        success_flag = False
        response = general_code = specific_code = None

        while try_num < try_limit:
            try_num += 1
            on_llm_call = getattr(self, "on_llm_call", None)
            if on_llm_call is not None:
                on_llm_call(step)
            response = self.llm.invoke(messages)
            patterns = [
                r'```python(.*?)```',
                r'```(.*?)```',
                r'"""(.*?)"""',
                r'""(.*?)""',
                r'"(.*?)"',
            ]
            general_code = None
            if getattr(self, "benchmark_name", None) == "crowdnav":
                blocks = _PYTHON_FENCE.findall(response.content or "")
                if len(blocks) == 1:
                    general_code = blocks[0].strip("\r\n")
            else:
                for pattern in patterns:
                    match = re.search(pattern, response.content, re.DOTALL)
                    if match:
                        general_code = match.group(1)
                        break
            if general_code and general_code.strip():
                specific_code = converter.general_to_specific(general_code)

                is_valid, check_msg = self.validation_function(specific_code, self.args)
                if is_valid:
                    success_flag = True
                    break
                print(check_msg)
                last_error = check_msg
                messages.append(response)
                messages.append(
                    HumanMessage(
                        content=(
                            "Your previous reward failed runtime validation and is discarded.\n"
                            f"{check_msg}\n"
                            "Use only listed attributes (e.g. self.robot.goal_distance, "
                            "not invented names like self.goal_distance alone). "
                            "Return one corrected Python reward in a ```python``` block."
                        )
                    )
                )
                continue
            # No fenced code block: ask explicitly instead of blind sleep/retry.
            last_error = "The reply must contain one non-empty Python code block."
            messages.append(response)
            messages.append(
                HumanMessage(
                    content=(
                        f"{last_error} "
                        "Return exactly one reward function inside a ```python``` fence "
                        "and nothing else outside that fence."
                    )
                )
            )
            if try_num < try_limit:
                time.sleep(1)
            continue

        if success_flag:
            return response, general_code, specific_code
        raise RuntimeError(
            f"Maximum number of tries ({try_limit}) reached while generating "
            f"reward ({generate_type}, step={step}). {last_error}"
        )

    def save_code(self, general_code, specific_code, step):
        code_dir = os.path.join(self.log_path, f"code_{step}")
        os.makedirs(code_dir, exist_ok=True)
        general_code_path = os.path.join(code_dir, f"general_{step}.py")
        specific_code_path = os.path.join(code_dir, f"specific_{step}.py")
        # LLM code may include unicode (e.g. →); Windows default cp1252 would crash.
        with open(general_code_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(general_code)
        with open(specific_code_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(specific_code)

        print_with_color(content=f"{step}_general code save to {general_code_path}", color="GREEN")
        print_with_color(content=f"{step}_specific code save to {specific_code_path}", color="GREEN")
        return general_code_path, specific_code_path

    def seed_first_generation(
        self, system_prompt: str, first_generation_prompt: str, instruction: str
    ) -> None:
        """Append system + first-user prompts; does not call the LLM."""
        system_message = SystemMessagePromptTemplate.from_template(system_prompt).format()
        first_generation_message = HumanMessagePromptTemplate.from_template(
            first_generation_prompt
        ).format(instruction=instruction)
        self.message_history.extend([system_message, first_generation_message])

    def seed_self_reflection(
        self, self_reflection_prompt: str, inference_results: str
    ) -> None:
        """Append reflection feedback; does not call the LLM."""
        self_reflection_message = HumanMessagePromptTemplate.from_template(
            self_reflection_prompt
        ).format(inference_results=inference_results)
        self.message_history.append(self_reflection_message)

    def append_human(self, content: str) -> None:
        self.message_history.append(HumanMessage(content=content))

    def propose_reward(self, map_dict: dict, step: int, generate_type: str = "propose", *, max_tries=None):
        """Generate one reward from current message_history without saving or appending."""
        chat_message = (
            ChatPromptTemplate.from_messages(self.message_history)
            .format_prompt()
            .to_messages()
        )
        return self.generate_code(
            chat_message=chat_message,
            map_dict=map_dict,
            step=step,
            generate_type=generate_type,
            max_tries=max_tries,
        )

    def first_generation(self, system_prompt: str, first_generation_prompt: str, instruction: str, map_dict: dict, step=0) -> Tuple[str, str, str, str]:
        self.seed_first_generation(system_prompt, first_generation_prompt, instruction)
        response, general_code, specific_code = self.propose_reward(
            map_dict, step, generate_type="first_generation"
        )
        self.message_history.append(response)
        general_code_path, specific_code_path = self.save_code(general_code, specific_code, step)
        return general_code, specific_code, general_code_path, specific_code_path

    def self_reflection(self, self_reflection_prompt: str, instruction: str, map_dict: dict, inference_results: str, step: int):
        self.seed_self_reflection(self_reflection_prompt, inference_results)
        response, general_code, specific_code = self.propose_reward(
            map_dict, step, generate_type="self_reflection"
        )
        self.message_history.append(response)
        general_code_path, specific_code_path = self.save_code(general_code, specific_code, step)
        return general_code, specific_code, general_code_path, specific_code_path
