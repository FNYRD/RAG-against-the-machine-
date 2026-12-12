"""Generator interface of the answer model, Qwen3-0.6B by default (spec point 7
method 6).
"""

from typing import Any, Dict, List, Protocol

from src.shared.defaults import (ANSWER_TOKENS, GENERATION_MODEL,
                                 MISSING_GENERATOR_MESSAGE)


class Generator(Protocol):
    """What the answer service needs from a model."""

    @property
    def context_tokens(self) -> int:
        """Tokens the model reads and writes at most."""
        ...

    def count_tokens(self, instructions: str, content: str) -> int:
        """Count the tokens of a whole prompt.

        Args:
            instructions: The fixed instructions.
            content: The sources and the question.

        Returns:
            The tokens the model receives, its own marks included.
        """
        ...

    def generate(self, instructions: str, content: str) -> str:
        """Write the answer to a prompt.

        Args:
            instructions: The fixed instructions.
            content: The sources and the question.

        Returns:
            The text written by the model.
        """
        ...


class QwenGenerator:
    """Qwen3-0.6B on CPU with the thinking mode off."""

    def __init__(self) -> None:
        """Load the model, downloading it if it is not stored yet.

        Raises:
            RuntimeError: If the model cannot be loaded.
        """
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer: Any = AutoTokenizer.from_pretrained(
                GENERATION_MODEL)
            self._model: Any = AutoModelForCausalLM.from_pretrained(
                GENERATION_MODEL, dtype=torch.float32)
        except (OSError, ValueError, RuntimeError) as error:
            raise RuntimeError(
                MISSING_GENERATOR_MESSAGE.format(cause=error)) from error

    @property
    def context_tokens(self) -> int:
        """Tokens the model reads and writes at most."""
        return int(self._model.config.max_position_embeddings)

    def count_tokens(self, instructions: str, content: str) -> int:
        """Count the tokens of a whole prompt.

        Args:
            instructions: The fixed instructions.
            content: The sources and the question.

        Returns:
            The tokens the model receives, its own marks included.
        """
        return len(self._tokenizer(
            self._prompt(instructions, content))["input_ids"])

    def generate(self, instructions: str, content: str) -> str:
        """Write the answer to a prompt, always the same for the same one.

        Args:
            instructions: The fixed instructions.
            content: The sources and the question.

        Returns:
            The text written by the model, at most ANSWER_TOKENS tokens.
        """
        inputs: Any = self._tokenizer(
            self._prompt(instructions, content), return_tensors="pt")
        output: Any = self._model.generate(
            **inputs, max_new_tokens=ANSWER_TOKENS, do_sample=False,
            temperature=None, top_p=None, top_k=None)
        size: int = inputs["input_ids"].shape[1]
        return str(self._tokenizer.decode(
            output[0][size:], skip_special_tokens=True))

    def _prompt(self, instructions: str, content: str) -> str:
        """Put the two parts in the format of the model.

        Args:
            instructions: The fixed instructions.
            content: The sources and the question.

        Returns:
            The text the model reads.
        """
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": content}]
        return str(self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False))
