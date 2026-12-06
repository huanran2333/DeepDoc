"""Use a configured backup OpenAI-compatible chat model on provider failures."""

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, Callable

from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from pydantic import PrivateAttr


class FallbackChatOpenAI(ChatOpenAI):
    """Keep Deep Agents' BaseChatModel interface while binding both tool models."""

    _backup: ChatOpenAI = PrivateAttr()

    def with_backup(self, backup: ChatOpenAI) -> "FallbackChatOpenAI":
        self._backup = backup
        return self

    def bind_tools(self, tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
                   **kwargs: Any) -> Runnable:
        primary = super().bind_tools(tools, **kwargs)
        return primary.with_fallbacks([self._backup.bind_tools(tools, **kwargs)],
                                      exceptions_to_handle=(OpenAIError,))

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        try:
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        except OpenAIError:
            return self._backup._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                         run_manager: Any = None, **kwargs: Any) -> ChatResult:
        try:
            return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        except OpenAIError:
            return await self._backup._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        iterator = super()._stream(*args, **kwargs)
        try:
            first = next(iterator)
        except OpenAIError:
            yield from self._backup._stream(*args, **kwargs)
            return
        except StopIteration:
            return
        yield first
        yield from iterator

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        iterator = super()._astream(*args, **kwargs)
        try:
            first = await anext(iterator)
        except OpenAIError:
            async for chunk in self._backup._astream(*args, **kwargs):
                yield chunk
            return
        except StopAsyncIteration:
            return
        yield first
        async for chunk in iterator:
            yield chunk
