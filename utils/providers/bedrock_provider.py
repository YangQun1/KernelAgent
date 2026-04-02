# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AWS Bedrock provider implementation using the Converse API."""

import logging
import os

from .base import BaseProvider, LLMResponse

try:
    import boto3

    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False
    boto3 = None

logger = logging.getLogger(__name__)

# Mapping from project model names to Bedrock model IDs.
# Models listed in test_boto3.py from the Bedrock foundation model catalog.
_MODEL_ID_MAP: dict[str, str] = {
    "claude-opus-4-6": "us.anthropic.claude-opus-4-6-v1",
    "claude-sonnet-4-6": "us.anthropic.claude-sonnet-4-6",
    "claude-opus-4-1-20250805": "us.anthropic.claude-opus-4-1-20250805-v1:0",
    "claude-sonnet-4-20250514": "us.anthropic.claude-sonnet-4-20250514-v1:0",
    "claude-sonnet-4-5-20250929": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "claude-haiku-4-5-20251001": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "claude-opus-4-20250514": "us.anthropic.claude-opus-4-20250514-v1:0",
    "claude-opus-4-5-20251101": "us.anthropic.claude-opus-4-5-20251101-v1:0",
    "claude-3-7-sonnet-20250219": "us.anthropic.claude-3-7-sonnet-20250219-v1:0",
    "claude-3-5-haiku-20241022": "us.anthropic.claude-3-5-haiku-20241022-v1:0",
    "claude-3-haiku-20240307": "us.anthropic.claude-3-haiku-20240307-v1:0",
}


class BedrockProvider(BaseProvider):
    """AWS Bedrock provider using the Converse API."""

    def __init__(self):
        self._region = os.environ.get("AWS_REGION", "us-east-2")
        super().__init__()

    def _initialize_client(self) -> None:
        if not BOTO3_AVAILABLE:
            logger.debug("boto3 is not installed; BedrockProvider unavailable.")
            return

        try:
            self.client = boto3.client(
                service_name="bedrock-runtime",
                region_name=self._region,
            )
            # Lightweight validation: ensure credentials are resolvable.
            # boto3 defers credential errors until the first API call, so we
            # just verify the client object was created successfully.
            logger.debug(
                "BedrockProvider initialized (region=%s).", self._region
            )
        except Exception as exc:
            logger.debug("Failed to initialize Bedrock client: %s", exc)
            self.client = None

    # ------------------------------------------------------------------
    # Model-ID helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_model_id(model_name: str) -> str:
        """Map a project-level model name to a Bedrock model ID."""
        if model_name in _MODEL_ID_MAP:
            return _MODEL_ID_MAP[model_name]
        # Fallback: prefix with "us.anthropic." if it looks like a Claude model
        if "claude" in model_name:
            return f"us.anthropic.{model_name}"
        return model_name

    # ------------------------------------------------------------------
    # Message conversion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _convert_messages(
        messages: list[dict[str, str]],
    ) -> tuple[list[dict], list[dict] | None]:
        """Convert standard chat messages to Bedrock Converse format.

        Returns:
            A tuple of (converse_messages, system_prompts).
            *system_prompts* is ``None`` when no system messages are present.
        """
        system_prompts: list[dict] = []
        converse_messages: list[dict] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                system_prompts.append({"text": content})
            else:
                converse_messages.append(
                    {"role": role, "content": [{"text": content}]}
                )

        return converse_messages, system_prompts or None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def get_response(
        self, model_name: str, messages: list[dict[str, str]], **kwargs
    ) -> LLMResponse:
        if not self.is_available():
            raise RuntimeError("Bedrock client not available")

        model_id = self._resolve_model_id(model_name)
        converse_messages, system_prompts = self._convert_messages(messages)

        temperature = kwargs.get("temperature", 0.7)
        if temperature > 1.0:
            logger.warning(
                "Bedrock Converse API does not support temperature > 1.0; "
                "clamping to 1.0 (requested: %s)",
                temperature,
            )
            temperature = 1.0

        # Build inference configuration
        inference_config: dict = {
            "maxTokens": min(
                kwargs.get("max_tokens", 8192),
                self.get_max_tokens_limit(model_name),
            ),
            "temperature": temperature,
        }
        if "top_p" in kwargs:
            inference_config["topP"] = kwargs["top_p"]

        # Build request kwargs for converse()
        request_kwargs: dict = {
            "modelId": model_id,
            "messages": converse_messages,
            "inferenceConfig": inference_config,
        }
        if system_prompts is not None:
            request_kwargs["system"] = system_prompts

        logger.debug("Bedrock converse request: model=%s", model_id)

        response = self.client.converse(**request_kwargs)

        # Parse response
        output_message = response.get("output", {}).get("message", {})
        content_blocks = output_message.get("content", [])
        text = content_blocks[0].get("text", "") if content_blocks else ""

        # Extract usage info
        usage_raw = response.get("usage", {})
        usage = {
            "prompt_tokens": usage_raw.get("inputTokens", 0),
            "completion_tokens": usage_raw.get("outputTokens", 0),
            "total_tokens": usage_raw.get("totalTokens", 0),
        }

        return LLMResponse(
            content=text,
            model=model_name,
            provider=self.name,
            usage=usage,
            response_id=response.get("ResponseMetadata", {}).get("RequestId"),
        )

    def get_multiple_responses(
        self, model_name: str, messages: list[dict[str, str]], n: int = 1, **kwargs
    ) -> list[LLMResponse]:
        """Generate *n* responses by repeating single calls with temperature offsets."""
        return [
            self.get_response(
                model_name,
                messages,
                temperature=kwargs.get("temperature", 0.7) + i * 0.1,
                **{k: v for k, v in kwargs.items() if k != "temperature"},
            )
            for i in range(n)
        ]

    def is_available(self) -> bool:
        return BOTO3_AVAILABLE and self.client is not None

    @property
    def name(self) -> str:
        return "bedrock"

    def get_max_tokens_limit(self, model_name: str) -> int:
        """Bedrock Anthropic models generally support up to 128000 output tokens."""
        return 128000
