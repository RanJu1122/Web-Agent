"""
api_adapters.py - Multi-provider API Adapters

Unified interface for different VLM API providers.
"""

from __future__ import annotations
from typing import Any, Optional


class APIAdapter:
    """Base API adapter."""

    def build_payload(
        self,
        model: str,
        messages: list[dict],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        """Build API request payload."""
        raise NotImplementedError

    def build_headers(self, api_key: str) -> dict[str, str]:
        """Build API request headers."""
        raise NotImplementedError

    def parse_response(self, data: dict) -> str:
        """Parse API response."""
        raise NotImplementedError


class OpenAIAdapter(APIAdapter):
    """OpenAI-compatible API (OpenAI, DashScope, vLLM, etc.)"""

    def build_payload(self, model, messages, max_tokens, temperature) -> dict:
        return {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

    def build_headers(self, api_key: str) -> dict:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

    def parse_response(self, data: dict) -> str:
        if "choices" in data:
            return data["choices"][0]["message"]["content"]
        return data.get("response", "")


class AzureAdapter(APIAdapter):
    """Azure OpenAI API."""

    def build_payload(self, model, messages, max_tokens, temperature) -> dict:
        return {
            "messages": messages,  # Azure 不需要 model 在 payload 中
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

    def build_headers(self, api_key: str) -> dict:
        return {
            "Content-Type": "application/json",
            "api-key": api_key,  # Azure uses api-key
        }

    def parse_response(self, data: dict) -> str:
        return data["choices"][0]["message"]["content"]


class ClaudeAdapter(APIAdapter):
    """Anthropic Claude API."""

    def build_payload(self, model, messages, max_tokens, temperature) -> dict:
        # Claude requires converting the message format
        claude_messages = []
        for msg in messages:
            if msg["role"] == "system":
                # Claude puts system in its own field
                continue
            claude_messages.append(msg)

        return {
            "model": model,
            "max_tokens": max_tokens,
            "messages": claude_messages,
        }

    def build_headers(self, api_key: str) -> dict:
        return {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }

    def parse_response(self, data: dict) -> str:
        return data["content"][0]["text"]


class GeminiAdapter(APIAdapter):
    """Google Gemini API."""

    def build_payload(self, model, messages, max_tokens, temperature) -> dict:
        # Gemini uses a different format
        contents = []
        for msg in messages:
            role = "user" if msg["role"] in ["user", "system"] else "model"
            parts = []

            if isinstance(msg["content"], str):
                parts.append({"text": msg["content"]})
            elif isinstance(msg["content"], list):
                for item in msg["content"]:
                    if item["type"] == "text":
                        parts.append({"text": item["text"]})
                    elif item["type"] == "image_url":
                        # Gemini format
                        parts.append({
                            "inline_data": {
                                "mime_type": "image/jpeg",
                                "data": item["image_url"]["url"].split(",")[1]  # Strip data:image/jpeg;base64, prefix
                            }
                        })

            contents.append({"role": role, "parts": parts})

        return {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            }
        }

    def build_headers(self, api_key: str) -> dict:
        return {"Content-Type": "application/json"}

    def parse_response(self, data: dict) -> str:
        return data["candidates"][0]["content"]["parts"][0]["text"]


def get_adapter(api_url: str, provider: Optional[str] = None) -> APIAdapter:
    """
    Return a suitable adapter based on API URL or provider parameter.

    Args:
        api_url: API endpoint URL
        provider: Explicit provider name (openai, azure, claude, gemini)

    Returns:
        APIAdapter instance
    """
    if provider:
        adapters = {
            "openai": OpenAIAdapter,
            "azure": AzureAdapter,
            "claude": ClaudeAdapter,
            "gemini": GeminiAdapter,
        }
        return adapters[provider]()

    # Auto-detect based on URL
    url_lower = api_url.lower()

    if "anthropic.com" in url_lower or "claude" in url_lower:
        return ClaudeAdapter()
    elif "azure.com" in url_lower or "openai.azure" in url_lower:
        return AzureAdapter()
    elif "generativelanguage.googleapis.com" in url_lower or "gemini" in url_lower:
        return GeminiAdapter()
    else:
        # Default to OpenAI-compatible format
        return OpenAIAdapter()
