"""
Centralized Prompt Security guardrail for LiteLLM Proxy.
 
Why this exists
---------------
The stock `prompt_security` guardrail shipped with LiteLLM scans prompts and
responses correctly, but it does NOT forward the per-request OpenAI `user`
field to Prompt Security — PS always sees user=None. This custom guardrail
calls the Prompt Security /api/protect endpoint directly and includes
data["user"] in the payload, so every request carries the calling
application's end-user identity into the PS console.
 
It lives entirely inside the LiteLLM container, so none of the upstream
applications need to change: they keep sending standard OpenAI requests
(including the `user` field) to the proxy, and PS scanning + per-user
attribution happen transparently here.
 
Config (litellm/config.yaml)
----------------------------
guardrails:
  - guardrail_name: "prompt-security-guard"
    litellm_params:
      guardrail: ps_guardrail.PSUserGuardrail
      mode: ["pre_call", "post_call"]   # pre_call scans/redacts the prompt,
                                        # post_call scans/redacts the response
      api_key: os.environ/PROMPT_SECURITY_API_KEY   # PS APP-ID
      api_base: os.environ/PROMPT_SECURITY_API_BASE # e.g. https://<region>.prompt.security
      default_on: true             # run on EVERY request, no per-app opt-in
 
docker-compose.yml (litellm service)
------------------------------------
volumes:
  - ./litellm/config.yaml:/app/config.yaml
  - ./litellm/ps_guardrail.py:/app/ps_guardrail.py
"""
 
import json
import logging
from typing import Any, Literal, Optional, Union
 
import httpx
 
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy._types import UserAPIKeyAuth
 
logger = logging.getLogger(__name__)
 
 
class PSUserGuardrail(CustomGuardrail):
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        user: Optional[str] = None,       # optional static fallback (PROMPT_SECURITY_USER)
        timeout: float = 10.0,
        **kwargs,
    ):
        # api_key here is the PS APP-ID; api_base is https://REGION.prompt.security
        self.app_id = api_key
        self.api_base = (api_base or "").rstrip("/")
        self.static_user = user
        self.timeout = timeout
        if not self.app_id or not self.api_base:
            raise ValueError(
                "PSUserGuardrail requires api_key (PS APP-ID) and api_base "
                "(https://REGION.prompt.security). Set PROMPT_SECURITY_API_KEY "
                "and PROMPT_SECURITY_API_BASE."
            )
        self._headers = {"APP-ID": self.app_id, "Content-Type": "application/json"}
        super().__init__(**kwargs)
 
    # ---- helpers ---------------------------------------------------------
 
    def _resolve_user(self, data: dict) -> Optional[str]:
        """Per-request OpenAI `user` wins; fall back to static config value."""
        return data.get("user") or self.static_user
 
    @staticmethod
    def _last_user_prompt(messages: list) -> str:
        for m in reversed(messages or []):
            if m.get("role") == "user":
                c = m.get("content", "")
                if isinstance(c, list):  # multimodal — concatenate text parts
                    c = " ".join(
                        p.get("text", "") for p in c if isinstance(p, dict)
                    )
                return c or ""
        return ""
 
    @staticmethod
    def _system_prompt(messages: list) -> Optional[str]:
        for m in messages or []:
            if m.get("role") == "system":
                c = m.get("content", "")
                if isinstance(c, list):
                    c = " ".join(
                        p.get("text", "") for p in c if isinstance(p, dict)
                    )
                return c or None
        return None
 
    async def _protect(self, payload: dict) -> dict:
        url = f"{self.api_base}/api/protect"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, json=payload, headers=self._headers)
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as e:
            verbose_proxy_logger.error(
                "PSUserGuardrail: PS API %s: %s", e.response.status_code, e.response.text[:300]
            )
            raise
        except httpx.RequestError as e:
            verbose_proxy_logger.error("PSUserGuardrail: PS connection error: %s", e)
            raise
 
    # ---- pre-call: scan the prompt ---------------------------------------
 
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: Literal[
            "completion", "text_completion", "embeddings",
            "image_generation", "moderation", "audio_transcription",
            "pass_through_endpoint", "rerank",
        ],
    ) -> Optional[Union[Exception, str, dict]]:
        messages = data.get("messages") or []
        user_prompt = self._last_user_prompt(messages)
        if not user_prompt:
            return data
 
        ps_user = self._resolve_user(data)
        payload: dict = {"prompt": user_prompt, "user": ps_user}
        system_prompt = self._system_prompt(messages)
        if system_prompt:
            payload["system_prompt"] = system_prompt
 
        verbose_proxy_logger.info(
            "PSUserGuardrail pre_call: user=%s prompt_chars=%d", ps_user, len(user_prompt)
        )
        result = (await self._protect(payload)).get("result", {})
        section = result.get("prompt", {}) or {}
        action = section.get("action", "pass")
        violations = section.get("violations") or result.get("violations") or []
        verbose_proxy_logger.info(
            "PSUserGuardrail pre_call: PS action=%s (user=%s)", action, ps_user
        )
 
        if action == "block":
            raise ValueError(
                f"Blocked by Prompt Security, Violations: {', '.join(str(v) for v in violations) or 'policy'}"
            )
 
        if action == "modify":
            modified = section.get("modified_text")
            if modified:
                # Replace the last user message with the sanitized text
                for i in range(len(messages) - 1, -1, -1):
                    if messages[i].get("role") == "user":
                        messages[i]["content"] = modified
                        break
                data["messages"] = messages
        return data
 
    # ---- post-call: scan the model's response ----------------------------
 
    async def async_post_call_success_hook(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        response: Any,
    ) -> Any:
        try:
            choices = getattr(response, "choices", None)
            if not choices:
                return response
            msg = getattr(choices[0], "message", None)
            reply = getattr(msg, "content", None) if msg else None
            if not reply or not isinstance(reply, str):
                return response
 
            ps_user = self._resolve_user(data)
            payload = {"response": reply, "user": ps_user}
            result = (await self._protect(payload)).get("result", {})
            section = result.get("response", {}) or {}
            action = section.get("action", "pass")
            violations = section.get("violations") or result.get("violations") or []
            verbose_proxy_logger.info(
                "PSUserGuardrail post_call: PS action=%s (user=%s)", action, ps_user
            )
 
            if action == "block":
                raise ValueError(
                    f"Blocked by Prompt Security, Violations: {', '.join(str(v) for v in violations) or 'policy'}"
                )
            if action == "modify":
                modified = section.get("modified_text")
                if modified:
                    choices[0].message.content = modified
        except ValueError:
            raise
        except Exception as e:
            # Fail-open on unexpected errors in the post-call path so a PS hiccup
            # doesn't blank out an already-generated response. Adjust to taste.
            verbose_proxy_logger.error("PSUserGuardrail post_call error: %s", e)
        return response
