"""Unit tests for model client factory and payload formatting."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from model_client import (
    LlamaCppClient,
    LlamaCppServerClient,
    OllamaClient,
    TransformersClient,
    get_model_client,
)


def test_get_model_client_factory() -> None:
    assert isinstance(get_model_client("ollama"), OllamaClient)
    assert isinstance(get_model_client("llamacpp_server"), LlamaCppServerClient)
    assert isinstance(get_model_client("transformers"), TransformersClient)
    assert isinstance(get_model_client("llamacpp"), LlamaCppClient)
    with pytest.raises(ValueError):
        get_model_client("unknown_backend")


def test_llamacpp_server_client_sends_multimodal_payload() -> None:
    client = LlamaCppServerClient(base_url="http://127.0.0.1:8080", model_name="test-model")
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": '{"patient_info_present": false, "results": []}'}}]
    }
    mock_resp.raise_for_status = MagicMock()

    with patch("model_client.requests.post", return_value=mock_resp) as post_mock:
        out = client.generate(
            prompt="Extract",
            system_prompt="System",
            images=[b"fake_png_bytes"],
            temperature=0.0,
            json_mode=True,
        )

    assert '"results": []' in out
    payload = post_mock.call_args.kwargs["json"]
    assert payload["response_format"] == {"type": "json_object"}
    user_content = payload["messages"][1]["content"]
    assert isinstance(user_content, list)
    assert user_content[0]["type"] == "image_url"
    assert user_content[0]["image_url"]["url"].startswith("data:image/png;base64,")
