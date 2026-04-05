import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock
from misalign.core.api import run_with_backoff


class TestRunWithBackoff:
    def test_success_first_try(self):
        mock_fn = AsyncMock(return_value="ok")
        result = asyncio.run(run_with_backoff(mock_fn, max_retries=3))
        assert result == "ok"
        assert mock_fn.call_count == 1

    def test_retry_on_rate_limit(self):
        import anthropic
        error = anthropic.RateLimitError(
            message="rate limited",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        mock_fn = AsyncMock(side_effect=[error, error, "ok"])
        result = asyncio.run(run_with_backoff(mock_fn, max_retries=3, initial_delay=0.01))
        assert result == "ok"
        assert mock_fn.call_count == 3

    def test_raises_after_max_retries(self):
        import anthropic
        error = anthropic.RateLimitError(
            message="rate limited",
            response=MagicMock(status_code=429, headers={}),
            body=None,
        )
        mock_fn = AsyncMock(side_effect=[error, error, error, error])
        with pytest.raises(anthropic.RateLimitError):
            asyncio.run(run_with_backoff(mock_fn, max_retries=3, initial_delay=0.01))



class TestModelCosts:
    def test_haiku_in_registry(self):
        from misalign.core.api import MODEL_COSTS
        assert "haiku" in MODEL_COSTS

    def test_sonnet_in_registry(self):
        from misalign.core.api import MODEL_COSTS
        assert "sonnet" in MODEL_COSTS

    def test_opus_in_registry(self):
        from misalign.core.api import MODEL_COSTS
        assert "opus" in MODEL_COSTS

    def test_model_has_required_fields(self):
        from misalign.core.api import MODEL_COSTS
        for name, info in MODEL_COSTS.items():
            assert "id" in info
            assert "input_cost_per_mtok" in info
            assert "output_cost_per_mtok" in info


class TestComputeCost:
    def test_zero_tokens(self):
        from misalign.core.api import compute_cost
        from unittest.mock import MagicMock
        usage = MagicMock(input_tokens=0, output_tokens=0)
        assert compute_cost(usage, "haiku") == 0.0

    def test_positive_cost(self):
        from misalign.core.api import compute_cost
        from unittest.mock import MagicMock
        usage = MagicMock(input_tokens=1000, output_tokens=100)
        cost = compute_cost(usage, "haiku")
        assert cost > 0

    def test_sonnet_costs_more_than_haiku(self):
        from misalign.core.api import compute_cost
        from unittest.mock import MagicMock
        usage = MagicMock(input_tokens=1000, output_tokens=100)
        haiku_cost = compute_cost(usage, "haiku")
        sonnet_cost = compute_cost(usage, "sonnet")
        assert sonnet_cost > haiku_cost


class TestCallModelJson:
    def test_passes_output_config_and_parses_json(self):
        from misalign.core.api import call_model_json
        schema = {
            "type": "object",
            "properties": {"category": {"type": "string"}},
            "required": ["category"],
            "additionalProperties": False,
        }
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text='{"category": "test"}')]
        mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)

        aclient = MagicMock()
        aclient.messages = MagicMock()
        aclient.messages.create = AsyncMock(return_value=mock_response)

        result, response = asyncio.run(
            call_model_json(aclient, "model-id", "prompt", schema=schema)
        )

        assert result == {"category": "test"}
        assert response is mock_response
        call_kwargs = aclient.messages.create.call_args
        assert "output_config" in call_kwargs.kwargs
        assert call_kwargs.kwargs["output_config"]["format"]["type"] == "json_schema"
        assert call_kwargs.kwargs["output_config"]["format"]["schema"] is schema


class TestGetAsyncClient:
    def test_returns_async_client(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        from misalign.core.api import get_async_client
        import anthropic
        client = get_async_client()
        assert isinstance(client, anthropic.AsyncAnthropic)
