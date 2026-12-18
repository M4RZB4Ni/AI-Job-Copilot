from decimal import Decimal
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from httpx2 import Request as HTTPRequest, Response as HTTPResponse
from psycopg import OperationalError
from psycopg_pool import PoolTimeout

# No provider calls or real credentials are needed for these tests.
with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
    from app.services import llm
    from app import main

from app.core.cost_logger import CostLogger
from app.core.exceptions import JobAnalysisError, UsageLogError
from app.core.exceptions import LLMProviderError
from app.services.providers import anthropic_provider


class AnalysisUsageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.usage_logger = AsyncMock()
        self.response = SimpleNamespace(
            model="claude-sonnet-5",
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
            content=[SimpleNamespace(type="tool_use", input={
                "role": "Engineer", "seniority": "Senior",
                "key_requirements": ["Python"], "red_flags": [],
                "matching_experience": [], "tailored_suggestions": [], "gaps": [],
            })],
        )
        self.create = AsyncMock(return_value=self.response)
        self.provider = anthropic_provider.AnthropicProvider(
            "test-key", "claude-sonnet-5", Decimal(2), Decimal(10),
        )
        self.patches = [
            patch.object(self.provider._client.messages, "create", self.create),
            patch.object(llm, "_retrieve_experience", return_value=[]),
        ]
        for mock_patch in self.patches:
            mock_patch.start()
            self.addCleanup(mock_patch.stop)

    async def test_success_logs_provider_model_tokens_and_cost(self):
        result = await llm.analyze_job_posting("Engineer posting", provider=self.provider, usage_logger=self.usage_logger)
        self.assertEqual(result.role, "Engineer")
        self.usage_logger.log_usage.assert_awaited_once_with(
            endpoint="/analyze", model="claude-sonnet-5",
            input_tokens=1000, output_tokens=100, cost_usd=Decimal("0.003"),
        )

    async def test_billable_response_is_logged_before_parse_failure(self):
        self.response.content = []
        with self.assertRaises(JobAnalysisError):
            await llm.analyze_job_posting("Engineer posting", provider=self.provider, usage_logger=self.usage_logger)
        self.usage_logger.log_usage.assert_awaited_once()

    async def test_database_failure_preserves_analysis(self):
        for failure in (OperationalError("secret-dsn"), PoolTimeout("secret-dsn")):
            with self.subTest(failure=failure):
                pool = MagicMock()
                connection = AsyncMock()
                connection.execute.side_effect = failure
                pool.connection.return_value.__aenter__.return_value = connection
                with patch("app.core.cost_logger.AsyncConnectionPool", return_value=pool):
                    usage_logger = CostLogger("postgresql://localhost/test")
                result = await llm.analyze_job_posting("Engineer posting", provider=self.provider, usage_logger=usage_logger)
                self.assertEqual(result.role, "Engineer")

    async def test_empty_input_does_not_call_provider_or_log_usage(self):
        with self.assertRaises(JobAnalysisError):
            await llm.analyze_job_posting(" ", provider=self.provider, usage_logger=self.usage_logger)
        self.create.assert_not_awaited()
        self.usage_logger.log_usage.assert_not_awaited()

    async def test_provider_connection_failure_is_not_logged_as_usage(self):
        self.create.side_effect = anthropic_provider.APIConnectionError(
            request=HTTPRequest("POST", "https://example.test/messages")
        )
        with self.assertRaises(LLMProviderError):
            await llm.analyze_job_posting("Engineer posting", provider=self.provider, usage_logger=self.usage_logger)
        self.usage_logger.log_usage.assert_not_awaited()

    async def test_api_errors_use_specific_provider_message_and_existing_status(self):
        cases = [
            (anthropic_provider.BadRequestError, 400, 400, "Claude API rejected the request"),
            (anthropic_provider.APIStatusError, 500, 502, "Claude API error"),
        ]
        for error_type, provider_status, app_status, prefix in cases:
            with self.subTest(error_type=error_type):
                self.create.side_effect = error_type(
                    "SDK fallback message",
                    response=HTTPResponse(
                        provider_status,
                        request=HTTPRequest("POST", "https://example.test/messages"),
                    ),
                    body={"error": {"message": "Specific provider message"}},
                )
                with self.assertRaises(LLMProviderError) as caught:
                    await llm.analyze_job_posting("Engineer posting", provider=self.provider, usage_logger=self.usage_logger)
                self.assertEqual(caught.exception.status_code, app_status)
                self.assertEqual(caught.exception.message, f"{prefix}: Specific provider message")
        self.usage_logger.log_usage.assert_not_awaited()

    async def test_unexpected_api_error_bodies_fall_back_without_crashing(self):
        bodies: list[object | None] = [
            None, "Non-JSON error response", [], {},
            {"error": None}, {"error": "Unexpected string"}, {"error": []},
            {"error": {}}, {"error": {"message": None}},
            {"error": {"message": 123}}, {"error": {"message": []}},
            {"error": {"message": ""}}, {"error": {"message": "   "}},
        ]
        for error_type, provider_status, app_status in (
            (anthropic_provider.BadRequestError, 400, 400), (anthropic_provider.APIStatusError, 500, 502)
        ):
            for body in bodies:
                with self.subTest(error_type=error_type, body=body):
                    self.create.side_effect = error_type(
                        "SDK fallback message",
                        response=HTTPResponse(
                            provider_status,
                            request=HTTPRequest("POST", "https://example.test/messages"),
                        ),
                        body=body,
                    )
                    with self.assertRaises(LLMProviderError) as caught:
                        await llm.analyze_job_posting("Engineer posting", provider=self.provider, usage_logger=self.usage_logger)
                    self.assertEqual(caught.exception.status_code, app_status)
                    self.assertTrue(caught.exception.message.endswith(": SDK fallback message"))
        self.usage_logger.log_usage.assert_not_awaited()

    async def test_timeout_uses_specific_handler_before_connection_handler(self):
        self.create.side_effect = anthropic_provider.APITimeoutError(
            request=HTTPRequest("POST", "https://example.test/messages")
        )
        with self.assertRaises(LLMProviderError) as caught:
            await llm.analyze_job_posting("Engineer posting", provider=self.provider, usage_logger=self.usage_logger)
        self.assertEqual(caught.exception.status_code, 504)
        self.usage_logger.log_usage.assert_not_awaited()


class ApplicationLifespanTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pool = MagicMock()
        self.pool.open = AsyncMock()
        self.pool.close = AsyncMock()
        connection = AsyncMock()
        cursor = AsyncMock()
        cursor.fetchone.return_value = {"table_name": "usage_log"}
        connection.execute.return_value = cursor
        self.pool.connection.return_value.__aenter__.return_value = connection
        with patch("app.core.cost_logger.AsyncConnectionPool", return_value=self.pool):
            self.usage_logger = CostLogger("postgresql://localhost/test")

    async def test_startup_initializes_and_shutdown_closes_logger(self):
        application = FastAPI()
        with patch.object(main, "CostLogger", return_value=self.usage_logger):
            async with main.lifespan(application):
                self.pool.open.assert_awaited_once()
                self.assertIs(application.state.cost_logger, self.usage_logger)
                self.pool.close.assert_not_awaited()
        self.pool.close.assert_awaited_once()

    async def test_initialization_error_prevents_startup_and_closes_logger(self):
        self.pool.open.side_effect = OperationalError("unavailable")
        application = FastAPI()
        with patch.object(main, "CostLogger", return_value=self.usage_logger):
            with self.assertRaises(UsageLogError):
                async with main.lifespan(application):
                    self.fail("Application must not start without usage storage")
        self.pool.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
