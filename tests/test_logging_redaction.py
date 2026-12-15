import logging

from core.monitoring.logging_config import SecretRedactionFilter


def test_redacts_secret_assignments_and_formatted_arguments():
    record = logging.LogRecord(
        name="agron.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="password=%s api_key='private value' access_token: abc123",
        args=("hunter2",),
        exc_info=None,
    )

    assert SecretRedactionFilter().filter(record) is True
    rendered = record.getMessage()

    assert "hunter2" not in rendered
    assert "private value" not in rendered
    assert "abc123" not in rendered
    assert rendered.count("[REDACTED]") == 3


def test_redacts_bearer_authorization_header():
    record = logging.LogRecord(
        name="agron.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="request Authorization: Bearer abc.def.ghi completed",
        args=(),
        exc_info=None,
    )

    SecretRedactionFilter().filter(record)

    assert "abc.def.ghi" not in record.getMessage()
    assert "Authorization: Bearer [REDACTED]" in record.getMessage()
