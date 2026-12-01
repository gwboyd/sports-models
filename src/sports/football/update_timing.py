"""Timing shared by automatic reconciliation and manual job presentation."""

from datetime import timedelta

# One hour for Scheduler delivery, one for Lambda's asynchronous queue, plus
# the final execution/retry overhead. Keep aligned with template.yaml.
DELIVERY_EXPIRY = timedelta(hours=3)
# Do not retire a claim that could still belong to a 900-second invocation.
STALE_CLAIM_AGE = timedelta(minutes=30)
