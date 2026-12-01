import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


@pytest.mark.parametrize("keys", [{}, {"ADMIN_API_KEY": "", "READ_API_KEY": "   "}, {"READ_API_KEY": "reader"}])
def test_missing_keys_do_not_break_startup_or_allow_access(keys):
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(f"""
            import os
            import dotenv
            dotenv.load_dotenv = lambda: None
            for key in ('ADMIN_API_KEY', 'FRONT_END_API_KEY', 'READ_API_KEY', 'NBA_API_KEY', 'AWS_API_KEY', 'LOCALHOST'):
                os.environ.pop(key, None)
            os.environ.update({keys!r})
            import main
            from fastapi.testclient import TestClient
            client = TestClient(main.app)
            assert client.get('/health').status_code == 200
            assert client.get('/nfl-picks').status_code == 401
            assert client.get('/nfl-picks', headers={{'Authorization': 'unknown'}}).status_code == 401
            assert client.get('/nfl-picks', headers={{'Authorization': '   '}}).status_code == 401
            if 'READ_API_KEY' in os.environ and os.environ['READ_API_KEY'].strip():
                assert main.api_key_auth('reader') == ['read']
                assert client.get('/model-update-jobs/anything', headers={{'Authorization': 'reader'}}).status_code == 403
            else:
                assert main.API_KEYS == {{}}
        """)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_dotenv_is_loaded_before_database_configuration():
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent("""
            import os
            import dotenv
            dotenv.load_dotenv = lambda: os.environ.update(SUPABASE_SCHEMA='audit_schema')
            import main
            from src.utils.db import sports_models_db
            assert sports_models_db.SCHEMA == 'audit_schema'
        """)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
