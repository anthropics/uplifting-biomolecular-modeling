# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Check that a public search stops if an unused copy of the model chooses another server."""

import os
import subprocess
import sys

import pytest

import opt_core

INSTALLED = 'DEFAULT = "https://api.colabfold.com"\nURL = "https://api.colabfold.com"\nRETRIES = 5\n'
# Creating a connection object doesn't contact the server.
SEARCH = """import http.client, model.search
from opt_core import servers
servers.gate("test", "", templates=["model"]), servers.allow("api.colabfold.com")
http.client.HTTPConnection("api.colabfold.com")
"""


@pytest.mark.parametrize(
    "copy, code",
    [
        ('URL = "https://msa.example.org"', 3),
        (INSTALLED.replace("URL =", "URL = os.getenv('MY_SERVER') or"), 3),
        (INSTALLED.replace("5", "9  # See 'https://example.org'."), 0),
        (INSTALLED, 0),
    ],
)
def test_copy_in_the_working_directory(tmp_path, copy, code):
    for folder, text in ("installed", INSTALLED), ("work", copy):
        (tmp_path / folder / "model").mkdir(parents=True)
        (tmp_path / folder / "model/search.py").write_text(text)
    (script := tmp_path / "installed/main.py").write_text(SEARCH)
    env = {"PYTHONPATH": os.path.dirname(opt_core.__path__[0])}
    assert subprocess.call([sys.executable, "-S", script], cwd=tmp_path / "work", env=env) == code
