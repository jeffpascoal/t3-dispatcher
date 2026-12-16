from __future__ import annotations

import os
from pathlib import Path

import pytest

from t3_dispatcher.__main__ import main
from t3_dispatcher.auth import StaticBearerTokenVerifier, hash_token


@pytest.mark.asyncio
async def test_mint_token_outputs_verifiable_pair(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["mint-token", "ops-bot"])
    assert rc == 0
    out = capsys.readouterr()
    assert out.err == ""

    lines = out.out.splitlines()
    hash_line = next(line for line in lines if line.startswith("ops-bot:"))
    client_id, digest = hash_line.split(":", 1)
    assert client_id == "ops-bot"

    raw_token = lines[-1]
    assert digest == hash_token(raw_token)

    tokens_file = tmp_path / "tokens.sha256"
    tokens_file.write_text(hash_line + "\n", encoding="utf-8")
    os.chmod(tokens_file, 0o600)

    verifier = StaticBearerTokenVerifier(tokens_file)
    access = await verifier.verify_token(raw_token)
    assert access is not None
    assert access.client_id == "ops-bot"


@pytest.mark.parametrize(
    "client_id",
    [
        "",
        "   ",
        " bot",
        "bot\t",
        "bot\n",
        "bot:1",
        "bot one",
        "bot\nid",
        "bot\x00id",
        "bot\x1bid",
        "bot\x7f",
    ],
)
def test_mint_token_rejects_invalid_client_id(
    client_id: str, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["mint-token", client_id])
    assert rc == 2
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err != ""
