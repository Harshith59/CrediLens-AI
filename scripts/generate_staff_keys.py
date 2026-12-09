from __future__ import annotations

import argparse
import json
import secrets


def build_staff_key_config(
    *,
    role: str,
    subject: str,
    tenant_id: str,
    key: str | None = None,
) -> tuple[str, dict[str, dict[str, str]]]:
    if role not in {"analyst", "reviewer", "admin"}:
        raise ValueError("role must be analyst, reviewer, or admin")
    if not subject.strip():
        raise ValueError("subject cannot be blank")
    if not tenant_id.strip():
        raise ValueError("tenant_id cannot be blank")

    generated_key = key or secrets.token_urlsafe(48)
    if len(generated_key) < 32:
        raise ValueError("API key must be at least 32 characters")

    config = {
        generated_key: {
            "role": role,
            "subject": subject.strip(),
            "tenant_id": tenant_id.strip(),
        }
    }
    return generated_key, config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a staff API key configuration without writing secrets to disk."
    )
    parser.add_argument("--role", choices=["analyst", "reviewer", "admin"], default="analyst")
    parser.add_argument("--subject", default="local-team")
    parser.add_argument("--tenant-id", default="local-team")
    args = parser.parse_args()

    key, config = build_staff_key_config(
        role=args.role,
        subject=args.subject,
        tenant_id=args.tenant_id,
    )
    print("CREDILENS_API_KEYS=" + json.dumps(config, separators=(",", ":")))
    print("Keep this value in the deployment secret manager or process environment.")
    print("The value will not be written to this repository.")


if __name__ == "__main__":
    main()
