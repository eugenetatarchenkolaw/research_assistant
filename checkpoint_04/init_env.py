import secrets
from pathlib import Path

if __name__ == "__main__":
    template = Path(".env.example").read_text(encoding="utf8")
    for key in ("JWT_SECRET", "POSTGRES_PASSWORD", "ADMIN_PASSWORD"):
        template = template.replace(f"{key}=\n", f"{key}={secrets.token_hex(32)}\n")
    with Path(".env").open("x", encoding="utf8") as out:
        out.write(template)
