"""Provision an Atlas account with python -m app.accounts USERNAME [--admin]."""

import argparse
import getpass
import secrets
import sys
import warnings

from psycopg.errors import UniqueViolation

from app.auth import normalize_username, password_digest, valid_username
from app.db import connection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    parser.add_argument("--admin", action="store_true")
    args = parser.parse_args()
    username = normalize_username(args.username)
    if not valid_username(username):
        parser.error("Use 3 to 64 letters, digits, dots, hyphens or underscores, starting with a letter or digit.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            password = getpass.getpass("Password: ")
            confirmation = getpass.getpass("Confirm password: ")
    except (getpass.GetPassWarning, EOFError):
        sys.exit("Run this command in an interactive terminal with hidden input.")
    if password != confirmation or not 12 <= len(password) <= 256 or not password.isprintable():
        parser.error("Passwords must match and contain 12 to 256 printable characters.")
    salt = secrets.token_bytes(16)
    digest = password_digest(password, salt)
    try:
        with connection() as conn:
            conn.execute(
                "INSERT INTO auth_users(username, password_salt, password_hash, is_admin) VALUES (%s, %s, %s, %s)",
                (username, salt, digest, args.admin),
            )
    except UniqueViolation:
        sys.exit("That Atlas username already exists.")
    print(f"Created {'administrator' if args.admin else 'member'} account {username}.")


if __name__ == "__main__":
    main()
