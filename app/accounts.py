"""Create an Atlas account or reset its password from a trusted terminal."""

import argparse
import getpass
import sys
import warnings

from psycopg.errors import UniqueViolation

from app.auth import (
    PASSWORD_REQUIREMENTS,
    USERNAME_REQUIREMENTS,
    create_account,
    new_password_hash,
    normalize_username,
    valid_password,
    valid_username,
)
from app.db import connection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--admin", action="store_true", help="Create an administrator account")
    action.add_argument("--reset-password", action="store_true", help="Set a new password for an existing account")
    args = parser.parse_args()
    username = normalize_username(args.username)
    if not valid_username(username):
        parser.error(USERNAME_REQUIREMENTS)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            password = getpass.getpass("New password: " if args.reset_password else "Password: ")
            confirmation = getpass.getpass("Confirm password: ")
    except (getpass.GetPassWarning, EOFError):
        sys.exit("Run this command in an interactive terminal with hidden input.")
    if password != confirmation:
        parser.error("Passwords must match.")
    if not valid_password(password):
        parser.error(PASSWORD_REQUIREMENTS)
    if args.reset_password:
        salt, digest = new_password_hash(password)
        with connection() as conn:
            account = conn.execute(
                "UPDATE auth_users SET password_salt=%s, password_hash=%s WHERE username=%s RETURNING id",
                (salt, digest, username),
            ).fetchone()
            if account is None:
                sys.exit(f"No Atlas account named {username}.")
            conn.execute("DELETE FROM auth_sessions WHERE user_id=%s", (account["id"],))
        print(f"Reset password for {username} and signed out its existing sessions.")
        return

    try:
        with connection() as conn:
            create_account(conn, username, password, is_admin=args.admin)
    except UniqueViolation:
        sys.exit("That Atlas username already exists.")
    print(f"Created {'administrator' if args.admin else 'member'} account {username}.")


if __name__ == "__main__":
    main()
