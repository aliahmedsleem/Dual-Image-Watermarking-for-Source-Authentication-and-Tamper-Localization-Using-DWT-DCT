"""Provision or rotate a local authority's bearer key from the server console."""
import argparse
import hashlib
import secrets

from app import connect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--rotate", action="store_true")
    args = parser.parse_args()
    name = args.name.strip()
    if not 1 <= len(name) <= 100:
        parser.error("Use a name between 1 and 100 characters.")
    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode()).digest()
    with connect() as db:
        if args.rotate:
            if not db.execute("UPDATE authorities SET digest=? WHERE name=?", (digest, name)).rowcount:
                parser.error("Unknown authority.")
        else:
            if not db.execute("INSERT OR IGNORE INTO authorities VALUES (?,?)", (name,digest)).rowcount:
                parser.error("Authority exists. Use --rotate to replace its key.")
    print("Keep this issuance key private:", token)


if __name__ == "__main__":
    main()
