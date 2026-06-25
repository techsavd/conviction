"""Optional integrations. Importing this package must not pull heavy deps.

Each integration submodule imports its third-party dependency lazily, inside the
functions that need it, so the conviction core stays stdlib-only.
"""
