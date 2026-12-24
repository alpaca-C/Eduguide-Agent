"""Tenant/owner identifiers shared by every storage layer.

Before accounts existed, uploads, notes, quizzes and chapter rows had no
owner.  That data belongs to the dev/legacy tenant: it is reachable when
auth is disabled (owner ``"local"``) or by records with no owner field, and
real user ids never collide with it.

Keeping this in a standalone module avoids storage layers importing the API
package just for a string normalizer.
"""

from __future__ import annotations

LEGACY_OWNERS = frozenset({"", "local"})


def tenant_key(owner_id: str) -> str:
    """Normalize an owner id for storage keys ("" == legacy/dev tenant)."""
    owner = owner_id or ""
    return "" if owner in LEGACY_OWNERS else owner
