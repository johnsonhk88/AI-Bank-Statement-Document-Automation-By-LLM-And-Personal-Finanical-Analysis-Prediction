from sqlalchemy import select

from app.config import settings
from app.core.security import hash_password
from app.db.session import AsyncSessionLocal
from app.models.user import User


async def ensure_admin() -> None:
    """Create or update the seeded admin so infra/.env always wins."""
    email = (settings.ADMIN_EMAIL or "").strip()
    password = settings.ADMIN_PASSWORD or ""
    password_hash = settings.ADMIN_PASSWORD_HASH or ""
    # Plain ADMIN_PASSWORD always wins over a stale ADMIN_PASSWORD_HASH.
    if password:
        password_hash = hash_password(password)
        settings.ADMIN_PASSWORD_HASH = password_hash
    if not email or not password_hash:
        return

    async with AsyncSessionLocal() as db:
        by_email = await db.execute(select(User).where(User.email == email))
        user = by_email.scalar_one_or_none()
        if user is None:
            any_admin = await db.execute(select(User).where(User.is_admin.is_(True)).limit(1))
            user = any_admin.scalar_one_or_none()
        if user is None:
            db.add(User(email=email, password_hash=password_hash, is_admin=True))
        else:
            user.email = email
            user.password_hash = password_hash
            user.is_admin = True
        await db.commit()
