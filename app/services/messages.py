from datetime import datetime, timezone

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chat, Message
from app.db.session import AsyncSessionLocal

DEFAULT_HISTORY_LIMIT = 12


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MessageService:
    async def get_history(
        self, chat_id: int, db: AsyncSession, limit: int | None = None
    ) -> list[dict[str, str]]:
        if limit is not None and limit > 0:
            recent_ids = (
                select(Message.id)
                .where(Message.chat_id == chat_id)
                .order_by(Message.id.desc())
                .limit(limit)
            )
            stmt = select(Message).where(Message.id.in_(recent_ids)).order_by(Message.id)
        else:
            stmt = select(Message).where(Message.chat_id == chat_id).order_by(Message.id)
        result = await db.execute(stmt)
        return [{"role": m.role, "content": m.content} for m in result.scalars().all()]

    async def add_message(
        self, chat_id: int, role: str, content: str, db: AsyncSession
    ) -> Message:
        message = Message(chat_id=chat_id, role=role, content=content)
        db.add(message)
        await db.execute(update(Chat).where(Chat.id == chat_id).values(updated_at=_utcnow()))
        await db.commit()
        await db.refresh(message)
        return message

    async def add_message_standalone(self, chat_id: int, role: str, content: str) -> None:
        async with AsyncSessionLocal() as db:
            await self.add_message(chat_id, role, content, db)

    async def clear_chat(self, chat_id: int, db: AsyncSession) -> None:
        await db.execute(delete(Message).where(Message.chat_id == chat_id))
        await db.commit()


message_service = MessageService()
