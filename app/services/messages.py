from datetime import datetime, timezone

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chat, Message
from app.db.session import AsyncSessionLocal

DEFAULT_HISTORY_LIMIT = 12


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MessageService:
    async def get_history(
        self,
        chat_id: int,
        db: AsyncSession,
        limit: int | None = None,
        include_sources: bool = False,
    ) -> list[dict]:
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
        history = []
        for message in result.scalars().all():
            item = {"role": message.role, "content": message.content}
            if include_sources:
                item["sources"] = message.sources or []
            history.append(item)
        return history

    async def add_message(
        self,
        chat_id: int,
        role: str,
        content: str,
        db: AsyncSession,
        sources: list[dict] | None = None,
    ) -> Message:
        message = Message(chat_id=chat_id, role=role, content=content, sources=sources)
        db.add(message)
        await db.execute(update(Chat).where(Chat.id == chat_id).values(updated_at=_utcnow()))
        await db.commit()
        await db.refresh(message)
        return message

    async def add_message_standalone(
        self,
        chat_id: int,
        role: str,
        content: str,
        sources: list[dict] | None = None,
    ) -> None:
        async with AsyncSessionLocal() as db:
            await self.add_message(chat_id, role, content, db, sources=sources)


message_service = MessageService()
