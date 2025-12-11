import time
from typing import Any
from uuid import uuid4

from src.agents.base import BaseAgent
from src.models import (
    AgentType,
    ConversationContext,
    ConversationMessage,
)

class MemoryAgent(BaseAgent[dict[str, Any], ConversationContext | None]):
    """
    Conversation memory management agent.
    Stores message history, retrieves context, cleans up old conversations.
    """
    agent_type = AgentType.MEMORY

    MAX_MESSAGES_PER_CONVERSATION = 50
    CONVERSATION_TTL_SECONDS = 3600

    def __init__(self) -> None:
        super().__init__()
        self._conversations: dict[str, ConversationContext] = {}
        self.logger.info(
            "MemoryAgent initialized",
            max_messages=self.MAX_MESSAGES_PER_CONVERSATION,
            ttl_seconds=self.CONVERSATION_TTL_SECONDS
        )

    async def process(self, input_data: dict[str, Any]) -> ConversationContext | None:
        """
        Process memory action.
        Supported actions: get, add, create, clear
        """
        action = input_data.get("action", "get")
        if action == "get":
            return await self._get_conversation(input_data)
        elif action == "add":
            return await self._add_message(input_data)
        elif action == "create":
            return await self._create_conversation(input_data)
        elif action == "clear":
            return await self._clear_conversation(input_data)
        else:
            raise ValueError(f"Invalid action: {action}")

    async def _get_conversation(
        self,
        input_data: dict[str, Any]
    ) -> ConversationContext | None:
        """
        Returns context for a conversation id if present.
        """
        conversation_id = input_data.get("conversation_id")
        if not conversation_id:
            return None
        context = self._conversations.get(conversation_id)
        if context:
            self.logger.debug(
                "conversation found",
                conversation_id=conversation_id,
                message_count=len(context.messages)
            )
        return context

    async def _add_message(
        self,
        input_data: dict[str, Any]
    ) -> ConversationContext | None:
        """
        Adds a message. Creates conversation if missing. FIFO if limit reached.
        """
        conversation_id = input_data.get("conversation_id")
        user_id = input_data.get("user_id", "unknown")
        message_data = input_data.get("message")

        if isinstance(message_data, dict):
            message = ConversationMessage(**message_data)
        elif isinstance(message_data, ConversationMessage):
            message = message_data
        else:
            raise ValueError("message must be dict or ConversationMessage")

        if conversation_id and conversation_id in self._conversations:
            context = self._conversations[conversation_id]
        else:
            conversation_id = conversation_id or str(uuid4())
            context = ConversationContext(
                conversation_id=conversation_id,
                user_id=user_id,
                messages=[]
            )
            self._conversations[conversation_id] = context

        context.messages.append(message)

        if len(context.messages) > self.MAX_MESSAGES_PER_CONVERSATION:
            context.messages = context.messages[-self.MAX_MESSAGES_PER_CONVERSATION:]
            self.logger.debug(
                "message limit reached, truncated",
                conversation_id=conversation_id,
                limit=self.MAX_MESSAGES_PER_CONVERSATION
            )

        from datetime import datetime
        context.updated_at = datetime.utcnow()

        self.logger.debug(
            "message added",
            conversation_id=conversation_id,
            role=message.role,
            message_count=len(context.messages)
        )

        return context

    async def _create_conversation(
        self,
        input_data: dict[str, Any]
    ) -> ConversationContext:
        """
        Creates new conversation for given user_id.
        """
        user_id = input_data.get("user_id", "unknown")
        conversation_id = str(uuid4())
        context = ConversationContext(
            conversation_id=conversation_id,
            user_id=user_id,
            messages=[]
        )
        self._conversations[conversation_id] = context
        self.logger.info(
            "conversation created",
            conversation_id=conversation_id,
            user_id=user_id
        )
        return context

    async def _clear_conversation(
        self,
        input_data: dict[str, Any]
    ) -> None:
        """
        Removes conversation from memory.
        """
        conversation_id = input_data.get("conversation_id")
        if conversation_id and conversation_id in self._conversations:
            del self._conversations[conversation_id]
            self.logger.info(
                "conversation deleted",
                conversation_id=conversation_id
            )
        return None

    def cleanup_old_conversations(self) -> int:
        """
        Removes inactive conversations older than CONVERSATION_TTL_SECONDS.
        """
        from datetime import datetime, timedelta
        cutoff = datetime.utcnow() - timedelta(
            seconds=self.CONVERSATION_TTL_SECONDS
        )
        old_ids = [
            cid for cid, ctx in self._conversations.items()
            if ctx.updated_at < cutoff
        ]
        for cid in old_ids:
            del self._conversations[cid]
        if old_ids:
            self.logger.info(
                "old conversations cleaned up",
                count=len(old_ids)
            )
        return len(old_ids)

    def get_stats(self) -> dict[str, Any]:
        """
        Returns statistics for monitoring and debugging.
        """
        total_messages = sum(
            len(ctx.messages) for ctx in self._conversations.values()
        )
        return {
            "active_conversations": len(self._conversations),
            "total_messages": total_messages,
            "max_messages_per_conversation": self.MAX_MESSAGES_PER_CONVERSATION,
            "ttl_seconds": self.CONVERSATION_TTL_SECONDS
        }
