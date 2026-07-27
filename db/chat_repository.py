"""
DB repository for chat persistence.
Tables: tblConversation, tblMessages, tblChatQuery

Row design: one tblMessages row = one full exchange.
  - UserMessage filled on user send  â†’ returns MessageId
  - BotMessage  filled on bot reply  â†’ UPDATE same row
"""
from db_pool import get_cursor
from utils.logger import log
from utils.logger import redact_sensitive


def get_user_keycode(username: str) -> str | None:
    """Look up the KeyCode for a given username in tblusers. Returns None if not found."""
    if not username:
        return None
    try:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT TOP 1 KeyCode FROM tblusers WHERE UserName = ?",
                username,
            )
            row = cursor.fetchone()
            return str(row[0]) if row and row[0] is not None else None
    except Exception as e:
        log.warning("DB: get_user_keycode failed (username=%s): %s", username, e)
        return None


def create_conversation(user_id: str = None) -> int:
    """Insert a new conversation row and return ConversationId (INT).
    user_id is the KeyCode looked up from tblusers (optional)."""
    with get_cursor(commit=True) as cursor:
        if user_id:
            cursor.execute(
                "INSERT INTO tblConversation (UserId) OUTPUT INSERTED.ConversationId VALUES (?)",
                user_id,
            )
        else:
            cursor.execute(
                "INSERT INTO tblConversation OUTPUT INSERTED.ConversationId DEFAULT VALUES"
            )
        row = cursor.fetchone()
        conv_id = row[0]
        log.debug("DB: created conversation %d (user_id=%s)", conv_id, user_id or "none")
        return conv_id


def rename_conversation(conversation_id: int, title: str) -> bool:
    """Update the Title of a conversation. Pass empty string to clear (reverts to first message)."""
    try:
        with get_cursor(commit=True) as cursor:
            cursor.execute(
                "UPDATE tblConversation SET Title = ? WHERE ConversationId = ?",
                title.strip() or None, conversation_id,
            )
        log.debug("DB: renamed conversation %d to '%s'", conversation_id, title[:50])
        return True
    except Exception as e:
        log.error("DB: rename_conversation failed (conv=%d): %s", conversation_id, e)
        return False


def toggle_pin_conversation(conversation_id: int, is_pinned: bool) -> bool:
    """Set or unset the IsPinned flag for a conversation."""
    try:
        with get_cursor(commit=True) as cursor:
            cursor.execute(
                "UPDATE tblConversation SET IsPinned = ? WHERE ConversationId = ?",
                1 if is_pinned else 0, conversation_id,
            )
        log.debug("DB: pin conversation %d â†’ %s", conversation_id, is_pinned)
        return True
    except Exception as e:
        log.error("DB: toggle_pin_conversation failed (conv=%d): %s", conversation_id, e)
        return False


def create_message(conversation_id: int, user_message: str) -> int:
    """
    Insert a new exchange row with the user's message.
    BotMessage starts as NULL â€” filled later via update_bot_message().
    Returns MessageId.
    """
    with get_cursor(commit=True) as cursor:
        cursor.execute(
            "INSERT INTO tblMessages (ConversationId, UserMessage) "
            "OUTPUT INSERTED.MessageId VALUES (?, ?)",
            conversation_id, user_message,
        )
        row = cursor.fetchone()
        msg_id = row[0]
        # If this is the conversation's first message, seed Title from it
        # (truncated) so history doesn't show NULL until the user renames.
        initial_title = (user_message or "").strip().replace("\n", " ")[:100]
        if initial_title:
            cursor.execute(
                "UPDATE tblConversation SET Title = ? "
                "WHERE ConversationId = ? AND Title IS NULL",
                initial_title, conversation_id,
            )
        log.debug("DB: created message %d (conv=%d)", msg_id, conversation_id)
        return msg_id


def _detect_bot_result(bot_message: str) -> int:
    """Determine if the bot gave a useful answer (1) or not (0).
    Returns 0 for no-result / error / not-found responses, 1 otherwise."""
    if not bot_message or not bot_message.strip():
        return 0
    msg_lower = bot_message.strip().lower()
    no_result_phrases = [
        "not found in the pdf",
        "was not found in the pdf documentation",
        "no data found",
        "no results found",
        "no result found",
        "no records found",
        "couldn't find any",
        "could not find any",
        "couldn't understand that query",
        "i'm not sure what you're asking",
        "not sure what you're asking",
        "please try rephrasing",
        "query failed to execute",
        "server error",
        "unable to process your request",
        "having trouble understanding",
        "not available in the current",
        "no context available",
        "not specified in the context",
        "i don't have information on that topic",
        "i'm sorry, i don't have information",
        "an error occurred while searching",
        "unable to connect to the database",
        "connectivity issue",
        "reached your token limit",
    ]
    for phrase in no_result_phrases:
        if phrase in msg_lower:
            return 0
    return 1


def build_response_metadata(
    pdf_images: list = None,
    ui_controls: list = None,
    navigation_actions: list = None,
) -> str:
    """Serialize versioned render metadata stored with a bot response."""
    import json
    images = pdf_images if isinstance(pdf_images, list) else []
    controls = ui_controls if isinstance(ui_controls, list) else []
    actions = navigation_actions if isinstance(navigation_actions, list) else []
    if not images and not controls and not actions:
        return ""
    return json.dumps({
        "version": 2,
        "pdf_images": images,
        "ui_controls": controls,
        "navigation_actions": actions,
    }, ensure_ascii=True, separators=(",", ":"))


def parse_response_metadata(value) -> dict:
    """Parse persisted render metadata and fail closed to an empty contract."""
    import json
    if not value:
        return {"pdf_images": [], "ui_controls": [], "navigation_actions": []}
    try:
        payload = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError, json.JSONDecodeError):
        return {"pdf_images": [], "ui_controls": [], "navigation_actions": []}
    if not isinstance(payload, dict):
        return {"pdf_images": [], "ui_controls": [], "navigation_actions": []}
    return {
        "pdf_images": payload.get("pdf_images") if isinstance(payload.get("pdf_images"), list) else [],
        "ui_controls": payload.get("ui_controls") if isinstance(payload.get("ui_controls"), list) else [],
        "navigation_actions": (
            payload.get("navigation_actions")
            if isinstance(payload.get("navigation_actions"), list)
            else []
        ),
    }


def update_bot_message(
    message_id: int,
    bot_message: str,
    pdf_images: list = None,
    ui_controls: list = None,
    navigation_actions: list = None,
) -> None:
    """Fill the BotMessage column for an existing exchange row.
    Also sets DownloadUrl to '' if it is still NULL (no Excel was generated).
    Also sets BotResult to 0 (no useful answer) or 1 (valid answer).
    PDF images, UI controls, and navigation actions are persisted as versioned
    response metadata.
    PdfImages remains populated for compatibility with existing clients."""
    import json
    images_json = json.dumps(pdf_images) if pdf_images else ''
    response_metadata_json = build_response_metadata(
        pdf_images,
        ui_controls,
        navigation_actions,
    )
    bot_result = _detect_bot_result(bot_message)
    try:
        with get_cursor(commit=True) as cursor:
            cursor.execute(
                "UPDATE tblMessages SET BotMessage = ?, DownloadUrl = COALESCE(DownloadUrl, ''), "
                "PdfImages = ?, ResponseMetadata = ?, BotResult = ? "
                "WHERE MessageId = ?",
                bot_message, images_json, response_metadata_json, bot_result, message_id,
            )
        log.debug("DB: updated bot message for msg %d (BotResult=%d)", message_id, bot_result)
    except Exception as e:
        log.error("DB: update_bot_message failed (msg=%d): %s", message_id, e)


def save_chat_query(conversation_id: int, message_id: int, generated_query: str) -> None:
    """Insert a generated SQL query row linked to a message."""
    try:
        with get_cursor(commit=True) as cursor:
            cursor.execute(
                "INSERT INTO tblChatQuery (ConversationId, MessageId, GeneratedQuery) "
                "VALUES (?, ?, ?)",
                conversation_id, message_id, generated_query,
            )
        log.debug("DB: saved chat query for msg %d", message_id)
    except Exception as e:
        # Audit failure must not crash the chat
        log.error("DB: save_chat_query failed (conv=%d msg=%d): %s", conversation_id, message_id, e)


def save_message_log(
    conversation_id: int,
    message_id: int,
    log_data: dict,
    total_tokens: int,
    reasoning: str = None,
) -> None:
    """
    Insert a pipeline execution log row into tblMessageLog.
    log_data is stored as JSON in the LogData column.
    reasoning is the CoT text from the NL2SQL generator stored in LlmReasoning.
    """
    import json
    try:
        with get_cursor(commit=True) as cursor:
            cursor.execute(
                "INSERT INTO tblMessageLog (ConversationId, MessageId, LogData, TotalTokens, LlmReasoning) "
                "VALUES (?, ?, ?, ?, ?)",
                conversation_id,
                message_id,
                redact_sensitive(json.dumps(log_data, default=str)),
                total_tokens,
                redact_sensitive(reasoning or ""),
            )
        log.debug("DB: saved message log for msg %d (%d tokens)", message_id, total_tokens)
    except Exception as e:
        # Log failure must never crash the chat
        log.error("DB: save_message_log failed (conv=%d msg=%d): %s", conversation_id, message_id, e)


def get_message_logs(limit: int = 200, user_id: str = None) -> list:
    """Return tblMessageLog rows with message context for the diagnostics popup."""
    limit = max(1, min(int(limit or 200), 500))
    try:
        with get_cursor() as cursor:
            if user_id:
                cursor.execute(
                    """
                    SELECT TOP (?)
                           ml.ConversationId,
                           ml.MessageId,
                           m.UserMessage,
                           m.BotMessage,
                           ml.LogData,
                           ml.TotalTokens,
                           ml.LlmReasoning,
                           m.CreatedAt
                    FROM   tblMessageLog ml
                    LEFT JOIN tblMessages m
                           ON m.MessageId = ml.MessageId
                    LEFT JOIN tblConversation c
                           ON c.ConversationId = ml.ConversationId
                    WHERE  c.UserId = ?
                    ORDER  BY ml.MessageId DESC
                    """,
                    limit, user_id,
                )
            else:
                cursor.execute(
                    """
                    SELECT TOP (?)
                           ml.ConversationId,
                           ml.MessageId,
                           m.UserMessage,
                           m.BotMessage,
                           ml.LogData,
                           ml.TotalTokens,
                           ml.LlmReasoning,
                           m.CreatedAt
                    FROM   tblMessageLog ml
                    LEFT JOIN tblMessages m
                           ON m.MessageId = ml.MessageId
                    ORDER  BY ml.MessageId DESC
                    """,
                    limit,
                )
            rows = cursor.fetchall()
            cols = [d[0] for d in cursor.description]
            return [dict(zip(cols, row)) for row in rows]
    except Exception as e:
        log.error("DB: get_message_logs failed: %s", e)
        return []


def update_feedback(message_id: int, feedback: int) -> None:
    """
    Update ResponseFeedback for a message row.
    feedback: 0=None, 1=ThumbsUp, 2=ThumbsDown
    """
    with get_cursor(commit=True) as cursor:
        cursor.execute(
            "UPDATE tblMessages SET ResponseFeedback = ? WHERE MessageId = ?",
            feedback, message_id,
        )
    log.debug("DB: updated feedback msg=%d value=%d", message_id, feedback)


def update_download_url(message_id: int, download_url: str) -> None:
    """Save the Excel download URL against a message row."""
    try:
        with get_cursor(commit=True) as cursor:
            cursor.execute(
                "UPDATE tblMessages SET DownloadUrl = ? WHERE MessageId = ?",
                download_url, message_id,
            )
        log.debug("DB: saved download_url for msg %d", message_id)
    except Exception as e:
        log.error("DB: update_download_url failed (msg=%d): %s", message_id, e)


def get_conversations(limit: int = 50, offset: int = 0) -> list:
    """
    Return up to `limit` recent conversations (most recent first), skipping `offset` rows.
    Each dict: ConversationId, CreatedAt, FirstUserMessage, MessageCount.
    """
    try:
        with get_cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    c.ConversationId,
                    c.Title,
                    ISNULL(c.IsPinned, 0) AS IsPinned,
                    MIN(m.CreatedAt)  AS CreatedAt,
                    (
                        SELECT TOP 1 um.UserMessage
                        FROM   tblMessages um
                        WHERE  um.ConversationId = c.ConversationId
                        ORDER  BY um.MessageId ASC
                    )                 AS FirstUserMessage,
                    COUNT(m.MessageId) AS MessageCount
                FROM  tblConversation c
                JOIN  tblMessages m ON m.ConversationId = c.ConversationId
                GROUP BY c.ConversationId, c.Title, c.IsPinned
                ORDER BY ISNULL(c.IsPinned, 0) DESC, MAX(m.CreatedAt) DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
                """,
                offset, limit,
            )
            rows = cursor.fetchall()
            cols = [d[0] for d in cursor.description]
            return [dict(zip(cols, row)) for row in rows]
    except Exception as e:
        log.error("DB: get_conversations failed: %s", e)
        return []


def get_last_session_context(conversation_id: int) -> dict:
    """
    Load the session context fields stored in the most recent message log.
    Used to restore in-memory session state when a history conversation is continued.
    Returns dict with slim_state, last_customer, last_product, last_date_from,
    last_date_to, last_table â€” or empty dict if not found.
    """
    import json as _json
    try:
        with get_cursor() as cursor:
            cursor.execute(
                """
                SELECT TOP 1 LogData
                FROM   tblMessageLog
                WHERE  ConversationId = ?
                  AND  LogData IS NOT NULL
                ORDER  BY MessageId DESC
                """,
                conversation_id,
            )
            row = cursor.fetchone()
            if not row or not row[0]:
                return {}
            log_data = _json.loads(row[0])
            return {
                "slim_state":    log_data.get("slim_state") or "",
                "last_customer": log_data.get("last_customer"),
                "last_product":  log_data.get("last_product"),
                "last_salesman":  log_data.get("last_salesman"),
                "last_date_from": log_data.get("last_date_from"),
                "last_date_to":   log_data.get("last_date_to"),
                "last_table":     log_data.get("last_table"),
                "last_intent":       log_data.get("last_intent"),
                "last_pdf_section":  log_data.get("last_pdf_section"),
                "last_pdf_topic":    log_data.get("last_pdf_topic"),
                "last_pdf_query":    log_data.get("last_pdf_query"),
                "pdf_chat_history":  log_data.get("pdf_chat_history") or [],
                # Rehydrate rolling summary and entity slots so the active
                # graph/frame path can resume a stored conversation with context.
                "rolling_summary":   log_data.get("rolling_summary") or "",
                "entity_slots":      log_data.get("entity_slots") or {},
                "active_period":     log_data.get("active_period"),
                "active_customer":   log_data.get("active_customer"),
                "active_product":    log_data.get("active_product"),
                "active_salesman":   log_data.get("active_salesman"),
                "active_metric":     log_data.get("active_metric"),
                "active_module":     log_data.get("active_module"),
                "top_entity":        log_data.get("top_entity"),
                "last_result_shape": log_data.get("last_result_shape"),
                "history":           log_data.get("history") or [],
                "base_question":     log_data.get("base_question"),
                "base_sql":          log_data.get("base_sql"),
                "base_intent":       log_data.get("base_intent"),
                "base_structural":   log_data.get("base_structural") or {},
                "base_result_summary": log_data.get("base_result_summary"),
                "last_standalone_query": log_data.get("last_standalone_query"),
                "last_resolved_entities": log_data.get("last_resolved_entities") or {},
                "last_date_keyword": log_data.get("last_date_keyword"),
                "last_result_top_entity": log_data.get("last_result_top_entity"),
                "last_result_rows_compact": log_data.get("last_result_rows_compact") or [],
                "recent_turns":       log_data.get("recent_turns") or [],
                "query_chain":       log_data.get("query_chain") or [],
                "query_frame":       log_data.get("query_frame") or {},
                "query_frame_action": log_data.get("query_frame_action"),
                "query_frame_confidence": log_data.get("query_frame_confidence"),
                "query_frame_rationale": log_data.get("query_frame_rationale"),
                "pending_agent_clarification": log_data.get("pending_agent_clarification"),
                "pending_pdf_clarification": log_data.get("pending_pdf_clarification"),
                "pending_product_refinement": log_data.get("pending_product_refinement"),
                # Structured SessionContext (Phase 1.5 â€” PR 1). Returned raw;
                # caller (app.py) reconstructs the dataclass via
                # SessionContext.from_dict() so import cycles stay clean.
                "session_context":   log_data.get("session_context") or {},
            }
    except Exception as e:
        log.error("DB: get_last_session_context failed (conv=%d): %s", conversation_id, e)
        return {}


def get_conversation_messages(conversation_id: int) -> list:
    """
    Return all messages for a conversation ordered by MessageId.
    Each dict: MessageId, UserMessage, BotMessage, DownloadUrl, CreatedAt.
    """
    try:
        with get_cursor() as cursor:
            cursor.execute(
                """
                SELECT MessageId, UserMessage, BotMessage,
                       DownloadUrl, CreatedAt, PdfImages, ResponseMetadata
                FROM   tblMessages
                WHERE  ConversationId = ?
                ORDER  BY MessageId
                """,
                conversation_id,
            )
            rows = cursor.fetchall()
            cols = [d[0] for d in cursor.description]
            return [dict(zip(cols, row)) for row in rows]
    except Exception as e:
        log.error("DB: get_conversation_messages failed (conv=%d): %s", conversation_id, e)
        return []


