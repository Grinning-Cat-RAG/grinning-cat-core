from cat import hook, MessageWhy, CatMessage, AgenticWorkflowOutput
from cat.services.memory.why_compaction import compact_memory_metadata


@hook(priority=2)
def before_cat_sends_message(message: CatMessage, agent_output: AgenticWorkflowOutput, cat) -> CatMessage:
    memory = []
    for d in cat.working_memory.context_memories:
        # The recalled document metadata is the citation source of truth: keep a
        # compact copy (so it is explicit and stable, not a shared/mutable view)
        # and carry `source` plus the chunk page range `page_start`/`page_end`
        # that the chunker added for paged sources. Non-paged sources simply
        # have no page keys; that is the backward-compatible fallback.
        # `page_content` and `metadata.source_chunks` are intentionally excluded:
        # full recalled documents stay in `working_memory.context_memories` for
        # the prompt, while `why.memory` only carries citation references.
        memory.append(
            {
                "metadata": compact_memory_metadata(d.document.metadata),
                "score": float(d.score) if d.score else None,
                "id": d.id,
            }
        )

    # why this response?
    message.why = MessageWhy(
        input=cat.working_memory.user_message.text,
        intermediate_steps=agent_output.intermediate_steps,
        memory=memory,
    )

    return message
