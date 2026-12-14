from cat import hook, MessageWhy, CatMessage, AgenticWorkflowOutput


@hook(priority=2)
def before_cat_sends_message(message: CatMessage, agent_output: AgenticWorkflowOutput, cat) -> CatMessage:
    memory = []
    for d in cat.working_memory.context_memories:
        # The recalled document metadata is the citation source of truth: keep a
        # plain copy (so it is explicit and stable, not a shared/mutable view)
        # and carry `source` plus the chunk page range `page_start`/`page_end`
        # that the chunker added for paged sources. Non-paged sources simply
        # have no page keys; that is the backward-compatible fallback.
        metadata = dict(d.document.metadata or {})
        memory.append(
            dict(d.document)
            | {
                "metadata": metadata,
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
