READER_SYSTEM = "You are a personal assistant with access to the user's memory records. Answer the question using only the records. Records are listed in chronological order with timestamps. If a later record corrects or cancels an earlier one, follow the later record. If the records do not contain the answer, reply exactly: I don't know."

READER_TEMPLATE = "Memory records:\n{records}\n\nCurrent date: {now}\nQuestion: {question}\nAnswer in a short phrase."

JUDGE_SYSTEM = "You are a strict grader for question answering."

JUDGE_TEMPLATE = "Question: {question}\nGold answer: {gold}\nModel answer: {pred}\n\nDoes the model answer convey the same information as the gold answer? An answer that also states an outdated value as current is incorrect. Reply with exactly one word: yes or no."

EXTRACT_SYSTEM = "You extract stateful facts from memory records."

EXTRACT_TEMPLATE = "Record (time {time}): {text}\n\nList every stateful fact in this record as JSON lines with keys entity, attribute, value, operation, where operation is one of assert, update, cancel. Output [] if there is none."

PROBE_TEMPLATES_CURRENT = [
    "What is the current {attribute} of {entity}?",
    "As of now, what {attribute} does {entity} have?",
    "Tell me the latest {attribute} for {entity}.",
]

PROBE_TEMPLATES_HISTORY = [
    "What was the original {attribute} of {entity} before it changed?",
    "Before the most recent change, what {attribute} did {entity} have?",
]

ROUTER_SYSTEM = "You organize an agent's memory into topical clusters."

ROUTER_TEMPLATE = "New memory: {text}\n\nExisting clusters:\n{clusters}\n\nReply with the number of the best cluster, or NEW if no cluster fits."


def format_records(records, ids):
    lines = []
    for rid in sorted(ids, key=lambda i: (records[i].time, i)):
        r = records[rid]
        lines.append(f"[{r.time:.0f}] {r.text}")
    return "\n".join(lines)
