function buildMessages(prompt, messages) {
    if (Array.isArray(messages) && messages.length) return messages;
    if (typeof messages === "string") {
        const trimmed = messages.trim();
        if (trimmed.startsWith("[")) {
            try { return JSON.parse(trimmed); } catch (e) { /* fall through */ }
        }
        if (trimmed) return [{ role: "user", content: messages }];
    }
    if (prompt != null && String(prompt).length) {
        return [{ role: "user", content: String(prompt) }];
    }
    throw new Error("Enter a prompt, or a messages array with a role and content for each item.");
}

module.exports = { buildMessages };
