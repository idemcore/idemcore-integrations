function wrapMessages(messages) {
    if (Array.isArray(messages)) return messages;
    if (messages == null) return [];
    if (typeof messages === "string") {
        const trimmed = messages.trim();
        if (trimmed.startsWith("[")) {
            try { return JSON.parse(trimmed); } catch (e) { /* fall through */ }
        }
        return [{ role: "user", content: messages }];
    }
    return messages;
}

module.exports = { wrapMessages };
