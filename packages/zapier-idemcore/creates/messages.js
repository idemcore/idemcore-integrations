function normalizeMessages(raw) {
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    if (trimmed.startsWith("[")) return JSON.parse(trimmed);
    return [{ role: "user", content: raw }];
  }
  return raw;
}

module.exports = { normalizeMessages };
