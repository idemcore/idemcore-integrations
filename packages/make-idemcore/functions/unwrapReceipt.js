function unwrapReceipt(value) {
    if (value == null || value === "") {
        throw new Error("A signed receipt is required.");
    }
    if (typeof value === "string") {
        const trimmed = value.trim();
        try { value = JSON.parse(trimmed); } catch (e) {
            throw new Error("The receipt must be valid JSON.");
        }
    }
    if (value && typeof value === "object") {
        if (value.receipt_id && (value.receipt_version || value.signature)) return value;
        if (value.receipt && typeof value.receipt === "object" && value.receipt.receipt_id) return value.receipt;
        if (value.idemcore && value.idemcore.receipt) return value.idemcore.receipt;
        if (value.idemcore_receipt) return value.idemcore_receipt;
    }
    return value;
}

module.exports = { unwrapReceipt };
