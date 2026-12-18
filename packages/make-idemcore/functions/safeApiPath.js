function safeApiPath(url) {
    if (url == null || String(url).trim() === "") {
        throw new Error("Enter a path that starts with /v1/.");
    }
    let p = String(url).trim();
    const origin = "https://api.idemcore.net";
    if (p.startsWith(origin)) {
        p = p.slice(origin.length) || "/";
    }
    if (!p.startsWith("/")) p = "/" + p;
    if (p.startsWith("//") || p.includes("://") || p.includes("\\") || p.includes("..")) {
        throw new Error("The path must start with /v1/ on the Idemcore API host.");
    }
    if (p !== "/v1" && !p.startsWith("/v1/")) {
        throw new Error("The path must start with /v1/.");
    }
    return p;
}

module.exports = { safeApiPath };
