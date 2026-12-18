const DEFAULT_BASE_URL = "https://api.idemcore.net";

function assertSafeBaseUrl(raw) {
  const value = (raw == null || String(raw).trim() === "") ? DEFAULT_BASE_URL : String(raw).trim();
  let url;
  try {
    url = new URL(value);
  } catch {
    throw new Error("Base URL must be a valid HTTPS URL, such as https://api.idemcore.net. See https://idemcore.net/docs#quickstart");
  }
  if (url.protocol !== "https:") {
    throw new Error("Base URL must use HTTPS. See https://idemcore.net/docs#quickstart");
  }
  if (url.hostname !== "api.idemcore.net") {
    throw new Error("Base URL must be https://api.idemcore.net. See https://idemcore.net/docs#quickstart");
  }
  if (url.pathname !== "/" && url.pathname !== "") {
    throw new Error("Base URL must not include a path. Use https://api.idemcore.net");
  }
  return `${url.protocol}//${url.hostname}`;
}

module.exports = { assertSafeBaseUrl, DEFAULT_BASE_URL };
