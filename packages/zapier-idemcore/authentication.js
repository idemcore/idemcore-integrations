const { assertSafeBaseUrl, DEFAULT_BASE_URL } = require("./auth_url");

module.exports = {
  type: "custom",
  fields: [
    {
      key: "apiKey",
      label: "API Key",
      type: "password",
      required: true,
      helpText: "Idemcore API key. Used only by the Chat action. Create a key in the console and see [Authentication](https://idemcore.net/docs#auth).",
    },
  ],
  connectionLabel: "Idemcore ({{host}})",
  test: async (z, bundle) => {
    const baseUrl = assertSafeBaseUrl(bundle.authData.baseUrl);
    if (!bundle.authData.apiKey) throw new Error("API key is required");
    const resp = await z.request({
      url: `${baseUrl}/v1/models`,
      headers: { Authorization: `Bearer ${bundle.authData.apiKey}` },
      skipThrowForStatus: true,
    });
    if (resp.status >= 400) {
      throw new Error("The API key was not accepted. Check the key and see https://idemcore.net/docs#auth");
    }
    return { ok: true, host: "api.idemcore.net", baseUrl };
  },
};
