class IdemcoreApi {
  constructor() {
    this.name = "idemcoreApi";
    this.displayName = "Idemcore API";
    this.documentationUrl = "https://idemcore.net/docs";
    this.properties = [
      {
        displayName: "API Key",
        name: "apiKey",
        type: "string",
        typeOptions: { password: true },
        required: true,
        default: "",
        description: "Idemcore API key (IDEMCORE_API_KEY). Not used for offline receipt checks.",
      },
      {
        displayName: "Base URL",
        name: "baseUrl",
        type: "string",
        default: "https://api.idemcore.net",
        description: "API base URL. Default is the public API.",
      },
    ];
  }
}

module.exports = { IdemcoreApi };
