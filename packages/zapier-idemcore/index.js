const { version: platformVersion } = require("zapier-platform-core");
const authentication = require("./authentication");
const chat = require("./creates/chat");
const verifyReceipt = require("./creates/verify_receipt");

module.exports = {
  version: require("./package.json").version,
  platformVersion,
  flags: { cleanInputData: false },
  authentication,
  creates: {
    [chat.key]: chat,
    [verifyReceipt.key]: verifyReceipt,
  },
};
