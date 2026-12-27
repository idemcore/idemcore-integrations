/**
 * Idemcore Docs add-on (Google Workspace / CardService).
 * Looks up a receipt on api.idemcore.net, stamps the open document,
 * and can ask Idemcore to generate text, then insert it with a stamp.
 * The user's API key is stored only in user properties and is never
 * written into the document, the card, or the stamp text.
 */

var API_BASE = 'https://api.idemcore.net';
var USER_KEY_PROPERTY = 'idemcore.apiKey';
var RECEIPT_RE = /^rcpt_[0-9a-f]{24}$/i;
var SHARE_RE = /^rshare_[0-9a-f]{32}$/i;
var LOGO_URL = 'https://idemcore.net/icon-512.png';
var ASK_DEFAULT_MODEL = 'qwen3-30b-a3b-fp8';
var ASK_MAX_TOKENS = 512;
var ASK_SELECTION_CAP = 2000;
var ASK_FETCH_TIMEOUT_SEC = 28;
var ASK_CONSOLE_URL = 'https://console.idemcore.net/';
var ASK_VERIFY_BASE = 'https://idemcore.net/r/';
var ASK_SYSTEM = 'Write only the requested text for a Google Doc. Do not add a preamble, title, or explanation unless asked.';
var ASK_MODELS = [
  { id: 'qwen3-30b-a3b-fp8', label: 'Qwen3 30B-A3B (recommended)', slow: false },
  { id: 'qwen3-coder-30b-a3b-fp8', label: 'Qwen3 Coder 30B-A3B', slow: true },
  { id: 'qwen3-vl-30b-a3b-fp8', label: 'Qwen3 VL 30B-A3B', slow: true },
];
// Retired model ids still sent by an already-open card; mapped to the default.
var ASK_MODEL_ALIASES = { 'qwen2.5-7b-instruct-q4': 'qwen3-30b-a3b-fp8' };
// Workspace add-on actions are cut off at 30 s; everything (waits, retries, share, insert) must finish within this.
var ASK_ACTION_BUDGET_SEC = 26;
// Time kept back after a retry starts: a warm short answer (~6-8 s) plus the share call (~2 s).
var ASK_RETRY_RESERVE_SEC = 10;
// Skip the public share call (~2 s) if the answer arrives after this, so the insert still fits; the stamp keeps the receipt id.
var ASK_SHARE_DEADLINE_SEC = 23;
// Pause used when a warming_up 503 has no Retry-After.
var ASK_RETRY_DEFAULT_WAIT_SEC = 5;
// Upper bound on chat attempts in one click (first call + retries).
var ASK_MAX_ATTEMPTS = 4;
var ASK_WARMING_MESSAGE = 'The model is warming up. Wait about 30 seconds, then choose Ask and insert again. Nothing was billed.';
var ASK_UNAVAILABLE_MESSAGE = 'This model is unavailable right now. Choose Qwen3 30B-A3B and try again.';


var API_KEY_RE = /^(?:ick_|idc_live_)[A-Za-z0-9_-]{43}$/;

function looksLikeMaskedApiKey_(key) {
  var s = String(key || '').trim();
  return /^(?:ick_|idc_)/.test(s) && /[…⋯]|\.{3}/.test(s);
}

function isIdemcoreApiKey_(key) {
  return API_KEY_RE.test(String(key || '').trim());
}

function apiKeyError_(key) {
  var s = String(key || '').trim();
  if (!s) return 'Paste an Idemcore API key to save it.';
  if (looksLikeMaskedApiKey_(s)) {
    return 'That looks like the masked key ID from the console, not the full key. The full key is shown only once when you create it. Create a new key if you no longer have it.';
  }
  if (s.indexOf('idc_test_') === 0) {
    return 'Test keys are not accepted yet. Paste a live key starting with idc_live_, or a legacy key starting with ick_.';
  }
  if (!isIdemcoreApiKey_(s)) {
    return 'That does not look like an Idemcore API key. Paste the full key (it starts with idc_live_ or ick_).';
  }
  return '';
}

function onHomepage(e) {
  return buildHomeCard_(e, '');
}

function saveApiKey(e) {
  var key = formValue_(e, 'apiKey');
  var err = apiKeyError_(key);
  if (err) {
    return notifyAndRefresh_(e, err, '');
  }
  PropertiesService.getUserProperties().setProperty(USER_KEY_PROPERTY, key);
  return notifyAndRefresh_(e, 'API key saved for your account on this add-on.', 'An Idemcore API key is saved for your account. It is stored only in your user properties.');
}

function clearApiKey(e) {
  PropertiesService.getUserProperties().deleteProperty(USER_KEY_PROPERTY);
  return notifyAndRefresh_(e, 'Saved API key removed.', 'The saved API key has been removed.');
}

function lookupReceipt(e) {
  try {
    var found = lookupReceipt_(e);
    var notice = formatLookupNotice_(found);
    return notifyAndRefresh_(e, 'Receipt found.', notice);
  } catch (err) {
    return notifyAndRefresh_(e, String(err.message || err), 'Could not look up that receipt. ' + String(err.message || err));
  }
}

function stampReceipt(e) {
  try {
    var found = lookupReceipt_(e);
    var stamped = appendStamp_(found);
    var notice = formatLookupNotice_(found) + '\n\nStamped at the end of this document.';
    return notifyAndRefresh_(e, 'Receipt stamped in this document.', notice);
  } catch (err) {
    return notifyAndRefresh_(e, String(err.message || err), 'Could not stamp this document. ' + String(err.message || err));
  }
}

function onAskFormChange(e) {
  return CardService.newActionResponseBuilder()
    .setNavigation(CardService.newNavigation().updateCard(buildHomeCard_(e, '')))
    .build();
}

function askAndInsert(e) {
  try {
    var result = askAndInsert_(e);
    return notifyAndRefresh_(e, 'Inserted and stamped.', result.notice);
  } catch (err) {
    return notifyAndRefresh_(e, String(err.message || err), 'Could not ask Idemcore. ' + String(err.message || err));
  }
}

function buildHomeCard_(e, notice) {
  var hasKey = !!getApiKey_();
  var card = CardService.newCardBuilder().setHeader(
    CardService.newCardHeader()
      .setTitle('Idemcore Receipt Stamp')
      .setSubtitle('Ask Idemcore, then stamp a verifiable receipt')
      .setImageUrl(LOGO_URL)
      .setImageStyle(CardService.ImageStyle.SQUARE)
  );

  if (notice) {
    card.addSection(
      CardService.newCardSection().addWidget(
        CardService.newTextParagraph().setText(notice)
      )
    );
  }

  card.addSection(buildAskSection_(e, hasKey));

  var keySection = CardService.newCardSection().setHeader('Idemcore API key');
  if (hasKey) {
    keySection.addWidget(
      CardService.newTextParagraph().setText(
        'A key is saved for your account on this add-on. It is stored only in your user properties and is never written into the document.'
      )
    );
    keySection.addWidget(
      CardService.newTextInput()
        .setFieldName('apiKey')
        .setTitle('Replace API key')
        .setHint('Paste a new key starting with idc_live_ or ick_ to replace the saved one.')
    );
    keySection.addWidget(
      CardService.newButtonSet()
        .addButton(
          CardService.newTextButton()
            .setText('Save key')
            .setOnClickAction(CardService.newAction().setFunctionName('saveApiKey'))
        )
        .addButton(
          CardService.newTextButton()
            .setText('Remove key')
            .setOnClickAction(CardService.newAction().setFunctionName('clearApiKey'))
        )
    );
  } else {
    keySection.addWidget(
      CardService.newTextParagraph().setText(
        'Save your Idemcore API key to look up a private receipt (rcpt_…) or to ask Idemcore to write in this document. Public share links (rshare_…) can be looked up without a key. The key is stored only for your account on this add-on.'
      )
    );
    keySection.addWidget(
      CardService.newTextInput()
        .setFieldName('apiKey')
        .setTitle('API key')
        .setHint('idc_live_… or ick_…')
    );
    keySection.addWidget(
      CardService.newTextButton()
        .setText('Save key')
        .setOnClickAction(CardService.newAction().setFunctionName('saveApiKey'))
    );
  }
  card.addSection(keySection);

  var stampSection = CardService.newCardSection().setHeader('Stamp a receipt');
  stampSection.addWidget(
    CardService.newTextInput()
      .setFieldName('receiptId')
      .setTitle('Receipt id')
      .setHint('rcpt_… or a receipt URL')
      .setValue(formValue_(e, 'receiptId'))
  );
  stampSection.addWidget(
    CardService.newTextInput()
      .setFieldName('shareId')
      .setTitle('Public share id')
      .setHint('rshare_… or a public share URL')
      .setValue(formValue_(e, 'shareId'))
  );
  stampSection.addWidget(
    CardService.newButtonSet()
      .addButton(
        CardService.newTextButton()
          .setText('Look up')
          .setOnClickAction(CardService.newAction().setFunctionName('lookupReceipt'))
      )
      .addButton(
        CardService.newTextButton()
          .setText('Stamp in this document')
          .setTextButtonStyle(CardService.TextButtonStyle.FILLED)
          .setOnClickAction(CardService.newAction().setFunctionName('stampReceipt'))
      )
  );

  var verifyUrl = publicShareUrlFromInput_(formValue_(e, 'shareId'));
  if (verifyUrl) {
    stampSection.addWidget(
      CardService.newTextButton()
        .setText('Open public share')
        .setOpenLink(
          CardService.newOpenLink()
            .setUrl(verifyUrl)
            .setOpenAs(CardService.OpenAs.FULL_SIZE)
            .setOnClose(CardService.OnClose.NOTHING)
        )
    );
  }
  card.addSection(stampSection);

  card.addSection(
    CardService.newCardSection().addWidget(
      CardService.newTextParagraph().setText(
        'The stamp is a badge in the document. Cryptographic checks run on api.idemcore.net when you look up a receipt, or in the Idemcore browser extension and the open verifier.'
      )
    )
  );

  return card.build();
}

function buildAskSection_(e, hasKey) {
  var section = CardService.newCardSection().setHeader('Ask Idemcore');
  var model = selectedAskModel_(e);
  if (!hasKey) {
    section.addWidget(
      CardService.newTextParagraph().setText(
        'Save your Idemcore API key below to generate text here. New accounts get $2 of trial credit, no card needed.'
      )
    );
    section.addWidget(
      CardService.newTextButton()
        .setText('Create a key in the console')
        .setOpenLink(
          CardService.newOpenLink()
            .setUrl(ASK_CONSOLE_URL)
            .setOpenAs(CardService.OpenAs.FULL_SIZE)
            .setOnClose(CardService.OnClose.NOTHING)
        )
    );
    addAskReceiptNote_(section, e);
    return section;
  }

  section.addWidget(
    CardService.newTextInput()
      .setFieldName('askPrompt')
      .setTitle('Prompt')
      .setHint('What should Idemcore write?')
      .setMultiline(true)
      .setValue(formValue_(e, 'askPrompt'))
  );
  section.addWidget(
    CardService.newSelectionInput()
      .setType(CardService.SelectionInputType.CHECK_BOX)
      .setFieldName('useSelection')
      .setTitle('Context')
      .addItem('Use the selected text as context', 'yes', formValue_(e, 'useSelection') === 'yes')
  );
  var modelInput = CardService.newSelectionInput()
    .setType(CardService.SelectionInputType.DROPDOWN)
    .setFieldName('askModel')
    .setTitle('Model')
    .setOnChangeAction(CardService.newAction().setFunctionName('onAskFormChange'));
  for (var i = 0; i < ASK_MODELS.length; i++) {
    var item = ASK_MODELS[i];
    modelInput.addItem(item.label, item.id, item.id === model);
  }
  section.addWidget(modelInput);
  var warning = timeoutWarning_(model);
  if (warning) {
    section.addWidget(CardService.newTextParagraph().setText(warning));
  }
  section.addWidget(
    CardService.newTextButton()
      .setText('Ask and insert')
      .setTextButtonStyle(CardService.TextButtonStyle.FILLED)
      .setOnClickAction(
        CardService.newAction()
          .setFunctionName('askAndInsert')
          .setLoadIndicator(CardService.LoadIndicator.SPINNER)
      )
  );
  section.addWidget(
    CardService.newTextParagraph().setText(
      'Generation can take up to about 30 seconds. If the model has been idle it may need a minute to warm up; if so, try again. The answer is inserted at the cursor, or right after the selected paragraph(s) if you have a selection, or at the end if there is neither, with a receipt stamp under it.'
    )
  );
  addAskReceiptNote_(section, e);
  return section;
}

function askAndInsert_(e) {
  var apiKey = getApiKey_();
  if (!apiKey) {
    throw new Error('Save an Idemcore API key to generate text, or create a key in the console (new accounts get $2 of trial credit, no card needed).');
  }
  var prompt = formValue_(e, 'askPrompt');
  if (!prompt) {
    throw new Error('Enter a prompt, then choose Ask and insert.');
  }
  var startedMs = Date.now();
  var resolved = resolveAskModel_(formValue_(e, 'askModel'));
  var model = resolved.model;
  var selectedText = '';
  var truncated = false;
  if (formValue_(e, 'useSelection') === 'yes') {
    var doc = DocumentApp.getActiveDocument();
    if (!doc) {
      throw new Error('Open a Google Doc and try again.');
    }
    var clipped = clipSelection_(getSelectedText_(doc));
    selectedText = clipped.text;
    truncated = clipped.truncated;
    if (!String(selectedText || '').trim()) {
      throw new Error('No text is selected. Select some text, or turn off “Use the selected text as context”.');
    }
  }

  var messages = buildAskMessages_(prompt, selectedText);
  // First call plus retries after cold-start 503s, while they fit in ASK_ACTION_BUDGET_SEC.
  var chatBody = null;
  for (var attempt = 1; attempt <= ASK_MAX_ATTEMPTS; attempt++) {
    try {
      chatBody = fetchApi_(API_BASE + '/v1/chat/completions', {
        method: 'post',
        apiKey: apiKey,
        timeoutSeconds: ASK_FETCH_TIMEOUT_SEC,
        body: {
          model: model,
          messages: messages,
          max_tokens: ASK_MAX_TOKENS,
          privacy: 'hash_only',
        },
      });
      break;
    } catch (err) {
      var plan = planWarmupRetry_({
        status: err && err.status,
        apiCode: err && err.apiCode,
        retryAfterSec: err && err.retryAfterSec,
        readySec: err && err.readySec,
        elapsedSec: (Date.now() - startedMs) / 1000,
        attempt: attempt,
      });
      if (!plan.retry) {
        if (err && err.status === 503) {
          var readyIn = err.readySec != null ? err.readySec : err.retryAfterSec;
          throw new Error(askUnavailableMessage_(err.apiCode, readyIn));
        }
        throw new Error(friendlyAskError_(err));
      }
      if (plan.waitSec > 0) Utilities.sleep(Math.round(plan.waitSec * 1000));
    }
  }

  var parsed = parseChatCompletion_(chatBody);
  var shareId = '';
  var verifyUrl = null;
  var shareError = '';
  if ((Date.now() - startedMs) / 1000 > ASK_SHARE_DEADLINE_SEC) {
    shareError = 'skipped: close to the 30-second limit';
  } else {
    try {
      var shareBody = fetchApi_(API_BASE + '/v1/receipts/' + parsed.receiptId + '/share', {
        method: 'post',
        apiKey: apiKey,
        timeoutSeconds: 10,
        body: { include_plaintext: false },
      });
      var share = parseShareResponse_(shareBody);
      shareId = share.shareId;
      verifyUrl = share.verifyUrl;
    } catch (err) {
      shareError = String(err.message || err);
    }
  }

  var found = {
    receiptId: parsed.receiptId,
    shareId: shareId,
    model: parsed.model,
    issuedAt: parsed.issuedAt,
    verifyUrl: verifyUrl,
  };
  insertAnswerAndStamp_(parsed.text, found);

  var noticeLines = [
    'Inserted the answer and a receipt stamp.',
    'Receipt: ' + parsed.receiptId,
  ];
  if (parsed.model) noticeLines.push('Model: ' + parsed.model);
  if (resolved.remappedFrom) noticeLines.push('Qwen2.5 7B is retired in Docs, so Qwen3 30B-A3B was used.');
  if (verifyUrl) noticeLines.push('Verify: ' + verifyUrl);
  else if (shareError) noticeLines.push('A public verify link could not be created. The receipt id is in the stamp.');
  if (truncated) noticeLines.push('The selected context was shortened to ' + ASK_SELECTION_CAP + ' characters.');
  return { notice: noticeLines.join('\n'), found: found, text: parsed.text };
}

function selectedAskModel_(e) {
  return resolveAskModel_(formValue_(e, 'askModel')).model;
}

function resolveAskModel_(modelId) {
  var id = String(modelId || '').trim();
  if (Object.prototype.hasOwnProperty.call(ASK_MODEL_ALIASES, id)) {
    return { model: ASK_MODEL_ALIASES[id], remappedFrom: id };
  }
  if (isAllowedAskModel_(id)) return { model: id, remappedFrom: '' };
  return { model: ASK_DEFAULT_MODEL, remappedFrom: '' };
}

function parseRetryAfter_(value, nowMs) {
  var raw = String(value == null ? '' : value).trim();
  if (!raw) return null;
  if (/^\d+(\.\d+)?$/.test(raw)) return Number(raw);
  var at = Date.parse(raw);
  if (isNaN(at)) return null;
  return Math.max(0, (at - (nowMs == null ? Date.now() : nowMs)) / 1000);
}

function isWarmingUpError_(status, apiCode) {
  if (Number(status) !== 503) return false;
  var code = String(apiCode || '');
  if (code === 'model_unavailable') return false;
  return code === '' || code === 'warming_up' || code === 'service_unavailable';
}

// Retry once after a 503 warming_up, only if it still fits inside the 30 s action limit.
function planWarmupRetry_(opts) {
  var o = opts || {};
  if (Number(o.attempt || 1) >= ASK_MAX_ATTEMPTS) return { retry: false, waitSec: 0 };
  if (!isWarmingUpError_(o.status, o.apiCode)) return { retry: false, waitSec: 0 };
  var hinted = o.retryAfterSec == null ? ASK_RETRY_DEFAULT_WAIT_SEC : Number(o.retryAfterSec);
  if (o.readySec != null && Number(o.readySec) >= 0) hinted = Math.min(hinted, Number(o.readySec));
  var waitSec = Math.max(0, hinted);
  // Retry only if the model should be ready early enough to answer and share inside the budget.
  if (Number(o.elapsedSec || 0) + waitSec + ASK_RETRY_RESERVE_SEC > ASK_ACTION_BUDGET_SEC) {
    return { retry: false, waitSec: 0 };
  }
  return { retry: true, waitSec: Math.round(waitSec * 10) / 10 };
}

function askUnavailableMessage_(apiCode, readySec) {
  if (String(apiCode || '') === 'model_unavailable') return ASK_UNAVAILABLE_MESSAGE;
  var n = Number(readySec);
  if (readySec == null || isNaN(n) || n <= 0) return ASK_WARMING_MESSAGE;
  var rounded = Math.max(5, Math.ceil(n / 5) * 5);
  return 'The model is warming up and should be ready in about ' + rounded + ' seconds. Choose Ask and insert again then. Nothing was billed.';
}

function isAllowedAskModel_(modelId) {
  for (var i = 0; i < ASK_MODELS.length; i++) {
    if (ASK_MODELS[i].id === modelId) return true;
  }
  return false;
}

function isSlowAskModel_(modelId) {
  for (var i = 0; i < ASK_MODELS.length; i++) {
    if (ASK_MODELS[i].id === modelId) return !!ASK_MODELS[i].slow;
  }
  return false;
}

function timeoutWarning_(modelId) {
  if (!isSlowAskModel_(modelId)) return '';
  return 'This model may not finish within the 30-second Docs limit. If it times out, try again or choose Qwen3 30B-A3B.';
}

function clipSelection_(text) {
  var raw = String(text || '');
  if (raw.length <= ASK_SELECTION_CAP) return { text: raw, truncated: false };
  return { text: raw.substring(0, ASK_SELECTION_CAP), truncated: true };
}

function buildAskMessages_(prompt, selectedText) {
  var messages = [{ role: 'system', content: ASK_SYSTEM }];
  var selection = String(selectedText || '').trim();
  var question = String(prompt || '').trim();
  if (selection) {
    messages.push({
      role: 'user',
      content:
        'Use the following selected text as context. Do not repeat it unless asked.\n\n---\n' +
        selection +
        '\n---\n\n' +
        question,
    });
  } else {
    messages.push({ role: 'user', content: question });
  }
  return messages;
}

function parseChatCompletion_(body) {
  if (!body || typeof body !== 'object') {
    throw new Error('The API did not return a chat response.');
  }
  var choice = body.choices && body.choices.length ? body.choices[0] : null;
  var content = String((choice && choice.message && choice.message.content) || '').trim();
  if (!content) {
    throw new Error('The model returned an empty answer. Try a shorter prompt.');
  }
  var receipt = (body.idemcore && body.idemcore.receipt) || null;
  var receiptId = String((receipt && (receipt.receipt_id || receipt.receiptId)) || '').trim();
  if (!receiptId) {
    throw new Error('The API did not return a receipt for this answer.');
  }
  return {
    text: content,
    receipt: receipt,
    receiptId: receiptId,
    model: String((receipt && (receipt.model || receipt.model_id)) || body.model || '').trim(),
    issuedAt: String((receipt && (receipt.issued_at || receipt.issuedAt)) || '').trim(),
  };
}

function parseShareResponse_(body) {
  var shareId = String((body && (body.share_id || body.shareId)) || '').trim();
  if (!shareId) return { shareId: '', verifyUrl: null };
  return { shareId: shareId, verifyUrl: siteShareUrl_(shareId) };
}

function siteShareUrl_(shareId) {
  var id = extractShareId_(shareId);
  if (!id) return null;
  return ASK_VERIFY_BASE + id;
}

function friendlyAskError_(err) {
  var raw = String((err && err.message) || err || '');
  if (/time\s*out|timed out|Timeout/i.test(raw)) {
    return 'The model did not answer in time. Try again, or choose Qwen3 30B-A3B.';
  }
  if (/service temporarily unavailable|temporarily unavailable|503/i.test(raw)) {
    return 'The model is temporarily unavailable. Try again in a moment.';
  }
  return raw;
}

function getSelectedText_(doc) {
  var selection = doc.getSelection();
  if (!selection) return '';
  var ranges = selection.getRangeElements();
  var parts = [];
  for (var i = 0; i < ranges.length; i++) {
    var rangeElement = ranges[i];
    var element = rangeElement.getElement();
    if (!element || !element.asText) continue;
    var text;
    try {
      text = element.asText().getText();
    } catch (err) {
      continue;
    }
    if (rangeElement.isPartial()) {
      text = text.substring(rangeElement.getStartOffset(), rangeElement.getEndOffsetInclusive() + 1);
    }
    if (text) parts.push(text);
  }
  return parts.join('\n').trim();
}

var ASK_RECEIPT_NOTE_EN = 'The receipt confirms the text was produced by the model and not changed. It does not confirm the content is true. Check it before use.';
var ASK_RECEIPT_NOTE_VI = 'Biên nhận xác nhận nội dung do model sinh ra và chưa bị sửa, không xác nhận nội dung đúng sự thật. Hãy kiểm tra trước khi dùng.';
var STAMP_COLOR = '#5f6368';
var STAMP_FONT_SIZE = 9;

function isVietnameseLocale_(e) {
  var locale = '';
  if (e && e.commonEventObject && e.commonEventObject.userLocale) {
    locale = String(e.commonEventObject.userLocale);
  } else if (e && e.userLocale) {
    locale = String(e.userLocale);
  } else {
    try {
      locale = String(Session.getActiveUserLocale() || '');
    } catch (err) {
      locale = '';
    }
  }
  locale = locale.toLowerCase().replace('_', '-');
  return locale === 'vi' || locale.indexOf('vi-') === 0;
}

function askReceiptNote_(e) {
  return isVietnameseLocale_(e) ? ASK_RECEIPT_NOTE_VI : ASK_RECEIPT_NOTE_EN;
}

function addAskReceiptNote_(section, e) {
  section.addWidget(CardService.newTextParagraph().setText(askReceiptNote_(e)));
}

function insertionMode_(hasSelection, hasCursor) {
  if (hasSelection) return 'after-selection';
  if (hasCursor) return 'after-cursor';
  return 'end';
}

function paragraphOf_(element) {
  var paragraph = element;
  if (!paragraph) return null;
  if (paragraph.getType && paragraph.getType() !== DocumentApp.ElementType.PARAGRAPH) {
    paragraph = paragraph.getParent();
  }
  while (paragraph && paragraph.getType && paragraph.getType() !== DocumentApp.ElementType.PARAGRAPH) {
    paragraph = paragraph.getParent();
  }
  if (paragraph && paragraph.getType && paragraph.getType() === DocumentApp.ElementType.PARAGRAPH) {
    return paragraph;
  }
  return null;
}

function getLastSelectedParagraph_(doc) {
  var selection = doc.getSelection();
  if (!selection) return null;
  var ranges = selection.getRangeElements();
  for (var i = ranges.length - 1; i >= 0; i--) {
    var paragraph = paragraphOf_(ranges[i].getElement());
    if (paragraph) return paragraph;
  }
  return null;
}

function getCursorParagraph_(doc) {
  var cursor = doc.getCursor();
  if (!cursor) return null;
  return paragraphOf_(cursor.getElement());
}

function insertAnswerAndStamp_(answerText, found) {
  var doc = DocumentApp.getActiveDocument();
  if (!doc) {
    throw new Error('Open a Google Doc and try again.');
  }
  var stampText = formatStampText_(found);
  var inserted = insertParagraphsAtCursorOrEnd_(doc, [String(answerText || ''), stampText]);
  if (inserted.stampPara && found.verifyUrl) {
    linkifyVerify_(inserted.stampPara, stampText, found.verifyUrl);
  }
  styleStampParagraph_(inserted.stampPara);
  return { ok: true, text: stampText, verifyUrl: found.verifyUrl || null };
}

function insertParagraphsAtCursorOrEnd_(doc, texts) {
  var body = doc.getBody();
  var anchor = getLastSelectedParagraph_(doc) || getCursorParagraph_(doc);
  var parent = null;
  var index = -1;
  if (anchor) {
    parent = anchor.getParent();
    try {
      index = parent.getChildIndex(anchor);
    } catch (err) {
      index = -1;
    }
  }
  var answerPara;
  var blankPara;
  var stampPara;
  if (parent && index >= 0 && parent.insertParagraph) {
    answerPara = parent.insertParagraph(index + 1, texts[0]);
    blankPara = parent.insertParagraph(index + 2, '');
    stampPara = parent.insertParagraph(index + 3, texts[1]);
  } else {
    answerPara = body.appendParagraph(texts[0]);
    blankPara = body.appendParagraph('');
    stampPara = body.appendParagraph(texts[1]);
  }
  return { answerPara: answerPara, blankPara: blankPara, stampPara: stampPara };
}

function styleStampParagraph_(para) {
  if (!para) return;
  try { para.setItalic(true); } catch (err) {}
  try { para.setFontSize(STAMP_FONT_SIZE); } catch (err) {}
  try { para.setForegroundColor(STAMP_COLOR); } catch (err) {}
}

function formatStampText_(found) {
  var parts = ['AI content with verifiable receipt'];
  if (found.receiptId) parts.push('Receipt: ' + found.receiptId);
  if (found.model) parts.push('Model: ' + found.model);
  if (found.issuedAt) parts.push('Issued: ' + found.issuedAt);
  if (found.check && found.check.ok === true) parts.push('API check: valid');
  if (found.verifyUrl) parts.push('Verify: ' + found.verifyUrl);
  else parts.push('Verify with the Idemcore extension or the open verifier.');
  return parts.join(' · ');
}

function linkifyVerify_(para, stampText, verifyUrl) {
  if (!para || !verifyUrl) return;
  var start = String(stampText || '').indexOf(verifyUrl);
  if (start < 0) return;
  try {
    para.editAsText().setLinkUrl(start, start + verifyUrl.length - 1, verifyUrl);
  } catch (err) {
    // The stamp text still includes the URL if linking fails.
  }
}

function notifyAndRefresh_(e, toast, notice) {
  return CardService.newActionResponseBuilder()
    .setNotification(CardService.newNotification().setText(toast))
    .setNavigation(CardService.newNavigation().updateCard(buildHomeCard_(e, notice)))
    .build();
}

function getApiKey_() {
  return String(PropertiesService.getUserProperties().getProperty(USER_KEY_PROPERTY) || '').trim();
}

function formValue_(e, name) {
  if (!e) return '';
  if (e.formInput && e.formInput[name] != null) {
    return String(e.formInput[name]).trim();
  }
  var inputs = e.commonEventObject && e.commonEventObject.formInputs;
  if (inputs && inputs[name] && inputs[name].stringInputs && inputs[name].stringInputs.value) {
    return String(inputs[name].stringInputs.value[0] || '').trim();
  }
  if (e.formInputs && e.formInputs[name] && e.formInputs[name].length) {
    return String(e.formInputs[name][0] || '').trim();
  }
  return '';
}

function lookupReceipt_(e) {
  var receiptInput = formValue_(e, 'receiptId');
  var shareInput = formValue_(e, 'shareId');
  var shareId = extractShareId_(shareInput) || extractShareId_(receiptInput);
  var receiptId = extractReceiptId_(receiptInput);
  if (!shareId && !receiptId) {
    throw new Error('Provide a receipt id (rcpt_…) or a public share id (rshare_…).');
  }

  var body;
  var source;
  if (shareId) {
    body = fetchApi_(API_BASE + '/v1/public/receipts/' + shareId.toLowerCase(), { method: 'get' });
    source = 'public';
  } else {
    var apiKey = getApiKey_();
    if (!apiKey) {
      throw new Error('Save an Idemcore API key to look up a private receipt, or provide a public share id instead.');
    }
    body = fetchApi_(API_BASE + '/v1/receipts/' + receiptId.toLowerCase(), { method: 'get', apiKey: apiKey });
    source = 'private';
  }

  var receipt = (body && body.receipt) || body;
  if (!receipt || typeof receipt !== 'object') {
    throw new Error('The API did not return a receipt.');
  }

  var id = String(receipt.receipt_id || receiptId || '').trim();
  var model = String(receipt.model || receipt.model_id || '').trim();
  var issuedAt = String(receipt.issued_at || receipt.issuedAt || '').trim();
  var verifyUrl = publicShareUrlFromInput_(shareId || shareInput);

  var check = null;
  var apiKey = getApiKey_();
  if (apiKey && receipt && receipt.receipt_id) {
    try {
      check = fetchApi_(API_BASE + '/v1/receipts/verify', {
        method: 'post',
        apiKey: apiKey,
        body: { receipt: receipt },
      });
    } catch (err) {
      check = { ok: false, skipped: true, error: String(err.message || err) };
    }
  }

  return {
    receiptId: id,
    shareId: shareId || '',
    model: model,
    issuedAt: issuedAt,
    verifyUrl: verifyUrl,
    source: source,
    check: check,
  };
}

function formatLookupNotice_(found) {
  var lines = ['Receipt found: ' + (found.receiptId || '(no id)')];
  if (found.model) lines.push('Model: ' + found.model);
  if (found.issuedAt) lines.push('Issued: ' + found.issuedAt);
  if (found.verifyUrl) lines.push('Public share: ' + found.verifyUrl);
  if (found.check && found.check.skipped) {
    lines.push('API check could not be completed: ' + found.check.error);
  } else if (found.check && found.check.ok === true) {
    lines.push('API check: valid.');
  } else if (found.check && found.check.ok === false) {
    lines.push('API check: not valid.');
  } else if (found.source === 'public') {
    lines.push('Looked up from the public share. Save an API key to also run an API check.');
  }
  return lines.join('\n');
}

function appendStamp_(found) {
  var doc = DocumentApp.getActiveDocument();
  if (!doc) {
    throw new Error('Open a Google Doc and try again.');
  }
  var text = formatStampText_(found);
  var para = doc.getBody().appendParagraph(text);
  if (found.verifyUrl) {
    linkifyVerify_(para, text, found.verifyUrl);
  }
  styleStampParagraph_(para);
  return { ok: true, text: text, verifyUrl: found.verifyUrl || null };
}

function extractReceiptId_(value) {
  var text = String(value || '').trim();
  if (!text) return '';
  if (RECEIPT_RE.test(text)) return text.toLowerCase();
  var match = text.match(/rcpt_[0-9a-f]{24}/i);
  if (match && isApiReceiptUrl_(text)) return match[0].toLowerCase();
  if (match && !/^https?:/i.test(text)) return match[0].toLowerCase();
  return '';
}

function extractShareId_(value) {
  var text = String(value || '').trim();
  if (!text) return '';
  if (SHARE_RE.test(text)) return text.toLowerCase();
  var match = text.match(/rshare_[0-9a-f]{32}/i);
  if (!match) return '';
  if (/^https?:/i.test(text) && !isAllowedShareUrl_(text)) return '';
  return match[0].toLowerCase();
}

function publicShareUrlFromInput_(value) {
  return siteShareUrl_(value);
}

function isAllowedShareUrl_(value) {
  try {
    var url = value.replace(/^[\s<]+|[\s>]+$/g, '');
    return (
      url.indexOf('https://api.idemcore.net/') === 0 ||
      url.indexOf('https://idemcore.net/') === 0
    );
  } catch (err) {
    return false;
  }
}

function isApiReceiptUrl_(value) {
  return String(value || '').indexOf('https://api.idemcore.net/') === 0;
}

function fetchApi_(url, opt) {
  assertApiUrl_(url);
  var headers = { Accept: 'application/json' };
  if (opt && opt.apiKey) {
    headers.Authorization = 'Bearer ' + opt.apiKey;
  }
  var params = {
    method: String((opt && opt.method) || 'get').toLowerCase(),
    headers: headers,
    muteHttpExceptions: true,
    followRedirects: true,
  };
  if (opt && opt.timeoutSeconds) {
    params.timeoutSeconds = opt.timeoutSeconds;
  }
  if (opt && opt.body != null) {
    params.contentType = 'application/json';
    params.payload = JSON.stringify(opt.body);
  }
  var res = UrlFetchApp.fetch(url, params);
  var code = res.getResponseCode();
  var text = res.getContentText() || '';
  var body = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch (err) {
      body = null;
    }
  }
  if (code < 200 || code >= 300) {
    var apiErr = new Error(apiErrorMessage_(code, body));
    apiErr.status = code;
    apiErr.apiCode = body && body.error && typeof body.error === 'object' ? String(body.error.code || '') : '';
    apiErr.retryAfterSec = parseRetryAfter_(headerValue_(res, 'retry-after'));
    var ready = body && body.error && typeof body.error === 'object' ? Number(body.error.estimated_ready_seconds) : NaN;
    apiErr.readySec = isNaN(ready) ? null : ready;
    throw apiErr;
  }
  return body;
}

function headerValue_(res, name) {
  var headers = (res && res.getHeaders && res.getHeaders()) || {};
  var want = String(name).toLowerCase();
  for (var k in headers) {
    if (String(k).toLowerCase() === want) return headers[k];
  }
  return null;
}

function assertApiUrl_(url) {
  if (String(url || '').indexOf('https://api.idemcore.net/') !== 0) {
    throw new Error('Requests are only allowed to api.idemcore.net.');
  }
}

function apiErrorMessage_(code, body) {
  var raw = '';
  var typ = '';
  if (body && typeof body === 'object') {
    if (typeof body.error === 'string') raw = body.error;
    else if (body.error && typeof body.error.message === 'string') {
      raw = body.error.message;
      typ = String(body.error.type || '');
    } else if (typeof body.message === 'string') raw = body.message;
    else if (typeof body.detail === 'string') raw = body.detail;
  }
  if (raw && /ick_|idc_[a-z]+_|bearer\s+/i.test(raw)) {
    raw = '';
  }
  if (code === 429 && typ === 'insufficient_quota') {
    return 'This Idemcore account has reached its usage limit.';
  }
  if (code === 429) return 'The API rate limit was reached. Wait a moment and try again.';
  if (code === 503) {
    var code503 = body && body.error && typeof body.error === 'object' ? String(body.error.code || '') : '';
    if (code503 === 'warming_up' || code503 === 'model_unavailable') return askUnavailableMessage_(code503);
    return 'The model is temporarily unavailable. Try again in a moment.';
  }
  if (raw) return raw;
  if (code === 401 || code === 403) return 'The API denied this request. Check the saved key and try again.';
  if (code === 404) return 'No receipt was found for that id.';
  return 'The API request failed (' + code + ').';
}
