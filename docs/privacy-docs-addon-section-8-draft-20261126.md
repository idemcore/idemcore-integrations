# Draft: idemcore.net/privacy §8 (Google Docs add-on)

Date: 26 Nov 2026 (Asia/Saigon).

**Published** 26 Nov 2026, 08:53 ICT (Asia/Saigon) on https://idemcore.net/privacy and `/vi/privacy` (SITE PROD `83115de7-9e1e-4088-8536-a3ec3a38702c`). The live wording also says the answer can be inserted immediately after any selected paragraph(s), matching the shipped Ask UX. See `docs/handoff/2026-11-26-docs-addon-ask-marketplace.md` and the site handoff `2026-11-26-privacy-docs-addon-s8.md`.

The live §8 today says the add-on only appends a stamp, does not read document content, and does not send document content. That statement would be false once “Ask Idemcore” is published, so this draft must go live before a public ship (a quiet test deployment for the developer account can proceed first).

The policy URL stays https://idemcore.net/privacy (no Marketplace field change).

---

## English (replacement for §8)

8. Google Docs add-on (Idemcore Receipt Stamp)

The Idemcore Receipt Stamp add-on for Google Docs uses the Documents scope limited to the document you have open (`https://www.googleapis.com/auth/documents.currentonly`). It can insert text that you asked Idemcore to generate, and a short receipt stamp, at the cursor or at the end of that document. It can also append a stamp for a receipt or public share id that you type into the add-on.

The add-on does not read the rest of the document. If you turn on “Use the selected text as context,” it reads only the text you have selected and sends that selection, together with the prompt you type, to `https://api.idemcore.net/` so Idemcore can generate an answer. If that option is off, the add-on does not read document content; it sends only the prompt you type (when you ask Idemcore to write) or the receipt / public share id you enter (when you look up or stamp a receipt).

The only external requests go to `https://api.idemcore.net/`. Optionally, your Idemcore API key is stored in Apps Script user properties for your account on this add-on. It is never written into the document and is never shown again after you save it. When a key is present, the add-on may also send a receipt record previously returned by the same Idemcore API so that API can run a cryptographic validity check, and it may create a public share of that receipt so readers can open a verify link. Generated runs use hash-only mode: prompt and answer text are not stored by Idemcore, and public shares are created without plaintext.

We do not share Workspace user data from this add-on with any third-party AI service. We do not use that data to create, train, or improve machine learning or artificial intelligence models. The use of raw or derived user data received from Workspace APIs will adhere to the Google User Data Policy, including the Limited Use requirements.

---

## Vietnamese (thay cho mục 8)

8. Tiện ích Google Docs (Idemcore Receipt Stamp)

Tiện ích Idemcore Receipt Stamp cho Google Docs dùng quyền Documents chỉ trên tài liệu bạn đang mở (`https://www.googleapis.com/auth/documents.currentonly`). Tiện ích có thể chèn đoạn văn do bạn yêu cầu Idemcore viết, kèm một stamp biên nhận ngắn, tại vị trí con trỏ hoặc ở cuối tài liệu. Tiện ích cũng có thể gắn stamp cho mã biên nhận hoặc mã chia sẻ công khai mà bạn nhập vào tiện ích.

Tiện ích không đọc phần còn lại của tài liệu. Nếu bạn bật “Use the selected text as context,” tiện ích chỉ đọc đoạn bạn đang chọn và gửi đoạn đó, cùng với câu lệnh bạn gõ, tới `https://api.idemcore.net/` để Idemcore tạo câu trả lời. Nếu tùy chọn này tắt, tiện ích không đọc nội dung tài liệu; chỉ gửi câu lệnh bạn gõ (khi bạn nhờ Idemcore viết) hoặc mã biên nhận / mã chia sẻ công khai bạn nhập (khi bạn tra hoặc đóng dấu biên nhận).

Mọi yêu cầu ra ngoài chỉ gửi tới `https://api.idemcore.net/`. Tùy chọn, khóa API Idemcore của bạn được lưu trong thuộc tính người dùng của Apps Script cho tài khoản của bạn trên tiện ích này. Khóa không bao giờ được ghi vào tài liệu và không được hiện lại sau khi bạn lưu. Khi có khóa, tiện ích có thể gửi bản ghi biên nhận mà cùng API Idemcore vừa trả về để API kiểm tra tính hợp lệ bằng mật mã, và có thể tạo bản chia sẻ công khai của biên nhận đó để người đọc mở được liên kết xác minh. Các lượt tạo nội dung dùng chế độ chỉ-hash: Idemcore không lưu nội dung prompt và câu trả lời, và bản chia sẻ công khai được tạo không kèm văn bản gốc.

Chúng tôi không chia sẻ dữ liệu người dùng Workspace từ tiện ích này với bất kỳ dịch vụ AI bên thứ ba nào. Chúng tôi không dùng dữ liệu đó để tạo, huấn luyện hoặc cải thiện mô hình học máy hay trí tuệ nhân tạo. The use of raw or derived user data received from Workspace APIs will adhere to the Google User Data Policy, including the Limited Use requirements.

---

## Notes for the site update (when approved)

- Keep section numbering and the bilingual layout used on the live page.
- Do not mention infrastructure providers.
- Do not change the privacy URL, terms URL, or Marketplace App Details as part of this copy update.
- After go-live, confirm EN and VI both show the new wording, then record the site deploy id in a handoff.
