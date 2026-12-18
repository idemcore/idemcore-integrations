# Changelog

## 0.1.4 (2026-11-20)

- No longer depends on `idemcore-verify`. Requires `idemcore>=0.3.1,<0.4`, which
  also has no `idemcore-verify` dependency.
- New optional extra `[verify]` installs `idemcore-verify>=0.4.0`. When it is
  installed and a format v2 log (`FORMAT idemcore-log/v2`) is passed, the log is
  checked on its own; `log_details` then has `n_positions`, `chain_claimed` and
  `chain_recomputed`. Logs in the earlier format are checked by
  `idemcore.verify_receipt` (L2) only, and `log_ok` stays `None`.

## 0.1.3 (2026-11-19)

- `IdemcoreLLM` is now a `FunctionCallingLLM` (`is_function_calling_model=True`):
  `chat_with_tools`, `stream_chat_with_tools`, `predict_and_call` and agents
  send OpenAI-format tools; `tool_required` and `tool_choice` are supported.
- Tool calls are returned on `message.additional_kwargs["tool_calls"]` and read
  with `get_tool_calls_from_response`; `MessageRole.TOOL` results (with
  `tool_call_id`) can be sent back for the final answer.
- Answers to requests sent with tools keep their signed receipt and also carry
  `prompt_messages` and `output_token_ids`; `verify_llamaindex_receipt` uses
  them, so these receipts verify offline.
- 0.1.2 was never published (it matched 0.1.1).
