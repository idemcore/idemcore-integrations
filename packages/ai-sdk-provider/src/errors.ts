/** Errors raised when a request cannot be sent to the Idemcore chat API. */
export class IdemcoreProviderError extends Error {
  readonly status?: number;
  readonly type: string;

  constructor(message: string, opts?: { type?: string; status?: number; cause?: unknown }) {
    super(message);
    this.name = "IdemcoreProviderError";
    this.type = opts?.type ?? "invalid_request_error";
    this.status = opts?.status;
    if (opts?.cause !== undefined) {
      (this as Error & { cause?: unknown }).cause = opts.cause;
    }
  }
}
