import { APICallError } from "@ai-sdk/provider";

export function isRetryableStatus(statusCode: number): boolean {
  return statusCode === 408 || statusCode === 409 || statusCode === 429 || statusCode >= 500;
}

export function headersToRecord(headers: Headers): Record<string, string> {
  const record: Record<string, string> = {};
  headers.forEach((value, key) => {
    record[key.toLowerCase()] = value;
  });
  return record;
}

export async function createApiCallError(params: {
  url: string;
  requestBodyValues: unknown;
  response: Response;
}): Promise<APICallError> {
  const { url, requestBodyValues, response } = params;
  const responseHeaders = headersToRecord(response.headers);
  const responseBody = await response.text().catch(() => "");

  let parsedData: unknown;
  let message = `Idemcore API error (${response.status} ${response.statusText || "Error"})`;

  if (responseBody) {
    try {
      parsedData = JSON.parse(responseBody);
      if (
        typeof parsedData === "object" &&
        parsedData !== null &&
        "error" in parsedData
      ) {
        const errField = (parsedData as { error?: unknown }).error;
        if (typeof errField === "string" && errField.length > 0) {
          message = errField;
        } else if (
          typeof errField === "object" &&
          errField !== null &&
          "message" in errField &&
          typeof (errField as { message?: unknown }).message === "string"
        ) {
          message = (errField as { message: string }).message;
        }
      }
    } catch {
      // Keep raw responseBody in APICallError; non-JSON body is preserved.
    }
  }

  return new APICallError({
    message,
    url,
    requestBodyValues,
    statusCode: response.status,
    responseHeaders,
    responseBody,
    isRetryable: isRetryableStatus(response.status),
    data: parsedData,
  });
}
