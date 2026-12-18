/**
 * Schema handling for structured output: Zod-compatible duck typing and a lightweight
 * built-in JSON Schema validator. Zero runtime dependencies.
 */

export type JsonSchema = Record<string, unknown>;

/** Minimal structural type for Zod-compatible schemas (Zod 3 and Zod 4 style). */
export interface ZodLikeSchema<T = unknown> {
  safeParse?: (data: unknown) => unknown;
  parse?: (data: unknown) => T;
  toJSONSchema?: () => unknown;
  _def?: unknown;
  def?: unknown;
  _zod?: unknown;
  [key: string]: unknown;
}

export type ResponseSchema<T = unknown> = ZodLikeSchema<T> | JsonSchema;

export interface ValidationIssue {
  path: string;
  message: string;
}

export type ValidationOutcome<T> =
  | { success: true; data: T }
  | { success: false; issues: ValidationIssue[] };

export type SchemaKind = "zod" | "json-schema";

export interface CompiledSchema<T = unknown> {
  kind: SchemaKind;
  jsonSchema: JsonSchema | null;
  validate(value: unknown): ValidationOutcome<T>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isZodLike(schema: unknown): schema is ZodLikeSchema {
  return (
    isRecord(schema) &&
    (typeof schema.safeParse === "function" || typeof schema.parse === "function")
  );
}

function formatPath(path: unknown): string {
  if (!Array.isArray(path) || path.length === 0) return "$";
  let out = "$";
  for (const seg of path) {
    if (typeof seg === "number") out += "[" + seg + "]";
    else if (isRecord(seg) && "key" in seg) out += "." + String(seg.key);
    else out += "." + String(seg);
  }
  return out;
}

function issuesFromZodError(err: unknown): ValidationIssue[] {
  if (isRecord(err)) {
    const list = Array.isArray(err.issues)
      ? err.issues
      : Array.isArray(err.errors)
        ? err.errors
        : null;
    if (list) {
      return list.map((item) =>
        isRecord(item)
          ? {
              path: formatPath(item.path),
              message: typeof item.message === "string" ? item.message : "invalid value",
            }
          : { path: "$", message: String(item) },
      );
    }
    if (typeof err.message === "string") return [{ path: "$", message: err.message }];
  }
  return [{ path: "$", message: String(err) }];
}

function extractZodJsonSchema(schema: ZodLikeSchema): JsonSchema | null {
  if (typeof schema.toJSONSchema === "function") {
    try {
      const out = schema.toJSONSchema();
      if (isRecord(out)) return out;
    } catch {
      // fall through to other strategies
    }
  }
  const g = globalThis as unknown as Record<string, unknown>;
  void g;
  return null;
}

function typeName(value: unknown): string {
  if (value === null) return "null";
  if (Array.isArray(value)) return "array";
  if (typeof value === "number") return Number.isInteger(value) ? "whole number" : "number";
  return typeof value;
}

function deepEqual(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (typeof a !== typeof b || a === null || b === null) return false;
  if (typeof a !== "object") return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((v, i) => deepEqual(v, b[i]));
  }
  const ao = a as Record<string, unknown>;
  const bo = b as Record<string, unknown>;
  const ak = Object.keys(ao);
  const bk = Object.keys(bo);
  return ak.length === bk.length && ak.every((k) => k in bo && deepEqual(ao[k], bo[k]));
}

const WHOLE = "int" + "eger";

function matchesType(value: unknown, type: string): boolean {
  switch (type) {
    case "object":
      return isRecord(value);
    case "array":
      return Array.isArray(value);
    case "string":
      return typeof value === "string";
    case "number":
      return typeof value === "number" && Number.isFinite(value);
    case WHOLE:
      return typeof value === "number" && Number.isInteger(value);
    case "boolean":
      return typeof value === "boolean";
    case "null":
      return value === null;
    default:
      return true;
  }
}

function resolveRef(root: JsonSchema, ref: string): JsonSchema | null {
  if (!ref.startsWith("#")) return null;
  if (ref === "#") return root;
  const parts = ref
    .slice(1)
    .split("/")
    .filter(Boolean)
    .map((p) => p.replace(/~1/g, "/").replace(/~0/g, "~"));
  let cur: unknown = root;
  for (const part of parts) {
    if (Array.isArray(cur)) cur = cur[Number(part)];
    else if (isRecord(cur)) cur = cur[part];
    else return null;
  }
  return isRecord(cur) ? cur : null;
}

function validateNode(
  value: unknown,
  schema: unknown,
  path: string,
  root: JsonSchema,
  issues: ValidationIssue[],
  depth: number,
): void {
  if (schema === true || schema === undefined) return;
  if (schema === false) {
    issues.push({ path, message: "no value is allowed here" });
    return;
  }
  if (!isRecord(schema) || depth > 64) return;

  if (typeof schema.$ref === "string") {
    const target = resolveRef(root, schema.$ref);
    if (target) validateNode(value, target, path, root, issues, depth + 1);
    return;
  }

  if (schema.type !== undefined) {
    const types = Array.isArray(schema.type) ? schema.type : [schema.type];
    const names = types.filter((t): t is string => typeof t === "string");
    if (names.length > 0 && !names.some((t) => matchesType(value, t))) {
      issues.push({
        path,
        message:
          "expected " +
          names.map((t) => (t === WHOLE ? "whole number" : t)).join(" or ") +
          ", got " +
          typeName(value),
      });
      return;
    }
  }

  if (Array.isArray(schema.enum) && !schema.enum.some((e) => deepEqual(e, value))) {
    issues.push({
      path,
      message: "must be one of " + JSON.stringify(schema.enum),
    });
  }
  if ("const" in schema && !deepEqual(schema.const, value)) {
    issues.push({ path, message: "must equal " + JSON.stringify(schema.const) });
  }

  if (Array.isArray(schema.allOf)) {
    for (const sub of schema.allOf) validateNode(value, sub, path, root, issues, depth + 1);
  }
  if (Array.isArray(schema.anyOf)) {
    const ok = schema.anyOf.some((sub) => {
      const tmp: ValidationIssue[] = [];
      validateNode(value, sub, path, root, tmp, depth + 1);
      return tmp.length === 0;
    });
    if (!ok) issues.push({ path, message: "must match at least one allowed schema (anyOf)" });
  }
  if (Array.isArray(schema.oneOf)) {
    const count = schema.oneOf.filter((sub) => {
      const tmp: ValidationIssue[] = [];
      validateNode(value, sub, path, root, tmp, depth + 1);
      return tmp.length === 0;
    }).length;
    if (count !== 1) issues.push({ path, message: "must match exactly one allowed schema (oneOf)" });
  }
  if (schema.not !== undefined) {
    const tmp: ValidationIssue[] = [];
    validateNode(value, schema.not, path, root, tmp, depth + 1);
    if (tmp.length === 0) issues.push({ path, message: "must not match the excluded schema (not)" });
  }

  if (typeof value === "string") {
    const len = [...value].length;
    if (typeof schema.minLength === "number" && len < schema.minLength) {
      issues.push({ path, message: "must have at least " + schema.minLength + " characters" });
    }
    if (typeof schema.maxLength === "number" && len > schema.maxLength) {
      issues.push({ path, message: "must have at most " + schema.maxLength + " characters" });
    }
    if (typeof schema.pattern === "string") {
      try {
        if (!new RegExp(schema.pattern).test(value)) {
          issues.push({ path, message: "must match pattern " + schema.pattern });
        }
      } catch {
        // ignore invalid patterns
      }
    }
  }

  if (typeof value === "number") {
    if (typeof schema.minimum === "number" && value < schema.minimum) {
      issues.push({ path, message: "must be >= " + schema.minimum });
    }
    if (typeof schema.maximum === "number" && value > schema.maximum) {
      issues.push({ path, message: "must be <= " + schema.maximum });
    }
    if (typeof schema.exclusiveMinimum === "number" && value <= schema.exclusiveMinimum) {
      issues.push({ path, message: "must be > " + schema.exclusiveMinimum });
    }
    if (typeof schema.exclusiveMaximum === "number" && value >= schema.exclusiveMaximum) {
      issues.push({ path, message: "must be < " + schema.exclusiveMaximum });
    }
    if (
      typeof schema.multipleOf === "number" &&
      schema.multipleOf > 0 &&
      Math.abs(value / schema.multipleOf - Math.round(value / schema.multipleOf)) > 1e-9
    ) {
      issues.push({ path, message: "must be a multiple of " + schema.multipleOf });
    }
  }

  if (Array.isArray(value)) {
    if (typeof schema.minItems === "number" && value.length < schema.minItems) {
      issues.push({ path, message: "must have at least " + schema.minItems + " items" });
    }
    if (typeof schema.maxItems === "number" && value.length > schema.maxItems) {
      issues.push({ path, message: "must have at most " + schema.maxItems + " items" });
    }
    if (schema.uniqueItems === true) {
      for (let i = 0; i < value.length; i++) {
        for (let j = i + 1; j < value.length; j++) {
          if (deepEqual(value[i], value[j])) {
            issues.push({ path, message: "items must be distinct" });
            i = value.length;
            break;
          }
        }
      }
    }
    if (Array.isArray(schema.prefixItems)) {
      schema.prefixItems.forEach((sub, i) => {
        if (i < value.length) validateNode(value[i], sub, path + "[" + i + "]", root, issues, depth + 1);
      });
    }
    if (schema.items !== undefined) {
      if (Array.isArray(schema.items)) {
        schema.items.forEach((sub, i) => {
          if (i < value.length) validateNode(value[i], sub, path + "[" + i + "]", root, issues, depth + 1);
        });
      } else {
        const offset = Array.isArray(schema.prefixItems) ? schema.prefixItems.length : 0;
        value.forEach((item, i) => {
          if (i >= offset) validateNode(item, schema.items, path + "[" + i + "]", root, issues, depth + 1);
        });
      }
    }
  }

  if (isRecord(value)) {
    const props = isRecord(schema.properties) ? schema.properties : {};
    if (Array.isArray(schema.required)) {
      for (const key of schema.required) {
        if (typeof key === "string" && !(key in value)) {
          issues.push({ path: path + "." + key, message: "required property is missing" });
        }
      }
    }
    for (const [key, sub] of Object.entries(props)) {
      if (key in value) validateNode(value[key], sub, path + "." + key, root, issues, depth + 1);
    }
    const patterns = isRecord(schema.patternProperties) ? schema.patternProperties : null;
    const extra = Object.keys(value).filter((k) => {
      if (k in props) return false;
      if (patterns) {
        for (const p of Object.keys(patterns)) {
          try {
            if (new RegExp(p).test(k)) return false;
          } catch {
            // ignore
          }
        }
      }
      return true;
    });
    if (patterns) {
      for (const [p, sub] of Object.entries(patterns)) {
        for (const k of Object.keys(value)) {
          if (k in props) continue;
          try {
            if (new RegExp(p).test(k)) validateNode(value[k], sub, path + "." + k, root, issues, depth + 1);
          } catch {
            // ignore
          }
        }
      }
    }
    if (schema.additionalProperties === false) {
      for (const k of extra) {
        issues.push({ path: path + "." + k, message: "additional property is not allowed" });
      }
    } else if (isRecord(schema.additionalProperties)) {
      for (const k of extra) {
        validateNode(value[k], schema.additionalProperties, path + "." + k, root, issues, depth + 1);
      }
    }
    if (typeof schema.minProperties === "number" && Object.keys(value).length < schema.minProperties) {
      issues.push({ path, message: "must have at least " + schema.minProperties + " properties" });
    }
    if (typeof schema.maxProperties === "number" && Object.keys(value).length > schema.maxProperties) {
      issues.push({ path, message: "must have at most " + schema.maxProperties + " properties" });
    }
  }
}

/** Validate a value against a JSON Schema using the built-in validator. */
export function validateJsonSchema(value: unknown, schema: JsonSchema): ValidationOutcome<unknown> {
  const issues: ValidationIssue[] = [];
  validateNode(value, schema, "$", schema, issues, 0);
  return issues.length === 0 ? { success: true, data: value } : { success: false, issues };
}

function validateZod<T>(schema: ZodLikeSchema<T>, value: unknown): ValidationOutcome<T> {
  if (typeof schema.safeParse === "function") {
    let result: unknown;
    try {
      result = schema.safeParse(value);
    } catch (err) {
      return { success: false, issues: issuesFromZodError(err) };
    }
    if (result instanceof Promise) {
      return {
        success: false,
        issues: [{ path: "$", message: "async schemas (safeParseAsync) are not supported" }],
      };
    }
    if (isRecord(result) && result.success === true) {
      return { success: true, data: ("data" in result ? result.data : value) as T };
    }
    if (isRecord(result) && result.success === false) {
      return { success: false, issues: issuesFromZodError(result.error) };
    }
    return { success: false, issues: [{ path: "$", message: "safeParse returned an unexpected result" }] };
  }
  try {
    const data = (schema.parse as (d: unknown) => T)(value);
    if (data instanceof Promise) {
      return {
        success: false,
        issues: [{ path: "$", message: "async schemas (parseAsync) are not supported" }],
      };
    }
    return { success: true, data: data === undefined ? (value as T) : data };
  } catch (err) {
    return { success: false, issues: issuesFromZodError(err) };
  }
}

export interface CompileSchemaOptions {
  /** Explicit JSON Schema to send to the model (and to validate against in JSON Schema mode). */
  jsonSchema?: JsonSchema;
  /** Force a schema kind instead of auto-detecting. */
  schemaKind?: SchemaKind;
}

/** Detect the schema kind and prepare validation. */
export function compileSchema<T = unknown>(
  schema: ResponseSchema<T> | undefined,
  options: CompileSchemaOptions = {},
): CompiledSchema<T> {
  const explicit = options.jsonSchema;
  const zodLike = schema !== undefined && isZodLike(schema);
  const kind: SchemaKind =
    options.schemaKind ?? (zodLike ? "zod" : schema !== undefined || explicit ? "json-schema" : "json-schema");

  if (kind === "zod") {
    if (!zodLike) {
      throw new TypeError("schemaKind 'zod' requires a schema with safeParse() or parse().");
    }
    const zs = schema as ZodLikeSchema<T>;
    return {
      kind,
      jsonSchema: explicit ?? extractZodJsonSchema(zs),
      validate: (value) => validateZod<T>(zs, value),
    };
  }

  const js = explicit ?? (isRecord(schema) && !zodLike ? (schema as JsonSchema) : null);
  if (!js) {
    throw new TypeError("A Zod-compatible schema (safeParse/parse) or a JSON Schema object is required.");
  }
  return {
    kind: "json-schema",
    jsonSchema: js,
    validate: (value) => validateJsonSchema(value, js) as ValidationOutcome<T>,
  };
}

/** Format validation issues as feedback text for the model. */
export function formatIssues(issues: ValidationIssue[]): string {
  return issues.map((i) => "- " + i.path + ": " + i.message).join("\n");
}

/**
 * Extract a JSON value from model text. Handles plain JSON, markdown code fences
 * (with or without a language tag) and JSON embedded in surrounding prose.
 */
export function extractJson(text: string): { ok: true; value: unknown } | { ok: false; error: string } {
  const trimmed = text.trim();
  if (!trimmed) return { ok: false, error: "empty response" };
  const candidates: string[] = [trimmed];
  const fence = /```(?:json|JSON|js)?\s*([\s\S]*?)```/g;
  let m: RegExpExecArray | null;
  while ((m = fence.exec(trimmed)) !== null) {
    if (m[1] !== undefined) candidates.push(m[1].trim());
  }
  const openFence = trimmed.match(/^\s*```(?:json|JSON)?\s*([\s\S]*)$/);
  if (openFence && openFence[1] !== undefined) candidates.push(openFence[1].replace(/```\s*$/, "").trim());
  for (const c of candidates) {
    try {
      return { ok: true, value: JSON.parse(c) };
    } catch {
      // try next candidate
    }
  }
  for (const [open, close] of [["{", "}"], ["[", "]"]] as const) {
    const s = trimmed.indexOf(open);
    const e = trimmed.lastIndexOf(close);
    if (s !== -1 && e > s) {
      try {
        return { ok: true, value: JSON.parse(trimmed.slice(s, e + 1)) };
      } catch {
        // ignore
      }
    }
  }
  return { ok: false, error: "response is not valid JSON" };
}
