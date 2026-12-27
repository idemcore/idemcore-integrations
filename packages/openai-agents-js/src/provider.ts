import type { ModelProvider } from "@openai/agents-core";

import {
  DEFAULT_IDEMCORE_MODEL,
  IdemcoreModel,
  normalizeModelName,
  type IdemcoreModelOptions,
} from "./model.js";
import { ReceiptLedger, type IdemcoreReceipt, type ReceiptEntry } from "./receipt.js";

export interface IdemcoreModelProviderOptions extends Omit<IdemcoreModelOptions, "model" | "receiptLedger"> {
  /** Model used when getModel() is called without a name. Defaults to qwen3-30b-a3b-fp8. */
  defaultModel?: string;
  /** Ledger shared by every model created by this provider. A new ledger is created when omitted. */
  receiptLedger?: ReceiptLedger;
}

/**
 * OpenAI Agents SDK `ModelProvider` that creates {@link IdemcoreModel} instances sharing one
 * {@link ReceiptLedger}. Register it with `setDefaultModelProvider()` to resolve model names
 * such as "idemcore/qwen3-30b-a3b-fp8".
 */
export class IdemcoreModelProvider implements ModelProvider {
  readonly receiptLedger: ReceiptLedger;
  readonly defaultModel: string | undefined;
  private readonly options: Omit<IdemcoreModelOptions, "model" | "receiptLedger">;
  private readonly models = new Map<string, IdemcoreModel>();

  constructor(options: IdemcoreModelProviderOptions = {}) {
    const { defaultModel, receiptLedger, ...rest } = options;
    this.defaultModel = defaultModel !== undefined ? normalizeModelName(defaultModel) : undefined;
    this.receiptLedger = receiptLedger ?? new ReceiptLedger();
    this.options = rest;
  }

  getModel(modelName?: string): IdemcoreModel {
    const name = normalizeModelName(modelName || this.defaultModel || DEFAULT_IDEMCORE_MODEL);
    let model = this.models.get(name);
    if (!model) {
      model = new IdemcoreModel({ ...this.options, model: name, receiptLedger: this.receiptLedger });
      this.models.set(name, model);
    }
    return model;
  }

  get lastReceipt(): IdemcoreReceipt | null {
    return this.receiptLedger.lastReceipt;
  }

  get lastReceiptEntry(): ReceiptEntry | null {
    return this.receiptLedger.lastReceiptEntry;
  }

  get receipts(): IdemcoreReceipt[] {
    return this.receiptLedger.receipts;
  }

  get receiptEntries(): ReceiptEntry[] {
    return this.receiptLedger.receiptEntries;
  }

  clearReceipts(): void {
    this.receiptLedger.clearReceipts();
  }
}
