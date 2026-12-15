/**
 * utils/csvParser.ts — RFC 4180 Compliant CSV Parser & Exporter
 * ===============================================================
 * Handles quoted values, commas inside quotes, escaped double quotes (""),
 * embedded newlines inside quoted fields, empty cells, and UTF-8 BOM without
 * silently discarding malformed rows.
 */

export interface CsvRowIssue {
  rowNumber: number; // 1-based data row index (excluding header)
  reason: string;
}

export interface ParsedCsvResult {
  headers: string[];
  rows: Record<string, string | number>[];
  rawRowCount: number;
  issues: CsvRowIssue[];
  syntaxError?: string;
}

export function parseCsvRecords(input: string): {
  records: string[][];
  syntaxError?: string;
} {
  const text = input.charCodeAt(0) === 0xfeff ? input.slice(1) : input;
  const records: string[][] = [];
  let currentRow: string[] = [];
  let currentField = '';
  let inQuotes = false;
  let fieldStart = true;

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];

    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          currentField += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        currentField += ch;
      }
      continue;
    }

    if (fieldStart && ch === '"') {
      inQuotes = true;
      fieldStart = false;
      continue;
    }

    fieldStart = false;

    if (ch === ',') {
      currentRow.push(currentField);
      currentField = '';
      fieldStart = true;
    } else if (ch === '\r') {
      if (text[i + 1] === '\n') {
        i += 1;
      }
      currentRow.push(currentField);
      records.push(currentRow);
      currentRow = [];
      currentField = '';
      fieldStart = true;
    } else if (ch === '\n') {
      currentRow.push(currentField);
      records.push(currentRow);
      currentRow = [];
      currentField = '';
      fieldStart = true;
    } else {
      currentField += ch;
    }
  }

  if (inQuotes) {
    return {
      records,
      syntaxError: `Unclosed quoted field detected near record ${records.length + 1}. Ensure all quotes are balanced.`,
    };
  }

  if (currentField.length > 0 || currentRow.length > 0) {
    currentRow.push(currentField);
    records.push(currentRow);
  }

  const nonEmptyRecords = records.filter(
    (row) => !(row.length === 1 && row[0].trim() === '')
  );

  return { records: nonEmptyRecords };
}

export function parseCsvText(input: string): ParsedCsvResult {
  const { records, syntaxError } = parseCsvRecords(input);
  if (syntaxError) {
    return {
      headers: [],
      rows: [],
      rawRowCount: 0,
      issues: [],
      syntaxError,
    };
  }

  if (records.length < 2) {
    return {
      headers: records[0]?.map((h) => h.trim()) || [],
      rows: [],
      rawRowCount: 0,
      issues: [],
      syntaxError: 'CSV file must contain a header row and at least one data row.',
    };
  }

  const headers = records[0].map((h) => h.trim());
  const rows: Record<string, string | number>[] = [];
  const issues: CsvRowIssue[] = [];

  for (let r = 1; r < records.length; r += 1) {
    const rawValues = records[r];
    if (rawValues.length !== headers.length) {
      issues.push({
        rowNumber: r,
        reason: `Expected ${headers.length} columns but found ${rawValues.length}.`,
      });
    }

    const rowObj: Record<string, string | number> = {};
    headers.forEach((header, idx) => {
      if (!header) return;
      const rawCell = idx < rawValues.length ? rawValues[idx].trim() : '';
      if (rawCell === '') {
        rowObj[header] = '';
      } else {
        const numVal = Number(rawCell);
        rowObj[header] = !Number.isNaN(numVal) ? numVal : rawCell;
      }
    });
    rows.push(rowObj);
  }

  return {
    headers,
    rows,
    rawRowCount: records.length - 1,
    issues,
  };
}

export function escapeCsvCell(value: unknown): string {
  if (value === null || value === undefined) return '';
  const str = String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}
