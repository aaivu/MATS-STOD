import fs from "node:fs/promises";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const require = createRequire(import.meta.url);
const bundledModules = path.join(os.homedir(), ".cache/codex-runtimes/codex-primary-runtime/dependencies/node");
const artifactModule = require.resolve("@oai/artifact-tool", {
  paths: [process.env.MATS_STOD_NODE_ROOT || bundledModules, path.dirname(import.meta.filename)],
});
const { FileBlob, Workbook, SpreadsheetFile } = await import(pathToFileURL(artifactModule).href);

const [input, output, option, comparisonPreview] = process.argv.slice(2);
const comparison = option === "--comparison";
const refreshSummary = option === "--refresh-summary";
const existingComparison = refreshSummary || option === "--append-summary";
const previewPath = comparison || existingComparison ? comparisonPreview : option;
const rows = existingComparison ? [] : JSON.parse(await fs.readFile(input, "utf8"));
const labels = { "si-ta": "Sinhala → Tamil", "ta-si": "Tamil → Sinhala" };
const metrics = [["BLEU", "bleu"], ["chrF++", "chrf"], ["xCOMET-lite", "xcomet"]];
const headers = comparison ? ["Document ID", ...metrics.flatMap(([label]) => [
  `A · ${label}`, `B · ${label}`,
])] : ["Document ID", "Translation direction", ...metrics.map(([label]) => label)];

function cellText(text) {
  if (text == null) return null;
  if (text.length > 32767) throw new Error("Document exceeds Excel's 32,767-character cell limit");
  return text.startsWith("=") ? `'${text}` : text;
}

function directionName(direction) {
  return labels[direction].replace(" → ", " to ");
}

function roundedMean(scores, metric) {
  if (!scores.length || !scores.every(Number.isFinite)) return null;
  const mean = scores.reduce((sum, score) => sum + score, 0) / scores.length;
  return Number(mean.toFixed(metric === "xcomet" ? 4 : 2));
}

function sheetValues(sourceRows) {
  const seen = new Set();
  return sourceRows.map((row) => {
    if (comparison) {
      if (seen.has(row.doc_id)) throw new Error(`Duplicate document: ${row.doc_id}`);
      seen.add(row.doc_id);
      const scores = metrics.flatMap(([, key]) => [row.graft[key], row.strict[key] ?? null]);
      if (!scores.every((score) => score === null || Number.isFinite(score))) {
        throw new Error(`Invalid score for ${row.doc_id}`);
      }
      return [cellText(row.doc_id), ...scores];
    }
    const key = `${row.doc_id}:${row.direction}`;
    if (!row.doc_id || seen.has(key) || !labels[row.direction]) throw new Error(`Invalid run: ${key}`);
    seen.add(key);
    const scores = metrics.map(([, metric]) => row[metric] ?? null);
    if (row.status === "Complete" && !scores.every(Number.isFinite)) {
      throw new Error(`Completed run is missing scores: ${key}`);
    }
    return [cellText(row.doc_id), labels[row.direction], ...scores];
  });
}

function writeTranslationAverages(sheet, sourceRows, lastResult) {
  const headerRow = lastResult + 2;
  const directions = [...new Set(sourceRows.map((row) => row.direction))];
  const groups = directions.map((direction) => [labels[direction],
    sourceRows.filter((row) => row.direction === direction)]);
  groups.push(["Overall", sourceRows]);
  const overallRow = headerRow + groups.length;
  const header = sheet.getRange(`A${headerRow}:E${headerRow}`);
  header.values = [["Final averages", "Translation direction", ...metrics.map(([label]) => `Mean ${label}`)]];
  header.format.fill = "#233F5B";
  header.format.font.color = "#FFFFFF";
  header.format.font.bold = true;
  header.format.rowHeight = 25;

  const firstAverage = headerRow + 1;
  sheet.getRange(`B${firstAverage}:E${overallRow}`).values = groups.map(([label, group]) => [
    label,
    ...metrics.map(([, metric]) => roundedMean(group.map((row) => row[metric]), metric)),
  ]);
  sheet.getRange(`C${firstAverage}:D${overallRow}`).setNumberFormat("0.00");
  sheet.getRange(`E${firstAverage}:E${overallRow}`).setNumberFormat("0.0000");
  const overview = sheet.getRange(`A${headerRow}:E${overallRow}`);
  overview.format.font.name = "Arial";
  overview.format.font.size = 10;
  overview.format.verticalAlignment = "center";
  sheet.getRange(`A${firstAverage}:E${overallRow}`).format.rowHeight = 21;
  const overall = sheet.getRange(`A${overallRow}:E${overallRow}`);
  overall.format.fill = "#ECF5FA";
  overall.format.font.bold = true;
  return overallRow;
}

function writeSheet(workbook, name, tableName, sourceRows, direction) {
  const values = sheetValues(sourceRows);
  const sheet = workbook.worksheets.add(name);
  sheet.showGridLines = false;
  sheet.tabColor = "#233F5B";
  sheet.freezePanes.freezeRows(1);
  const last = values.length + 1;
  const lastColumn = comparison ? "G" : "E";
  const data = sheet.getRange(`A1:${lastColumn}${last}`);
  data.values = [headers, ...values];
  data.format.font.name = "Arial";
  data.format.font.size = 10;

  const table = sheet.tables.add(`A1:${lastColumn}${last}`, true, tableName);
  table.style = "TableStyleMedium2";
  table.showFilterButton = true;
  const heading = sheet.getRange(`A1:${lastColumn}1`);
  heading.format.fill = "#233F5B";
  heading.format.font.color = "#FFFFFF";
  heading.format.font.bold = true;
  heading.format.rowHeight = 27;
  heading.format.verticalAlignment = "center";
  const body = sheet.getRange(`A2:${lastColumn}${last}`);
  body.format.verticalAlignment = "center";
  body.format.rowHeight = 20;

  const widths = comparison ? { A: 31, B: 14, C: 14, D: 14, E: 14, F: 19, G: 19 } : {
    A: 32, B: 24, C: 16, D: 17, E: 21,
  };
  for (const [column, width] of Object.entries(widths)) {
    sheet.getRange(`${column}1:${column}${last}`).format.columnWidth = width;
  }
  sheet.getRange(comparison ? `B2:G${last}` : `C2:E${last}`).setNumberFormat("0.0000");
  return { sheet, last: comparison ? last : writeTranslationAverages(sheet, sourceRows, last),
    lastColumn, direction };
}

function writeSummary(workbook, directionSheets, refresh = false) {
  const name = "Final comparison";
  const sheet = refresh ? workbook.worksheets.getItem(name) : workbook.worksheets.add(name);
  const lastData = directionSheets.length + 1;
  const legendRow = lastData + 2;
  const preview = { sheet, last: legendRow + 1, lastColumn: "G", direction: "summary" };
  const means = directionSheets.map(({ sheet: source, last }) => {
    const scores = source.getRange(`B2:G${last}`).values;
    return metrics.flatMap(([, metric], index) => [
      roundedMean(scores.map((row) => row[index * 2]), metric),
      roundedMean(scores.map((row) => row[index * 2 + 1]), metric),
    ]);
  });
  const values = sheet.getRange(`B2:G${lastData}`);
  if (refresh) values.clear({ applyTo: "contents" });
  values.values = means;
  if (refresh) return preview;

  const summaryHeaders = ["Direction", ...metrics.flatMap(([label]) => [
    `Mean ${label} · A`, `Mean ${label} · B`,
  ])];
  sheet.getRange("A1:G1").values = [summaryHeaders];
  sheet.getRange(`A2:A${lastData}`).values = directionSheets.map(({ direction }) => [labels[direction]]);
  sheet.getRange(`B2:E${lastData}`).setNumberFormat("0.00");
  sheet.getRange(`F2:G${lastData}`).setNumberFormat("0.0000");
  sheet.getRange(`A${legendRow}:A${legendRow + 1}`).values = [
    ["A · GRAFT merging"], ["B · Strict blank-line splitting"],
  ];

  sheet.showGridLines = false;
  sheet.tabColor = "#233F5B";
  const area = sheet.getRange(`A1:G${legendRow + 1}`);
  area.format.font.name = "Arial";
  area.format.font.size = 10;
  area.format.verticalAlignment = "center";
  const heading = sheet.getRange("A1:G1");
  heading.format.fill = "#233F5B";
  heading.format.font.color = "#FFFFFF";
  heading.format.font.bold = true;
  heading.format.rowHeight = 27;
  sheet.getRange(`A2:G${lastData}`).format.rowHeight = 22;
  sheet.getRange("A2:G2").format.fill = "#ECF5FA";
  for (const [index, row] of means.entries()) {
    for (let metric = 0; metric < row.length; metric += 2) {
      const [a, b] = row.slice(metric, metric + 2);
      if (a === null || b === null || a === b) continue;
      const column = "BCDEFG"[metric + (b > a ? 1 : 0)];
      sheet.getRange(`${column}${index + 2}`).format.font.bold = true;
    }
  }
  for (const [column, width] of Object.entries({ A: 29, B: 17, C: 17, D: 18, E: 18, F: 23, G: 23 })) {
    sheet.getRange(`${column}1:${column}${legendRow + 1}`).format.columnWidth = width;
  }
  return preview;
}

const workbook = existingComparison
  ? await SpreadsheetFile.importXlsx(await FileBlob.load(input))
  : Workbook.create();
const sheets = [];
if (existingComparison) {
  const directionSheets = Object.keys(labels).map((direction) => {
    const sheet = workbook.worksheets.getItem(directionName(direction));
    return { sheet, last: sheet.getUsedRange(true).values.length, direction };
  });
  sheets.push(writeSummary(workbook, directionSheets, refreshSummary));
} else if (comparison) {
  const groups = { "si-ta": [], "ta-si": [] };
  for (const row of rows) {
    const direction = row.direction ?? "si-ta";
    if (!Object.hasOwn(groups, direction)) throw new Error(`Invalid direction: ${direction}`);
    groups[direction].push(row);
  }
  for (const [direction, group] of Object.entries(groups)) {
    if (!group.length) continue;
    sheets.push(writeSheet(workbook, directionName(direction),
      `Comparison_${direction.replace("-", "_")}`, group, direction));
  }
  sheets.push(writeSummary(workbook, sheets));
} else {
  sheets.push(writeSheet(workbook, "Translation results", "TranslationRuns", rows));
}

workbook.recalculate();
await fs.mkdir(path.dirname(output), { recursive: true });
const temporary = `${output}.tmp`;
const xlsx = await SpreadsheetFile.exportXlsx(workbook);
await xlsx.save(temporary);
await fs.rename(temporary, output);
await fs.rm(`${temporary}.inspect.ndjson`, { force: true });

for (const { sheet, last, lastColumn, direction } of sheets) {
  if (!previewPath) break;
  const extension = path.extname(previewPath);
  const destination = direction ? `${previewPath.slice(0, -extension.length)}_${direction}${extension}`
    : previewPath;
  const scoreOnly = comparison || existingComparison;
  const bottom = Math.min(last, scoreOnly ? 12 : 28);
  const scores = await workbook.inspect({
    kind: "table", range: `${sheet.name}!A1:${lastColumn}${bottom}`,
    include: "values,formulas", tableMaxRows: bottom, tableMaxCols: scoreOnly ? 7 : 5,
  });
  await fs.writeFile(`${destination}.scores.ndjson`, scores.ndjson);
  const preview = await workbook.render({
    sheetName: sheet.name, range: `A1:${lastColumn}${bottom}`, format: "png",
  });
  await fs.writeFile(destination, new Uint8Array(await preview.arrayBuffer()));
}
