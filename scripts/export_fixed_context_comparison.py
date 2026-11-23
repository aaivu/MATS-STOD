"""Export saved fixed-context corpus scores to an evaluator-facing workbook.

Run with a Python environment containing openpyxl. YAML configs are read with
this project's .venv interpreter; no translations or metrics are rerun.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.workbook.properties import CalcProperties
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = {'si-ta': 'Sinhala → Tamil', 'ta-si': 'Tamil → Sinhala'}
METRICS = ('chrf', 'bleu', 'xcomet')
NAVY, TEAL, INK = '20364A', '376C76', '253746'


def collect(runs: Path) -> list[dict]:
    paths = sorted(runs.glob('fixed-context*/results.json'))
    if not paths:
        raise ValueError('No saved fixed-context results found')
    configs = json.loads(subprocess.check_output([
        str(ROOT / '.venv/bin/python'), '-c',
        'import json,sys,yaml; print(json.dumps([yaml.safe_load(open(p)) for p in sys.argv[1:]]))',
        *[str(p.parent / 'config_used.yaml') for p in paths],
    ], text=True))
    rows = []
    for path, config in zip(paths, configs, strict=True):
        result = json.loads(path.read_text())
        mode = config['translation']['condition']
        if mode not in {'fixed_context_translation_only', 'fixed_context_e1'}:
            continue
        direction = result['direction']
        if direction not in DIRECTIONS:
            continue
        before, after = (config['translation'][k] for k in ('context_before', 'context_after'))
        if before != after or before not in {1, 2, 3}:
            continue
        corpus = result.get('corpus')
        if not corpus or corpus['n_docs'] != 10:
            raise ValueError(f'{path}: expected the completed 10-document experiment')
        e1 = mode == 'fixed_context_e1'
        if e1 and not (config['terminology']['enabled'] and config['terminology']['method'] == 'python_scan'):
            raise ValueError(f'{path}: E1 settings inconsistent')
        values = {'chrf': corpus['chrf'], 'bleu': corpus['bleu'], 'xcomet': corpus.get('extra', {}).get('xcomet')}
        if any(result.get('evaluation_status', {}).get(m, {}).get('status') != 'completed'
               or values[m] is None for m in METRICS):
            raise ValueError(f'{path}: missing or incomplete metric; refusing to fill in a score')
        inputs = {d['doc_id']: {k: d['sha256'][k] for k in ('source', 'reference')}
                  for d in result['evaluation_inputs']}
        if len(inputs) != corpus['n_docs']:
            raise ValueError(f'{path}: evaluation coverage mismatch')
        comparable_settings = {
            'llm': config['llm'], 'langs': config['langs'], 'evaluation': config['evaluation'],
            'translation': {k: v for k, v in config['translation'].items()
                            # request_token_limit is used only by single_llm_document,
                            # and was absent from the older fixed-context YAML schema.
                            if k not in {'condition', 'context_before', 'context_after', 'request_token_limit'}},
        }
        glossary_hash = None
        if e1:
            snapshot = json.loads((path.parent / 'glossary_snapshot.json').read_text())
            glossary_hash = snapshot['sha256']
        rows.append(dict(
            direction=direction, window=before + 1 + after, e1=e1, scores=values,
            documents=corpus['n_docs'], model=result['model'], prompt=config['translation']['prompt_version'],
            sentence_count=sum(d['n_sentences'] for d in result['input_summary']['documents']),
            run_id=path.parent.name, results_file=str(path.relative_to(ROOT)),
            results_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            glossary_hash=glossary_hash, evaluation_inputs=inputs,
            comparison_settings=comparable_settings,
        ))
    keys = [(r['direction'], r['window'], r['e1']) for r in rows]
    expected = {(d, w, e) for d in DIRECTIONS for w in (3, 5, 7) for e in (False, True)}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError('Expected exactly 12 runs: 3/5/7 × no terminology/E1 × two directions')
    for direction in DIRECTIONS:
        group = [r for r in rows if r['direction'] == direction]
        for row in group[1:]:
            for key in ('evaluation_inputs', 'comparison_settings', 'model', 'sentence_count'):
                if row[key] != group[0][key]:
                    raise ValueError(f'{row["run_id"]}: {key} differs; comparison needs review')
    if len({r['glossary_hash'] for r in rows if r['e1']}) != 1:
        raise ValueError('The E1 runs use different glossary snapshots')
    return sorted(rows, key=lambda r: (list(DIRECTIONS).index(r['direction']), r['window'], r['e1']))


def setup(ws, title: str, subtitle: str, widths: list[int]):
    n = len(widths)
    ws.sheet_view.showGridLines = False
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n)
    ws.cell(1, 1, title).font = Font(name='Calibri', size=19, bold=True, color=NAVY)
    ws.row_dimensions[1].height = 32
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=n)
    ws.cell(2, 1, subtitle).font = Font(name='Calibri', size=11, color=INK)
    ws.cell(2, 1).alignment = Alignment(wrap_text=True, vertical='center')
    ws.row_dimensions[2].height = 38
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.freeze_panes = 'C7'
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = 'landscape'
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1
    ws.print_options.horizontalCentered = True
    ws.oddFooter.center.text = 'Fixed-context translation experiments | &P'
    ws.sheet_properties.tabColor = TEAL


def note(ws, row: int, text: str, columns: int, height: int = 30):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=columns)
    cell = ws.cell(row, 1, text)
    cell.font = Font(name='Calibri', size=10, color=INK)
    cell.alignment = Alignment(wrap_text=True, vertical='center')
    ws.row_dimensions[row].height = height


def table(ws, row: int, headers: list[str], data: list[list], name: str,
          numeric: tuple[int, ...] = (), deltas: bool = False):
    for j, header in enumerate(headers, 1):
        cell = ws.cell(row, j, header)
        cell.fill = PatternFill('solid', fgColor=NAVY)
        cell.font = Font(name='Calibri', bold=True, color='FFFFFF', size=11)
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    ws.row_dimensions[row].height = 29
    for i, record in enumerate(data, row + 1):
        ws.row_dimensions[i].height = 26
        for j, value in enumerate(record, 1):
            cell = ws.cell(i, j, value)
            cell.font = Font(name='Calibri', size=11, color=INK)
            cell.alignment = Alignment(vertical='center', wrap_text=True,
                                       horizontal='right' if j in numeric else 'left')
            if j in numeric:
                cell.number_format = '+0.0000;-0.0000;0.0000' if deltas else '0.0000'
                if deltas and value:
                    cell.fill = PatternFill('solid', fgColor='E5F1E9' if value > 0 else 'F8E9E9')
                    cell.font = Font(name='Calibri', size=11, color='245B3C' if value > 0 else '863E3E')
    last = row + len(data)
    t = Table(displayName=name, ref=f'A{row}:{get_column_letter(len(headers))}{last}')
    t.tableStyleInfo = TableStyleInfo(name='TableStyleMedium2', showRowStripes=True,
                                    showFirstColumn=False, showLastColumn=False)
    ws.add_table(t)
    return last


def export(rows: list[dict], output: Path):
    wb = Workbook()
    wb.remove(wb.active)
    wb.calculation = CalcProperties(calcId=191029, fullCalcOnLoad=True)
    wb.properties.creator = 'MATS-STOD'
    wb.properties.title = 'Fixed-context translation: comparison of 3, 5 and 7 sentence windows'
    by_key = {(r['direction'], r['window'], r['e1']): r for r in rows}
    changes = []
    for direction in DIRECTIONS:
        for size in (3, 5, 7):
            no, e1 = by_key[direction, size, False], by_key[direction, size, True]
            delta = {m: round(e1['scores'][m] - no['scores'][m], 4) for m in METRICS}
            changes.append(dict(direction=direction, window=size, delta=delta))

    ws = wb.create_sheet('Experiment scores')
    setup(ws, 'Fixed-context translation | overall scores',
          '12 completed experiments · 10 documents per run · 169 sentence units per direction · Gemini 2.5 Flash',
          [23, 15, 24, 13, 15, 15, 16])
    note(ws, 4, 'Only aggregate scores are shown. The window includes the target; only that sentence is translated. Higher scores are better.', 7)
    data = [[DIRECTIONS[r['direction']], r['window'], 'E1: Python glossary scan' if r['e1'] else 'None',
             r['documents'], *[r['scores'][m] for m in METRICS]] for r in rows]
    table(ws, 6, ['Direction', 'Window size', 'Terminology', 'Documents', 'chrF++', 'BLEU', 'xCOMET-lite'], data,
          'ExperimentScores', (5, 6, 7))
    for direction in DIRECTIONS:
        for column, metric in [(5, 'chrf'), (6, 'bleu'), (7, 'xcomet')]:
            maximum = max(r['scores'][metric] for r in rows if r['direction'] == direction)
            for i, r in enumerate(rows, 7):
                if r['direction'] == direction and r['scores'][metric] == maximum:
                    ws.cell(i, column).font = Font(name='Calibri', size=11, bold=True, color=INK)
    note(ws, 20, 'Bold values: highest observed score within that direction and metric. Compare scores within the same direction; they are not percentages of correct translations.', 7, 36)
    note(ws, 22, 'Observed E1 effect: all three metrics are lower in each of the six matched comparisons. These runs do not show an aggregate score gain from E1.', 7, 36)
    note(ws, 24, 'No statistical significance test or repeated-run estimate is included. Score changes alone do not establish general improvement or glossary correctness.', 7, 36)
    ws.print_area = 'A1:G24'

    ws = wb.create_sheet('Score changes')
    setup(ws, 'Score changes | terminology and context size',
          'Absolute differences in each metric’s native scale. Positive = higher score; negative = lower score. No relative-percentage claims.',
          [23, 26, 18, 18, 17, 17, 22])
    note(ws, 4, 'A. E1 effect: E1 score − no-terminology score, at the same direction and window size.', 7)
    e1_data = [[DIRECTIONS[c['direction']], c['window'], 'Same window, no terms',
                *[c['delta'][m] for m in METRICS],
                'All three lower' if all(v < 0 for v in c['delta'].values()) else 'Mixed / higher'] for c in changes]
    table(ws, 6, ['Direction', 'Window size', 'Reference experiment', 'Δ chrF++', 'Δ BLEU', 'Δ xCOMET-lite', 'Observed pattern'],
          e1_data, 'E1Effects', (4, 5, 6), True)
    note(ws, 15, 'B. Context-size effect: 5- or 7-sentence score − 3-sentence score, within the same direction and terminology method.', 7, 36)
    context_data = []
    for direction in DIRECTIONS:
        for e1 in (False, True):
            base = by_key[direction, 3, e1]
            for size in (5, 7):
                run = by_key[direction, size, e1]
                context_data.append([DIRECTIONS[direction], 'E1' if e1 else 'No terminology', size,
                                     *[round(run['scores'][m] - base['scores'][m], 4) for m in METRICS], '3-sentence window'])
    table(ws, 17, ['Direction', 'Terminology', 'Window size', 'Δ chrF++', 'Δ BLEU', 'Δ xCOMET-lite', 'Reference window'],
          context_data, 'ContextEffects', (4, 5, 6), True)
    note(ws, 28, 'The 3-sentence window is a reference for context-size comparisons, not a zero-context LLM baseline. No overall winner is asserted when metrics disagree.', 7, 36)
    ws.print_area = 'A1:G28'

    ws = wb.create_sheet('Study notes')
    setup(ws, 'Study scope and interpretation', 'Read alongside the two comparison tables. No individual-document scores are included.', [29, 102])
    notes = [
        ('Experiments', '3-, 5- and 7-sentence windows, each with no terminology or E1, in both Sinhala → Tamil and Tamil → Sinhala.'),
        ('Window definition', '3 = 1 previous + target + 1 following; 5 = 2 + target + 2; 7 = 3 + target + 3. Boundaries use available context only.'),
        ('Data coverage', 'The same 10 source/reference document pairs and 169 supplied sentence units in each direction. Existing sentence lines are used directly.'),
        ('Comparability checked', 'Saved source/reference hashes, document coverage, model settings, active translation settings, prompt version and evaluation settings match within each direction.'),
        ('Translation setup', 'gemini-2.5-flash; translate/v1. Only the target is translated; line/paragraph separators are preserved.'),
        ('E1 method', 'python_scan: deterministic glossary lookup on the target only. Approved pairs enter the translation prompt. No terminology LLM call; one common glossary hash across E1 runs.'),
        ('chrF++ and BLEU', 'Copied from the saved corpus scores using all 10 whole documents. They are not recomputed as means of document scores. Reported in their usual 0–100 scale.'),
        ('xCOMET-lite', 'Saved result from myyycroft/XCOMET-lite: mean of document means, with paragraph matching where available and otherwise whole-document scoring. Shown on its native scale.'),
        ('Difference calculation', 'E1 effect = E1 − no terminology at the same window/direction. Context effect = window 5 or 7 − window 3 at the same method/direction. Differences are absolute score units.'),
        ('Current observations', 'E1 has lower scores in all six matched comparisons. Without terminology, Sinhala → Tamil has its highest chrF++/xCOMET at window 3 and BLEU at window 5; Tamil → Sinhala peaks at window 5 for all three.'),
        ('Limits of interpretation', 'One saved result per condition and a small 10-document corpus. No repeated-run variance, confidence intervals or significance tests were computed. Automatic metrics measure agreement/estimated quality, not proof of semantic correctness or terminology accuracy.'),
        ('Coverage exclusions', 'This workbook includes only the 12 requested fixed-context runs. Graph/GRAFT runs, single-document tests, and failed/incomplete experiments are excluded. No zero-context LLM result is represented.'),
        ('Presentation', 'Both gains and decreases are shown. No pooled score across directions or composite score across different metrics is calculated. Four decimals are retained from saved results.'),
        ('Source provenance', 'See Run sources for exact input files. The accompanying comparison.json stores full hashes and comparison metadata for verification.'),
    ]
    table(ws, 6, ['Item', 'Explanation'], [list(r) for r in notes], 'StudyNotes')
    for i in range(7, 7 + len(notes)):
        ws.row_dimensions[i].height = 55
    ws.freeze_panes = 'B7'
    ws.page_setup.fitToHeight = 2
    ws.print_area = f'A1:B{6 + len(notes)}'

    ws = wb.create_sheet('Run sources')
    setup(ws, 'Saved-run provenance', 'These files supply the displayed scores. Five-sentence no-terminology runs use the older fixed-context-all naming.',
          [23, 12, 17, 39, 72])
    source_data = [[DIRECTIONS[r['direction']], r['window'], 'E1' if r['e1'] else 'None', r['run_id'], r['results_file']] for r in rows]
    table(ws, 6, ['Direction', 'Window', 'Terminology', 'Run folder', 'Saved score file'], source_data, 'RunSources')
    for i in range(7, 19):
        ws.row_dimensions[i].height = 38
        r = rows[i - 7]
        ws.cell(i, 5).hyperlink = '../../' + r['results_file']
        ws.cell(i, 5).font = Font(name='Calibri', size=10, color='376C76', underline='single')
    note(ws, 21, 'Source/reference hash checks and identical settings establish run comparability. They do not establish statistical significance.', 5, 36)
    ws.print_area = 'A1:E21'
    output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)
    audit = output.with_suffix('.json')
    audit.write_text(json.dumps({'experiments': rows, 'e1_differences': changes,
                                'source': 'Saved corpus scores; no translation or evaluation rerun',
                                'ignored_inactive_setting': 'translation.request_token_limit: single_llm_document only; absent from earlier fixed-context YAML schema'}, ensure_ascii=False, indent=2) + '\n')
    # Reopen the actual artifact and verify saved numbers and structure.
    checked = load_workbook(output, data_only=True)
    assert checked.sheetnames == ['Experiment scores', 'Score changes', 'Study notes', 'Run sources']
    for i, run in enumerate(rows, 7):
        assert [checked['Experiment scores'].cell(i, j).value for j in (5, 6, 7)] == [run['scores'][m] for m in METRICS]
    for i, change in enumerate(changes, 7):
        assert [checked['Score changes'].cell(i, j).value for j in (4, 5, 6)] == [change['delta'][m] for m in METRICS]
    print(f'Created and checked: {output}')
    print('12 experiments; 6 matched E1 comparisons; both directions; no document-level score rows.')
    for change in changes:
        print(change['direction'], change['window'], change['delta'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/experiment_comparison/fixed_context_comparison.xlsx')
    args = parser.parse_args()
    export(collect(args.runs), args.out)
