import json

import pytest

from mats_stod.llm.factory import build_llm
from mats_stod.llm.fake import FakeLLM
from mats_stod.pipelines.fixed_context import MODE, load_sentences, translate_sentences


@pytest.mark.parametrize('window', [1, 2, 3])
@pytest.mark.parametrize('count', [1, 2, 3, 7])
def test_fixed_windows_and_translation_only(tmp_path, settings, count, window):
    path = tmp_path / 'sentences.json'
    texts = [f'S{i + 1}' for i in range(count)]
    path.write_text(json.dumps(texts))
    sentences = load_sentences(path, 'doc')
    settings.translation.condition = MODE
    settings.translation.context_before = window
    settings.translation.context_after = window
    settings.llm.use_cache = False
    # Even an enabled terminology configuration with a missing glossary is bypassed.
    settings.terminology.enabled = True
    settings.terminology.glossary_path = '/missing/glossary.json'
    settings.translation.context_token_budget = 0
    prompts = []

    def respond(messages, params):
        prompt = messages[-1].content
        prompts.append(prompt)
        target = prompt.split('Target sentence:\n')[1].split('\n\nFollowing context:')[0]
        return json.dumps({'translation': 'T' + target[1:]})

    fake = FakeLLM(responder=respond)
    records = translate_sentences(sentences, settings, build_llm(settings, provider=fake))
    assert fake.call_count == count
    assert [r.target_text for r in records] == [f'T{i + 1}' for i in range(count)]
    for i, r in enumerate(records):
        assert r.metadata['previous_context'] == texts[max(0, i - window):i]
        assert r.metadata['following_context'] == texts[i + 1:i + 1 + window]
        assert r.metadata['target_source'] == texts[i]
        assert r.metadata['prompt'] == prompts[i]
        assert 'Translate ONLY the target sentence' in prompts[i]
        assert 'not present in the target sentence' in prompts[i]
        assert r.metadata['terminology_pairs'] == []
        assert not r.metadata['context_truncated']


@pytest.mark.parametrize('payload', [[], [''], [{'text': 'a', 'seg_id': 'x'}, {'text': 'b', 'seg_id': 'x'}]])
def test_invalid_saved_sentences(tmp_path, payload):
    path = tmp_path / 'sentences.json'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_sentences(path, 'doc')


def test_cli_writes_ordered_artifacts(tmp_path):
    from typer.testing import CliRunner
    from mats_stod.cli import app

    sentences = tmp_path / 'saved.json'
    sentences.write_text(json.dumps({'sentences': ['S1', 'S2', 'S3']}))
    config = tmp_path / 'config.yaml'
    config.write_text(f'paths:\n  runs: {tmp_path / "runs"}\nllm:\n  use_cache: false\n')
    result = CliRunner().invoke(app, [
        'translate-fixed-context', '--sentences', str(sentences), '--doc-id', 'doc',
        '--config', str(config), '--experiment',
        'configs/experiments/fixed_context_translation_only.yaml',
        '--provider', 'fake', '--run-id', 'smoke',
    ])
    assert result.exit_code == 0, result.output
    base = tmp_path / 'runs' / 'smoke' / 'documents' / 'doc'
    records = json.loads((base / 'records.json').read_text())
    assert [r['source_text'] for r in records] == ['S1', 'S2', 'S3']
    assert records[0]['metadata']['following_context'] == ['S2', 'S3']
    assert (base / 'translation.txt').read_text() == '\n'.join(r['target_text'] for r in records) + '\n'
    assert not (base / 'sentences.json').exists()
    assert not (base / 'graph.json').exists()
    assert not (base / 'terminology.json').exists()


def test_existing_sentence_lines_are_never_split(tmp_path, monkeypatch):
    from mats_stod.segmentation.sentences import SentenceSplitter

    def forbidden(*args, **kwargs):
        raise AssertionError('Sentence splitter must not be called')

    monkeypatch.setattr(SentenceSplitter, 'split', forbidden)
    path = tmp_path / 'document.si'
    path.write_text('First. Still the same supplied sentence!\n\n  Second sentence.  \nThird\n')
    sentences = load_sentences(path, 'doc')
    assert [s.text for s in sentences] == [
        'First. Still the same supplied sentence!', '  Second sentence.  ', 'Third',
    ]
    raw = path.read_text()
    assert all(raw[s.char_start:s.char_end] == s.text for s in sentences)


@pytest.mark.parametrize('ending', ['', '\n'])
def test_output_preserves_original_blank_lines(tmp_path, settings, ending):
    from mats_stod.pipelines.fixed_context import assemble_translation

    path = tmp_path / 'document.si'
    path.write_text('\nS1\n\nS2\n \t\n\nS3' + ending)
    sentences = load_sentences(path, 'doc')
    settings.translation.condition = MODE
    settings.llm.use_cache = False
    fake = FakeLLM(responses=[json.dumps({'translation': f'T{i}'}) for i in range(1, 4)])
    records = translate_sentences(sentences, settings, build_llm(settings, provider=fake))
    assert assemble_translation(path, sentences, records) == '\nT1\n\nT2\n \t\n\nT3' + ending


def test_graph_command_rejects_fixed_context_experiment():
    from typer.testing import CliRunner
    from mats_stod.cli import app

    result = CliRunner().invoke(app, [
        'translate', '--experiment', 'configs/experiments/fixed_context_translation_only.yaml',
        '--source', 'si', '--target', 'ta',
    ])
    assert result.exit_code != 0
    assert 'Use translate-fixed-context' in result.output


@pytest.mark.parametrize('window', [1, 2, 3])
def test_batch_translates_and_evaluates_in_one_report(tmp_path, monkeypatch, window):
    from typer.testing import CliRunner
    from mats_stod.cli import app
    from mats_stod.segmentation.sentences import SentenceSplitter

    def forbidden(*args, **kwargs):
        raise AssertionError('Must use existing sentence lines directly')

    monkeypatch.setattr(SentenceSplitter, 'split', forbidden)
    corpus = tmp_path / 'parallel'
    for name in ['doc_a', 'doc_b', 'doc_source_only']:
        directory = corpus / name
        directory.mkdir(parents=True)
        (directory / f'{name}.si').write_text(f'{name} first. Same supplied line!\n\n{name} last.\n')
        if name != 'doc_source_only':
            (directory / f'{name}.ta').write_text(f'{name} reference translation.\n')
    config = tmp_path / 'config.yaml'
    config.write_text(f'paths:\n  runs: {tmp_path / "runs"}\nllm:\n  use_cache: false\nevaluation:\n  xcomet_enabled: false\n  comet_enabled: false\n')
    experiment = {
        1: 'configs/experiments/fixed_context_3_sentences_translation_only.yaml',
        2: 'configs/experiments/fixed_context_translation_only.yaml',
        3: 'configs/experiments/fixed_context_7_sentences_translation_only.yaml',
    }[window]
    result = CliRunner().invoke(app, [
        'translate-fixed-context', '--data', str(corpus), '--portion', 'all',
        '--config', str(config), '--experiment',
        experiment,
        '--source', 'si', '--target', 'ta', '--provider', 'fake', '--run-id', 'batch',
    ])
    assert result.exit_code == 0, result.output
    run = tmp_path / 'runs' / 'batch'
    results = json.loads((run / 'results.json').read_text())
    assert results['corpus']['n_docs'] == 2
    assert {d['doc_id'] for d in results['documents']} == {'doc_a', 'doc_b'}
    assert results['input_summary']['context_before'] == window
    assert results['input_summary']['context_after'] == window
    assert results['input_summary']['translated_documents'] == 3
    assert results['input_summary']['source_only_documents'] == 1
    report = (run / 'report.md').read_text()
    assert 'Per-document scores' in report
    assert 'doc_a' in report and 'doc_b' in report
    assert results['calls']['by_purpose'].keys() == {'translation'}
    for directory in (run / 'documents').iterdir():
        records = json.loads((directory / 'records.json').read_text())
        assert len(records) == 2
        assert (directory / 'translation.txt').read_text().count('\n') == 3
        assert 'Same supplied line!' in records[0]['source_text']
        assert records[0]['metadata']['following_context'] == [records[1]['source_text']]
        assert all(r['metadata']['terminology_pairs'] == [] for r in records)
        assert not (directory / 'terminology.json').exists()
        assert not (directory / 'graph.json').exists()
        assert not (directory / 'sentences.json').exists()


def test_fixed_context_rejects_conflicting_input_options(tmp_path):
    from typer.testing import CliRunner
    from mats_stod.cli import app

    path = tmp_path / 'doc.si'
    path.write_text('One sentence.\n')
    result = CliRunner().invoke(app, [
        'translate-fixed-context', '--sentences', str(path), '--data', str(tmp_path),
    ])
    assert result.exit_code != 0
    assert 'not both' in result.output


@pytest.fixture
def e1_glossary(tmp_path):
    path = tmp_path / 'glossary.json'
    path.write_text(json.dumps({
        'version': 'e1-test', 'domain': 'government', 'entries': [
            {'id': 'ministry', 'definition': 'A ministry', 'terms': {
                'si': {'preferred': 'අමාත්‍යාංශය'},
                'ta': {'preferred': 'அமைச்சு'},
            }},
        ],
    }, ensure_ascii=False))
    return path


@pytest.mark.parametrize('size', [3, 5, 7])
@pytest.mark.parametrize('source,target,source_term,target_term', [
    ('si', 'ta', 'අමාත්‍යාංශය', 'அமைச்சு'),
    ('ta', 'si', 'அமைச்சு', 'අමාත්‍යාංශය'),
])
def test_e1_scans_target_only_without_extra_llm_calls(
    tmp_path, e1_glossary, size, source, target, source_term, target_term,
):
    from mats_stod.config import load_settings

    settings = load_settings(overlays=[f'configs/experiments/fixed_context_{size}_sentences_e1.yaml'])
    settings.langs.source, settings.langs.target = source, target
    settings.terminology.glossary_path = str(e1_glossary)
    settings.llm.use_cache = False
    path = tmp_path / f'doc.{source}'
    texts = ['S1', 'S2', 'S3', source_term, 'S5', 'S6', 'S7']
    path.write_text('\n'.join(texts))
    sentences = load_sentences(path, 'doc')
    fake = FakeLLM(default='{"translation": "translated target"}')
    llm = build_llm(settings, provider=fake)
    records = translate_sentences(sentences, settings, llm)
    assert fake.call_count == len(texts)
    assert llm.ledger.summary()['by_purpose'].keys() == {'translation'}
    radius = (size - 1) // 2
    for i, record in enumerate(records):
        metadata = record.metadata
        assert metadata['previous_context'] == texts[max(0, i-radius):i]
        assert metadata['following_context'] == texts[i+1:i+1+radius]
        assert record.context_strategy == 'fixed_context_e1'
        term = metadata['terminology']
        assert term['extraction_method'] == 'python_scan'
        assert term['tokens_in'] == term['tokens_out'] == 0
        if i == 3:
            assert metadata['terminology_pairs'][0]['target_preferred'] == target_term
            assert 'BEGIN APPROVED TERMINOLOGY' in metadata['prompt']
            assert target_term in metadata['prompt']
        else:
            # Nearby glossary terms must not be applied to another target.
            assert metadata['terminology_pairs'] == []
            assert 'BEGIN APPROVED TERMINOLOGY' not in metadata['prompt']
        assert 'Translate ONLY the target sentence' in metadata['prompt']


def test_e1_batch_saves_audit_and_report(tmp_path, e1_glossary):
    from typer.testing import CliRunner
    from mats_stod.cli import app

    corpus = tmp_path / 'parallel'
    for name in ['doc_a', 'doc_b']:
        directory = corpus / name
        directory.mkdir(parents=True)
        (directory / f'{name}.si').write_text('අමාත්‍යාංශය\n\nNo glossary term.\n')
        (directory / f'{name}.ta').write_text('அமைச்சு\n\nNo glossary term.\n')
    config = tmp_path / 'config.yaml'
    config.write_text(f'paths:\n  runs: {tmp_path / "runs"}\nllm:\n  use_cache: false\n'
                      f'terminology:\n  glossary_path: {e1_glossary}\n'
                      'evaluation:\n  xcomet_enabled: false\n  comet_enabled: false\n')
    result = CliRunner().invoke(app, [
        'translate-fixed-context', '--data', str(corpus), '--config', str(config),
        '--experiment', 'configs/experiments/fixed_context_5_sentences_e1.yaml',
        '--source', 'si', '--target', 'ta', '--provider', 'fake', '--run-id', 'batch-e1',
    ])
    assert result.exit_code == 0, result.output
    run = tmp_path / 'runs' / 'batch-e1'
    results = json.loads((run / 'results.json').read_text())
    assert results['corpus']['n_docs'] == 2
    assert results['terminology_method'] == 'python_scan'
    assert results['terminology_operational']['matches'] == 2
    assert results['calls']['by_purpose'].keys() == {'translation'}
    snapshot = json.loads((run / 'glossary_snapshot.json').read_text())
    assert snapshot['version'] == 'e1-test'
    assert 'Terminology operations' in (run / 'report.md').read_text()
    for directory in (run / 'documents').iterdir():
        terms = json.loads((directory / 'terminology.json').read_text())
        assert len(terms) == 2
        assert terms[0]['glossary_hash'] == snapshot['sha256']
        assert len(terms[0]['matches']) == 1
        assert terms[1]['matches'] == []
        assert (directory / 'translation.txt').read_text().count('\n') == 3
        assert not (directory / 'graph.json').exists()


@pytest.mark.parametrize('enabled,method', [(False, 'python_scan'), (True, 'hybrid')])
def test_e1_rejects_wrong_terminology_settings(settings, enabled, method):
    settings.translation.condition = 'fixed_context_e1'
    settings.terminology.enabled = enabled
    settings.terminology.method = method
    fake = FakeLLM()
    with pytest.raises(ValueError, match='requires terminology.enabled'):
        translate_sentences([], settings, build_llm(settings, provider=fake))
    assert fake.call_count == 0
