"""Qwen transport and checkpointed reflection and refinement."""
import copy
import itertools
import json
import threading
import time
import traceback

import jsonschema
import numpy as np
import requests

from .audit_rules import (
    CONFIG, CONTRACT_INSTRUCTION, CONTRACT_SYSTEM, REPAIR_INSTRUCTION, REPAIR_SYSTEM,
    apply_constraint_repairs, carry_constraint_proofs, confirmed_value, constraint_repair_schema,
    constraint_repair_tasks, contract_schema, cross_audit_guard, digest, guard, judge_only,
    normalize_contract, read, root_anchor_catalogue, save, source_spans,
)
from .prompts import (
    DECOMPOSE_INSTRUCTION, DECOMPOSE_SYSTEM, INSTRUCTION, SEARCH_INSTRUCTION, SEARCH_SYSTEM,
    SYSTEM, decomposition_schema, normalize_audit, normalize_searches, output_schema,
    preserve_main_audit_statuses, search_schema, unresolved_requirements,
)


def audit_output_budget(attempt, prompt_length, errors):
    budgets = (8192, 16384, 32768)
    desired = budgets[attempt] if any("Incomplete JSON completion" in e for e in errors) else budgets[0]
    return min(desired, CONFIG["max_context_tokens"] - prompt_length - CONFIG["judge_retry_reserve_tokens"])


def audit_payload(self, row, ranking, extra=()):
    scored = np.asarray(row['child_scores'])
    best = [row['candidate_ids'][int(i)] for i in scored.argmax(1)]
    visible = list(dict.fromkeys(ranking[:3] + list(extra) + best + ranking))[:CONFIG['judge_candidates']]
    query = row['parent_query'] + '\n' + '\n'.join(r['capability'] for r in row['requirements'])
    views = []
    for sid in visible:
        view = self.evidence(sid, query)
        tokens = self.qtok.encode(view, add_special_tokens=False)
        budget = CONFIG['judge_evidence_tokens_per_skill']
        views.append({'skill_id': sid, 'evidence': self.qtok.decode(tokens[:budget], skip_special_tokens=False),
                      'view_truncated': len(tokens) > budget})
    payload = {'query_id': row['query_id'], 'parent_query': row['parent_query'],
               'requirements': [dict(r,
                   hard_constraints=row.get('constraint_contract', {}).get('requirements', {}).get(r['requirement_id'], []),
                   constraint_verification_blocked=r['requirement_id'] in row.get('constraint_contract', {}).get('blocked_requirements', []))
                   for r in row['requirements']],
               'current_ranking': ranking[:3]}
    for budget in [1800, 1200, 800, 400]:
        candidates = []
        for c in views:
            view = self.qtok.decode(self.qtok.encode(c['evidence'], add_special_tokens=False)[:budget], skip_special_tokens=False)
            spans = source_spans(view)
            assert spans
            candidates.append({'skill_id': c['skill_id'], 'evidence_spans': [{'id': s['id'], 'text': s['text']} for s in spans],
                               'view_truncated': c['view_truncated'] or budget != 1800})
        payload['candidates'] = candidates
        messages = [{'role': 'system', 'content': SYSTEM},
                    {'role': 'user', 'content': INSTRUCTION + '\n\n' + json.dumps(payload, ensure_ascii=False)}]
        # Transformers 5 defaults to a BatchEncoding: len(result) counts
        # fields, not tokens. Explicitly request the token-ID list.
        length = len(self.qtok.apply_chat_template(messages, tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False))
        if length + CONFIG['max_completion_tokens'] + CONFIG.get('judge_retry_reserve_tokens', 256) < CONFIG['max_context_tokens']:
            return payload, messages, length
    raise ValueError('Root and requirements exceed the frozen context budget')


class AuditFailure(RuntimeError):
    pass


class StableJudge:
    def __init__(self, backend, out, urls):
        self.backend, self.out, self.urls = backend, out, urls
        self.counter = itertools.count()
        self.local = threading.local()
        self.directory = out / 'judge_cache'
        self.directory.mkdir(exist_ok=True)
        self.error_directory = out / 'judge_error_cache'
        self.error_directory.mkdir(exist_ok=True)
        for url in urls:
            with requests.Session() as session:
                session.trust_env = False
                r = session.get(url + '/models', timeout=15)
            r.raise_for_status()
            if CONFIG['model'] not in {m['id'] for m in r.json()['data']}:
                raise AuditFailure(f'{url} is not serving {CONFIG["model"]}')

    def audit(self, row, ranking, extra=(), bypass_cache=False, previous=None):
        started = time.perf_counter()
        _, timing, payload, raw = self._raw_audit(row, ranking, extra, bypass_cache)
        body, retained = carry_constraint_proofs(preserve_main_audit_statuses(raw, payload), payload, previous)
        tasks = constraint_repair_tasks(body, payload)
        repairs, errors, repair_calls, repair_tokens = [], [], 0, 0
        repair_dir = self.out / 'constraint_repair_cache'
        repair_dir.mkdir(exist_ok=True)
        size = CONFIG['constraint_repair_batch_cells']
        for offset in range(0, len(tasks), size):
            batch = tasks[offset:offset + size]
            visible = {t['skill_id'] for t in batch}
            request = {'parent_query': payload.get('parent_query', ''), 'checks': batch,
                       'candidates': [c for c in payload['candidates'] if c['skill_id'] in visible]}
            schema = constraint_repair_schema(batch, payload)
            key = digest([CONFIG, REPAIR_SYSTEM, REPAIR_INSTRUCTION, request, schema])
            target = repair_dir / (key + '.json')
            try:
                if target.exists() and not bypass_cache:
                    saved = read(target)
                    assert saved['model'] == CONFIG['model'] and saved['payload'] == request
                    response_body = saved['body']
                else:
                    if not hasattr(self.local, 'session'):
                        self.local.session = requests.Session()
                        self.local.session.trust_env = False
                    url = self.urls[next(self.counter) % len(self.urls)]
                    response = self.local.session.post(url + '/chat/completions', json={
                        'model': CONFIG['model'], 'temperature': 0,
                        'messages': [{'role':'system','content':REPAIR_SYSTEM},
                                     {'role':'user','content':REPAIR_INSTRUCTION + '\n\n' + json.dumps(request, ensure_ascii=False)}],
                        'max_tokens': CONFIG['constraint_repair_max_completion_tokens'],
                        'response_format': {'type':'json_schema','json_schema':{'name':'constraint_citation_recheck','strict':True,'schema':schema}},
                        'chat_template_kwargs': {'enable_thinking':False}}, timeout=(10,180))
                    repair_calls += 1
                    response.raise_for_status()
                    value = response.json()
                    assert value.get('model') == CONFIG['model'], 'Wrong citation-repair model identity'
                    repair_tokens += value.get('usage', {}).get('completion_tokens', 0)
                    assert value['choices'][0].get('finish_reason') == 'stop', 'Incomplete citation repair'
                    response_body = json.loads(value['choices'][0]['message']['content'])
                    # Verify structure and literal citations before caching it.
                    apply_constraint_repairs(body, payload, batch, response_body)
                    if not bypass_cache:
                        save(target, {'model':value['model'],'payload':request,'body':response_body,'usage':value.get('usage',{})})
                body, events = apply_constraint_repairs(body, payload, batch, response_body)
                repairs.extend(events)
            except Exception as error:
                if 'model identity' in str(error):
                    raise
                errors.append({'cells':batch,'error':type(error).__name__ + ': ' + str(error)[:300]})
        audit = normalize_audit(body, payload)
        timing.update(seconds=time.perf_counter() - started,
                      constraint_proofs_retained=retained, constraint_citation_repairs=repairs,
                      constraint_repair_errors=errors, constraint_repair_calls=repair_calls,
                      constraint_repair_tokens=repair_tokens,
                      unresolved_consistency_issues=audit['consistency_issues'])
        stage = digest([CONFIG, payload, previous.get('evidence_identity', {}) if previous else {}, retained, body])
        save(self.out / 'final_audit_cache' / (stage + '.json'),
             {'query_id': row['query_id'], 'model':CONFIG['model'], 'payload':payload, 'original_body':raw,
              'body':body, 'normalized':audit, 'timing':timing})
        return audit, timing

    def _raw_audit(self, row, ranking, extra=(), bypass_cache=False):
        contract_timing = self.contract(row)
        payload, messages, length = self.backend.payload(row, ranking, extra)
        key = digest([CONFIG, messages])
        path = self.directory / (key + '.json')
        if path.exists() and not bypass_cache:
            saved = read(path)
            return normalize_audit(saved['body'], payload), {'cache_hit': True, 'prompt_tokens': length, 'seconds': 0}, payload, saved['body']
        if not hasattr(self.local, 'session'):
            self.local.session = requests.Session()
            self.local.session.trust_env = False
        errors, reconciliation = [], []
        request_messages = messages
        all_started = time.perf_counter()
        for attempt in range(3):
            value, body, stage = None, None, 'request'
            try:
                url = self.urls[next(self.counter) % len(self.urls)]
                response = self.local.session.post(url + '/chat/completions', json={
                    'model': CONFIG['model'], 'messages': request_messages, 'temperature': 0,
                    'max_tokens': audit_output_budget(attempt, length, errors),
                    'response_format': {'type': 'json_schema', 'json_schema': {
                        'name': 'skill_bundle_audit', 'strict': True, 'schema': output_schema(payload)}},
                    'chat_template_kwargs': {'enable_thinking': False}}, timeout=(10, 1800))
                response.raise_for_status()
                value = response.json()
                stage = 'completion'
                if value.get('model') != CONFIG['model']:
                    raise RuntimeError('API returned the wrong model identity')
                assert value['choices'][0].get('finish_reason') == 'stop', 'Incomplete JSON completion'
                body = json.loads(value['choices'][0]['message']['content'])
                stage = 'validation'
                import jsonschema
                jsonschema.validate(body, output_schema(payload))
                audit = normalize_audit(body, payload)
                if audit['consistency_issues'] and attempt == 0:
                    reconciliation.append({'body': body, 'issues': audit['consistency_issues'], 'usage': value.get('usage', {})})
                    request_messages = messages + [{'role': 'user', 'content': 'Reconcile these matrix/bundle inconsistencies from your prior audit using ONLY the original supplied evidence: '
                         + json.dumps(audit['consistency_issues'], ensure_ascii=False)
                         + '. Return the complete corrected JSON. Judge documented capabilities, not whether work has already been executed. Keep explicit platform/method constraints.'}]
                    continue
                timing = {'cache_hit': False, 'seconds': time.perf_counter() - all_started,
                          **value.get('usage', {}), 'prompt_tokens_measured': length, 'endpoint': url,
                          'evidence_warnings': len(audit['warnings']), 'contract_timing': contract_timing,
                          'consistency_recheck_calls': len(reconciliation),
                          'prior_completion_tokens': sum(x['usage'].get('completion_tokens', 0) for x in reconciliation),
                          'unresolved_consistency_issues': audit['consistency_issues']}
                if not bypass_cache:
                    save(path, {'model': value['model'], 'body': body, 'payload': payload, 'timing': timing,
                                'request_messages': request_messages, 'consistency_reconciliation': reconciliation})
                return audit, timing, payload, body
            except Exception as error:
                if 'wrong model identity' in str(error):
                    raise
                errors.append(type(error).__name__ + ': ' + str(error)[:300])
                request_messages = messages + [{'role': 'user', 'content':
                    'Your previous response could not be validated: ' + errors[-1]
                    + '. Return the complete corrected compact JSON, using exactly the supplied candidate and requirement order and only supplied source IDs.'}]
                save(self.error_directory / (key + '_' + str(time.time_ns()) + '.json'),
                     {'query_id': row['query_id'], 'stage': stage, 'attempt': attempt,
                      'error': type(error).__name__ + ': ' + str(error), 'traceback': traceback.format_exc(),
                      'payload': payload, 'response': value})
                time.sleep(attempt + 1)
        raise AuditFailure('Audit did not complete after bounded recovery: ' + '; '.join(errors))

    def contract(self, row):
        if 'constraint_contract' in row:
            return {'cache_hit': True, 'seconds': 0}
        spans = source_spans(row['parent_query'], prefix='R')
        catalogue = root_anchor_catalogue(row['parent_query'])
        payload = {'root_source_spans': [{'id': s['id'], 'text': s['text']} for s in spans],
                   'root_anchor_catalogue': [{'id': s['id'], 'text': s['text'], 'execution_parameter_hint': s['execution_parameter']} for s in catalogue],
                   'requirements': row['requirements']}
        key = digest([CONFIG, CONTRACT_SYSTEM, CONTRACT_INSTRUCTION, payload])
        directory = self.out / 'constraint_cache'
        directory.mkdir(exist_ok=True)
        target = directory / (key + '.json')
        if target.exists():
            body = read(target)['body']
            row['constraint_contract'] = normalize_contract(body, row['requirements'], catalogue)
            return {'cache_hit': True, 'seconds': 0}
        if not hasattr(self.local, 'session'):
            self.local.session = requests.Session()
            self.local.session.trust_env = False
        messages = [{'role': 'system', 'content': CONTRACT_SYSTEM},
                    {'role': 'user', 'content': CONTRACT_INSTRUCTION + '\n\n' + json.dumps(payload, ensure_ascii=False)}]
        started = time.perf_counter()
        for attempt in range(2):
            try:
                url = self.urls[next(self.counter) % len(self.urls)]
                response = self.local.session.post(url + '/chat/completions', json={
                    'model': CONFIG['model'], 'messages': messages, 'temperature': 0, 'max_tokens': 1536,
                    'response_format': {'type': 'json_schema', 'json_schema': {'name': 'original_constraint_contract',
                        'strict': True, 'schema': contract_schema(row['requirements'], catalogue)}},
                    'chat_template_kwargs': {'enable_thinking': False}}, timeout=(10, 1800))
                response.raise_for_status()
                value = response.json()
                assert value['model'] == CONFIG['model'], 'Wrong constraint-extractor model identity'
                assert value['choices'][0].get('finish_reason') == 'stop', 'Incomplete constraint contract'
                body = json.loads(value['choices'][0]['message']['content'])
                row['constraint_contract'] = normalize_contract(body, row['requirements'], catalogue)
                timing = {'seconds': time.perf_counter() - started, **value.get('usage', {}), 'cache_hit': False}
                save(target, {'model': value['model'], 'payload': payload, 'body': body, 'catalogue': catalogue,
                              'normalized': row['constraint_contract'], 'timing': timing})
                return timing
            except Exception as error:
                save(self.error_directory / (key + '_contract_' + str(time.time_ns()) + '.json'),
                     {'query_id': row['query_id'], 'stage': 'constraint_contract', 'error': str(error), 'attempt': attempt})
                if attempt == 1:
                    raise AuditFailure('Constraint extraction failed: ' + str(error)) from error
        raise AssertionError('Unreachable')


class Judge(StableJudge):
    def request(self, stage, payload, schema, system, instruction, max_tokens=4096):
        messages = [{'role': 'system', 'content': system},
                    {'role': 'user', 'content': instruction + '\n\n' + json.dumps(payload, ensure_ascii=False)}]
        key = digest([CONFIG, stage, messages, schema, max_tokens])
        target = self.out / (stage + '_cache') / (key + '.json')
        if target.exists():
            cached = read(target)
            assert cached['model'] == CONFIG['model'] and cached['payload'] == payload
            return cached['body'], {'stage': stage, 'cache_hit': True, 'seconds': 0}
        if not hasattr(self.local, 'session'):
            self.local.session = requests.Session()
            self.local.session.trust_env = False
        start, errors = time.perf_counter(), []
        original_messages = copy.deepcopy(messages)
        for attempt in range(3):
            value = None
            try:
                url = self.urls[next(self.counter) % len(self.urls)]
                response = self.local.session.post(url + '/chat/completions', json={
                    'model': CONFIG['model'], 'messages': messages, 'temperature': 0,
                    'max_tokens': max_tokens,
                    'response_format': {'type': 'json_schema', 'json_schema': {
                        'name': stage, 'strict': True, 'schema': schema}},
                    'chat_template_kwargs': {'enable_thinking': False}}, timeout=(10, 1800))
                response.raise_for_status()
                value = response.json()
                if value.get('model') != CONFIG['model']:
                    raise RuntimeError('wrong model identity')
                if value['choices'][0].get('finish_reason') != 'stop':
                    raise AuditFailure('Truncated page; no partial output accepted')
                body = json.loads(value['choices'][0]['message']['content'])
                import jsonschema
                jsonschema.validate(body, schema)
                timing = {'stage': stage, 'cache_hit': False, 'seconds': time.perf_counter() - start,
                          'endpoint': url, 'attempts': attempt + 1, **value.get('usage', {})}
                save(target, {'model': value['model'], 'payload': payload, 'body': body,
                              'timing': timing, 'messages': messages, 'schema': schema})
                return body, timing
            except Exception as error:
                if 'wrong model identity' in str(error):
                    raise
                errors.append(type(error).__name__ + ': ' + str(error)[:500])
                save(self.error_directory / (key + '_' + str(time.time_ns()) + '.json'),
                     {'stage': stage, 'error': errors[-1], 'response': value, 'attempt': attempt})
                detail = getattr(error, 'message', str(error))[:800]
                messages = original_messages + [{'role': 'user', 'content':
                    'The previous page failed validation: ' + detail
                    + '. Return a complete corrected JSON page. Choose only supplied original anchor names and existing parent path IDs. If output space is insufficient, finish a valid page with more=true; do not truncate JSON.'}]
                time.sleep(attempt + 1)
        raise AuditFailure(stage + ': ' + '; '.join(errors))

    def decompose(self, seed):
        catalogue = root_anchor_catalogue(seed['parent_query'])
        original = {'query_id': seed['query_id'], 'parent_query': seed['parent_query'],
                    'root_anchor_catalogue': [
                        {'text': a['text'], 'execution_parameter_hint': a['execution_parameter']}
                        for a in catalogue]}
        pages, requirements, timings = [], [], []
        seen, stalls = set(), 0
        while True:
            request = dict(original, previous_requirements=requirements, page=len(pages) + 1,
                           retry_empty_page=stalls)
            body, timing = self.request('fresh_decomposition', request, decomposition_schema(catalogue),
                                        DECOMPOSE_SYSTEM, DECOMPOSE_INSTRUCTION)
            timings.append(timing)
            added = 0
            for item in body['requirements']:
                capability, query = item['capability'].strip(), item['search_query'].strip()
                if not capability or not query or (capability, query) in seen:
                    continue
                seen.add((capability, query))
                requirements.append({**item, 'capability': capability, 'search_query': query})
                added += 1
            pages.append(body)
            if requirements and not body['more']:
                break
            if not added:
                stalls += 1
                if stalls >= 3:
                    raise AuditFailure('Decomposition produced no new complete requirements on three attempts')
            else:
                stalls = 0
                if not body['more']:
                    break
        assert requirements
        reqs = [{'requirement_id': f'f{i + 1}', 'capability': r['capability'],
                 'search_query': r['search_query']} for i, r in enumerate(requirements)]
        anchor_ids = {a['text']: a['id'] for a in catalogue}
        contract = normalize_contract(
            {'requirements': [{'requirement_id': r['requirement_id'], 'constraints': [
                {'anchor_id': anchor_ids[c['anchor']], 'kind': c['kind']} for c in item['constraints']]}
                              for r, item in zip(reqs, requirements)]}, reqs, catalogue)
        if not contract['valid']:
            raise AuditFailure('Fresh decomposition returned invalid original-root constraints')
        result = {'requirements': reqs, 'constraint_contract': contract,
                  'decomposition_provenance': {'model': CONFIG['model'], 'pages': len(pages)}}
        save(self.out / 'decompositions' / (digest(seed['query_id']) + '.json'), {**result, 'timings': timings})
        return result, timings

    def generate_searches(self, row, ranking, audit, round_no, used):
        unresolved = unresolved_requirements(row, ranking, audit)
        assert unresolved
        reqs = {r['requirement_id']: r for r in row['requirements']}
        payload = {
            'query_id': row['query_id'], 'parent_query': row['parent_query'], 'next_round': round_no,
            'unresolved': [{
                **reqs[rid],
                'hard_constraints': row['constraint_contract']['requirements'].get(rid, []),
                'bundle_status': audit['bundle'][rid]['status'] if audit else 'unknown',
                'current_member_assessments': {
                    sid: audit['matrix'].get(sid, {}).get(rid, {}) for sid in ranking[:3]} if audit else {},
                'frontier': [row['path_nodes'][p] for p in row['frontier'][rid]],
            } for rid in unresolved],
            'omission_notes': audit.get('omission_notes', []) if audit else [],
            'previously_executed': [
                {'requirement_id': r, 'parent_path_id': p, 'search_query': q}
                for r, p, q in sorted(used)],
        }
        generated, timings, stalls, page = [], [], 0, 0
        feedback, targets = [], list(unresolved)
        while True:
            request = dict(payload, already_generated_this_round=generated, page=page + 1,
                           unresolved=[r for r in payload['unresolved'] if r['requirement_id'] in targets],
                           generation_feedback=feedback,
                           uncovered_requirements=[r for r in unresolved if r not in {
                               g['requirement_id'] for g in generated}], retry_no_progress=stalls)
            body, timing = self.request('additional_queries', request, search_schema(row, targets),
                                        SEARCH_SYSTEM, SEARCH_INSTRUCTION)
            timings.append(timing)
            previously_seen = used | {
                (g['requirement_id'], g['parent_path_id'], g['search_query']) for g in generated}
            new, issues = normalize_searches(
                body, row, targets, previously_seen)
            feedback = []
            for item in body['queries']:
                key = item['requirement_id'], item['parent_path_id'], str(item['search_query']).strip()
                if key in previously_seen:
                    feedback.append({'requirement_id': key[0], 'parent_path_id': key[1],
                                     'rejected_query': key[2],
                                     'reason': 'Exact duplicate under the same parent path. Rewrite it.'})
                previously_seen.add(key)
            generated.extend(new)
            missing = set(unresolved) - {g['requirement_id'] for g in generated}
            page += 1
            if not body['more'] and not missing and generated:
                break
            stalls = 0 if new else stalls + 1
            targets = [r for r in unresolved if r in missing] if missing and not body['more'] else list(unresolved)
            if stalls >= CONFIG['search_max_no_progress_pages']:
                raise AuditFailure('Search generation failed to cover unresolved requirements: '
                                   + ','.join(sorted(missing)) + '; ' + ','.join(issues))
        return generated, timings


SEARCH_PAGE_ITEMS = 4
SEARCH_QUERY_MAX_CHARACTERS = 512
SEARCH_REASON_MAX_CHARACTERS = 256


def wire_request(stage, payload, schema, instruction):
    payload, schema = copy.deepcopy(payload), copy.deepcopy(schema)
    if stage == 'fresh_decomposition':
        anchors = payload['root_anchor_catalogue']
        for index, anchor in enumerate(anchors):
            anchor['anchor_index'] = index
        target = schema['properties']['requirements']['items']['properties']['constraints']['items']['properties']['anchor']
        target.clear()
        target.update(type='integer', enum=list(range(len(anchors))))
        instruction += '\nTransport format: each constraint.anchor must be the integer anchor_index of its chosen root_anchor_catalogue entry. The program maps this index to the exact original anchor text. Do not output anchor text in that field. All original constraint-selection standards still apply.'
    elif stage == 'additional_queries':
        target = schema['properties']['queries']
        target['maxItems'] = SEARCH_PAGE_ITEMS
        for option in target['items']['anyOf']:
            option['properties']['search_query']['maxLength'] = SEARCH_QUERY_MAX_CHARACTERS
            option['properties']['reason']['maxLength'] = SEARCH_REASON_MAX_CHARACTERS
        instruction += '\nTransport pagination: return at most FOUR queries in this page. Keep each search_query within 512 characters and each reason within 256 characters. If useful additional queries remain, set more=true and continue on a later page; otherwise set more=false. There is no total query-count cap.'
    return payload, schema, instruction


def decode(stage, wire_body, original_payload, original_schema):
    body = copy.deepcopy(wire_body)
    if stage == 'fresh_decomposition':
        anchors = original_payload['root_anchor_catalogue']
        for requirement in body['requirements']:
            for constraint in requirement['constraints']:
                index = constraint['anchor']
                assert type(index) is int and 0 <= index < len(anchors)
                constraint['anchor'] = anchors[index]['text']
    jsonschema.validate(body, original_schema)
    return body


class TransportJudge(Judge):
    def request(self, stage, payload, schema, system, instruction, max_tokens=4096):
        if stage not in ('fresh_decomposition', 'additional_queries'):
            return super().request(stage, payload, schema, system, instruction, max_tokens)
        wire_payload, wire_schema, wire_instruction = wire_request(stage, payload, schema, instruction)
        body, timing = super().request(stage, wire_payload, wire_schema, system, wire_instruction, max_tokens)
        decoded = decode(stage, body, payload, schema)
        return decoded, timing


class Verifier(TransportJudge):
    def request(self, stage, payload, schema, system, instruction, max_tokens=4096):
        if stage == 'additional_queries' and payload.get('generation_feedback'):
            payload = copy.deepcopy(payload)
            payload['pagination_continuation_notice'] = {
                'already_generated_queries_are_retained': True,
                'requirements_still_without_a_query': payload.get('uncovered_requirements', []),
                'instruction': 'Continue this page; do not restart the round. Previously generated queries already count for their requirement IDs. Return only useful NEW searches. When no useful new searches remain and all required searches are covered by retained queries, return queries=[] and more=false. This ends pagination, not Judge evaluation. Do not repeat queries merely because the retrieval audit is partial.'}
            instruction += '\nHonor pagination_continuation_notice. more refers to additional NEW searches, not whether the retrieval task passed Judge.'
        return super().request(stage, payload, schema, system, instruction, max_tokens)


def solve(seed, backend, judge, progress=None, round_limit=None):
    round_limit = CONFIG['max_rounds'] if round_limit is None else round_limit
    if not 0 <= round_limit <= CONFIG['max_rounds']:
        raise ValueError('Round count must be between zero and five')
    started = time.perf_counter()
    statefile = judge.out / 'query_states' / (digest(seed['query_id']) + '.json')
    notify = progress or (lambda *args: None)
    if statefile.exists():
        saved = read(statefile)
        row, current, initial = saved['row'], saved['current'], saved['initial']
        audit, rounds, actions = saved['audit'], saved['rounds'], saved['actions']
        timings, used = saved['timings'], {tuple(x) for x in saved['used']}
        prior_seconds = saved['seconds']
    else:
        notify(seed['query_id'], 'decomposing', 0)
        decomposition, timings = judge.decompose(seed)
        notify(seed['query_id'], 'initial_retrieval', 1)
        row, initial_event = backend.initial(seed, decomposition)
        initial = row['baseline_ranking'].copy()
        current, audit, rounds = initial.copy(), None, []
        actions, prior_seconds = [initial_event], 0
        used = {(r['requirement_id'], '', r['search_query']) for r in row['requirements']}

    def checkpoint():
        save(statefile, {'row': row, 'current': current, 'initial': initial, 'audit': audit,
                         'rounds': rounds, 'actions': actions, 'timings': timings,
                         'used': sorted(used), 'seconds': prior_seconds + time.perf_counter() - started})

    if not rounds:
        checkpoint()
    assert len(rounds) <= round_limit
    for round_no in range(len(rounds) + 1, round_limit + 1):
        round_started = time.perf_counter()
        if rounds and rounds[-1]['passed']:
            break
        if round_no > 1:
            notify(seed['query_id'], 'generating_searches', round_no)
            try:
                gaps, timing = judge.generate_searches(row, current, audit, round_no, used)
                timings.extend(timing)
            except AuditFailure as error:
                # A technical failure is not a completed retrieval/judgment
                # round. Retain the last successful checkpoint and surface the
                # unfinished question, so an incomplete run cannot be scored.
                checkpoint()
                raise AuditFailure(f'{seed["query_id"]}: round {round_no} not executed: {error}') from error
            used.update((g['requirement_id'], g['parent_path_id'], g['search_query']) for g in gaps)
            notify(seed['query_id'], 'additional_retrieval', round_no)
            row, event = backend.update(row, gaps, round_no)
            current += [s for s in row['candidate_ids'] if s not in current]
            select_start = time.perf_counter()
            proposal = backend.select(row)
            event.update(before_ranking=current.copy(), proposed_ranking=proposal.copy(),
                         selection_seconds=time.perf_counter() - select_start)
            notify(seed['query_id'], 'auditing_proposal', round_no)
            try:
                proposed_audit, timing = judge.audit(row, proposal, current[:3], previous=audit)
                timings.append(dict(timing, stage='proposal_audit', round=round_no))
                violations = guard(current, proposal, row, proposed_audit)
                if audit:
                    violations += cross_audit_guard(current, proposal, row, audit, proposed_audit)
                event.update(accepted=not violations, guard_violations=sorted(set(violations)))
                if not violations:
                    current, audit = proposal, proposed_audit
                else:
                    # A rejected proposal's bundle verdict does not describe the
                    # retained team. Audit that team, then keep exploring if unresolved.
                    audit, timing = judge.audit(row, current, proposal[:3], previous=audit)
                    timings.append(dict(timing, stage='retained_team_audit', round=round_no))
            except AuditFailure as error:
                raise AuditFailure(f"{seed['query_id']}: round {round_no} audit did not complete") from error
            actions.append(event)
        else:
            notify(seed['query_id'], 'initial_audit', round_no)
            try:
                audit, timing = judge.audit(row, current)
                timings.append(dict(timing, stage='initial_audit', round=round_no))
                proposal = judge_only(current, row, backend.gram(row), audit)
                if proposal[:3] != current[:3]:
                    event = {'action': 'judge_only_guarded_swap', 'round': round_no,
                             'before_ranking': current.copy(), 'proposed_ranking': proposal.copy()}
                    try:
                        checked, timing = judge.audit(row, proposal, current[:3], previous=audit)
                        timings.append(dict(timing, stage='judge_swap_recheck', round=round_no))
                        violations = guard(current, proposal, row, checked)
                        violations += cross_audit_guard(current, proposal, row, audit, checked)
                        if confirmed_value(proposal, row, checked) <= confirmed_value(current, row, checked):
                            violations.append('recheck_no_strict_confirmed_gain')
                        event.update(accepted=not violations, guard_violations=sorted(set(violations)))
                        if not violations:
                            current, audit = proposal, checked
                    except AuditFailure as error:
                        event.update(accepted=False, error=str(error), guard_violations=['recheck_failed'])
                    actions.append(event)
            except AuditFailure as error:
                raise AuditFailure(f"{seed['query_id']}: initial audit did not complete") from error
        unresolved = unresolved_requirements(row, current, audit)
        rounds.append({'round': round_no, 'ranking': current.copy(), 'passed': not unresolved,
                       'unresolved': unresolved, 'audit_available': audit is not None,
                       'search_queries': len(gaps) if round_no > 1 else 0,
                       'candidate_count': len(row['candidate_ids']),
                       'bundle': audit['bundle'] if audit else None,
                       'seconds': time.perf_counter() - round_started})
        checkpoint()
        notify(seed['query_id'], 'passed' if not unresolved else 'round_complete', round_no)

    universe = row['candidate_ids']
    initial_complete = initial + [s for s in universe if s not in initial]
    for record in rounds:
        record['ranking'] += [s for s in universe if s not in record['ranking']]
    passed_round = next((r['round'] for r in rounds if r['passed']), None)
    result = {'query_id': seed['query_id'], 'rankings': {'initial': initial_complete, 'final': current},
              'rounds': rounds, 'passed_round': passed_round,
              'terminal_status': 'first_stage_only' if not round_limit else 'passed' if passed_round else (
                  'unresolved_stage_output' if round_limit < CONFIG['max_rounds'] else 'unresolved_final_output'),
              'execution_round_limit': round_limit,
              'requirements': row['requirements'], 'constraint_contract': row['constraint_contract'],
              'decomposition_provenance': row.get('decomposition_provenance', {}),
              'path_nodes': row['path_nodes'], 'frontier': row['frontier'],
              'actions': actions, 'timings': timings,
              'seconds': prior_seconds + time.perf_counter() - started}
    assert 0 <= len(rounds) <= CONFIG['max_rounds']
    for ranking in list(result['rankings'].values()) + [r['ranking'] for r in rounds]:
        assert len(ranking) == len(set(ranking)) == len(universe) and set(ranking) == set(universe)
    return result
