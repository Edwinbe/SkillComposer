"""Branch expansion keeps the actual ancestors of every additional query."""
import copy

def make_query(history, current):
    history_lines = "\n".join(f"q{i + 1}: {q}" for i, q in enumerate(history))
    return f"[PATH_CONTEXT]\n{history_lines}\n\n[CURRENT_QUERY]\nq{len(history) + 1}: {current}"


def expand_paths(row, queries, round_no):
    updated = copy.deepcopy(row); replaced = set(); added = []
    capabilities = {r['requirement_id']: r['capability'] for r in row['requirements']}
    for i, q in enumerate(queries):
        rid, parent_id = q['requirement_id'], q['parent_path_id']
        assert parent_id in row['frontier'][rid]
        parent = row['path_nodes'][parent_id]
        assert parent['round'] < round_no and parent['requirement_id'] == rid
        chain = []; ancestor = parent
        while ancestor is not None:
            chain.append(ancestor['query'])
            ancestor = row['path_nodes'].get(ancestor['parent_path_id'])
        history = [row['parent_query'], capabilities[rid]] + list(reversed(chain))
        pid = f'{rid}.r{round_no}.q{i+1}'
        assert pid not in updated['path_nodes']
        updated['path_nodes'][pid] = dict(path_id=pid, parent_path_id=parent_id,
            requirement_id=rid, round=round_no, query=q['search_query'],
            path_text=make_query(history, q['search_query']))
        replaced.add(parent_id); added.append(pid)
    for rid in updated['frontier']:
        updated['frontier'][rid] = [p for p in row['frontier'][rid] if p not in replaced]
        updated['frontier'][rid] += [p for p in added if updated['path_nodes'][p]['requirement_id'] == rid]
        assert updated['frontier'][rid]
    return updated, added
