"""Speed patch for LocAgent dependency_graph/build_graph.py (output-identical): find_all_possible_callee recomputed the
file-level part (recursively imported __init__ files and their contents) for every class/function node; that part depends
only on the file node and on CONTAINS/IMPORTS edges, which the calling loop never adds, so it is cached per file per graph."""
import re, sys
p = sys.argv[1]
s = open(p).read()
if "_LA_FILE_CACHE" in s: print("already patched", p); sys.exit(0)
old = """        if graph.nodes[cur_node]['type'] == NODE_TYPE_FILE:

            # check recursive imported files"""
assert s.count(old) == 1
new = """        if graph.nodes[cur_node]['type'] == NODE_TYPE_FILE:
            _cache = _LA_FILE_CACHE.setdefault(graph, {})   # per graph (weak key: freed with the graph)
            if cur_node in _cache:   # speed patch: identical file-level result for every node of this file
                _nodes, _alias = _cache[cur_node]
                callee_nodes.extend(_nodes); callee_alias.update(_alias)
                break
            _n0, _a0 = len(callee_nodes), dict(callee_alias)
            # check recursive imported files"""
s = s.replace(old, new)
old2 = """                    if graph.nodes[dst_node]['type'] in [NODE_TYPE_FUNCTION, NODE_TYPE_CLASS]:
                        callee_nodes.append(dst_node)

            break

        pre_node = cur_node"""
assert s.count(old2) == 1, s.count(old2)
new2 = """                    if graph.nodes[dst_node]['type'] in [NODE_TYPE_FUNCTION, NODE_TYPE_CLASS]:
                        callee_nodes.append(dst_node)

            assert not _a0, "speed patch assumes no aliases before the file-level part"
            _cache[cur_node] = (callee_nodes[_n0:], dict(callee_alias))
            break

        pre_node = cur_node"""
s = s.replace(old2, new2)
s = s.replace("def find_all_possible_callee(node, graph):", "import weakref\n_LA_FILE_CACHE = weakref.WeakKeyDictionary()\n\n\ndef find_all_possible_callee(node, graph):", 1)
open(p, "w").write(s)
print("patched", p)
