import numpy as np
from collections import Counter
from collections import deque
import heapq
import pickle
import os
import math

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

class HyperGraph():
    N = 0
    M = 0
    V = set()
    E = []
    elist = dict({})

    def __init__(self):
        self.N = 0
        self.M = 0
        self.V = set()
        self.E = []
        self.elist = {}

    def nodes(self):

        return set(self.V)

    def hyperedges(self):

        return list(self.E)

    def is_connected(self):

        searched = {v: 0 for v in self.V}
        nodes = set()
        v = np.random.choice(list(self.V))

        Q = deque()
        searched[v] = 1
        Q.append(v)
        while len(Q) > 0:
            v = Q.popleft()
            nodes.add(v)
            for m in self.elist[v]:
                for w in self.E[m]:
                    if searched[w] == 0:
                        searched[w] = 1
                        Q.append(w)

        return self.N == sum(list(searched.values()))

    def node_degree(self, v=None, ndarray=False):
        if v is None:
            if ndarray is False:
                node_degree = {}
                for m in range(0, self.M):
                    for v in self.E[m]:
                        node_degree[v] = node_degree.get(v, 0) + 1
                return node_degree
            else:
                node_degree = np.zeros(self.N, dtype=int)
                for m in range(0, self.M):
                    for v in self.E[m]:
                        node_degree[v] += 1
                return node_degree
        elif v not in self.elist:
            print("ERROR: node index is out of range.")
            return -1
        else:
            return len(self.elist[v])

    def hyperedge_size(self, m=None, ndarray=False):
        if m is None:
            if ndarray is False:
                return {m: len(self.E[m]) for m in range(0, self.M)}
            else:
                l = np.zeros(self.M, dtype=int)
                for m in range(0, self.M):
                    l[m] = len(self.E[m])
                return l
        elif m < 0 or m >= self.M:
            print("ERROR: hyperedge index is out of range.")
            return -1
        else:
            return len(self.E[m])

    def node_degree_distribution(self, func):
        if func == 'freq':
            return dict(Counter(list(self.node_degree().values())))
        elif func == 'prob':
            d = dict(Counter(list(self.node_degree().values())))
            return {k: float(d[k])/self.N for k in d}
        elif func == 'survival':
            d_ = dict(Counter(list(self.node_degree().values())))
            lst = sorted(list(d_.items()), key=lambda x:x[0], reverse=False)
            d = {}
            for i in range(0, len(lst)):
                k = lst[i][0]
                n = sum([lst[j][1] for j in range(i, len(lst))])
                d[k] = float(n)/self.N
            return d
        else:
            print("ERROR: given function is not supported.")
            return {}

    def hyperedge_size_distribution(self, func):
        if func == 'freq':
            return dict(Counter(list(self.hyperedge_size().values())))
        elif func == 'prob':
            d = dict(Counter(list(self.hyperedge_size().values())))
            return {k: float(d[k])/self.M for k in d}
        elif func == 'survival':
            d_ = dict(Counter(list(self.hyperedge_size().values())))
            lst = sorted(list(d_.items()), key=lambda x:x[0], reverse=False)
            d = {}
            for i in range(0, len(lst)):
                k = lst[i][0]
                n = sum([lst[j][1] for j in range(i, len(lst))])
                d[k] = float(n)/self.M
            return d
        else:
            print("ERROR: given function is not supported.")
            return {}

    def print_info(self):

        node_degree = {i: 0 for i in self.V}
        hyperedge_size = {m: 0 for m in range(0, self.M)}
        for m in range(0, self.M):
            for i in self.E[m]:
                node_degree[i] += 1
            hyperedge_size[m] = len(self.E[m])

        node_degree_lst = list(node_degree.values())
        hyperedge_size_lst = list(hyperedge_size.values())

        print("Number of nodes:", self.N)
        print("Number of hyperedges:", self.M)
        print("Average degree of node:", float(sum(node_degree_lst)) / self.N)
        print("Minimum degree of node:", min(node_degree_lst))
        print("Maximum degree of node:", max(node_degree_lst))
        print("Average size of hyperedge:", float(sum(hyperedge_size_lst)) / self.M)
        print("Minimum size of hyperedge:", min(hyperedge_size_lst))
        print("Maximum size of hyperedge:", max(hyperedge_size_lst))
        print("Proportion of nodes with degree one:", float(len([i for i in self.V if node_degree[i] == 1])) / self.N)
        print("Hypergraph is connected:", self.is_connected())
        print()

        return

    def true_node_importance(self, mode='degree', edge_weight='inverse_size', **kwargs):
        if mode == 'degree':
            degree = self.node_degree()
            return {v: float(degree[v]) for v in degree}
        elif mode == 'diffusion':
            return self.dynamic_diffusion_importance(
                beta=kwargs.get('diffusion_beta', 0.1),
                max_steps=kwargs.get('diffusion_steps', 3),
                num_mc=kwargs.get('diffusion_mc', 8),
                candidate_size=kwargs.get('candidate_size', 300),
                seed=kwargs.get('seed', 0),
            )
        elif mode == 'spread':
            # One-step diffusion proxy: how many node exposures a seed can
            # generate through its incident hyperedges, counting multiplicity
            # across higher-order interactions.
            scores = {v: 0.0 for v in self.V}
            for v in self.V:
                score = 0.0
                for m in self.elist[v]:
                    score += max(0.0, float(len(self.E[m]) - 1))
                scores[v] = score
            return scores
        elif mode == 'weighted':
            scores = {v: 0.0 for v in self.V}
            for m in range(0, self.M):
                size = float(len(self.E[m]))
                if edge_weight == 'inverse_size':
                    w = 1.0 / size
                elif edge_weight == 'size':
                    w = size
                elif edge_weight == 'uniform':
                    w = 1.0
                else:
                    raise ValueError("ERROR: given edge_weight is not supported.")
                for v in self.E[m]:
                    scores[v] += w
            return scores
        else:
            raise ValueError("ERROR: given mode is not supported.")

    def topk_ground_truth(self, k: int, mode='degree', edge_weight='inverse_size', **kwargs):
        if k <= 0:
            return []
        scores = self.true_node_importance(mode=mode, edge_weight=edge_weight, **kwargs)
        return [v for v, _ in sorted(scores.items(), key=lambda x: (-x[1], str(x[0])))[:k]]

    def _dynamic_candidate_nodes(self, candidate_size: int = 300):
        candidate_size = max(1, int(candidate_size))
        candidates = set()
        degree_scores = {v: float(len(self.elist[v])) for v in self.V}
        spread_scores = {v: 0.0 for v in self.V}
        weighted_scores = {v: 0.0 for v in self.V}
        hyperedge_sizes = [float(len(e)) for e in self.E]

        for m, nodes in enumerate(self.E):
            spread_w = max(0.0, hyperedge_sizes[m] - 1.0)
            inverse_w = 0.0 if hyperedge_sizes[m] == 0 else 1.0 / hyperedge_sizes[m]
            for v in nodes:
                spread_scores[v] += spread_w
                weighted_scores[v] += inverse_w

        key_fn = lambda x: (x[1], str(x[0]))
        for scores in [degree_scores, spread_scores, weighted_scores]:
            top_nodes = heapq.nlargest(candidate_size, scores.items(), key=key_fn)
            candidates.update([v for v, _ in top_nodes])
        return list(candidates)

    def _simulate_diffusion_once(self, seed, beta: float, max_steps: int, rng):
        active = {seed}
        frontier = {seed}
        elist = self.elist
        hyperedges = self.E
        rand = rng.random

        for _ in range(max_steps):
            frontier_hyperedges = set()
            for v in frontier:
                frontier_hyperedges.update(elist.get(v, []))
            if len(frontier_hyperedges) == 0:
                break

            new_active = set()
            active_contains = active.__contains__
            for m in frontier_hyperedges:
                for w in hyperedges[m]:
                    if (not active_contains(w)) and rand() < beta:
                        new_active.add(w)
            if len(new_active) == 0:
                break
            active.update(new_active)
            frontier = new_active

        return float(len(active))

    def dynamic_diffusion_importance(self,
                                     beta: float = 0.1,
                                     max_steps: int = 3,
                                     num_mc: int = 8,
                                     candidate_size: int = 300,
                                     seed: int = 0):
        candidates = self._dynamic_candidate_nodes(candidate_size=candidate_size)
        rng = np.random.default_rng(seed)
        scores = {}
        simulate_once = self._simulate_diffusion_once

        for v in candidates:
            spread = 0.0
            for _ in range(num_mc):
                spread += simulate_once(v, beta=beta, max_steps=max_steps, rng=rng)
            scores[v] = spread / num_mc

        return scores

    def structural_profile(self):
        node_degree = np.array(list(self.node_degree().values()), dtype=float)
        hyperedge_size = np.array(list(self.hyperedge_size().values()), dtype=float)

        if len(node_degree) == 0 or len(hyperedge_size) == 0:
            return {}

        deg_mean = float(np.mean(node_degree))
        deg_std = float(np.std(node_degree))
        size_mean = float(np.mean(hyperedge_size))
        size_std = float(np.std(hyperedge_size))

        # Lightweight redundancy proxy: for each node, average hyperedge size
        # around it (minus itself). This is much cheaper than explicit pairwise
        # overlap on large datasets and still captures how redundant/localized
        # the surrounding higher-order neighborhood is.
        local_redundancy = []
        for v in self.V:
            incident = self.elist[v]
            if len(incident) == 0:
                continue
            neigh_mass = sum([max(0, len(self.E[m]) - 1) for m in incident])
            local_redundancy.append(float(neigh_mass) / len(incident))

        return {
            'num_nodes': int(self.N),
            'num_hyperedges': int(self.M),
            'avg_node_degree': deg_mean,
            'std_node_degree': deg_std,
            'cv_node_degree': 0.0 if deg_mean == 0 else deg_std / deg_mean,
            'p_degree_eq_1': float(np.mean(node_degree == 1)),
            'avg_hyperedge_size': size_mean,
            'std_hyperedge_size': size_std,
            'cv_hyperedge_size': 0.0 if size_mean == 0 else size_std / size_mean,
            'max_hyperedge_size': float(np.max(hyperedge_size)),
            'mean_local_redundancy': 0.0 if len(local_redundancy) == 0 else float(np.mean(local_redundancy)),
        }

    def mean_pairwise_overlap_redundancy(self):
        if self.M == 0 or self.N == 0:
            return 0.0

        edge_sets = [set(e) for e in self.E]
        node_scores = []
        for v in self.V:
            incident = self.elist.get(v, [])
            if len(incident) < 2:
                continue
            overlaps = []
            for i in range(len(incident)):
                m1 = incident[i]
                for j in range(i + 1, len(incident)):
                    m2 = incident[j]
                    overlaps.append(max(0, len(edge_sets[m1].intersection(edge_sets[m2])) - 1))
            if len(overlaps) > 0:
                node_scores.append(float(np.mean(overlaps)))

        return 0.0 if len(node_scores) == 0 else float(np.mean(node_scores))

def construct_hypergraph_from_hyperedge_list(E: list):
    H = HyperGraph()

    V = []
    for m in range(0, len(E)):
        e = E[m]
        V += list(e)
        for v in e:
            if v not in H.elist:
                H.elist[v] = []
            H.elist[v].append(m)

    H.V = set(V)
    H.N = len(H.V)
    H.E = E
    H.M = len(H.E)

    return H

def generate_synthetic_overlap_hypergraph(num_nodes: int = 5000,
                                          num_hyperedges: int = 4000,
                                          hyperedge_size: int = 6,
                                          redundancy: float = 0.1,
                                          history_window: int = 12,
                                          seed: int = 0):
    if num_nodes < hyperedge_size:
        raise ValueError("ERROR: num_nodes must be at least as large as hyperedge_size.")
    if hyperedge_size < 2:
        raise ValueError("ERROR: hyperedge_size must be at least 2.")
    if num_hyperedges < 1:
        raise ValueError("ERROR: num_hyperedges must be positive.")
    if redundancy < 0.0 or redundancy > 1.0:
        raise ValueError("ERROR: redundancy must be in [0, 1].")

    rng = np.random.default_rng(seed)
    nodes = list(range(num_nodes))
    rng.shuffle(nodes)
    edges = []
    recent_edges = deque(maxlen=max(1, int(history_window)))

    # First cover all nodes once so that the final hypergraph keeps the requested
    # node set, then control overlap only in the remaining hyperedges.
    cover_edges = int(math.ceil(float(num_nodes) / hyperedge_size))
    for i in range(min(cover_edges, num_hyperedges)):
        start = i * hyperedge_size
        edge = list(nodes[start:start + hyperedge_size])
        if len(edge) < hyperedge_size:
            pad_pool = [v for v in nodes if v not in edge]
            chosen = rng.choice(pad_pool, size=hyperedge_size - len(edge), replace=False)
            edge.extend([int(v) for v in np.atleast_1d(chosen)])
        edge = sorted(set(edge))
        if len(edge) < hyperedge_size:
            fill_pool = [v for v in range(num_nodes) if v not in edge]
            chosen = rng.choice(fill_pool, size=hyperedge_size - len(edge), replace=False)
            edge.extend([int(v) for v in np.atleast_1d(chosen)])
        edge = sorted(edge)
        edges.append(edge)
        recent_edges.append(set(edge))

    core_pool_size = min(num_nodes, max(hyperedge_size + 2, 2 * hyperedge_size))
    core_pool = set(int(v) for v in rng.choice(range(num_nodes), size=core_pool_size, replace=False))
    target_overlap = int(round(redundancy * (hyperedge_size - 1)))
    target_overlap = max(0, min(hyperedge_size - 1, target_overlap))

    for _ in range(len(edges), num_hyperedges):
        edge = set()

        shared_take = min(target_overlap, hyperedge_size, len(core_pool))
        if shared_take > 0:
            chosen = rng.choice(sorted(core_pool), size=shared_take, replace=False)
            edge.update([int(v) for v in np.atleast_1d(chosen)])

        recent_pool = set()
        for e in recent_edges:
            recent_pool.update(e)
        recent_pool.difference_update(edge)

        remaining = hyperedge_size - len(edge)
        if remaining > 0 and len(recent_pool) > 0:
            recent_take = min(max(0, remaining - 1), len(recent_pool))
            if recent_take > 0:
                chosen = rng.choice(sorted(recent_pool), size=recent_take, replace=False)
                edge.update([int(v) for v in np.atleast_1d(chosen)])

        remaining = hyperedge_size - len(edge)
        if remaining > 0:
            global_pool = [v for v in range(num_nodes) if v not in edge]
            chosen = rng.choice(global_pool, size=remaining, replace=False)
            edge.update([int(v) for v in np.atleast_1d(chosen)])

        edge = sorted(edge)
        edges.append(edge)
        recent_edges.append(set(edge))

    return construct_hypergraph_from_hyperedge_list(edges)

def save_synthetic_overlap_hypergraph(hypergraph_name: str,
                                      num_nodes: int = 5000,
                                      num_hyperedges: int = 4000,
                                      hyperedge_size: int = 6,
                                      redundancy: float = 0.1,
                                      history_window: int = 12,
                                      seed: int = 0):
    H = generate_synthetic_overlap_hypergraph(
        num_nodes=num_nodes,
        num_hyperedges=num_hyperedges,
        hyperedge_size=hyperedge_size,
        redundancy=redundancy,
        history_window=history_window,
        seed=seed,
    )
    path = os.path.join(DATA_DIR, hypergraph_name + ".pickle")
    with open(path, mode="wb") as f:
        pickle.dump(H, f)
    return H

def construct_hypergraph():

    dataset_name = {
        'coauth-DBLP-full': 'dblp',
        'coauth-MAG-Geology-full': 'mag-geology',
        'coauth-MAG-History-full': 'mag-history',
        'amazon-reviews': 'amazon',
        'threads-stack-overflow-full': 'stack-overflow',
        'contact-primary-school': 'contact-primary-school',
        'phs-email-Enron': 'phs-email-Enron',
        'senate-bills': 'senate-bills',
        'tags-ask-ubuntu': 'tags-ask-ubuntu',
    }

    for hypergraph_name in dataset_name:

        if hypergraph_name in {'coauth-DBLP-full', 'coauth-MAG-Geology-full', 'coauth-MAG-History-full', 'threads-stack-overflow-full', 'senate-bills', 'tags-ask-ubuntu'}:

            base_dir = "./data/" + str(hypergraph_name) + "/"
            if hypergraph_name == 'tags-ask-ubuntu':
                if os.path.isdir("./data/tags-ask-ubuntu/"):
                    base_dir = "./data/tags-ask-ubuntu/"
                elif os.path.isdir("./data/tags-ask-ubuntu.tar/"):
                    base_dir = "./data/tags-ask-ubuntu.tar/"
                else:
                    base_dir = "./data/tags-ask-ubuntu/"

            f1_path = base_dir + str(hypergraph_name) + "-nverts.txt"
            f1 = open(f1_path, 'r')
            f2_path = base_dir + str(hypergraph_name) + "-simplices.txt"
            f2 = open(f2_path, 'r')

            lines1 = f1.readlines()
            lines2 = f2.readlines()

            E = []
            c = 0
            for line1 in lines1:
                nv = int(line1[:-1].split(" ")[0])
                if nv < 2:
                    continue
                e = []
                for i in range(0, nv):
                    v = int(lines2[c+i][:-1])
                    e.append(v)
                e = list(set(e))
                if len(e) < 2:
                    continue
                E.append(e)
                c += nv

            f1.close()
            f2.close()

            H = construct_hypergraph_from_hyperedge_list(E)
            H_lcc = extract_largest_connected_component(H)
            print(hypergraph_name, "Number of nodes", H_lcc.N, "Number of hyperedges", H_lcc.M)

            with open("./data/" + dataset_name[hypergraph_name] + ".pickle", mode='wb') as f:
                pickle.dump(H_lcc, f)

        elif hypergraph_name == 'cat-edge-MAG-10':
            f1_path = "./data/" + str(hypergraph_name) + "/hyperedges.txt"
            f1 = open(f1_path, 'r')

            lines1 = f1.readlines()

            E = []
            c = 0
            for line1 in lines1:
                e = list(set(list(line1[:-1].split("	"))))
                if len(e) < 2:
                    continue
                E.append(e)
                c += len(e)

            f1.close()

            H = construct_hypergraph_from_hyperedge_list(E)
            H_lcc = extract_largest_connected_component(H)
            print(hypergraph_name, "Number of nodes", H_lcc.N, "Number of hyperedges", H_lcc.M)

            with open("./data/" + dataset_name[hypergraph_name] + ".pickle", mode='wb') as f:
                pickle.dump(H_lcc, f)

        elif hypergraph_name in {'contact-primary-school', 'contact-high-school', 'amazon-reviews'}:
            f1_path = "./data/" + str(hypergraph_name) + "/hyperedges-" + str(hypergraph_name) + ".txt"
            f1 = open(f1_path, 'r')

            lines1 = f1.readlines()

            E = []
            c = 0
            for line1 in lines1:
                e = list(set(list(line1[:-1].split(","))))
                if len(e) < 2:
                    continue
                E.append(e)
                c += len(e)

            f1.close()

            H = construct_hypergraph_from_hyperedge_list(E)
            H_lcc = extract_largest_connected_component(H)
            print(hypergraph_name, "Number of nodes", H_lcc.N, "Number of hyperedges", H_lcc.M)

            with open("./data/" + dataset_name[hypergraph_name] + ".pickle", mode='wb') as f:
                pickle.dump(H_lcc, f)

        elif hypergraph_name == 'phs-email-Enron':
            f1_path = "./data/" + str(hypergraph_name) + "/email-Enron.txt"
            f1 = open(f1_path, 'r')

            lines1 = f1.readlines()

            E = []
            for line1 in lines1:
                e = list(set(list(line1[:-1].split(" "))))
                if len(e) < 2:
                    continue
                E.append(e)

            f1.close()

            H = construct_hypergraph_from_hyperedge_list(E)
            H_lcc = extract_largest_connected_component(H)
            print(hypergraph_name, "Number of nodes", H_lcc.N, "Number of hyperedges", H_lcc.M)

            with open("./data/" + dataset_name[hypergraph_name] + ".pickle", mode='wb') as f:
                pickle.dump(H_lcc, f)

    return

def extract_largest_connected_component(H: HyperGraph):

    N = H.N
    searched = {v: 0 for v in H.V}
    lcc_nodes = set()
    lcc_hyperedges = set()
    while len(lcc_nodes) < N - sum(list(searched.values())):

        v = min([v_ for v_ in H.V if searched[v_] == 0])
        hyperedges_ = set()
        nodes_ = set()

        Q = deque()
        searched[v] = 1
        Q.append(v)
        while len(Q) > 0:
            v = Q.pop()
            nodes_.add(v)
            for m in H.elist[v]:
                hyperedges_.add(m)
                for w in H.E[m]:
                    if searched[w] == 0:
                        searched[w] = 1
                        Q.append(w)

        if len(nodes_) > len(lcc_nodes):
            lcc_nodes = nodes_
            lcc_hyperedges = hyperedges_

    H_lcc = construct_hypergraph_from_hyperedge_list([H.E[m] for m in sorted(list(lcc_hyperedges))])

    return H_lcc

def read_hypergraph(hypergraph_name, print_info=False):
    path = os.path.join(DATA_DIR, hypergraph_name + ".pickle")
    if not os.path.isfile(path):
        print("ERROR: given hypergraph data is not found.")
        return

    with open(path, mode="rb") as f:
        H = pickle.load(f)

    if print_info:
        H.print_info()

    return H
