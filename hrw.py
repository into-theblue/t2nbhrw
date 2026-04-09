import numpy as np
import hypergraph

def projected_random_walk(H:hypergraph.HyperGraph, r: int):

    sampling_lst = []
    queried_node = {v: 0 for v in H.V}
    queried_hyperedge = {m: 0 for m in range(0, H.M)}

    v = np.random.choice(list(H.V))
    norm = np.sum([len(H.E[m]) - 1 for m in H.elist[v]])
    p = [float(len(H.E[m]) - 1)/norm for m in H.elist[v]]
    m = np.random.choice(H.elist[v], p=p)

    queried_node[v] = 1
    for m_ in H.elist[v]:
        queried_hyperedge[m_] = 1

    sampling_lst.append((v, H.elist[v], m, H.E[m]))

    while len(sampling_lst) < r:
        flag = True
        while flag:
            nextv = np.random.choice(H.E[m])
            if nextv != v:
                v = nextv
                flag = False

        norm = np.sum([len(H.E[m]) - 1 for m in H.elist[v]])
        p = [float(len(H.E[m]) - 1) / norm for m in H.elist[v]]
        m = np.random.choice(H.elist[v], p=p)

        queried_node[v] = 1
        for m_ in H.elist[v]:
            queried_hyperedge[m_] = 1

        sampling_lst.append((v, H.elist[v], m, H.E[m]))

    return sampling_lst, queried_node, queried_hyperedge

def Carletti_random_walk(H:hypergraph.HyperGraph, r: int):

    sampling_lst = []
    queried_node = {v: 0 for v in H.V}
    queried_hyperedge = {m: 0 for m in range(0, H.M)}

    v = np.random.choice(list(H.V))
    norm = np.sum([pow(len(H.E[m]) - 1, 2) for m in H.elist[v]])
    p = [float(pow(len(H.E[m]) - 1, 2))/norm for m in H.elist[v]]
    m = np.random.choice(H.elist[v], p=p)

    queried_node[v] = 1
    for m_ in H.elist[v]:
        queried_hyperedge[m_] = 1

    sampling_lst.append((v, H.elist[v], m, H.E[m]))

    while len(sampling_lst) < r:
        flag = True
        while flag:
            nextv = np.random.choice(H.E[m])
            if nextv != v:
                v = nextv
                flag = False

        norm = np.sum([pow(len(H.E[m]) - 1, 2) for m in H.elist[v]])
        p = [float(pow(len(H.E[m]) - 1, 2)) / norm for m in H.elist[v]]
        m = np.random.choice(H.elist[v], p=p)

        queried_node[v] = 1
        for m_ in H.elist[v]:
            queried_hyperedge[m_] = 1

        sampling_lst.append((v, H.elist[v], m, H.E[m]))

    return sampling_lst, queried_node, queried_hyperedge

def higher_order_random_walk(H:hypergraph.HyperGraph, r: int, seed_v: int, seed_m: int):
    sampling_lst = []
    queried_node = {v: 0 for v in H.V}
    queried_hyperedge = {m: 0 for m in range(0, H.M)}

    v = seed_v
    m = seed_m

    queried_node[v] = 1
    queried_hyperedge[m] = 1

    sampling_lst.append((v, H.elist[v], m, H.E[m]))

    while len(sampling_lst) < r:
        flag = True
        while flag:
            nextv = np.random.choice(H.E[m])
            if nextv != v:
                v = nextv
                flag = False

        m = np.random.choice(H.elist[v])

        queried_node[v] = 1
        queried_hyperedge[m] = 1

        sampling_lst.append((v, H.elist[v], m, H.E[m]))

    return sampling_lst, queried_node, queried_hyperedge

def non_backtracking_higher_order_random_walk(H:hypergraph.HyperGraph, r: int, seed_v: int, seed_m: int):
    sampling_lst = []
    queried_node = {v: 0 for v in H.V}
    queried_hyperedge = {m: 0 for m in range(0, H.M)}

    v = seed_v
    m = seed_m

    queried_node[v] = 1
    queried_hyperedge[m] = 1

    sampling_lst.append((v, H.elist[v], m, H.E[m]))

    while len(sampling_lst) < r:
        flag = True
        while flag:
            nextv = np.random.choice(H.E[m])
            if nextv != v:
                v = nextv
                flag = False

        if len(H.elist[v]) == 0:
            print("ERROR: zero node degree")
            exit()
        elif len(H.elist[v]) == 1:
            m = np.random.choice(H.elist[v])
        else:
            flag = True
            while flag:
                nextm = np.random.choice(H.elist[v])
                if nextm != m:
                    m = nextm
                    flag = False

        queried_node[v] = 1
        queried_hyperedge[m] = 1

        sampling_lst.append((v, H.elist[v], m, H.E[m]))

    return sampling_lst, queried_node, queried_hyperedge

def _edge_novelty_score(edge_visit_count: dict, m: int):
    return 1.0 / (1.0 + float(edge_visit_count.get(m, 0)))

def _observed_hyperedges_from_sampling(sampling_lst: list):
    observed_hyperedges = {}
    for x in sampling_lst:
        observed_hyperedges[x[2]] = set(x[3])
    return observed_hyperedges

def _edge_importance_score(H: hypergraph.HyperGraph,
                           m: int,
                           observed_node_scores: dict):
    nodes = H.E[m]
    if len(nodes) == 0:
        return 0.0
    return float(np.mean([observed_node_scores.get(v, 0.0) for v in nodes]))

def _edge_guidance_components(H: hypergraph.HyperGraph,
                              m: int,
                              observed_node_scores: dict,
                              observed_nodes: set,
                              node_visit_count: dict):
    nodes = H.E[m]
    if len(nodes) == 0:
        return 0.0, 0.0, 0.0, 0.0

    score_vals = [observed_node_scores.get(v, 0.0) for v in nodes]
    mean_importance = float(np.mean(score_vals))
    max_importance = float(np.max(score_vals))

    unseen_nodes = [v for v in nodes if v not in observed_nodes]
    unseen_ratio = float(len(unseen_nodes)) / len(nodes)
    low_visit_bonus = float(np.mean([1.0 / (1.0 + node_visit_count.get(v, 0)) for v in nodes]))
    return mean_importance, max_importance, unseen_ratio, low_visit_bonus

def _node_visit_count_from_sampling(sampling_lst: list):
    node_visit_count = {}
    for x in sampling_lst:
        v = x[0]
        node_visit_count[v] = node_visit_count.get(v, 0) + 1
    return node_visit_count

def _observed_nodes_from_sampling(sampling_lst: list):
    observed_nodes = set()
    for x in sampling_lst:
        for v in x[3]:
            observed_nodes.add(v)
    return observed_nodes

def _edge_task_guidance_score(H: hypergraph.HyperGraph,
                              m: int,
                              observed_node_scores: dict,
                              observed_nodes: set,
                              node_visit_count: dict,
                              importance_balance: float,
                              frontier_balance: float):
    mean_importance, max_importance, unseen_ratio, low_visit_bonus = _edge_guidance_components(
        H,
        m,
        observed_node_scores,
        observed_nodes,
        node_visit_count,
    )
    importance_part = importance_balance * mean_importance + (1.0 - importance_balance) * max_importance
    frontier_part = frontier_balance * unseen_ratio + (1.0 - frontier_balance) * low_visit_bonus
    return importance_part + frontier_part

def _adaptive_edge_weights(H: hypergraph.HyperGraph,
                           candidate_edges: list,
                           sampling_lst: list,
                           edge_visit_count: dict,
                           novelty_weight: float,
                           importance_mode: str,
                           edge_weight: str,
                           importance_balance: float,
                           frontier_balance: float):
    observed_node_scores = sampled_node_importance(
        sampling_lst,
        mode=importance_mode,
        edge_weight=edge_weight,
    )
    observed_nodes = _observed_nodes_from_sampling(sampling_lst)
    node_visit_count = _node_visit_count_from_sampling(sampling_lst)

    scores = []
    for m in candidate_edges:
        novelty = _edge_novelty_score(edge_visit_count, m)
        guidance = _edge_task_guidance_score(
            H,
            m,
            observed_node_scores,
            observed_nodes,
            node_visit_count,
            importance_balance=importance_balance,
            frontier_balance=frontier_balance,
        )
        score = novelty_weight * novelty + (1.0 - novelty_weight) * guidance
        scores.append(max(score, 1e-12))

    norm = float(np.sum(scores))
    if norm <= 0.0:
        return [1.0 / len(candidate_edges) for _ in candidate_edges]
    return [score / norm for score in scores]


def two_stage_task_adaptive_nbhorw(H: hypergraph.HyperGraph,
                                   r: int,
                                   seed_v: int,
                                   seed_m: int,
                                   stage_ratio: float = 0.5,
                                   explore_novelty_weight: float = 0.8,
                                   exploit_novelty_weight: float = 0.2,
                                   importance_mode: str = 'degree',
                                   edge_weight: str = 'inverse_size',
                                   importance_balance: float = 0.6,
                                   frontier_balance: float = 0.7):
    sampling_lst = []
    queried_node = {v: 0 for v in H.V}
    queried_hyperedge = {m: 0 for m in range(0, H.M)}
    edge_visit_count = {}

    v = seed_v
    m = seed_m
    stage_cut = max(1, int(np.ceil(float(r) * stage_ratio)))

    queried_node[v] = 1
    queried_hyperedge[m] = 1
    edge_visit_count[m] = 1
    sampling_lst.append((v, H.elist[v], m, H.E[m]))

    while len(sampling_lst) < r:
        flag = True
        while flag:
            nextv = np.random.choice(H.E[m])
            if nextv != v:
                v = nextv
                flag = False

        candidate_edges = list(H.elist[v])
        if len(candidate_edges) == 0:
            print("ERROR: zero node degree")
            exit()

        if len(candidate_edges) > 1:
            candidate_edges = [cand for cand in candidate_edges if cand != m]
            if len(candidate_edges) == 0:
                candidate_edges = list(H.elist[v])

        novelty_weight = explore_novelty_weight if len(sampling_lst) < stage_cut else exploit_novelty_weight
        probs = _adaptive_edge_weights(
            H,
            candidate_edges,
            sampling_lst,
            edge_visit_count,
            novelty_weight=novelty_weight,
            importance_mode=importance_mode,
            edge_weight=edge_weight,
            importance_balance=importance_balance,
            frontier_balance=frontier_balance,
        )
        m = np.random.choice(candidate_edges, p=probs)

        queried_node[v] = 1
        queried_hyperedge[m] = 1
        edge_visit_count[m] = edge_visit_count.get(m, 0) + 1
        sampling_lst.append((v, H.elist[v], m, H.E[m]))

    return sampling_lst, queried_node, queried_hyperedge

def calc_num_queries(sampling_lst: list, hrw_: str):

    if hrw_ in {'PRW', 'CRW'}:
        # 对于投影随机游走（PRW/CRW），每一步：
        # - 访问 1 个节点
        # - 访问与该节点相邻的所有超边（数量为 len(x[1]))
        num_queries_to_nodes = len(sampling_lst)
        num_queries_to_hyperedges = sum(len(x[1]) for x in sampling_lst)
    elif hrw_ in {'LRW', 'NBRW', 'HORW', 'NBHORW', 'TSNBHORW'}:
        # 对于线性/非回溯随机游走（LRW/NBRW），每一步近似认为：
        # - 访问 1 个节点
        # - 访问 1 条超边
        num_queries_to_nodes = len(sampling_lst)
        num_queries_to_hyperedges = len(sampling_lst)
    else:
        print("ERROR: given random walk is not supported.")
        exit()

    return num_queries_to_nodes, num_queries_to_hyperedges

def sample_repeated_ratio(sampling_lst: list, hrw_: str, l: int):

    if l == 1:
        if hrw_ in {'LRW', 'NBRW', 'HORW', 'NBHORW', 'TSNBHORW'}:
            node_sample_repeated_ratio = float(len([k for k in range(1, len(sampling_lst))
                                               if sampling_lst[k][0] == sampling_lst[k-1][0]])) / (len(sampling_lst)-1)
            hyperedge_sample_repeated_ratio = float(len([k for k in range(1, len(sampling_lst))
                                               if sampling_lst[k][2] == sampling_lst[k - 1][2]])) / (len(sampling_lst) - 1)
        else:
            raise ValueError("ERROR: given random walk is not supported.")
    elif l == 2:
        if hrw_ in {'LRW', 'NBRW', 'HORW', 'NBHORW', 'TSNBHORW'}:
            node_sample_repeated_ratio = float(len([k for k in range(2, len(sampling_lst))
                                               if sampling_lst[k][0] in {sampling_lst[k-1][0], sampling_lst[k-2][0]}])) / (len(sampling_lst)-2)
            hyperedge_sample_repeated_ratio = float(len([k for k in range(2, len(sampling_lst))
                                               if sampling_lst[k][2] in {sampling_lst[k-1][2], sampling_lst[k-2][2]}])) / (len(sampling_lst)-2)
        else:
            raise ValueError("ERROR: given random walk is not supported.")
    else:
        raise ValueError("ERROR: given length l is not valid.")

    return node_sample_repeated_ratio, hyperedge_sample_repeated_ratio

def average_node_degree_estimator(sampling_lst: list):

    return float(1) / (np.average([float(1) / len(sampling_lst[i][1]) for i in range(1, len(sampling_lst))]))

def node_degree_dist_estimator(sampling_lst: list):
    Phi = np.sum([float(1) / len(sampling_lst[k][1]) for k in range(1, len(sampling_lst))])
    Phi_ = {}

    for k in range(1, len(sampling_lst)):
        x = sampling_lst[k]
        d = len(x[1])
        Phi_[d] = Phi_.get(d, 0) + float(1) / d

    return {d: float(Phi_[d]) / Phi for d in Phi_}

def average_hyperedge_size_estimator(sampling_lst: list):

    return float(1) / np.average([float(1) / (len(sampling_lst[k][3])) for k in range(1, len(sampling_lst))])

def hyperedge_size_dist_estimator(sampling_lst: list):
    Psi = np.sum([float(1) / len(sampling_lst[k][3]) for k in range(1, len(sampling_lst))])
    Psi_ = {}

    for k in range(1, len(sampling_lst)):
        x = sampling_lst[k]
        s = len(x[3])
        Psi_[s] = Psi_.get(s, 0) + float(1) / s

    return {s: float(Psi_[s]) / Psi for s in Psi_}

def _simulate_diffusion_once_observed(seed, node_to_hyperedges: dict, observed_hyperedges: dict, beta: float, max_steps: int, rng):
    active = {seed}
    frontier = {seed}
    rand = rng.random

    for _ in range(max_steps):
        frontier_hyperedges = set()
        for v in frontier:
            frontier_hyperedges.update(node_to_hyperedges.get(v, set()))
        if len(frontier_hyperedges) == 0:
            break

        new_active = set()
        active_contains = active.__contains__
        for m in frontier_hyperedges:
            for w in observed_hyperedges[m]:
                if (not active_contains(w)) and rand() < beta:
                    new_active.add(w)
        if len(new_active) == 0:
            break
        active.update(new_active)
        frontier = new_active

    return float(len(active))


def sampled_node_importance(sampling_lst: list,
                            mode: str = 'degree',
                            edge_weight: str = 'inverse_size',
                            diffusion_beta: float = 0.1,
                            diffusion_steps: int = 3,
                            diffusion_mc: int = 8,
                            seed: int = 0):
    observed_hyperedges = {}
    for x in sampling_lst:
        m = x[2]
        observed_hyperedges[m] = set(x[3])

    node_to_hyperedges = {}
    for m, nodes in observed_hyperedges.items():
        for v in nodes:
            if v not in node_to_hyperedges:
                node_to_hyperedges[v] = set()
            node_to_hyperedges[v].add(m)

    if mode == 'degree':
        return {v: float(len(node_to_hyperedges[v])) for v in node_to_hyperedges}
    elif mode == 'diffusion':
        rng = np.random.default_rng(seed)
        scores = {}
        simulate_once = _simulate_diffusion_once_observed
        for v in node_to_hyperedges:
            spread = 0.0
            for _ in range(diffusion_mc):
                spread += simulate_once(
                    v,
                    node_to_hyperedges,
                    observed_hyperedges,
                    beta=diffusion_beta,
                    max_steps=diffusion_steps,
                    rng=rng,
                )
            scores[v] = spread / diffusion_mc
        return scores
    elif mode == 'spread':
        scores = {}
        for v, incident in node_to_hyperedges.items():
            score = 0.0
            for m in incident:
                score += max(0.0, float(len(observed_hyperedges[m]) - 1))
            scores[v] = score
        return scores
    elif mode == 'weighted':
        scores = {}
        for v, incident in node_to_hyperedges.items():
            score = 0.0
            for m in incident:
                size = float(len(observed_hyperedges[m]))
                if edge_weight == 'inverse_size':
                    score += 1.0 / size
                elif edge_weight == 'size':
                    score += size
                elif edge_weight == 'uniform':
                    score += 1.0
                else:
                    raise ValueError("ERROR: given edge_weight is not supported.")
            scores[v] = score
        return scores
    else:
        raise ValueError("ERROR: given mode is not supported.")

def topk_nodes(score_dict: dict, k: int):
    if k <= 0 or len(score_dict) == 0:
        return []

    return [v for v, _ in sorted(score_dict.items(), key=lambda x: (-x[1], str(x[0])))[:k]]

def topk_jaccard_stability(topk_lst: list):
    if len(topk_lst) <= 1:
        return 0.0

    dist_lst = []
    for i in range(len(topk_lst)):
        A = set(topk_lst[i])
        for j in range(i + 1, len(topk_lst)):
            B = set(topk_lst[j])
            union = A | B
            if len(union) == 0:
                dist_lst.append(0.0)
            else:
                dist_lst.append(1.0 - float(len(A & B)) / len(union))

    if len(dist_lst) == 0:
        return 0.0

    return float(np.average(dist_lst))

def coverage_ratio(sampling_lst: list, H: hypergraph.HyperGraph):
    observed_nodes = set()
    observed_hyperedges = set()

    for x in sampling_lst:
        observed_hyperedges.add(x[2])
        for v in x[3]:
            observed_nodes.add(v)

    node_cov = 0.0 if H.N == 0 else float(len(observed_nodes)) / H.N
    hyperedge_cov = 0.0 if H.M == 0 else float(len(observed_hyperedges)) / H.M
    return node_cov, hyperedge_cov
