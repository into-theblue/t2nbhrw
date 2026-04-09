import math
import importlib
import numpy as np
from collections import defaultdict, Counter
import os
import shutil
import csv
import re
import hypergraph
import hrw

def calc_NRMSE(true_value: float, est_lst: list):

    return math.sqrt(np.average([math.pow((float(est_lst[i])/true_value)-1, 2) for i in range(0, len(est_lst))]))

def calc_L1_dist(true_dist: dict, est_dist: dict):
    l1_dist = 0
    for k in true_dist:
        l1_dist += math.fabs(true_dist[k] - est_dist.get(k, 0))

    return l1_dist

def calc_NRMSE_for_dist(true_dist: dict, est_lst: list):

    return math.sqrt(np.average([math.pow(calc_L1_dist(true_dist, est_lst[i]), 2) for i in range(0, len(est_lst))]))

def calc_l1_distance(true_dist, sampling_lst):
    sample_dist = defaultdict(float)
    for x in sampling_lst:
        v, m = x[0], x[2]
        sample_dist[(v, m)] += 1

    for (v, m) in sample_dist:
        sample_dist[(v, m)] = float(sample_dist[(v, m)]) / len(sampling_lst)

    return sum([math.fabs(true_dist[(v, m)] - sample_dist.get((v, m), 0)) for (v, m) in true_dist])

# Evaluation of number of queries
def _tsnbhorw_defaults(adaptive_kwargs: dict = None):
    defaults = {
        "stage_ratio": 0.5,
        "explore_novelty_weight": 0.8,
        "exploit_novelty_weight": 0.2,
        "importance_mode": "degree",
        "edge_weight": "inverse_size",
        "importance_balance": 0.6,
        "frontier_balance": 0.7,
    }
    if adaptive_kwargs is None:
        return defaults
    merged = dict(defaults)
    merged.update(adaptive_kwargs)
    return merged

def sim_1(hypergraph_name: str, min_r:int, max_r: int, num_runs: int, adaptive_kwargs: dict = None):

    num_queries_to_nodes = {
        'PRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'CRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'TSNBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    num_queries_to_hyperedges = {
        'PRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'CRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'TSNBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    H = hypergraph.read_hypergraph(hypergraph_name)
    adaptive_kwargs = _tsnbhorw_defaults(adaptive_kwargs)

    for i in range(num_runs):

        sampling_lst, queried_node, queried_hyperedge = hrw.projected_random_walk(H, max_r)

        for r in range(min_r, max_r + 1, 10):

            n_q_v, n_q_e = hrw.calc_num_queries(sampling_lst[:r], 'PRW')
            num_queries_to_nodes['PRW'][r].append(n_q_v)
            num_queries_to_hyperedges['PRW'][r].append(n_q_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.Carletti_random_walk(H, max_r)

        for r in range(min_r, max_r + 1, 10):

            n_q_v, n_q_e = hrw.calc_num_queries(sampling_lst[:r], 'CRW')
            num_queries_to_nodes['CRW'][r].append(n_q_v)
            num_queries_to_hyperedges['CRW'][r].append(n_q_e)

        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])
        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)

        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = hrw.calc_num_queries(sampling_lst[:r], 'HORW')
            num_queries_to_nodes['HORW'][r].append(n_q_v)
            num_queries_to_hyperedges['HORW'][r].append(n_q_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)

        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = hrw.calc_num_queries(sampling_lst[:r], 'NBHORW')
            num_queries_to_nodes['NBHORW'][r].append(n_q_v)
            num_queries_to_hyperedges['NBHORW'][r].append(n_q_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.two_stage_task_adaptive_nbhorw(
            H,
            max_r,
            seed_v,
            seed_m,
            **adaptive_kwargs,
        )

        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = hrw.calc_num_queries(sampling_lst[:r], 'TSNBHORW')
            num_queries_to_nodes['TSNBHORW'][r].append(n_q_v)
            num_queries_to_hyperedges['TSNBHORW'][r].append(n_q_e)

    for rw in ["PRW", "CRW", "HORW", 'NBHORW', 'TSNBHORW']:
        with open("./results/" + hypergraph_name + "_number_of_queries_to_nodes_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(num_queries_to_nodes[rw][r]))]) + "\n")

    for rw in ["PRW", "CRW", "HORW", 'NBHORW', 'TSNBHORW']:
        with open("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(num_queries_to_hyperedges[rw][r]))]) + "\n")

    return

def _calc_num_queries_strict(sampling_lst: list, hrw_: str):
    queried_nodes = set()
    queried_hyperedges = set()

    if hrw_ in {'PRW', 'CRW'}:
        for x in sampling_lst:
            queried_nodes.add(x[0])
            for m in x[1]:
                queried_hyperedges.add(m)
    elif hrw_ in {'HORW', 'NBHORW', 'TSNBHORW'}:
        for x in sampling_lst:
            queried_nodes.add(x[0])
            queried_hyperedges.add(x[2])
    else:
        raise ValueError("ERROR: given random walk is not supported.")

    return len(queried_nodes), len(queried_hyperedges)

# Strict evaluation of number of queries (unique queried nodes/hyperedges)
def sim_1_strict(hypergraph_name: str, min_r:int, max_r: int, num_runs: int, adaptive_kwargs: dict = None):

    num_queries_to_nodes = {
        'PRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'CRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'TSNBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    num_queries_to_hyperedges = {
        'PRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'CRW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'TSNBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    H = hypergraph.read_hypergraph(hypergraph_name)
    adaptive_kwargs = _tsnbhorw_defaults(adaptive_kwargs)

    for i in range(num_runs):

        sampling_lst, queried_node, queried_hyperedge = hrw.projected_random_walk(H, max_r)
        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = _calc_num_queries_strict(sampling_lst[:r], 'PRW')
            num_queries_to_nodes['PRW'][r].append(n_q_v)
            num_queries_to_hyperedges['PRW'][r].append(n_q_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.Carletti_random_walk(H, max_r)
        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = _calc_num_queries_strict(sampling_lst[:r], 'CRW')
            num_queries_to_nodes['CRW'][r].append(n_q_v)
            num_queries_to_hyperedges['CRW'][r].append(n_q_e)

        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])
        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = _calc_num_queries_strict(sampling_lst[:r], 'HORW')
            num_queries_to_nodes['HORW'][r].append(n_q_v)
            num_queries_to_hyperedges['HORW'][r].append(n_q_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = _calc_num_queries_strict(sampling_lst[:r], 'NBHORW')
            num_queries_to_nodes['NBHORW'][r].append(n_q_v)
            num_queries_to_hyperedges['NBHORW'][r].append(n_q_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.two_stage_task_adaptive_nbhorw(
            H,
            max_r,
            seed_v,
            seed_m,
            **adaptive_kwargs,
        )
        for r in range(min_r, max_r + 1, 10):
            n_q_v, n_q_e = _calc_num_queries_strict(sampling_lst[:r], 'TSNBHORW')
            num_queries_to_nodes['TSNBHORW'][r].append(n_q_v)
            num_queries_to_hyperedges['TSNBHORW'][r].append(n_q_e)

    for rw in ["PRW", "CRW", "HORW", 'NBHORW', 'TSNBHORW']:
        with open("./results/" + hypergraph_name + "_number_of_queries_to_nodes_" + rw + "_strict.txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(num_queries_to_nodes[rw][r]))]) + "\n")

    for rw in ["PRW", "CRW", "HORW", 'NBHORW', 'TSNBHORW']:
        with open("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_" + rw + "_strict.txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(num_queries_to_hyperedges[rw][r]))]) + "\n")

    return

# Evaluation of average node degree estimator
def sim_2(hypergraph_name: str, min_r:int, max_r: int, num_runs: int):

    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)

    est_lst = {r: [] for r in range(min_r, max_r + 1, 10)}
    est_lst_ = {r: [] for r in range(min_r, max_r + 1, 10)}
    true_val = np.average([len(H.elist[v]) for v in H.V])

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.average_node_degree_estimator(sampling_lst[:r])
            est_lst[r].append(x)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.average_node_degree_estimator(sampling_lst[:r])
            est_lst_[r].append(x)

    with open("./results/" + hypergraph_name + "_average_node_degree_nrmse_horw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE(true_val, est_lst[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_average_node_degree_nrmse_nbhorw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE(true_val, est_lst_[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    return

# Evaluation of node degree distribution estimator
def sim_3(hypergraph_name: str, min_r: int, max_r: int, num_runs: int, adaptive_kwargs: dict = None):

    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    adaptive_kwargs = _tsnbhorw_defaults(adaptive_kwargs)

    est_lst = {r: [] for r in range(min_r, max_r + 1, 10)}
    est_lst_ = {r: [] for r in range(min_r, max_r + 1, 10)}
    est_lst_t = {r: [] for r in range(min_r, max_r + 1, 10)}
    true_dist = H.node_degree_distribution(func='prob')

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.node_degree_dist_estimator(sampling_lst[:r])
            est_lst[r].append(x)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.node_degree_dist_estimator(sampling_lst[:r])
            est_lst_[r].append(x)

        sampling_lst, queried_node, queried_hyperedge = hrw.two_stage_task_adaptive_nbhorw(
            H,
            max_r,
            seed_v,
            seed_m,
            **adaptive_kwargs,
        )
        for r in range(min_r, max_r + 1, 10):
            x = hrw.node_degree_dist_estimator(sampling_lst[:r])
            est_lst_t[r].append(x)

    with open("./results/" + hypergraph_name + "_node_degree_dist_nrmse_horw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE_for_dist(true_dist, est_lst[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_node_degree_dist_nrmse_nbhorw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE_for_dist(true_dist, est_lst_[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_node_degree_dist_nrmse_tsnbhorw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE_for_dist(true_dist, est_lst_t[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    return

# Evaluation of average hyperedge size estimator
def sim_4(hypergraph_name: str, min_r:int, max_r: int, num_runs: int):

    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    est_lst = {r: [] for r in range(min_r, max_r + 1, 10)}
    est_lst_ = {r: [] for r in range(min_r, max_r + 1, 10)}
    true_val = np.average([len(H.E[m]) for m in range(0, H.M)])

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.average_hyperedge_size_estimator(sampling_lst[:r])
            est_lst[r].append(x)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.average_hyperedge_size_estimator(sampling_lst[:r])
            est_lst_[r].append(x)

    with open("./results/" + hypergraph_name + "_average_hyperedge_size_nrmse_horw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE(true_val, est_lst[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_average_hyperedge_size_nrmse_nbhorw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE(true_val, est_lst_[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    return

# Evaluation of hyperedge size distribution estimator
def sim_5(hypergraph_name: str, min_r: int, max_r: int, num_runs: int):

    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    est_lst = {r: [] for r in range(min_r, max_r + 1, 10)}
    est_lst_ = {r: [] for r in range(min_r, max_r + 1, 10)}
    true_dist = H.hyperedge_size_distribution(func='prob')

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.hyperedge_size_dist_estimator(sampling_lst[:r])
            est_lst[r].append(x)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        for r in range(min_r, max_r + 1, 10):
            x = hrw.hyperedge_size_dist_estimator(sampling_lst[:r])
            est_lst_[r].append(x)

    with open("./results/" + hypergraph_name + "_hyperedge_size_dist_nrmse_horw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE_for_dist(true_dist, est_lst[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_hyperedge_size_dist_nrmse_nbhorw.txt", mode='w') as f:
        for r in range(min_r, max_r + 1, 10):
            nrmse = calc_NRMSE_for_dist(true_dist, est_lst_[r])
            f.write(",".join([str(r), str(nrmse)]) + "\n")

    return

# Evaluation of node degree distribution estimator by node degree
def sim_6(hypergraph_name: str, r: int, num_runs: int):

    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)

    true_dist = H.node_degree_distribution(func='prob')
    node_degree_set = set(list(true_dist.keys()))
    est_lst = {k: [] for k in node_degree_set}
    est_lst_ = {k: [] for k in node_degree_set}

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, r, seed_v, seed_m)
        x = hrw.node_degree_dist_estimator(sampling_lst[:r])
        for k in node_degree_set:
            est_lst[k].append(x.get(k, 0.0))

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, r, seed_v, seed_m)
        x = hrw.node_degree_dist_estimator(sampling_lst[:r])
        for k in node_degree_set:
            est_lst_[k].append(x.get(k, 0.0))

    with open("./results/" + hypergraph_name + "_node_degree_dist_by_k_nrmse_horw.txt", mode='w') as f:
        for k in node_degree_set:
            nrmse = calc_NRMSE(true_dist[k], est_lst[k])
            f.write(",".join([str(k), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_node_degree_dist_by_k_nrmse_nbhorw.txt", mode='w') as f:
        for k in node_degree_set:
            nrmse = calc_NRMSE(true_dist[k], est_lst_[k])
            f.write(",".join([str(k), str(nrmse)]) + "\n")

    return

# Evaluation of hyperedge size distribution estimator by hyperedge size
def sim_7(hypergraph_name: str, r: int, num_runs: int):
    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)

    true_dist = H.hyperedge_size_distribution(func='prob')
    hyperedge_size_set = set(list(true_dist.keys()))
    est_lst = {s: [] for s in hyperedge_size_set}
    est_lst_ = {s: [] for s in hyperedge_size_set}

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, r, seed_v, seed_m)
        x = hrw.hyperedge_size_dist_estimator(sampling_lst[:r])
        for s in hyperedge_size_set:
            est_lst[s].append(x.get(s, 0.0))

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, r, seed_v, seed_m)
        x = hrw.hyperedge_size_dist_estimator(sampling_lst[:r])
        for s in hyperedge_size_set:
            est_lst_[s].append(x.get(s, 0.0))

    with open("./results/" + hypergraph_name + "_hyperedge_size_dist_by_s_nrmse_horw.txt", mode='w') as f:
        for s in hyperedge_size_set:
            nrmse = calc_NRMSE(true_dist[s], est_lst[s])
            f.write(",".join([str(s), str(nrmse)]) + "\n")

    with open("./results/" + hypergraph_name + "_hyperedge_size_dist_by_s_nrmse_nbhorw.txt", mode='w') as f:
        for s in hyperedge_size_set:
            nrmse = calc_NRMSE(true_dist[s], est_lst_[s])
            f.write(",".join([str(s), str(nrmse)]) + "\n")

    return

# Evaluation of sample repeated ratio
def sim_8(hypergraph_name: str, min_r:int, max_r: int, num_runs: int, repeat_l: int = 2, adaptive_kwargs: dict = None):
    # repeat_l=2 is more informative for node revisits in the current walk implementation.

    node_sample_repeated_ratio = {
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'TSNBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    hyperedge_sample_repeated_ratio = {
        'HORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'NBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
        'TSNBHORW': {r: [] for r in range(min_r, max_r + 1, 10)},
    }

    H = hypergraph.read_hypergraph(hypergraph_name)
    adaptive_kwargs = _tsnbhorw_defaults(adaptive_kwargs)

    for i in range(num_runs):

        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)

        for r in range(min_r, max_r + 1, 10):
            r_v, r_e = hrw.sample_repeated_ratio(sampling_lst[:r], 'HORW', l=repeat_l)
            node_sample_repeated_ratio['HORW'][r].append(r_v)
            hyperedge_sample_repeated_ratio['HORW'][r].append(r_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)

        for r in range(min_r, max_r + 1, 10):
            r_v, r_e = hrw.sample_repeated_ratio(sampling_lst[:r], 'NBHORW', l=repeat_l)
            node_sample_repeated_ratio['NBHORW'][r].append(r_v)
            hyperedge_sample_repeated_ratio['NBHORW'][r].append(r_e)

        sampling_lst, queried_node, queried_hyperedge = hrw.two_stage_task_adaptive_nbhorw(
            H,
            max_r,
            seed_v,
            seed_m,
            **adaptive_kwargs,
        )

        for r in range(min_r, max_r + 1, 10):
            r_v, r_e = hrw.sample_repeated_ratio(sampling_lst[:r], 'TSNBHORW', l=repeat_l)
            node_sample_repeated_ratio['TSNBHORW'][r].append(r_v)
            hyperedge_sample_repeated_ratio['TSNBHORW'][r].append(r_e)

    for rw in ["HORW", 'NBHORW', 'TSNBHORW']:
        with open("./results/" + hypergraph_name + "_node_sample_repeated_ratio_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(node_sample_repeated_ratio[rw][r]))]) + "\n")

    for rw in ["HORW", 'NBHORW', 'TSNBHORW']:
        with open("./results/" + hypergraph_name + "_hyperedge_sample_repeated_ratio_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(hyperedge_sample_repeated_ratio[rw][r]))]) + "\n")

    return

def _acc_at_k(pred_topk: list, true_topk: list, k: int):
    if k <= 0:
        return 0.0
    return float(len(set(pred_topk) & set(true_topk))) / k

def _f1_at_k(pred_topk: list, true_topk: list):
    pred_set = set(pred_topk)
    true_set = set(true_topk)
    if len(pred_set) == 0 and len(true_set) == 0:
        return 1.0
    if len(pred_set) == 0 or len(true_set) == 0:
        return 0.0
    tp = float(len(pred_set & true_set))
    precision = tp / len(pred_set)
    recall = tp / len(true_set)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)

def _read_series(path: str):
    with open(path, mode='r') as f:
        d = {}
        for line in f.readlines():
            x, y = line.strip().split(",")
            d[int(x)] = float(y)
    return d

def _read_ci_series(path: str):
    with open(path, mode='r') as f:
        d = {}
        for line in f.readlines():
            x, lo, hi = line.strip().split(",")
            d[int(x)] = (float(lo), float(hi))
    return d

def _min_max_normalize(values: dict):
    if len(values) == 0:
        return {}
    xs = list(values.values())
    mn, mx = min(xs), max(xs)
    if mx - mn == 0:
        return {k: 0.0 for k in values}
    return {k: (values[k] - mn) / (mx - mn) for k in values}

def _joint_min_max_normalize(values_a: dict, values_b: dict):
    keys = sorted(list(set(values_a.keys()) & set(values_b.keys())))
    if len(keys) == 0:
        return {}, {}

    all_vals = [values_a[k] for k in keys] + [values_b[k] for k in keys]
    mn, mx = min(all_vals), max(all_vals)
    if mx - mn == 0:
        return ({k: 0.0 for k in keys}, {k: 0.0 for k in keys})

    a_norm = {k: (values_a[k] - mn) / (mx - mn) for k in keys}
    b_norm = {k: (values_b[k] - mn) / (mx - mn) for k in keys}
    return a_norm, b_norm

def _multi_min_max_normalize(*value_dicts):
    if len(value_dicts) == 0:
        return []

    common_keys = sorted(set.intersection(*[set(d.keys()) for d in value_dicts]))
    if len(common_keys) == 0:
        return [{} for _ in value_dicts]

    all_vals = []
    for d in value_dicts:
        all_vals.extend([d[k] for k in common_keys])

    mn, mx = min(all_vals), max(all_vals)
    if mx - mn == 0:
        return [{k: 0.0 for k in common_keys} for _ in value_dicts]

    return [{k: (d[k] - mn) / (mx - mn) for k in common_keys} for d in value_dicts]

def _ci_bounds(xs: list, alpha: float = 0.05):
    if len(xs) == 0:
        return 0.0, 0.0
    lo = float(np.percentile(xs, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(xs, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi

def _bootstrap_mean_diff_ci(xs_a: list, xs_b: list, alpha: float = 0.05, num_boot: int = 300, seed: int = 0):
    if len(xs_a) == 0 or len(xs_b) == 0 or len(xs_a) != len(xs_b):
        return 0.0, 0.0, 0.0
    diffs = np.array([float(b) - float(a) for a, b in zip(xs_a, xs_b)], dtype=float)
    mean_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    boot = []
    n = len(diffs)
    for _ in range(num_boot):
        idx = rng.integers(0, n, size=n)
        boot.append(float(np.mean(diffs[idx])))
    lo = float(np.percentile(boot, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    return mean_diff, lo, hi

def _paired_sign_test_pvalue(xs_a: list, xs_b: list):
    diffs = [float(b) - float(a) for a, b in zip(xs_a, xs_b)]
    n_pos = len([d for d in diffs if d > 0])
    n_neg = len([d for d in diffs if d < 0])
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    p = 0.0
    denom = float(2 ** n)
    for i in range(0, k + 1):
        p += math.comb(n, i) / denom
    return min(1.0, 2.0 * p)

def _std(xs: list):
    if len(xs) <= 1:
        return 0.0
    return float(np.std(np.array(xs, dtype=float), ddof=0))

def _read_paired_significance_summary(path: str):
    if not os.path.exists(path):
        return {
            "count": 0,
            "sig_fraction": 0.0,
            "positive_ci_fraction": 0.0,
            "mean_diff_avg": 0.0,
        }

    count = 0
    n_sig = 0
    n_pos_ci = 0
    mean_diffs = []
    with open(path, mode='r') as f:
        for line in f.readlines():
            line = line.strip()
            if line == "":
                continue
            parts = line.split(",")
            if len(parts) < 5:
                continue
            try:
                mean_diff = float(parts[1])
                ci_lo = float(parts[2])
                ci_hi = float(parts[3])
                p = float(parts[4])
            except ValueError:
                continue
            count += 1
            mean_diffs.append(mean_diff)
            if p < 0.05:
                n_sig += 1
            if ci_lo > 0:
                n_pos_ci += 1

    if count == 0:
        return {
            "count": 0,
            "sig_fraction": 0.0,
            "positive_ci_fraction": 0.0,
            "mean_diff_avg": 0.0,
        }

    return {
        "count": count,
        "sig_fraction": float(n_sig) / count,
        "positive_ci_fraction": float(n_pos_ci) / count,
        "mean_diff_avg": _mean(mean_diffs),
    }

def _write_paired_metric_significance(hypergraph_name: str,
                                      metric_name: str,
                                      metric_data: dict,
                                      left_key: str,
                                      right_key: str,
                                      suffix: str):
    path = "./results/" + hypergraph_name + "_" + metric_name + "_" + suffix + ".txt"
    common_rs = sorted(list(set(metric_data[left_key].keys()) & set(metric_data[right_key].keys())))
    with open(path, mode='w') as f:
        for r in common_rs:
            mean_diff, lo, hi = _bootstrap_mean_diff_ci(metric_data[left_key][r], metric_data[right_key][r])
            pval = _paired_sign_test_pvalue(metric_data[left_key][r], metric_data[right_key][r])
            f.write(",".join([str(r), str(mean_diff), str(lo), str(hi), str(pval)]) + "\n")

def sim_9_vital_node_identification(hypergraph_name: str,
                                    min_r: int,
                                    max_r: int,
                                    num_runs: int,
                                    k: int = 100,
                                    importance_mode: str = 'degree',
                                    edge_weight: str = 'inverse_size',
                                    adaptive_kwargs: dict = None):
    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    true_topk = H.topk_ground_truth(k, mode=importance_mode, edge_weight=edge_weight)
    methods = ['horw', 'nbhorw', 'tsnbhorw']
    adaptive_kwargs = _tsnbhorw_defaults(adaptive_kwargs)
    adaptive_kwargs["importance_mode"] = importance_mode
    adaptive_kwargs["edge_weight"] = edge_weight

    acc = {method: {r: [] for r in range(min_r, max_r + 1, 10)} for method in methods}
    f1 = {method: {r: [] for r in range(min_r, max_r + 1, 10)} for method in methods}
    coverage = {method: {r: [] for r in range(min_r, max_r + 1, 10)} for method in methods}
    topk_samples = {method: {r: [] for r in range(min_r, max_r + 1, 10)} for method in methods}

    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst_h, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        sampling_lst_n, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)
        sampling_lst_t, queried_node, queried_hyperedge = hrw.two_stage_task_adaptive_nbhorw(
            H,
            max_r,
            seed_v,
            seed_m,
            **adaptive_kwargs,
        )

        for r in range(min_r, max_r + 1, 10):
            score_h = hrw.sampled_node_importance(sampling_lst_h[:r], mode=importance_mode, edge_weight=edge_weight)
            score_n = hrw.sampled_node_importance(sampling_lst_n[:r], mode=importance_mode, edge_weight=edge_weight)
            score_t = hrw.sampled_node_importance(sampling_lst_t[:r], mode=importance_mode, edge_weight=edge_weight)
            topk_h = hrw.topk_nodes(score_h, k)
            topk_n = hrw.topk_nodes(score_n, k)
            topk_t = hrw.topk_nodes(score_t, k)

            acc['horw'][r].append(_acc_at_k(topk_h, true_topk, k))
            acc['nbhorw'][r].append(_acc_at_k(topk_n, true_topk, k))
            acc['tsnbhorw'][r].append(_acc_at_k(topk_t, true_topk, k))
            f1['horw'][r].append(_f1_at_k(topk_h, true_topk))
            f1['nbhorw'][r].append(_f1_at_k(topk_n, true_topk))
            f1['tsnbhorw'][r].append(_f1_at_k(topk_t, true_topk))

            node_cov_h, edge_cov_h = hrw.coverage_ratio(sampling_lst_h[:r], H)
            node_cov_n, edge_cov_n = hrw.coverage_ratio(sampling_lst_n[:r], H)
            node_cov_t, edge_cov_t = hrw.coverage_ratio(sampling_lst_t[:r], H)
            coverage['horw'][r].append(0.5 * (node_cov_h + edge_cov_h))
            coverage['nbhorw'][r].append(0.5 * (node_cov_n + edge_cov_n))
            coverage['tsnbhorw'][r].append(0.5 * (node_cov_t + edge_cov_t))

            topk_samples['horw'][r].append(topk_h)
            topk_samples['nbhorw'][r].append(topk_n)
            topk_samples['tsnbhorw'][r].append(topk_t)

    instability = {method: {r: hrw.topk_jaccard_stability(topk_samples[method][r]) for r in range(min_r, max_r + 1, 10)} for method in methods}

    metric_ci = {
        'topk_acc': acc,
        'topk_f1': f1,
        'coverage': coverage,
    }

    for rw in methods:
        with open("./results/" + hypergraph_name + "_topk_acc_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(acc[rw][r]))]) + "\n")
        with open("./results/" + hypergraph_name + "_topk_f1_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(f1[rw][r]))]) + "\n")
        with open("./results/" + hypergraph_name + "_instability_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(instability[rw][r])]) + "\n")
        with open("./results/" + hypergraph_name + "_coverage_" + rw + ".txt", mode='w') as f:
            for r in range(min_r, max_r + 1, 10):
                f.write(",".join([str(r), str(np.average(coverage[rw][r]))]) + "\n")
        for metric_name, metric_data in metric_ci.items():
            with open("./results/" + hypergraph_name + "_" + metric_name + "_" + rw + "_ci.txt", mode='w') as f:
                for r in range(min_r, max_r + 1, 10):
                    lo, hi = _ci_bounds(metric_data[rw][r])
                    f.write(",".join([str(r), str(lo), str(hi)]) + "\n")

    paired_metrics = {
        'topk_acc': acc,
        'topk_f1': f1,
        'coverage': coverage,
    }
    for metric_name, metric_data in paired_metrics.items():
        _write_paired_metric_significance(
            hypergraph_name,
            metric_name,
            metric_data,
            left_key='horw',
            right_key='nbhorw',
            suffix='paired_significance',
        )
        _write_paired_metric_significance(
            hypergraph_name,
            metric_name,
            metric_data,
            left_key='nbhorw',
            right_key='tsnbhorw',
            suffix='paired_significance_nb_vs_ts',
        )
        _write_paired_metric_significance(
            hypergraph_name,
            metric_name,
            metric_data,
            left_key='horw',
            right_key='tsnbhorw',
            suffix='paired_significance_ho_vs_ts',
        )

    return

def sim_10_composite_phi(hypergraph_name: str,
                         min_r: int,
                         max_r: int,
                         alpha: float = 1.0,
                         beta: float = 1.0,
                         gamma: float = 1.0,
                         nrmse_metric: str = 'node_degree_dist'):
    nrmse_path = {
        'node_degree_dist': (
            "./results/" + hypergraph_name + "_node_degree_dist_nrmse_horw.txt",
            "./results/" + hypergraph_name + "_node_degree_dist_nrmse_nbhorw.txt",
            "./results/" + hypergraph_name + "_node_degree_dist_nrmse_tsnbhorw.txt",
        ),
        'hyperedge_size_dist': (
            "./results/" + hypergraph_name + "_hyperedge_size_dist_nrmse_horw.txt",
            "./results/" + hypergraph_name + "_hyperedge_size_dist_nrmse_nbhorw.txt",
            None,
        ),
        'average_node_degree': (
            "./results/" + hypergraph_name + "_average_node_degree_nrmse_horw.txt",
            "./results/" + hypergraph_name + "_average_node_degree_nrmse_nbhorw.txt",
            None,
        ),
        'average_hyperedge_size': (
            "./results/" + hypergraph_name + "_average_hyperedge_size_nrmse_horw.txt",
            "./results/" + hypergraph_name + "_average_hyperedge_size_nrmse_nbhorw.txt",
            None,
        ),
    }

    if nrmse_metric not in nrmse_path:
        raise ValueError("ERROR: given nrmse_metric is not supported.")

    acc_h = _read_series("./results/" + hypergraph_name + "_topk_acc_horw.txt")
    acc_n = _read_series("./results/" + hypergraph_name + "_topk_acc_nbhorw.txt")
    acc_t = _read_series("./results/" + hypergraph_name + "_topk_acc_tsnbhorw.txt")
    instab_h = _read_series("./results/" + hypergraph_name + "_instability_horw.txt")
    instab_n = _read_series("./results/" + hypergraph_name + "_instability_nbhorw.txt")
    instab_t = _read_series("./results/" + hypergraph_name + "_instability_tsnbhorw.txt")
    nrmse_h = _read_series(nrmse_path[nrmse_metric][0])
    nrmse_n = _read_series(nrmse_path[nrmse_metric][1])
    nrmse_t_path = nrmse_path[nrmse_metric][2]
    if nrmse_t_path is None or (not os.path.isfile(nrmse_t_path)):
        raise ValueError("ERROR: tsnbhorw NRMSE file is not available for the requested nrmse_metric.")
    nrmse_t = _read_series(nrmse_t_path)

    rs = [
        r for r in range(min_r, max_r + 1, 10)
        if r in acc_h and r in acc_n and r in acc_t
        and r in instab_h and r in instab_n and r in instab_t
        and r in nrmse_h and r in nrmse_n and r in nrmse_t
    ]
    if len(rs) == 0:
        raise ValueError("ERROR: no overlapping r values found. Run sim_9 first and ensure NRMSE files exist.")

    acc_h_n, acc_n_n, acc_t_n = _multi_min_max_normalize(
        {r: acc_h[r] for r in rs},
        {r: acc_n[r] for r in rs},
        {r: acc_t[r] for r in rs},
    )
    nrmse_h_n, nrmse_n_n, nrmse_t_n = _multi_min_max_normalize(
        {r: nrmse_h[r] for r in rs},
        {r: nrmse_n[r] for r in rs},
        {r: nrmse_t[r] for r in rs},
    )
    instab_h_n, instab_n_n, instab_t_n = _multi_min_max_normalize(
        {r: instab_h[r] for r in rs},
        {r: instab_n[r] for r in rs},
        {r: instab_t[r] for r in rs},
    )

    phi_h = {r: alpha * acc_h_n[r] - beta * nrmse_h_n[r] - gamma * instab_h_n[r] for r in rs}
    phi_n = {r: alpha * acc_n_n[r] - beta * nrmse_n_n[r] - gamma * instab_n_n[r] for r in rs}
    phi_t = {r: alpha * acc_t_n[r] - beta * nrmse_t_n[r] - gamma * instab_t_n[r] for r in rs}

    with open("./results/" + hypergraph_name + "_phi_horw.txt", mode='w') as f:
        for r in rs:
            f.write(",".join([str(r), str(phi_h[r])]) + "\n")

    with open("./results/" + hypergraph_name + "_phi_nbhorw.txt", mode='w') as f:
        for r in rs:
            f.write(",".join([str(r), str(phi_n[r])]) + "\n")

    with open("./results/" + hypergraph_name + "_phi_tsnbhorw.txt", mode='w') as f:
        for r in rs:
            f.write(",".join([str(r), str(phi_t[r])]) + "\n")

    return

def sim_11_dynamic_vital_node_identification(hypergraph_name: str,
                                             budgets: list,
                                             num_runs: int,
                                             k: int = 100,
                                             diffusion_beta: float = 0.1,
                                             diffusion_steps: int = 3,
                                             diffusion_mc: int = 8,
                                             candidate_size: int = 300):
    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    budgets = sorted(list(set([int(r) for r in budgets if int(r) > 0])))
    if len(budgets) == 0:
        raise ValueError("ERROR: budgets must contain at least one positive integer.")

    true_topk = H.topk_ground_truth(
        k,
        mode='diffusion',
        diffusion_beta=diffusion_beta,
        diffusion_steps=diffusion_steps,
        diffusion_mc=diffusion_mc,
        candidate_size=candidate_size,
        seed=0,
    )

    acc = {'horw': {r: [] for r in budgets}, 'nbhorw': {r: [] for r in budgets}}
    f1 = {'horw': {r: [] for r in budgets}, 'nbhorw': {r: [] for r in budgets}}
    coverage = {'horw': {r: [] for r in budgets}, 'nbhorw': {r: [] for r in budgets}}
    topk_samples = {'horw': {r: [] for r in budgets}, 'nbhorw': {r: [] for r in budgets}}

    max_r = max(budgets)
    for i in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])

        sampling_lst_h, queried_node, queried_hyperedge = hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)
        sampling_lst_n, queried_node, queried_hyperedge = hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)

        for r in budgets:
            score_h = hrw.sampled_node_importance(
                sampling_lst_h[:r],
                mode='diffusion',
                diffusion_beta=diffusion_beta,
                diffusion_steps=diffusion_steps,
                diffusion_mc=diffusion_mc,
                seed=i,
            )
            score_n = hrw.sampled_node_importance(
                sampling_lst_n[:r],
                mode='diffusion',
                diffusion_beta=diffusion_beta,
                diffusion_steps=diffusion_steps,
                diffusion_mc=diffusion_mc,
                seed=i,
            )
            topk_h = hrw.topk_nodes(score_h, k)
            topk_n = hrw.topk_nodes(score_n, k)

            acc['horw'][r].append(_acc_at_k(topk_h, true_topk, k))
            acc['nbhorw'][r].append(_acc_at_k(topk_n, true_topk, k))
            f1['horw'][r].append(_f1_at_k(topk_h, true_topk))
            f1['nbhorw'][r].append(_f1_at_k(topk_n, true_topk))

            node_cov_h, edge_cov_h = hrw.coverage_ratio(sampling_lst_h[:r], H)
            node_cov_n, edge_cov_n = hrw.coverage_ratio(sampling_lst_n[:r], H)
            coverage['horw'][r].append(0.5 * (node_cov_h + edge_cov_h))
            coverage['nbhorw'][r].append(0.5 * (node_cov_n + edge_cov_n))

            topk_samples['horw'][r].append(topk_h)
            topk_samples['nbhorw'][r].append(topk_n)

    instability = {
        'horw': {r: hrw.topk_jaccard_stability(topk_samples['horw'][r]) for r in budgets},
        'nbhorw': {r: hrw.topk_jaccard_stability(topk_samples['nbhorw'][r]) for r in budgets},
    }
    metric_ci = {'dynamic_topk_acc': acc, 'dynamic_topk_f1': f1, 'dynamic_coverage': coverage}

    for rw in ['horw', 'nbhorw']:
        with open("./results/" + hypergraph_name + "_dynamic_topk_acc_" + rw + ".txt", mode='w') as f:
            for r in budgets:
                f.write(",".join([str(r), str(np.average(acc[rw][r]))]) + "\n")
        with open("./results/" + hypergraph_name + "_dynamic_topk_f1_" + rw + ".txt", mode='w') as f:
            for r in budgets:
                f.write(",".join([str(r), str(np.average(f1[rw][r]))]) + "\n")
        with open("./results/" + hypergraph_name + "_dynamic_instability_" + rw + ".txt", mode='w') as f:
            for r in budgets:
                f.write(",".join([str(r), str(instability[rw][r])]) + "\n")
        with open("./results/" + hypergraph_name + "_dynamic_coverage_" + rw + ".txt", mode='w') as f:
            for r in budgets:
                f.write(",".join([str(r), str(np.average(coverage[rw][r]))]) + "\n")
        for metric_name, metric_data in metric_ci.items():
            with open("./results/" + hypergraph_name + "_" + metric_name + "_" + rw + "_ci.txt", mode='w') as f:
                for r in budgets:
                    lo, hi = _ci_bounds(metric_data[rw][r])
                    f.write(",".join([str(r), str(lo), str(hi)]) + "\n")

    for metric_name, metric_data in metric_ci.items():
        with open("./results/" + hypergraph_name + "_" + metric_name + "_paired_significance.txt", mode='w') as f:
            for r in budgets:
                mean_diff, lo, hi = _bootstrap_mean_diff_ci(metric_data['horw'][r], metric_data['nbhorw'][r])
                pval = _paired_sign_test_pvalue(metric_data['horw'][r], metric_data['nbhorw'][r])
                f.write(",".join([str(r), str(mean_diff), str(lo), str(hi), str(pval)]) + "\n")

    return

def _ensure_nrmse_metric(hypergraph_name: str, min_r: int, max_r: int, num_runs: int, nrmse_metric: str, adaptive_kwargs: dict = None):
    if nrmse_metric == 'node_degree_dist':
        sim_3(hypergraph_name, min_r, max_r, num_runs, adaptive_kwargs=adaptive_kwargs)
    elif nrmse_metric == 'hyperedge_size_dist':
        sim_5(hypergraph_name, min_r, max_r, num_runs)
    elif nrmse_metric == 'average_node_degree':
        sim_2(hypergraph_name, min_r, max_r, num_runs)
    elif nrmse_metric == 'average_hyperedge_size':
        sim_4(hypergraph_name, min_r, max_r, num_runs)
    else:
        raise ValueError("ERROR: given nrmse_metric is not supported.")
    return

def run_mainline_pipeline(hypergraph_name: str,
                          min_r: int,
                          max_r: int,
                          num_runs: int,
                          k: int = 100,
                          importance_mode: str = 'degree',
                          edge_weight: str = 'inverse_size',
                          alpha: float = 1.0,
                          beta: float = 1.0,
                          gamma: float = 1.0,
                          nrmse_metric: str = 'node_degree_dist',
                          repeat_l: int = 2,
                          adaptive_kwargs: dict = None):
    # Mainline pipeline for the core paper story:
    # nominal query cost, strict unique-exposure cost, repeat ratio,
    # vital-node metrics, and composite phi.
    sim_1(hypergraph_name, min_r, max_r, num_runs, adaptive_kwargs=adaptive_kwargs)
    sim_1_strict(hypergraph_name, min_r, max_r, num_runs, adaptive_kwargs=adaptive_kwargs)
    sim_8(hypergraph_name, min_r, max_r, num_runs, repeat_l=repeat_l, adaptive_kwargs=adaptive_kwargs)
    sim_9_vital_node_identification(
        hypergraph_name,
        min_r,
        max_r,
        num_runs,
        k=k,
        importance_mode=importance_mode,
        edge_weight=edge_weight,
        adaptive_kwargs=adaptive_kwargs,
    )
    _ensure_nrmse_metric(hypergraph_name, min_r, max_r, num_runs, nrmse_metric, adaptive_kwargs=adaptive_kwargs)
    sim_10_composite_phi(
        hypergraph_name,
        min_r,
        max_r,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        nrmse_metric=nrmse_metric
    )
    return

def run_tsnbhorw_configured_experiment(hypergraph_name: str,
                                       min_r: int = 100,
                                       max_r: int = 1000,
                                       num_runs: int = 30,
                                       k: int = 100,
                                       importance_mode: str = 'degree',
                                       edge_weight: str = 'inverse_size',
                                       alpha: float = 1.0,
                                       beta: float = 1.0,
                                       gamma: float = 1.0,
                                       nrmse_metric: str = 'node_degree_dist',
                                       repeat_l: int = 2,
                                       adaptive_kwargs: dict = None,
                                       tag: str = None):
    adaptive_kwargs = _tsnbhorw_defaults(adaptive_kwargs)
    run_mainline_pipeline(
        hypergraph_name,
        min_r,
        max_r,
        num_runs,
        k=k,
        importance_mode=importance_mode,
        edge_weight=edge_weight,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        nrmse_metric=nrmse_metric,
        repeat_l=repeat_l,
        adaptive_kwargs=adaptive_kwargs,
    )
    export_mainline_summary(hypergraph_name, min_r, max_r)

    if tag is None:
        tag = (
            f"tsnb_stage{adaptive_kwargs['stage_ratio']}_"
            f"enw{adaptive_kwargs['explore_novelty_weight']}_"
            f"xnw{adaptive_kwargs['exploit_novelty_weight']}_"
            f"ib{adaptive_kwargs['importance_balance']}_"
            f"fb{adaptive_kwargs['frontier_balance']}_"
            f"k{k}_runs{num_runs}"
        )
    _snapshot_outputs(hypergraph_name, tag)
    return

def run_tsnbhorw_parameter_sweep(hypergraph_name: str,
                                 adaptive_grid: list,
                                 min_r: int = 100,
                                 max_r: int = 1000,
                                 num_runs: int = 20,
                                 k: int = 100,
                                 importance_mode: str = 'degree',
                                 edge_weight: str = 'inverse_size',
                                 alpha: float = 1.0,
                                 beta: float = 1.0,
                                 gamma: float = 1.0,
                                 nrmse_metric: str = 'node_degree_dist',
                                 repeat_l: int = 2,
                                 tag_prefix: str = "tsnb_sweep"):
    rows_out = []

    for idx, adaptive_kwargs in enumerate(adaptive_grid, start=1):
        adaptive_kwargs = _tsnbhorw_defaults(adaptive_kwargs)
        tag = (
            f"{tag_prefix}_{idx}_"
            f"sr{adaptive_kwargs['stage_ratio']}_"
            f"enw{adaptive_kwargs['explore_novelty_weight']}_"
            f"xnw{adaptive_kwargs['exploit_novelty_weight']}_"
            f"ib{adaptive_kwargs['importance_balance']}_"
            f"fb{adaptive_kwargs['frontier_balance']}"
        )
        run_tsnbhorw_configured_experiment(
            hypergraph_name,
            min_r=min_r,
            max_r=max_r,
            num_runs=num_runs,
            k=k,
            importance_mode=importance_mode,
            edge_weight=edge_weight,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            nrmse_metric=nrmse_metric,
            repeat_l=repeat_l,
            adaptive_kwargs=adaptive_kwargs,
            tag=tag,
        )

        summary_path = "./results/" + hypergraph_name + "_mainline_summary.csv"
        rows = _read_mainline_summary_csv(summary_path)
        if len(rows) == 0:
            continue

        acc_nb = _overall_advantage_stats(rows, "acc_nbhorw", "acc_tsnbhorw", True)
        cov_nb = _overall_advantage_stats(rows, "coverage_nbhorw", "coverage_tsnbhorw", True)
        instab_nb = _overall_advantage_stats(rows, "instability_nbhorw", "instability_tsnbhorw", False)
        phi_nb = _overall_advantage_stats(rows, "phi_nbhorw", "phi_tsnbhorw", True)
        strict_nb = _overall_advantage_stats(
            rows,
            "query_hyperedges_nbhorw_strict",
            "query_hyperedges_tsnbhorw_strict",
            False,
        )

        last = rows[-1]
        row = {
            "config_id": idx,
            "stage_ratio": adaptive_kwargs["stage_ratio"],
            "explore_novelty_weight": adaptive_kwargs["explore_novelty_weight"],
            "exploit_novelty_weight": adaptive_kwargs["exploit_novelty_weight"],
            "importance_balance": adaptive_kwargs["importance_balance"],
            "frontier_balance": adaptive_kwargs["frontier_balance"],
            "mean_acc_ts": _mean([r["acc_tsnbhorw"] for r in rows]),
            "mean_acc_nb": _mean([r["acc_nbhorw"] for r in rows]),
            "mean_cov_ts": _mean([r["coverage_tsnbhorw"] for r in rows]),
            "mean_cov_nb": _mean([r["coverage_nbhorw"] for r in rows]),
            "mean_instab_ts": _mean([r["instability_tsnbhorw"] for r in rows]),
            "mean_instab_nb": _mean([r["instability_nbhorw"] for r in rows]),
            "mean_phi_ts": _mean([r["phi_tsnbhorw"] for r in rows]),
            "mean_phi_nb": _mean([r["phi_nbhorw"] for r in rows]),
            "mean_strict_ts": _mean([r["query_hyperedges_tsnbhorw_strict"] for r in rows]),
            "mean_strict_nb": _mean([r["query_hyperedges_nbhorw_strict"] for r in rows]),
            "acc_vs_nb_win_budgets": acc_nb["wins"],
            "coverage_vs_nb_win_budgets": cov_nb["wins"],
            "instability_vs_nb_win_budgets": instab_nb["wins"],
            "phi_vs_nb_win_budgets": phi_nb["wins"],
            "strict_vs_nb_win_budgets": strict_nb["wins"],
            "end_acc_ts": last["acc_tsnbhorw"],
            "end_acc_nb": last["acc_nbhorw"],
            "end_cov_ts": last["coverage_tsnbhorw"],
            "end_cov_nb": last["coverage_nbhorw"],
            "end_instab_ts": last["instability_tsnbhorw"],
            "end_instab_nb": last["instability_nbhorw"],
            "end_phi_ts": last["phi_tsnbhorw"],
            "end_phi_nb": last["phi_nbhorw"],
            "tag": tag,
        }
        rows_out.append(row)

    rows_out = sorted(
        rows_out,
        key=lambda x: (
            x["mean_phi_ts"] - x["mean_phi_nb"],
            x["mean_acc_ts"] - x["mean_acc_nb"],
            x["coverage_vs_nb_win_budgets"],
            x["instability_vs_nb_win_budgets"],
        ),
        reverse=True,
    )

    csv_path = "./results/" + hypergraph_name + f"_{tag_prefix}_summary.csv"
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank",
            "config_id",
            "stage_ratio",
            "explore_novelty_weight",
            "exploit_novelty_weight",
            "importance_balance",
            "frontier_balance",
            "mean_acc_ts", "mean_acc_nb",
            "mean_cov_ts", "mean_cov_nb",
            "mean_instab_ts", "mean_instab_nb",
            "mean_phi_ts", "mean_phi_nb",
            "mean_strict_ts", "mean_strict_nb",
            "acc_vs_nb_win_budgets",
            "coverage_vs_nb_win_budgets",
            "instability_vs_nb_win_budgets",
            "phi_vs_nb_win_budgets",
            "strict_vs_nb_win_budgets",
            "end_acc_ts", "end_acc_nb",
            "end_cov_ts", "end_cov_nb",
            "end_instab_ts", "end_instab_nb",
            "end_phi_ts", "end_phi_nb",
            "tag",
        ])
        for rank, row in enumerate(rows_out, start=1):
            writer.writerow([
                rank,
                row["config_id"],
                row["stage_ratio"],
                row["explore_novelty_weight"],
                row["exploit_novelty_weight"],
                row["importance_balance"],
                row["frontier_balance"],
                row["mean_acc_ts"], row["mean_acc_nb"],
                row["mean_cov_ts"], row["mean_cov_nb"],
                row["mean_instab_ts"], row["mean_instab_nb"],
                row["mean_phi_ts"], row["mean_phi_nb"],
                row["mean_strict_ts"], row["mean_strict_nb"],
                row["acc_vs_nb_win_budgets"],
                row["coverage_vs_nb_win_budgets"],
                row["instability_vs_nb_win_budgets"],
                row["phi_vs_nb_win_budgets"],
                row["strict_vs_nb_win_budgets"],
                row["end_acc_ts"], row["end_acc_nb"],
                row["end_cov_ts"], row["end_cov_nb"],
                row["end_instab_ts"], row["end_instab_nb"],
                row["end_phi_ts"], row["end_phi_nb"],
                row["tag"],
            ])
    return rows_out

def export_mainline_summary(hypergraph_name: str, min_r: int, max_r: int):
    rs = list(range(min_r, max_r + 1, 10))

    acc_h = _read_series("./results/" + hypergraph_name + "_topk_acc_horw.txt")
    acc_n = _read_series("./results/" + hypergraph_name + "_topk_acc_nbhorw.txt")
    acc_t = _read_series("./results/" + hypergraph_name + "_topk_acc_tsnbhorw.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_acc_tsnbhorw.txt") else {}
    acc_h_ci = _read_ci_series("./results/" + hypergraph_name + "_topk_acc_horw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_acc_horw_ci.txt") else {}
    acc_n_ci = _read_ci_series("./results/" + hypergraph_name + "_topk_acc_nbhorw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_acc_nbhorw_ci.txt") else {}
    acc_t_ci = _read_ci_series("./results/" + hypergraph_name + "_topk_acc_tsnbhorw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_acc_tsnbhorw_ci.txt") else {}
    f1_h = _read_series("./results/" + hypergraph_name + "_topk_f1_horw.txt")
    f1_n = _read_series("./results/" + hypergraph_name + "_topk_f1_nbhorw.txt")
    f1_t = _read_series("./results/" + hypergraph_name + "_topk_f1_tsnbhorw.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_f1_tsnbhorw.txt") else {}
    f1_h_ci = _read_ci_series("./results/" + hypergraph_name + "_topk_f1_horw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_f1_horw_ci.txt") else {}
    f1_n_ci = _read_ci_series("./results/" + hypergraph_name + "_topk_f1_nbhorw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_f1_nbhorw_ci.txt") else {}
    f1_t_ci = _read_ci_series("./results/" + hypergraph_name + "_topk_f1_tsnbhorw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_topk_f1_tsnbhorw_ci.txt") else {}
    instab_h = _read_series("./results/" + hypergraph_name + "_instability_horw.txt")
    instab_n = _read_series("./results/" + hypergraph_name + "_instability_nbhorw.txt")
    instab_t = _read_series("./results/" + hypergraph_name + "_instability_tsnbhorw.txt") if os.path.isfile("./results/" + hypergraph_name + "_instability_tsnbhorw.txt") else {}
    cov_h = _read_series("./results/" + hypergraph_name + "_coverage_horw.txt")
    cov_n = _read_series("./results/" + hypergraph_name + "_coverage_nbhorw.txt")
    cov_t = _read_series("./results/" + hypergraph_name + "_coverage_tsnbhorw.txt") if os.path.isfile("./results/" + hypergraph_name + "_coverage_tsnbhorw.txt") else {}
    cov_h_ci = _read_ci_series("./results/" + hypergraph_name + "_coverage_horw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_coverage_horw_ci.txt") else {}
    cov_n_ci = _read_ci_series("./results/" + hypergraph_name + "_coverage_nbhorw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_coverage_nbhorw_ci.txt") else {}
    cov_t_ci = _read_ci_series("./results/" + hypergraph_name + "_coverage_tsnbhorw_ci.txt") if os.path.isfile("./results/" + hypergraph_name + "_coverage_tsnbhorw_ci.txt") else {}
    phi_h = _read_series("./results/" + hypergraph_name + "_phi_horw.txt")
    phi_n = _read_series("./results/" + hypergraph_name + "_phi_nbhorw.txt")
    phi_t = _read_series("./results/" + hypergraph_name + "_phi_tsnbhorw.txt") if os.path.isfile("./results/" + hypergraph_name + "_phi_tsnbhorw.txt") else {}
    qn_h_nom = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_nodes_HORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_nodes_HORW.txt") else {}
    qn_n_nom = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_nodes_NBHORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_nodes_NBHORW.txt") else {}
    qn_t_nom = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_nodes_TSNBHORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_nodes_TSNBHORW.txt") else {}
    qe_h_nom = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_HORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_HORW.txt") else {}
    qe_n_nom = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_NBHORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_NBHORW.txt") else {}
    qe_t_nom = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_TSNBHORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_TSNBHORW.txt") else {}
    qn_h = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_nodes_HORW_strict.txt")
    qn_n = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_nodes_NBHORW_strict.txt")
    qn_t = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_nodes_TSNBHORW_strict.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_nodes_TSNBHORW_strict.txt") else {}
    qe_h = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_HORW_strict.txt")
    qe_n = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_NBHORW_strict.txt")
    qe_t = _read_series("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_TSNBHORW_strict.txt") if os.path.isfile("./results/" + hypergraph_name + "_number_of_queries_to_hyperedges_TSNBHORW_strict.txt") else {}
    repn_h = _read_series("./results/" + hypergraph_name + "_node_sample_repeated_ratio_HORW.txt")
    repn_n = _read_series("./results/" + hypergraph_name + "_node_sample_repeated_ratio_NBHORW.txt")
    repn_t = _read_series("./results/" + hypergraph_name + "_node_sample_repeated_ratio_TSNBHORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_node_sample_repeated_ratio_TSNBHORW.txt") else {}
    repe_h = _read_series("./results/" + hypergraph_name + "_hyperedge_sample_repeated_ratio_HORW.txt")
    repe_n = _read_series("./results/" + hypergraph_name + "_hyperedge_sample_repeated_ratio_NBHORW.txt")
    repe_t = _read_series("./results/" + hypergraph_name + "_hyperedge_sample_repeated_ratio_TSNBHORW.txt") if os.path.isfile("./results/" + hypergraph_name + "_hyperedge_sample_repeated_ratio_TSNBHORW.txt") else {}

    out_path = "./results/" + hypergraph_name + "_mainline_summary.csv"
    header = ",".join([
        "r",
        "acc_horw", "acc_nbhorw",
        "acc_tsnbhorw",
        "acc_horw_ci_low", "acc_horw_ci_high",
        "acc_nbhorw_ci_low", "acc_nbhorw_ci_high",
        "acc_tsnbhorw_ci_low", "acc_tsnbhorw_ci_high",
        "f1_horw", "f1_nbhorw",
        "f1_tsnbhorw",
        "f1_horw_ci_low", "f1_horw_ci_high",
        "f1_nbhorw_ci_low", "f1_nbhorw_ci_high",
        "f1_tsnbhorw_ci_low", "f1_tsnbhorw_ci_high",
        "instability_horw", "instability_nbhorw",
        "instability_tsnbhorw",
        "coverage_horw", "coverage_nbhorw",
        "coverage_tsnbhorw",
        "coverage_horw_ci_low", "coverage_horw_ci_high",
        "coverage_nbhorw_ci_low", "coverage_nbhorw_ci_high",
        "coverage_tsnbhorw_ci_low", "coverage_tsnbhorw_ci_high",
        "phi_horw", "phi_nbhorw",
        "phi_tsnbhorw",
        "query_nodes_horw_nominal", "query_nodes_nbhorw_nominal",
        "query_nodes_tsnbhorw_nominal",
        "query_hyperedges_horw_nominal", "query_hyperedges_nbhorw_nominal",
        "query_hyperedges_tsnbhorw_nominal",
        "query_nodes_horw_strict", "query_nodes_nbhorw_strict",
        "query_nodes_tsnbhorw_strict",
        "query_hyperedges_horw_strict", "query_hyperedges_nbhorw_strict",
        "query_hyperedges_tsnbhorw_strict",
        "node_repeat_horw", "node_repeat_nbhorw",
        "node_repeat_tsnbhorw",
        "hyperedge_repeat_horw", "hyperedge_repeat_nbhorw",
        "hyperedge_repeat_tsnbhorw"
    ])

    with open(out_path, mode='w') as f:
        f.write(header + "\n")
        for r in rs:
            row = [
                r,
                acc_h.get(r, ""), acc_n.get(r, ""), acc_t.get(r, ""),
                acc_h_ci.get(r, ("", ""))[0], acc_h_ci.get(r, ("", ""))[1],
                acc_n_ci.get(r, ("", ""))[0], acc_n_ci.get(r, ("", ""))[1],
                acc_t_ci.get(r, ("", ""))[0], acc_t_ci.get(r, ("", ""))[1],
                f1_h.get(r, ""), f1_n.get(r, ""), f1_t.get(r, ""),
                f1_h_ci.get(r, ("", ""))[0], f1_h_ci.get(r, ("", ""))[1],
                f1_n_ci.get(r, ("", ""))[0], f1_n_ci.get(r, ("", ""))[1],
                f1_t_ci.get(r, ("", ""))[0], f1_t_ci.get(r, ("", ""))[1],
                instab_h.get(r, ""), instab_n.get(r, ""), instab_t.get(r, ""),
                cov_h.get(r, ""), cov_n.get(r, ""), cov_t.get(r, ""),
                cov_h_ci.get(r, ("", ""))[0], cov_h_ci.get(r, ("", ""))[1],
                cov_n_ci.get(r, ("", ""))[0], cov_n_ci.get(r, ("", ""))[1],
                cov_t_ci.get(r, ("", ""))[0], cov_t_ci.get(r, ("", ""))[1],
                phi_h.get(r, ""), phi_n.get(r, ""), phi_t.get(r, ""),
                qn_h_nom.get(r, ""), qn_n_nom.get(r, ""), qn_t_nom.get(r, ""),
                qe_h_nom.get(r, ""), qe_n_nom.get(r, ""), qe_t_nom.get(r, ""),
                qn_h.get(r, ""), qn_n.get(r, ""), qn_t.get(r, ""),
                qe_h.get(r, ""), qe_n.get(r, ""), qe_t.get(r, ""),
                repn_h.get(r, ""), repn_n.get(r, ""), repn_t.get(r, ""),
                repe_h.get(r, ""), repe_n.get(r, ""), repe_t.get(r, ""),
            ]
            f.write(",".join([str(x) for x in row]) + "\n")

    return

def _safe_tag(s: str):
    return str(s).replace(".", "p").replace("-", "m").replace(" ", "_")

def _snapshot_outputs(hypergraph_name: str, tag: str):
    base = "./results/"
    tag = _safe_tag(tag)
    files = [
        f"{hypergraph_name}_topk_acc_horw.txt",
        f"{hypergraph_name}_topk_acc_nbhorw.txt",
        f"{hypergraph_name}_topk_acc_tsnbhorw.txt",
        f"{hypergraph_name}_topk_acc_horw_ci.txt",
        f"{hypergraph_name}_topk_acc_nbhorw_ci.txt",
        f"{hypergraph_name}_topk_acc_tsnbhorw_ci.txt",
        f"{hypergraph_name}_topk_f1_horw.txt",
        f"{hypergraph_name}_topk_f1_nbhorw.txt",
        f"{hypergraph_name}_topk_f1_tsnbhorw.txt",
        f"{hypergraph_name}_topk_f1_horw_ci.txt",
        f"{hypergraph_name}_topk_f1_nbhorw_ci.txt",
        f"{hypergraph_name}_topk_f1_tsnbhorw_ci.txt",
        f"{hypergraph_name}_instability_horw.txt",
        f"{hypergraph_name}_instability_nbhorw.txt",
        f"{hypergraph_name}_instability_tsnbhorw.txt",
        f"{hypergraph_name}_coverage_horw.txt",
        f"{hypergraph_name}_coverage_nbhorw.txt",
        f"{hypergraph_name}_coverage_tsnbhorw.txt",
        f"{hypergraph_name}_coverage_horw_ci.txt",
        f"{hypergraph_name}_coverage_nbhorw_ci.txt",
        f"{hypergraph_name}_coverage_tsnbhorw_ci.txt",
        f"{hypergraph_name}_topk_acc_paired_significance.txt",
        f"{hypergraph_name}_topk_f1_paired_significance.txt",
        f"{hypergraph_name}_coverage_paired_significance.txt",
        f"{hypergraph_name}_topk_acc_paired_significance_nb_vs_ts.txt",
        f"{hypergraph_name}_topk_f1_paired_significance_nb_vs_ts.txt",
        f"{hypergraph_name}_coverage_paired_significance_nb_vs_ts.txt",
        f"{hypergraph_name}_topk_acc_paired_significance_ho_vs_ts.txt",
        f"{hypergraph_name}_topk_f1_paired_significance_ho_vs_ts.txt",
        f"{hypergraph_name}_coverage_paired_significance_ho_vs_ts.txt",
        f"{hypergraph_name}_phi_horw.txt",
        f"{hypergraph_name}_phi_nbhorw.txt",
        f"{hypergraph_name}_phi_tsnbhorw.txt",
        f"{hypergraph_name}_number_of_queries_to_nodes_TSNBHORW.txt",
        f"{hypergraph_name}_number_of_queries_to_hyperedges_TSNBHORW.txt",
        f"{hypergraph_name}_number_of_queries_to_nodes_TSNBHORW_strict.txt",
        f"{hypergraph_name}_number_of_queries_to_hyperedges_TSNBHORW_strict.txt",
        f"{hypergraph_name}_node_sample_repeated_ratio_TSNBHORW.txt",
        f"{hypergraph_name}_hyperedge_sample_repeated_ratio_TSNBHORW.txt",
        f"{hypergraph_name}_mainline_summary.csv",
        f"{hypergraph_name}_dynamic_topk_acc_horw.txt",
        f"{hypergraph_name}_dynamic_topk_acc_nbhorw.txt",
        f"{hypergraph_name}_dynamic_topk_acc_horw_ci.txt",
        f"{hypergraph_name}_dynamic_topk_acc_nbhorw_ci.txt",
        f"{hypergraph_name}_dynamic_topk_f1_horw.txt",
        f"{hypergraph_name}_dynamic_topk_f1_nbhorw.txt",
        f"{hypergraph_name}_dynamic_topk_f1_horw_ci.txt",
        f"{hypergraph_name}_dynamic_topk_f1_nbhorw_ci.txt",
        f"{hypergraph_name}_dynamic_instability_horw.txt",
        f"{hypergraph_name}_dynamic_instability_nbhorw.txt",
        f"{hypergraph_name}_dynamic_coverage_horw.txt",
        f"{hypergraph_name}_dynamic_coverage_nbhorw.txt",
        f"{hypergraph_name}_dynamic_coverage_horw_ci.txt",
        f"{hypergraph_name}_dynamic_coverage_nbhorw_ci.txt",
        f"{hypergraph_name}_dynamic_topk_acc_paired_significance.txt",
        f"{hypergraph_name}_dynamic_topk_f1_paired_significance.txt",
        f"{hypergraph_name}_dynamic_coverage_paired_significance.txt",
    ]
    for fn in files:
        src = base + fn
        if os.path.isfile(src):
            dst = base + fn.replace(".txt", f"_{tag}.txt").replace(".csv", f"_{tag}.csv")
            shutil.copyfile(src, dst)

def _read_mainline_summary_csv(path: str):
    rows = []
    with open(path, mode='r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {}
            for k, v in row.items():
                if v == "":
                    parsed[k] = None
                elif k == "r":
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows

def _mean(xs: list):
    if len(xs) == 0:
        return 0.0
    return float(np.average(xs))

def submission_tsnbhorw_defaults():
    return {
        "stage_ratio": 0.3,
        "explore_novelty_weight": 0.8,
        "exploit_novelty_weight": 0.3,
        "importance_balance": 0.6,
        "frontier_balance": 0.9,
        "importance_mode": "degree",
        "edge_weight": "inverse_size",
    }

def _trapezoid_auc(xs: list, ys: list):
    if len(xs) <= 1 or len(xs) != len(ys):
        return 0.0
    area = 0.0
    for i in range(1, len(xs)):
        area += 0.5 * float(xs[i] - xs[i - 1]) * float(ys[i] + ys[i - 1])
    return area

def _bootstrap_from_diffs(diffs: list, alpha: float = 0.05, num_boot: int = 1000, seed: int = 0):
    if len(diffs) == 0:
        return 0.0, 0.0, 0.0
    arr = np.array(diffs, dtype=float)
    mean_diff = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    boot = []
    n = len(arr)
    for _ in range(num_boot):
        idx = rng.integers(0, n, size=n)
        boot.append(float(np.mean(arr[idx])))
    lo = float(np.percentile(boot, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    return mean_diff, lo, hi

def _collect_submission_curves(hypergraph_name: str,
                               min_r: int,
                               max_r: int,
                               num_runs: int,
                               k: int,
                               importance_mode: str,
                               edge_weight: str,
                               repeat_l: int,
                               adaptive_kwargs: dict):
    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    budgets = list(range(min_r, max_r + 1, 10))
    true_topk = H.topk_ground_truth(k, mode=importance_mode, edge_weight=edge_weight)
    methods = ["horw", "nbhorw", "tsnbhorw"]
    curves = {
        method: {
            "acc": [],
            "coverage": [],
            "strict_hyperedges": [],
            "hyperedge_repeat": [],
        } for method in methods
    }

    for _ in range(num_runs):
        seed_v = np.random.choice(list(H.V))
        seed_m = np.random.choice(H.elist[seed_v])
        samples = {
            "horw": hrw.higher_order_random_walk(H, max_r, seed_v, seed_m)[0],
            "nbhorw": hrw.non_backtracking_higher_order_random_walk(H, max_r, seed_v, seed_m)[0],
            "tsnbhorw": hrw.two_stage_task_adaptive_nbhorw(H, max_r, seed_v, seed_m, **adaptive_kwargs)[0],
        }

        for method, sampling_lst in samples.items():
            acc_curve = []
            coverage_curve = []
            strict_curve = []
            repeat_curve = []
            for r in budgets:
                sampled = sampling_lst[:r]
                scores = hrw.sampled_node_importance(sampled, mode=importance_mode, edge_weight=edge_weight)
                pred_topk = hrw.topk_nodes(scores, k)
                acc_curve.append(_acc_at_k(pred_topk, true_topk, k))
                node_cov, edge_cov = hrw.coverage_ratio(sampled, H)
                coverage_curve.append(0.5 * (node_cov + edge_cov))
                _, strict_h = _calc_num_queries_strict(sampled, "TSNBHORW")
                strict_curve.append(float(strict_h))
                _, rep_e = hrw.sample_repeated_ratio(sampled, "TSNBHORW", l=repeat_l)
                repeat_curve.append(rep_e)

            curves[method]["acc"].append(acc_curve)
            curves[method]["coverage"].append(coverage_curve)
            curves[method]["strict_hyperedges"].append(strict_curve)
            curves[method]["hyperedge_repeat"].append(repeat_curve)

    return budgets, curves

def export_auc_significance(hypergraph_name: str,
                            min_r: int = 100,
                            max_r: int = 1000,
                            num_runs: int = 30,
                            k: int = 100,
                            importance_mode: str = "degree",
                            edge_weight: str = "inverse_size",
                            repeat_l: int = 2,
                            adaptive_kwargs: dict = None,
                            suffix: str = "submission_auc"):
    adaptive_kwargs = _tsnbhorw_defaults(submission_tsnbhorw_defaults() if adaptive_kwargs is None else adaptive_kwargs)
    budgets, curves = _collect_submission_curves(
        hypergraph_name,
        min_r=min_r,
        max_r=max_r,
        num_runs=num_runs,
        k=k,
        importance_mode=importance_mode,
        edge_weight=edge_weight,
        repeat_l=repeat_l,
        adaptive_kwargs=adaptive_kwargs,
    )

    metric_specs = [
        ("acc", True),
        ("coverage", True),
        ("strict_hyperedges", False),
        ("hyperedge_repeat", False),
    ]
    comparisons = [
        ("nbhorw", "tsnbhorw", "nb_vs_ts"),
        ("horw", "tsnbhorw", "ho_vs_ts"),
    ]

    csv_path = f"./results/{hypergraph_name}_{suffix}.csv"
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "metric", "comparison", "higher_is_better",
            "mean_left_auc", "mean_right_auc",
            "mean_diff", "ci_low", "ci_high", "sign_test_pvalue",
            "wins_right", "ties", "wins_left",
        ])
        for metric_name, higher_is_better in metric_specs:
            for left_key, right_key, comp_tag in comparisons:
                auc_left = [_trapezoid_auc(budgets, ys) for ys in curves[left_key][metric_name]]
                auc_right = [_trapezoid_auc(budgets, ys) for ys in curves[right_key][metric_name]]
                diffs = [b - a for a, b in zip(auc_left, auc_right)]
                mean_diff, lo, hi = _bootstrap_from_diffs(diffs, num_boot=1000, seed=0)
                pval = _paired_sign_test_pvalue(auc_left, auc_right)
                wins_right = len([d for d in diffs if d > 0]) if higher_is_better else len([d for d in diffs if d < 0])
                wins_left = len([d for d in diffs if d < 0]) if higher_is_better else len([d for d in diffs if d > 0])
                ties = len(diffs) - wins_right - wins_left
                writer.writerow([
                    metric_name,
                    comp_tag,
                    int(higher_is_better),
                    _mean(auc_left),
                    _mean(auc_right),
                    mean_diff,
                    lo,
                    hi,
                    pval,
                    wins_right,
                    ties,
                    wins_left,
                ])
    return csv_path

def export_representative_point_significance(hypergraph_name: str,
                                             budgets_of_interest: list = None,
                                             suffix: str = "representative_points"):
    if budgets_of_interest is None:
        budgets_of_interest = [100, 500, 1000]
    budgets_of_interest = sorted(list(set([int(x) for x in budgets_of_interest])))

    metric_specs = [
        ("topk_acc", "acc", True),
        ("coverage", "coverage", True),
    ]
    comparisons = [
        ("paired_significance_nb_vs_ts", "nb_vs_ts"),
        ("paired_significance_ho_vs_ts", "ho_vs_ts"),
    ]

    rows_out = []
    for metric_prefix, label, higher_is_better in metric_specs:
        for file_suffix, comp_tag in comparisons:
            path = f"./results/{hypergraph_name}_{metric_prefix}_{file_suffix}.txt"
            if not os.path.isfile(path):
                continue
            with open(path, mode="r") as f:
                for line in f:
                    r, mean_diff, ci_low, ci_high, pval = line.strip().split(",")
                    r = int(r)
                    if r not in budgets_of_interest:
                        continue
                    rows_out.append({
                        "metric": label,
                        "comparison": comp_tag,
                        "r": r,
                        "higher_is_better": int(higher_is_better),
                        "mean_diff": float(mean_diff),
                        "ci_low": float(ci_low),
                        "ci_high": float(ci_high),
                        "pvalue": float(pval),
                    })

    csv_path = f"./results/{hypergraph_name}_{suffix}.csv"
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "comparison", "r", "higher_is_better", "mean_diff", "ci_low", "ci_high", "pvalue"])
        for row in rows_out:
            writer.writerow([
                row["metric"], row["comparison"], row["r"], row["higher_is_better"],
                row["mean_diff"], row["ci_low"], row["ci_high"], row["pvalue"],
            ])
    return csv_path

def run_submission_core_suite(datasets: list = None,
                              min_r: int = 100,
                              max_r: int = 1000,
                              num_runs: int = 30,
                              k: int = 100):
    if datasets is None:
        datasets = ["mag-history", "dblp"]
    adaptive_kwargs = submission_tsnbhorw_defaults()
    outputs = []
    for ds in datasets:
        tag = f"submission_core_{ds.replace('-', '_')}_runs{num_runs}"
        run_tsnbhorw_configured_experiment(
            ds,
            min_r=min_r,
            max_r=max_r,
            num_runs=num_runs,
            k=k,
            nrmse_metric="node_degree_dist",
            adaptive_kwargs=adaptive_kwargs,
            tag=tag,
        )
        export_auc_significance(
            ds,
            min_r=min_r,
            max_r=max_r,
            num_runs=num_runs,
            k=k,
            adaptive_kwargs=adaptive_kwargs,
            suffix="submission_auc",
        )
        export_representative_point_significance(
            ds,
            budgets_of_interest=[min_r, int((min_r + max_r) / 2), max_r],
            suffix="submission_representative_points",
        )
        outputs.append(ds)
    return outputs



def _median(xs: list):
    if len(xs) == 0:
        return 0.0
    return float(np.median(np.array(xs, dtype=float)))

def _read_structure_profile_csv(path: str):
    profile = {}
    with open(path, mode='r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                profile[str(row["metric"])] = float(row["value"])
            except (TypeError, ValueError, KeyError):
                continue
    return profile

def _rankdata(xs: list):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks

def _pearson_corr(xs: list, ys: list):
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(x * y) / denom)

def _spearman_corr(xs: list, ys: list):
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    return _pearson_corr(_rankdata(xs), _rankdata(ys))

def _standardized_ols_coeffs(feature_rows: list, target: list, feature_names: list):
    if len(feature_rows) == 0 or len(feature_rows) != len(target):
        return {name: 0.0 for name in feature_names}, 0.0
    X = np.array([[float(row[name]) for name in feature_names] for row in feature_rows], dtype=float)
    y = np.array(target, dtype=float)
    if X.shape[0] < 3:
        return {name: 0.0 for name in feature_names}, 0.0

    x_mean = np.mean(X, axis=0)
    x_std = np.std(X, axis=0)
    x_std[x_std == 0.0] = 1.0
    Xs = (X - x_mean) / x_std

    y_mean = np.mean(y)
    y_std = float(np.std(y))
    if y_std == 0.0:
        return {name: 0.0 for name in feature_names}, 0.0
    ys = (y - y_mean) / y_std

    X_design = np.column_stack([np.ones(Xs.shape[0]), Xs])
    beta, _, _, _ = np.linalg.lstsq(X_design, ys, rcond=None)
    pred = X_design @ beta
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 0.0 if ss_tot == 0.0 else max(0.0, 1.0 - ss_res / ss_tot)
    coefs = {name: float(beta[i + 1]) for i, name in enumerate(feature_names)}
    return coefs, r2

def _best_threshold(feature_values: list, target_values: list):
    if len(feature_values) != len(target_values) or len(feature_values) < 4:
        return None
    pairs = sorted([(float(x), float(y)) for x, y in zip(feature_values, target_values)], key=lambda t: t[0])
    candidates = []
    for i in range(len(pairs) - 1):
        if pairs[i][0] != pairs[i + 1][0]:
            candidates.append(0.5 * (pairs[i][0] + pairs[i + 1][0]))
    if len(candidates) == 0:
        return None

    best = None
    for thr in candidates:
        left = [y for x, y in pairs if x <= thr]
        right = [y for x, y in pairs if x > thr]
        if len(left) < 2 or len(right) < 2:
            continue
        sse = float(np.sum((np.array(left) - np.mean(left)) ** 2) + np.sum((np.array(right) - np.mean(right)) ** 2))
        gap = float(np.mean(right) - np.mean(left))
        if best is None or sse < best["sse"]:
            best = {
                "threshold": float(thr),
                "left_mean": float(np.mean(left)),
                "right_mean": float(np.mean(right)),
                "gap": gap,
                "sse": sse,
                "n_left": len(left),
                "n_right": len(right),
            }
    return best

def export_dataset_structure(hypergraph_name: str):
    H: hypergraph.HyperGraph = hypergraph.read_hypergraph(hypergraph_name)
    profile = H.structural_profile()
    if len(profile) == 0:
        raise ValueError("ERROR: structural profile is empty.")

    csv_path = "./results/" + hypergraph_name + "_structure_profile.csv"
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in profile.items():
            writer.writerow([k, v])

    txt_path = "./results/" + hypergraph_name + "_structure_profile.txt"
    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write(f"Structural profile for {hypergraph_name}\n")
        for k, v in profile.items():
            f.write(f"- {k}: {v}\n")
    return

def run_synthetic_redundancy_experiment(prefix: str = "synthetic-overlap",
                                        redundancy_levels=(0.1, 0.3, 0.5, 0.7),
                                        num_nodes: int = 5000,
                                        num_hyperedges: int = 4000,
                                        hyperedge_size: int = 6,
                                        history_window: int = 12,
                                        min_r: int = 100,
                                        max_r: int = 1000,
                                        num_runs: int = 30,
                                        k: int = 100,
                                        num_graph_seeds: int = 3,
                                        importance_mode: str = "degree",
                                        edge_weight: str = "inverse_size",
                                        alpha: float = 1.0,
                                        beta: float = 1.0,
                                        gamma: float = 1.0,
                                        nrmse_metric: str = "node_degree_dist",
                                        repeat_l: int = 2,
                                        seed: int = 0):
    importlib.reload(hypergraph)
    out_rows = []

    for i, rho in enumerate(redundancy_levels):
        rho_tag = int(round(float(rho) * 100))
        per_seed_rows = []
        for j in range(num_graph_seeds):
            hypergraph_name = f"{prefix}-rho{rho_tag:02d}-seed{j}"
            hypergraph.save_synthetic_overlap_hypergraph(
                hypergraph_name,
                num_nodes=num_nodes,
                num_hyperedges=num_hyperedges,
                hyperedge_size=hyperedge_size,
                redundancy=float(rho),
                history_window=history_window,
                seed=seed + i * 100 + j,
            )

            run_mainline_pipeline(
                hypergraph_name,
                min_r,
                max_r,
                num_runs,
                k=k,
                importance_mode=importance_mode,
                edge_weight=edge_weight,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                nrmse_metric=nrmse_metric,
                repeat_l=repeat_l,
            )
            export_mainline_summary(hypergraph_name, min_r, max_r)
            export_dataset_structure(hypergraph_name)

            H = hypergraph.read_hypergraph(hypergraph_name)
            profile = H.structural_profile()
            pairwise_overlap = H.mean_pairwise_overlap_redundancy()
            rows = _read_mainline_summary_csv("./results/" + hypergraph_name + "_mainline_summary.csv")
            acc_sig = _read_paired_significance_summary("./results/" + hypergraph_name + "_topk_acc_paired_significance.txt")
            cov_sig = _read_paired_significance_summary("./results/" + hypergraph_name + "_coverage_paired_significance.txt")

            per_seed_rows.append({
                "dataset": hypergraph_name,
                "num_nodes": profile["num_nodes"],
                "num_hyperedges": profile["num_hyperedges"],
                "avg_hyperedge_size": profile["avg_hyperedge_size"],
                "mean_local_redundancy": profile["mean_local_redundancy"],
                "mean_pairwise_overlap_redundancy": pairwise_overlap,
                "mean_acc_diff_nb_minus_ho": _mean([row["acc_nbhorw"] - row["acc_horw"] for row in rows]),
                "mean_coverage_diff_nb_minus_ho": _mean([row["coverage_nbhorw"] - row["coverage_horw"] for row in rows]),
                "mean_hyperedge_repeat_reduction": _mean([row["hyperedge_repeat_horw"] - row["hyperedge_repeat_nbhorw"] for row in rows]),
                "mean_strict_hyperedge_diff_nb_minus_ho": _mean([row["query_hyperedges_nbhorw_strict"] - row["query_hyperedges_horw_strict"] for row in rows]),
                "acc_sig_fraction": acc_sig["sig_fraction"],
                "acc_positive_ci_fraction": acc_sig["positive_ci_fraction"],
                "coverage_sig_fraction": cov_sig["sig_fraction"],
                "coverage_positive_ci_fraction": cov_sig["positive_ci_fraction"],
            })

        out_rows.append({
            "dataset": f"{prefix}-rho{rho_tag:02d}",
            "target_redundancy": float(rho),
            "num_graph_seeds": num_graph_seeds,
            "num_nodes": _mean([row["num_nodes"] for row in per_seed_rows]),
            "num_hyperedges": _mean([row["num_hyperedges"] for row in per_seed_rows]),
            "avg_hyperedge_size": _mean([row["avg_hyperedge_size"] for row in per_seed_rows]),
            "mean_local_redundancy": _mean([row["mean_local_redundancy"] for row in per_seed_rows]),
            "mean_pairwise_overlap_redundancy": _mean([row["mean_pairwise_overlap_redundancy"] for row in per_seed_rows]),
            "std_pairwise_overlap_redundancy": _std([row["mean_pairwise_overlap_redundancy"] for row in per_seed_rows]),
            "mean_acc_diff_nb_minus_ho": _mean([row["mean_acc_diff_nb_minus_ho"] for row in per_seed_rows]),
            "std_acc_diff_nb_minus_ho": _std([row["mean_acc_diff_nb_minus_ho"] for row in per_seed_rows]),
            "mean_coverage_diff_nb_minus_ho": _mean([row["mean_coverage_diff_nb_minus_ho"] for row in per_seed_rows]),
            "std_coverage_diff_nb_minus_ho": _std([row["mean_coverage_diff_nb_minus_ho"] for row in per_seed_rows]),
            "mean_hyperedge_repeat_reduction": _mean([row["mean_hyperedge_repeat_reduction"] for row in per_seed_rows]),
            "std_hyperedge_repeat_reduction": _std([row["mean_hyperedge_repeat_reduction"] for row in per_seed_rows]),
            "mean_strict_hyperedge_diff_nb_minus_ho": _mean([row["mean_strict_hyperedge_diff_nb_minus_ho"] for row in per_seed_rows]),
            "std_strict_hyperedge_diff_nb_minus_ho": _std([row["mean_strict_hyperedge_diff_nb_minus_ho"] for row in per_seed_rows]),
            "mean_acc_sig_fraction": _mean([row["acc_sig_fraction"] for row in per_seed_rows]),
            "mean_acc_positive_ci_fraction": _mean([row["acc_positive_ci_fraction"] for row in per_seed_rows]),
            "mean_coverage_sig_fraction": _mean([row["coverage_sig_fraction"] for row in per_seed_rows]),
            "mean_coverage_positive_ci_fraction": _mean([row["coverage_positive_ci_fraction"] for row in per_seed_rows]),
        })

    csv_path = "./results/" + prefix + "_summary.csv"
    header = [
        "dataset",
        "target_redundancy",
        "num_graph_seeds",
        "num_nodes",
        "num_hyperedges",
        "avg_hyperedge_size",
        "mean_local_redundancy",
        "mean_pairwise_overlap_redundancy",
        "std_pairwise_overlap_redundancy",
        "mean_acc_diff_nb_minus_ho",
        "std_acc_diff_nb_minus_ho",
        "mean_coverage_diff_nb_minus_ho",
        "std_coverage_diff_nb_minus_ho",
        "mean_hyperedge_repeat_reduction",
        "std_hyperedge_repeat_reduction",
        "mean_strict_hyperedge_diff_nb_minus_ho",
        "std_strict_hyperedge_diff_nb_minus_ho",
        "mean_acc_sig_fraction",
        "mean_acc_positive_ci_fraction",
        "mean_coverage_sig_fraction",
        "mean_coverage_positive_ci_fraction",
    ]
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)

    txt_path = "./results/" + prefix + "_summary.txt"
    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write("Synthetic local-redundancy experiment\n")
        f.write(f"prefix={prefix}, num_nodes={num_nodes}, num_hyperedges={num_hyperedges}, hyperedge_size={hyperedge_size}, num_runs={num_runs}, k={k}, num_graph_seeds={num_graph_seeds}\n\n")
        for row in out_rows:
            f.write(
                f"{row['dataset']}: target_rho={row['target_redundancy']:.2f}, "
                f"pairwise_overlap={row['mean_pairwise_overlap_redundancy']:.4f}+-{row['std_pairwise_overlap_redundancy']:.4f}, "
                f"acc_diff_nb_minus_ho={row['mean_acc_diff_nb_minus_ho']:.6f}+-{row['std_acc_diff_nb_minus_ho']:.6f}, "
                f"coverage_diff_nb_minus_ho={row['mean_coverage_diff_nb_minus_ho']:.6f}+-{row['std_coverage_diff_nb_minus_ho']:.6f}, "
                f"hyperedge_repeat_reduction={row['mean_hyperedge_repeat_reduction']:.6f}+-{row['std_hyperedge_repeat_reduction']:.6f}, "
                f"strict_hyperedge_diff_nb_minus_ho={row['mean_strict_hyperedge_diff_nb_minus_ho']:.6f}+-{row['std_strict_hyperedge_diff_nb_minus_ho']:.6f}, "
                f"coverage_sig_fraction={row['mean_coverage_sig_fraction']:.3f}, "
                f"acc_sig_fraction={row['mean_acc_sig_fraction']:.3f}\n"
            )
    return out_rows

def run_structure_effect_analysis(real_datasets=None,
                                  synthetic_prefix: str = "synthetic-overlap",
                                  output_prefix: str = "structure_effect",
                                  use_synthetic_seed_level: bool = True):
    if real_datasets is None:
        real_datasets = ["mag-geology", "mag-history", "dblp", "amazon", "stack-overflow"]

    common_feature_names = [
        "avg_node_degree",
        "cv_node_degree",
        "p_degree_eq_1",
        "avg_hyperedge_size",
        "cv_hyperedge_size",
        "mean_local_redundancy",
    ]
    synthetic_feature_names = common_feature_names + ["mean_pairwise_overlap_redundancy"]
    targets = [
        "coverage_gain",
        "repeat_gain",
        "acc_gain",
        "strict_hyperedge_diff",
    ]

    sample_rows = []

    for ds in real_datasets:
        profile_path = os.path.join("./results", f"{ds}_structure_profile.csv")
        summary_path = os.path.join("./results", f"{ds}_mainline_summary.csv")
        if not os.path.isfile(profile_path):
            profile_path = os.path.join("./results", f"final_{ds.replace('-', '_')}", f"{ds}_structure_profile.csv")
        if not os.path.isfile(summary_path):
            summary_path = os.path.join("./results", f"final_{ds.replace('-', '_')}", f"{ds}_mainline_summary.csv")
        if not os.path.isfile(profile_path) or not os.path.isfile(summary_path):
            continue

        profile = _read_structure_profile_csv(profile_path)
        rows = _read_mainline_summary_csv(summary_path)
        sample_rows.append({
            "sample": ds,
            "group": "real",
            "target_redundancy": None,
            "num_nodes": profile.get("num_nodes", 0.0),
            "num_hyperedges": profile.get("num_hyperedges", 0.0),
            "avg_node_degree": profile.get("avg_node_degree", 0.0),
            "cv_node_degree": profile.get("cv_node_degree", 0.0),
            "p_degree_eq_1": profile.get("p_degree_eq_1", 0.0),
            "avg_hyperedge_size": profile.get("avg_hyperedge_size", 0.0),
            "cv_hyperedge_size": profile.get("cv_hyperedge_size", 0.0),
            "mean_local_redundancy": profile.get("mean_local_redundancy", 0.0),
            "mean_pairwise_overlap_redundancy": None,
            "coverage_gain": _mean([row["coverage_nbhorw"] - row["coverage_horw"] for row in rows]),
            "repeat_gain": _mean([row["hyperedge_repeat_horw"] - row["hyperedge_repeat_nbhorw"] for row in rows]),
            "acc_gain": _mean([row["acc_nbhorw"] - row["acc_horw"] for row in rows]),
            "strict_hyperedge_diff": _mean([row["query_hyperedges_nbhorw_strict"] - row["query_hyperedges_horw_strict"] for row in rows]),
        })

    synthetic_summary_path = os.path.join("./results", synthetic_prefix + "_summary.csv")
    if os.path.isfile(synthetic_summary_path):
        synthetic_rows = _read_mainline_summary_csv(synthetic_summary_path) if False else None
        agg_rows = []
        with open(synthetic_summary_path, mode='r', newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                agg_rows.append(row)

        for row in agg_rows:
            sample_rows.append({
                "sample": str(row["dataset"]),
                "group": "synthetic-agg",
                "target_redundancy": float(row.get("target_redundancy", 0.0)),
                "num_nodes": float(row.get("num_nodes", 0.0)),
                "num_hyperedges": float(row.get("num_hyperedges", 0.0)),
                "avg_node_degree": float(row.get("avg_hyperedge_size", 0.0)) * float(row.get("num_hyperedges", 0.0)) / max(1.0, float(row.get("num_nodes", 1.0))),
                "cv_node_degree": 0.0,
                "p_degree_eq_1": 0.0,
                "avg_hyperedge_size": float(row.get("avg_hyperedge_size", 0.0)),
                "cv_hyperedge_size": 0.0,
                "mean_local_redundancy": float(row.get("mean_local_redundancy", 0.0)),
                "mean_pairwise_overlap_redundancy": float(row.get("mean_pairwise_overlap_redundancy", 0.0)),
                "coverage_gain": float(row.get("mean_coverage_diff_nb_minus_ho", 0.0)),
                "repeat_gain": float(row.get("mean_hyperedge_repeat_reduction", 0.0)),
                "acc_gain": float(row.get("mean_acc_diff_nb_minus_ho", 0.0)),
                "strict_hyperedge_diff": float(row.get("mean_strict_hyperedge_diff_nb_minus_ho", 0.0)),
            })

    if use_synthetic_seed_level:
        pattern = re.compile(rf"^{re.escape(synthetic_prefix)}-rho\d{{2}}-seed\d+$")
        for fn in os.listdir("./results"):
            if not fn.endswith("_mainline_summary.csv"):
                continue
            ds = fn[:-len("_mainline_summary.csv")]
            if not pattern.match(ds):
                continue
            profile_path = os.path.join("./results", ds + "_structure_profile.csv")
            if not os.path.isfile(profile_path):
                continue
            profile = _read_structure_profile_csv(profile_path)
            H = hypergraph.read_hypergraph(ds)
            pairwise_overlap = H.mean_pairwise_overlap_redundancy()
            rows = _read_mainline_summary_csv(os.path.join("./results", fn))
            target_rho = None
            m = re.search(r"rho(\d{2})", ds)
            if m is not None:
                target_rho = float(m.group(1)) / 100.0
            sample_rows.append({
                "sample": ds,
                "group": "synthetic-seed",
                "target_redundancy": target_rho,
                "num_nodes": profile.get("num_nodes", 0.0),
                "num_hyperedges": profile.get("num_hyperedges", 0.0),
                "avg_node_degree": profile.get("avg_node_degree", 0.0),
                "cv_node_degree": profile.get("cv_node_degree", 0.0),
                "p_degree_eq_1": profile.get("p_degree_eq_1", 0.0),
                "avg_hyperedge_size": profile.get("avg_hyperedge_size", 0.0),
                "cv_hyperedge_size": profile.get("cv_hyperedge_size", 0.0),
                "mean_local_redundancy": profile.get("mean_local_redundancy", 0.0),
                "mean_pairwise_overlap_redundancy": pairwise_overlap,
                "coverage_gain": _mean([row["coverage_nbhorw"] - row["coverage_horw"] for row in rows]),
                "repeat_gain": _mean([row["hyperedge_repeat_horw"] - row["hyperedge_repeat_nbhorw"] for row in rows]),
                "acc_gain": _mean([row["acc_nbhorw"] - row["acc_horw"] for row in rows]),
                "strict_hyperedge_diff": _mean([row["query_hyperedges_nbhorw_strict"] - row["query_hyperedges_horw_strict"] for row in rows]),
            })

    if len(sample_rows) == 0:
        raise ValueError("ERROR: no samples found for structure-effect analysis.")

    samples_csv = os.path.join("./results", output_prefix + "_samples.csv")
    sample_header = [
        "sample", "group", "target_redundancy", "num_nodes", "num_hyperedges",
        "avg_node_degree", "cv_node_degree", "p_degree_eq_1", "avg_hyperedge_size",
        "cv_hyperedge_size", "mean_local_redundancy", "mean_pairwise_overlap_redundancy",
        "coverage_gain", "repeat_gain", "acc_gain", "strict_hyperedge_diff",
    ]
    with open(samples_csv, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sample_header)
        writer.writeheader()
        for row in sample_rows:
            writer.writerow(row)

    corr_rows = []
    reg_rows = []
    threshold_rows = []

    for target in targets:
        ys = [float(row[target]) for row in sample_rows]
        for feat in synthetic_feature_names:
            feat_rows = [row for row in sample_rows if row.get(feat) is not None]
            if len(feat_rows) < 4:
                continue
            xs = [float(row.get(feat, 0.0)) for row in feat_rows]
            y_sub = [float(row[target]) for row in feat_rows]
            corr_rows.append({
                "target": target,
                "feature": feat,
                "scope": "all" if feat in common_feature_names else "synthetic-only",
                "spearman": _spearman_corr(xs, y_sub),
                "pearson": _pearson_corr(xs, y_sub),
            })

        common_rows = [
            row for row in sample_rows
            if all(row.get(name) is not None for name in common_feature_names)
        ]
        common_coefs, common_r2 = _standardized_ols_coeffs(common_rows, [float(row[target]) for row in common_rows], common_feature_names)
        sorted_common = sorted(common_feature_names, key=lambda name: abs(common_coefs[name]), reverse=True)
        for rank, feat in enumerate(sorted_common, start=1):
            reg_rows.append({
                "target": target,
                "feature": feat,
                "scope": "common-model",
                "rank": rank,
                "std_coef": common_coefs[feat],
                "r2": common_r2,
            })

        synthetic_rows = [
            row for row in sample_rows
            if row["group"].startswith("synthetic") and row.get("mean_pairwise_overlap_redundancy") is not None
        ]
        if len(synthetic_rows) >= 4:
            synth_feat = "mean_pairwise_overlap_redundancy"
            synth_x = [float(row[synth_feat]) for row in synthetic_rows]
            synth_y = [float(row[target]) for row in synthetic_rows]
            synth_corr = _spearman_corr(synth_x, synth_y)
            reg_rows.append({
                "target": target,
                "feature": synth_feat,
                "scope": "synthetic-overlap-model",
                "rank": 1,
                "std_coef": synth_corr,
                "r2": synth_corr * synth_corr,
            })
            best = _best_threshold(synth_x, synth_y)
        else:
            best = None

        if best is not None and len(synthetic_rows) >= 4:
            threshold_rows.append({
                "target": target,
                "feature": "mean_pairwise_overlap_redundancy",
                "scope": "synthetic-overlap-model",
                "threshold": best["threshold"],
                "left_mean": best["left_mean"],
                "right_mean": best["right_mean"],
                "gap": best["gap"],
                "n_left": best["n_left"],
                "n_right": best["n_right"],
            })

    corr_csv = os.path.join("./results", output_prefix + "_correlation.csv")
    with open(corr_csv, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["target", "feature", "scope", "spearman", "pearson"])
        writer.writeheader()
        for row in corr_rows:
            writer.writerow(row)

    reg_csv = os.path.join("./results", output_prefix + "_regression.csv")
    with open(reg_csv, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["target", "feature", "scope", "rank", "std_coef", "r2"])
        writer.writeheader()
        for row in reg_rows:
            writer.writerow(row)

    thr_csv = os.path.join("./results", output_prefix + "_thresholds.csv")
    with open(thr_csv, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["target", "feature", "scope", "threshold", "left_mean", "right_mean", "gap", "n_left", "n_right"])
        writer.writeheader()
        for row in threshold_rows:
            writer.writerow(row)

    txt_path = os.path.join("./results", output_prefix + "_summary.txt")
    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write("Structure-effect analysis\n")
        f.write(f"num_samples={len(sample_rows)}\n")
        groups = Counter([row["group"] for row in sample_rows])
        for g, n in groups.items():
            f.write(f"- {g}: {n}\n")
        f.write("\nTop correlations by target:\n")
        for target in targets:
            rows = [row for row in corr_rows if row["target"] == target]
            rows = sorted(rows, key=lambda row: abs(float(row["spearman"])), reverse=True)
            top = rows[:3]
            f.write(f"\n[{target}]\n")
            for row in top:
                f.write(f"  {row['feature']} ({row['scope']}): spearman={row['spearman']:.4f}, pearson={row['pearson']:.4f}\n")

        f.write("\nStandardized regression coefficients:\n")
        for target in targets:
            rows = [row for row in reg_rows if row["target"] == target]
            common_rows = [row for row in rows if row["scope"] == "common-model"]
            synth_rows = [row for row in rows if row["scope"] == "synthetic-overlap-model"]
            common_r2 = common_rows[0]["r2"] if len(common_rows) > 0 else 0.0
            f.write(f"\n[{target}] common-model R2={common_r2:.4f}\n")
            for row in common_rows[:5]:
                f.write(f"  rank{row['rank']} {row['feature']}: coef={row['std_coef']:.4f}\n")
            for row in synth_rows:
                f.write(f"  synthetic-overlap {row['feature']}: coef={row['std_coef']:.4f}, R2={row['r2']:.4f}\n")

        f.write("\nBest empirical thresholds:\n")
        for row in threshold_rows:
            f.write(
                f"- {row['target']} ({row['scope']}): feature={row['feature']}, threshold={row['threshold']:.4f}, "
                f"left_mean={row['left_mean']:.6f}, right_mean={row['right_mean']:.6f}, gap={row['gap']:.6f}\n"
            )

    return {
        "samples": sample_rows,
        "correlation": corr_rows,
        "regression": reg_rows,
        "thresholds": threshold_rows,
    }

def run_query_cost_information_alignment(datasets=None,
                                         output_prefix: str = "query_cost_alignment"):
    """
    Quantify whether strict unique-exposure cost aligns with newly acquired
    information better than nominal query cost.

    The analysis uses paired dataset-budget samples and compares the gain in
    coverage (NB-HO-RW minus HO-RW) with the corresponding nominal/strict cost
    differences. If nominal cost differences are degenerate while strict cost
    differences vary and correlate with coverage gain, then strict cost is the
    more informative proxy for information-acquisition effort.
    """
    if datasets is None:
        datasets = ["mag-geology", "mag-history", "dblp", "amazon", "stack-overflow"]

    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    sample_rows = []
    for ds in datasets:
        summary_path = os.path.join(results_dir, f"{ds}_mainline_summary.csv")
        if not os.path.isfile(summary_path):
            summary_path = os.path.join(results_dir, f"final_{ds.replace('-', '_')}", f"{ds}_mainline_summary.csv")
        if not os.path.isfile(summary_path):
            continue

        rows = _read_mainline_summary_csv(summary_path)
        for row in rows:
            sample_rows.append({
                "dataset": ds,
                "r": row["r"],
                "coverage_gain": row["coverage_nbhorw"] - row["coverage_horw"],
                "acc_gain": row["acc_nbhorw"] - row["acc_horw"],
                "f1_gain": row["f1_nbhorw"] - row["f1_horw"],
                "query_nodes_nominal_diff": row["query_nodes_nbhorw_nominal"] - row["query_nodes_horw_nominal"],
                "query_hyperedges_nominal_diff": row["query_hyperedges_nbhorw_nominal"] - row["query_hyperedges_horw_nominal"],
                "query_nodes_strict_diff": row["query_nodes_nbhorw_strict"] - row["query_nodes_horw_strict"],
                "query_hyperedges_strict_diff": row["query_hyperedges_nbhorw_strict"] - row["query_hyperedges_horw_strict"],
            })

    out_samples = os.path.join(results_dir, f"{output_prefix}_samples.csv")
    if len(sample_rows) > 0:
        fieldnames = [
            "dataset", "r", "coverage_gain", "acc_gain", "f1_gain",
            "query_nodes_nominal_diff", "query_hyperedges_nominal_diff",
            "query_nodes_strict_diff", "query_hyperedges_strict_diff",
        ]
        with open(out_samples, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sample_rows)

    def _variance(xs):
        if len(xs) <= 1:
            return 0.0
        return float(np.var(np.array(xs, dtype=float)))

    metric_specs = [
        ("coverage_gain", "query_nodes_nominal_diff", "node_nominal"),
        ("coverage_gain", "query_hyperedges_nominal_diff", "hyperedge_nominal"),
        ("coverage_gain", "query_nodes_strict_diff", "node_strict"),
        ("coverage_gain", "query_hyperedges_strict_diff", "hyperedge_strict"),
        ("acc_gain", "query_nodes_nominal_diff", "node_nominal"),
        ("acc_gain", "query_hyperedges_nominal_diff", "hyperedge_nominal"),
        ("acc_gain", "query_nodes_strict_diff", "node_strict"),
        ("acc_gain", "query_hyperedges_strict_diff", "hyperedge_strict"),
    ]

    summary_rows = []
    for target_key, cost_key, cost_metric in metric_specs:
        xs = [float(r[cost_key]) for r in sample_rows]
        ys = [float(r[target_key]) for r in sample_rows]
        var_x = _variance(xs)
        if var_x <= 1e-15:
            spearman = None
            pearson = None
            note = "zero_variance_cost_diff"
        else:
            spearman = _spearman_corr(xs, ys)
            pearson = _pearson_corr(xs, ys)
            note = ""
        summary_rows.append({
            "target": target_key,
            "cost_metric": cost_metric,
            "variance_cost_diff": var_x,
            "spearman": spearman,
            "pearson": pearson,
            "note": note,
        })

    out_summary = os.path.join(results_dir, f"{output_prefix}_summary.csv")
    with open(out_summary, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["target", "cost_metric", "variance_cost_diff", "spearman", "pearson", "note"]
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    out_txt = os.path.join(results_dir, f"{output_prefix}_summary.txt")
    zero_node_nominal = all(abs(float(r["query_nodes_nominal_diff"])) <= 1e-15 for r in sample_rows)
    zero_edge_nominal = all(abs(float(r["query_hyperedges_nominal_diff"])) <= 1e-15 for r in sample_rows)
    with open(out_txt, mode="w", encoding="utf-8") as f:
        f.write("Nominal vs strict query-cost alignment with new information\n")
        f.write(f"num_samples={len(sample_rows)}\n")
        f.write(f"datasets={','.join(datasets)}\n\n")
        f.write("Variance check for paired cost differences:\n")
        f.write(f"- node nominal diff all zero: {zero_node_nominal}\n")
        f.write(f"- hyperedge nominal diff all zero: {zero_edge_nominal}\n\n")

        f.write("Correlation with coverage_gain:\n")
        for tag in ["node_nominal", "hyperedge_nominal", "node_strict", "hyperedge_strict"]:
            rec = next(r for r in summary_rows if r["target"] == "coverage_gain" and r["cost_metric"] == tag)
            f.write(
                f"- {tag}: variance={rec['variance_cost_diff']:.12f}, "
                f"spearman={rec['spearman']}, pearson={rec['pearson']}, note={rec['note']}\n"
            )

        f.write("\nCorrelation with acc_gain:\n")
        for tag in ["node_nominal", "hyperedge_nominal", "node_strict", "hyperedge_strict"]:
            rec = next(r for r in summary_rows if r["target"] == "acc_gain" and r["cost_metric"] == tag)
            f.write(
                f"- {tag}: variance={rec['variance_cost_diff']:.12f}, "
                f"spearman={rec['spearman']}, pearson={rec['pearson']}, note={rec['note']}\n"
            )

        f.write("\nInterpretation:\n")
        f.write(
            "Strict cost is better aligned with newly acquired information if nominal cost differences "
            "are degenerate while strict cost differences remain variable and correlate with coverage gain.\n"
        )

    return {
        "samples": sample_rows,
        "summary": summary_rows,
        "samples_path": out_samples,
        "summary_path": out_summary,
        "text_path": out_txt,
    }

def _metric_diff(row: dict, horw_col: str, nb_col: str, higher_is_better: bool = True):
    horw_v = row.get(horw_col)
    nb_v = row.get(nb_col)
    if horw_v is None or nb_v is None:
        return 0.0
    return (nb_v - horw_v) if higher_is_better else (horw_v - nb_v)

def _overall_advantage_stats(rows: list, horw_col: str, nb_col: str, higher_is_better: bool = True):
    diffs = [_metric_diff(row, horw_col, nb_col, higher_is_better=higher_is_better) for row in rows]
    wins = sum(1 for x in diffs if x > 0)
    ties = sum(1 for x in diffs if x == 0)
    losses = sum(1 for x in diffs if x < 0)
    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_advantage": _mean(diffs),
        "max_advantage": max(diffs) if diffs else 0.0,
        "min_advantage": min(diffs) if diffs else 0.0,
    }

def _moving_average(values: list, window: int):
    if window <= 1 or len(values) == 0:
        return list(values)
    out = []
    half = window // 2
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        out.append(_mean(values[lo:hi]))
    return out

def _find_regime_segments(rs: list, diffs: list, smooth_window: int = 5, eps: float = 1e-6):
    if len(rs) == 0:
        return []

    smoothed = _moving_average(diffs, smooth_window)
    states = []
    for x in smoothed:
        if x > eps:
            states.append("NBHORW_better")
        elif x < -eps:
            states.append("HORW_better")
        else:
            states.append("balanced")

    segments = []
    start = 0
    for i in range(1, len(rs)):
        if states[i] != states[i - 1]:
            segments.append({
                "start_r": rs[start],
                "end_r": rs[i - 1],
                "state": states[start],
                "idx_start": start,
                "idx_end": i - 1,
            })
            start = i

    segments.append({
        "start_r": rs[start],
        "end_r": rs[-1],
        "state": states[start],
        "idx_start": start,
        "idx_end": len(rs) - 1,
    })
    return segments

def _segment_rows(rows: list, start_idx: int, end_idx: int):
    return rows[start_idx:end_idx + 1]

def _driver_scores(rows: list):
    metric_specs = [
        ("accuracy", "acc_horw", "acc_nbhorw", True),
        ("f1", "f1_horw", "f1_nbhorw", True),
        ("coverage", "coverage_horw", "coverage_nbhorw", True),
        ("instability", "instability_horw", "instability_nbhorw", False),
        ("node_repeat", "node_repeat_horw", "node_repeat_nbhorw", False),
        ("hyperedge_repeat", "hyperedge_repeat_horw", "hyperedge_repeat_nbhorw", False),
        ("query_nodes_strict", "query_nodes_horw_strict", "query_nodes_nbhorw_strict", False),
        ("query_hyperedges_strict", "query_hyperedges_horw_strict", "query_hyperedges_nbhorw_strict", False),
    ]

    scores = []
    for label, horw_col, nb_col, higher_is_better in metric_specs:
        diffs = [_metric_diff(row, horw_col, nb_col, higher_is_better=higher_is_better) for row in rows]
        magnitude_base = _mean([
            abs((row.get(horw_col) or 0.0)) + abs((row.get(nb_col) or 0.0))
            for row in rows
        ]) / 2.0
        scale = magnitude_base if magnitude_base > 1e-12 else 1.0
        score = _mean(diffs) / scale
        scores.append((label, score))

    scores.sort(key=lambda x: abs(x[1]), reverse=True)
    return scores

def _top_driver_text(rows: list, top_n: int = 3):
    label_map = {
        "accuracy": "accuracy",
        "f1": "F1",
        "coverage": "coverage",
        "instability": "stability",
        "node_repeat": "node deduplication",
        "hyperedge_repeat": "hyperedge deduplication",
        "query_nodes_strict": "node strict query cost",
        "query_hyperedges_strict": "hyperedge strict query cost",
    }

    pos = []
    neg = []
    for label, score in _driver_scores(rows):
        if score > 0:
            pos.append(label_map[label])
        elif score < 0:
            neg.append(label_map[label])

    pos = pos[:top_n]
    neg = neg[:top_n]
    return pos, neg

def analyze_mainline_patterns(hypergraph_name: str, min_r: int, max_r: int):
    summary_path = "./results/" + hypergraph_name + "_mainline_summary.csv"
    rows = [row for row in _read_mainline_summary_csv(summary_path) if min_r <= row["r"] <= max_r]
    if len(rows) == 0:
        raise ValueError("ERROR: no rows found in mainline summary for the given budget range.")

    metric_specs = [
        ("acc", "acc_horw", "acc_nbhorw", True),
        ("f1", "f1_horw", "f1_nbhorw", True),
        ("instability", "instability_horw", "instability_nbhorw", False),
        ("coverage", "coverage_horw", "coverage_nbhorw", True),
        ("phi", "phi_horw", "phi_nbhorw", True),
        ("query_nodes_strict", "query_nodes_horw_strict", "query_nodes_nbhorw_strict", False),
        ("query_hyperedges_strict", "query_hyperedges_horw_strict", "query_hyperedges_nbhorw_strict", False),
        ("node_repeat", "node_repeat_horw", "node_repeat_nbhorw", False),
        ("hyperedge_repeat", "hyperedge_repeat_horw", "hyperedge_repeat_nbhorw", False),
    ]

    csv_path = "./results/" + hypergraph_name + "_pattern_analysis.csv"
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "wins_nbhorw", "ties", "wins_horw", "mean_nb_advantage", "max_nb_advantage", "min_nb_advantage"])
        for name, horw_col, nb_col, higher_is_better in metric_specs:
            stats = _overall_advantage_stats(rows, horw_col, nb_col, higher_is_better=higher_is_better)
            writer.writerow([
                name,
                stats["wins"],
                stats["ties"],
                stats["losses"],
                stats["mean_advantage"],
                stats["max_advantage"],
                stats["min_advantage"],
            ])

    txt_path = "./results/" + hypergraph_name + "_pattern_analysis.txt"
    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write(f"Pattern analysis for {hypergraph_name} (r in [{min_r}, {max_r}])\n")
        f.write("Metric, win-counts, and mean NBHORW advantage over HORW are listed below.\n")
        f.write("Note: nominal query cost follows the original query-count definition; strict query cost measures unique exposure cost.\n\n")
        for name, horw_col, nb_col, higher_is_better in metric_specs:
            stats = _overall_advantage_stats(rows, horw_col, nb_col, higher_is_better=higher_is_better)
            f.write(
                f"- {name}: NBHORW wins {stats['wins']}/{len(rows)} points, "
                f"ties {stats['ties']}, HORW wins {stats['losses']}; "
                f"mean advantage = {stats['mean_advantage']:.6f}\n"
            )

    return

def analyze_budget_regimes(hypergraph_name: str,
                           min_r: int,
                           max_r: int,
                           primary_metric: str = "phi",
                           smooth_window: int = 5,
                           eps: float = 1e-6):
    summary_path = "./results/" + hypergraph_name + "_mainline_summary.csv"
    rows = [row for row in _read_mainline_summary_csv(summary_path) if min_r <= row["r"] <= max_r]
    if len(rows) == 0:
        raise ValueError("ERROR: no rows found in mainline summary for the given budget range.")

    metric_map = {
        "phi": ("phi_horw", "phi_nbhorw", True),
        "acc": ("acc_horw", "acc_nbhorw", True),
        "f1": ("f1_horw", "f1_nbhorw", True),
        "coverage": ("coverage_horw", "coverage_nbhorw", True),
        "instability": ("instability_horw", "instability_nbhorw", False),
    }
    if primary_metric not in metric_map:
        raise ValueError("ERROR: unsupported primary_metric.")

    horw_col, nb_col, higher_is_better = metric_map[primary_metric]
    rs = [row["r"] for row in rows]
    diffs = [_metric_diff(row, horw_col, nb_col, higher_is_better=higher_is_better) for row in rows]
    segments = _find_regime_segments(rs, diffs, smooth_window=smooth_window, eps=eps)

    csv_path = "./results/" + hypergraph_name + "_budget_regimes.csv"
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "primary_metric", "regime_id", "start_r", "end_r", "state",
            "mean_phi_adv", "mean_acc_adv", "mean_coverage_adv",
            "mean_instability_adv", "mean_query_edge_adv", "mean_repeat_edge_adv",
            "positive_drivers", "negative_drivers"
        ])
        for idx, seg in enumerate(segments, start=1):
            seg_rows = _segment_rows(rows, seg["idx_start"], seg["idx_end"])
            pos, neg = _top_driver_text(seg_rows)
            writer.writerow([
                primary_metric,
                idx,
                seg["start_r"],
                seg["end_r"],
                seg["state"],
                _overall_advantage_stats(seg_rows, "phi_horw", "phi_nbhorw", True)["mean_advantage"],
                _overall_advantage_stats(seg_rows, "acc_horw", "acc_nbhorw", True)["mean_advantage"],
                _overall_advantage_stats(seg_rows, "coverage_horw", "coverage_nbhorw", True)["mean_advantage"],
                _overall_advantage_stats(seg_rows, "instability_horw", "instability_nbhorw", False)["mean_advantage"],
                _overall_advantage_stats(seg_rows, "query_hyperedges_horw_strict", "query_hyperedges_nbhorw_strict", False)["mean_advantage"],
                _overall_advantage_stats(seg_rows, "hyperedge_repeat_horw", "hyperedge_repeat_nbhorw", False)["mean_advantage"],
                "|".join(pos),
                "|".join(neg),
            ])

    txt_path = "./results/" + hypergraph_name + "_budget_mechanism.txt"
    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write(f"Budget-regime mechanism analysis for {hypergraph_name}\n")
        f.write(f"Primary metric: {primary_metric}; smooth_window={smooth_window}; eps={eps}\n\n")
        if len(segments) == 1:
            f.write("A single dominant regime is detected across the full budget range.\n\n")
        for idx, seg in enumerate(segments, start=1):
            seg_rows = _segment_rows(rows, seg["idx_start"], seg["idx_end"])
            pos, neg = _top_driver_text(seg_rows)
            f.write(
                f"Regime {idx}: r={seg['start_r']} to {seg['end_r']} -> {seg['state']}\n"
            )
            f.write(
                f"  Mean NB advantage: phi={_overall_advantage_stats(seg_rows, 'phi_horw', 'phi_nbhorw', True)['mean_advantage']:.6f}, "
                f"acc={_overall_advantage_stats(seg_rows, 'acc_horw', 'acc_nbhorw', True)['mean_advantage']:.6f}, "
                f"coverage={_overall_advantage_stats(seg_rows, 'coverage_horw', 'coverage_nbhorw', True)['mean_advantage']:.6f}\n"
            )
            f.write(
                f"  Mean NB savings/improvements: instability={_overall_advantage_stats(seg_rows, 'instability_horw', 'instability_nbhorw', False)['mean_advantage']:.6f}, "
                f"hyperedge_repeat={_overall_advantage_stats(seg_rows, 'hyperedge_repeat_horw', 'hyperedge_repeat_nbhorw', False)['mean_advantage']:.6f}\n"
            )
            f.write(
                f"  Main positive drivers for NBHORW: {', '.join(pos) if pos else 'none'}\n"
            )
            f.write(
                f"  Main negative drivers for NBHORW: {', '.join(neg) if neg else 'none'}\n\n"
            )

    return

def run_explanatory_analysis(hypergraph_name: str,
                             min_r: int,
                             max_r: int,
                             primary_metric: str = "phi",
                             smooth_window: int = 5,
                             eps: float = 1e-6):
    export_dataset_structure(hypergraph_name)
    analyze_mainline_patterns(hypergraph_name, min_r, max_r)
    analyze_budget_regimes(
        hypergraph_name,
        min_r,
        max_r,
        primary_metric=primary_metric,
        smooth_window=smooth_window,
        eps=eps,
    )
    return

def analyze_importance_consistency(hypergraph_name: str,
                                   k: int,
                                   importance_settings: list,
                                   min_r: int,
                                   max_r: int):
    rows_out = []
    txt_path = "./results/" + hypergraph_name + f"_importance_consistency_k{k}.txt"
    csv_path = "./results/" + hypergraph_name + f"_importance_consistency_k{k}.csv"

    for mode, edge_weight in importance_settings:
        tag = _safe_tag(f"imp_{mode}_{edge_weight}_k{k}")
        path = "./results/" + hypergraph_name + "_mainline_summary_" + tag + ".csv"
        if not os.path.isfile(path):
            continue
        rows = [row for row in _read_mainline_summary_csv(path) if min_r <= row["r"] <= max_r]
        if len(rows) == 0:
            continue
        acc_stats = _overall_advantage_stats(rows, "acc_horw", "acc_nbhorw", True)
        f1_stats = _overall_advantage_stats(rows, "f1_horw", "f1_nbhorw", True)
        phi_stats = _overall_advantage_stats(rows, "phi_horw", "phi_nbhorw", True)
        rows_out.append({
            "mode": mode,
            "edge_weight": edge_weight,
            "acc_wins_nb": acc_stats["wins"],
            "f1_wins_nb": f1_stats["wins"],
            "phi_wins_nb": phi_stats["wins"],
            "mean_acc_adv": acc_stats["mean_advantage"],
            "mean_f1_adv": f1_stats["mean_advantage"],
            "mean_phi_adv": phi_stats["mean_advantage"],
        })

    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "edge_weight", "acc_wins_nb", "f1_wins_nb", "phi_wins_nb", "mean_acc_adv", "mean_f1_adv", "mean_phi_adv"])
        for row in rows_out:
            writer.writerow([
                row["mode"], row["edge_weight"], row["acc_wins_nb"], row["f1_wins_nb"],
                row["phi_wins_nb"], row["mean_acc_adv"], row["mean_f1_adv"], row["mean_phi_adv"]
            ])

    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write(f"Importance-consistency analysis for {hypergraph_name}, k={k}\n")
        f.write("This report checks whether the relative advantage of NBHORW is robust across node-importance definitions.\n\n")
        for row in rows_out:
            f.write(
                f"- mode={row['mode']}, edge_weight={row['edge_weight']}: "
                f"NB wins acc on {row['acc_wins_nb']} points, "
                f"F1 on {row['f1_wins_nb']} points, "
                f"phi on {row['phi_wins_nb']} points; "
                f"mean acc adv={row['mean_acc_adv']:.6f}, "
                f"mean phi adv={row['mean_phi_adv']:.6f}\n"
            )
    return

def ensure_mainline_prerequisites(hypergraph_name: str, min_r: int, max_r: int, num_runs: int, repeat_l: int = 2):
    sim_1(hypergraph_name, min_r, max_r, num_runs)
    sim_1_strict(hypergraph_name, min_r, max_r, num_runs)
    sim_8(hypergraph_name, min_r, max_r, num_runs, repeat_l=repeat_l)
    sim_3(hypergraph_name, min_r, max_r, num_runs)
    return

def run_k_sensitivity(
    hypergraph_name: str,
    min_r: int,
    max_r: int,
    num_runs: int,
    k_values: list,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    nrmse_metric: str = "node_degree_dist",
    importance_mode: str = "degree",
    edge_weight: str = "inverse_size",
):
    for k in k_values:
        sim_9_vital_node_identification(
            hypergraph_name,
            min_r,
            max_r,
            num_runs,
            k=k,
            importance_mode=importance_mode,
            edge_weight=edge_weight,
        )
        sim_10_composite_phi(
            hypergraph_name,
            min_r,
            max_r,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            nrmse_metric=nrmse_metric,
        )
        export_mainline_summary(hypergraph_name, min_r, max_r)
        _snapshot_outputs(hypergraph_name, f"k{k}")
    return

def run_importance_ablation(
    hypergraph_name: str,
    min_r: int,
    max_r: int,
    num_runs: int,
    k: int,
    importance_settings: list,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    nrmse_metric: str = "node_degree_dist",
):
    # importance_settings example:
    # [('degree', 'inverse_size'), ('weighted', 'inverse_size'), ('weighted', 'size')]
    for mode, edge_weight in importance_settings:
        sim_9_vital_node_identification(
            hypergraph_name,
            min_r,
            max_r,
            num_runs,
            k=k,
            importance_mode=mode,
            edge_weight=edge_weight,
        )
        sim_10_composite_phi(
            hypergraph_name,
            min_r,
            max_r,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            nrmse_metric=nrmse_metric,
        )
        export_mainline_summary(hypergraph_name, min_r, max_r)
        _snapshot_outputs(hypergraph_name, f"imp_{mode}_{edge_weight}_k{k}")
    return

def run_phi_weight_sweep(
    hypergraph_name: str,
    min_r: int,
    max_r: int,
    num_runs: int,
    k: int,
    weight_sets: list,
    nrmse_metric: str = "node_degree_dist",
    importance_mode: str = "degree",
    edge_weight: str = "inverse_size",
):
    # weight_sets example:
    # [(1.0,1.0,1.0), (2.0,1.0,1.0), (1.0,2.0,1.0), (1.0,1.0,2.0)]
    sim_9_vital_node_identification(
        hypergraph_name,
        min_r,
        max_r,
        num_runs,
        k=k,
        importance_mode=importance_mode,
        edge_weight=edge_weight,
    )
    for alpha, beta, gamma in weight_sets:
        sim_10_composite_phi(
            hypergraph_name,
            min_r,
            max_r,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            nrmse_metric=nrmse_metric,
        )
        export_mainline_summary(hypergraph_name, min_r, max_r)
        _snapshot_outputs(hypergraph_name, f"phi_k{k}_a{alpha}_b{beta}_g{gamma}")
    return

def run_repeat_convergence(
    hypergraph_name: str,
    min_r: int,
    max_r: int,
    repeat_values: list,
    k: int = 100,
    importance_mode: str = "degree",
    edge_weight: str = "inverse_size",
):
    repeat_values = sorted(list(set([int(x) for x in repeat_values if int(x) > 0])))
    if len(repeat_values) == 0:
        raise ValueError("ERROR: repeat_values must contain at least one positive integer.")

    rows = []
    for num_runs in repeat_values:
        sim_9_vital_node_identification(
            hypergraph_name,
            min_r,
            max_r,
            num_runs,
            k=k,
            importance_mode=importance_mode,
            edge_weight=edge_weight,
        )
        _snapshot_outputs(hypergraph_name, f"repeatconv_k{k}_runs{num_runs}")

        instab_h = _read_series("./results/" + hypergraph_name + "_instability_horw.txt")
        instab_n = _read_series("./results/" + hypergraph_name + "_instability_nbhorw.txt")
        acc_h = _read_series("./results/" + hypergraph_name + "_topk_acc_horw.txt")
        acc_n = _read_series("./results/" + hypergraph_name + "_topk_acc_nbhorw.txt")
        rs = [r for r in range(min_r, max_r + 1, 10) if r in instab_h and r in instab_n]
        if len(rs) == 0:
            continue

        row = {
            "num_runs": num_runs,
            "mean_instability_horw": _mean([instab_h[r] for r in rs]),
            "mean_instability_nbhorw": _mean([instab_n[r] for r in rs]),
            "end_instability_horw": instab_h[max(rs)],
            "end_instability_nbhorw": instab_n[max(rs)],
            "start_instability_horw": instab_h[min(rs)],
            "start_instability_nbhorw": instab_n[min(rs)],
            "mean_acc_horw": _mean([acc_h[r] for r in rs if r in acc_h]),
            "mean_acc_nbhorw": _mean([acc_n[r] for r in rs if r in acc_n]),
        }
        rows.append(row)

    csv_path = "./results/" + hypergraph_name + f"_repeat_convergence_k{k}.csv"
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "num_runs",
            "mean_instability_horw", "mean_instability_nbhorw",
            "start_instability_horw", "start_instability_nbhorw",
            "end_instability_horw", "end_instability_nbhorw",
            "mean_acc_horw", "mean_acc_nbhorw",
        ])
        for row in rows:
            writer.writerow([
                row["num_runs"],
                row["mean_instability_horw"], row["mean_instability_nbhorw"],
                row["start_instability_horw"], row["start_instability_nbhorw"],
                row["end_instability_horw"], row["end_instability_nbhorw"],
                row["mean_acc_horw"], row["mean_acc_nbhorw"],
            ])

    txt_path = "./results/" + hypergraph_name + f"_repeat_convergence_k{k}.txt"
    with open(txt_path, mode='w', encoding='utf-8') as f:
        f.write(f"Repeat-convergence analysis for {hypergraph_name}, k={k}\n")
        f.write("This report checks whether instability stabilizes as the number of repeated runs increases.\n\n")
        prev = None
        for row in rows:
            line = (
                f"- runs={row['num_runs']}: "
                f"mean instability HORW={row['mean_instability_horw']:.6f}, "
                f"NBHORW={row['mean_instability_nbhorw']:.6f}; "
                f"end-point instability HORW={row['end_instability_horw']:.6f}, "
                f"NBHORW={row['end_instability_nbhorw']:.6f}"
            )
            if prev is not None:
                line += (
                    f"; delta mean instability HORW={row['mean_instability_horw'] - prev['mean_instability_horw']:.6f}, "
                    f"NBHORW={row['mean_instability_nbhorw'] - prev['mean_instability_nbhorw']:.6f}"
                )
            f.write(line + "\n")
            prev = row
    return

def run_parameter_sensitivity_suite(
    hypergraph_name: str,
    min_r: int,
    max_r: int,
    num_runs: int = 30,
    k_values: list = None,
    weight_sets: list = None,
    repeat_values: list = None,
    base_k: int = 100,
    nrmse_metric: str = "node_degree_dist",
    importance_mode: str = "degree",
    edge_weight: str = "inverse_size",
):
    if k_values is None:
        k_values = [50, 200, 500]
    if weight_sets is None:
        weight_sets = [(2.0, 1.0, 1.0), (1.0, 2.0, 1.0), (1.0, 1.0, 2.0)]
    if repeat_values is None:
        repeat_values = [10, 20, 30, 50]

    run_k_sensitivity(
        hypergraph_name,
        min_r,
        max_r,
        num_runs,
        k_values=k_values,
        alpha=1.0,
        beta=1.0,
        gamma=1.0,
        nrmse_metric=nrmse_metric,
        importance_mode=importance_mode,
        edge_weight=edge_weight,
    )
    run_phi_weight_sweep(
        hypergraph_name,
        min_r,
        max_r,
        num_runs,
        k=base_k,
        weight_sets=weight_sets,
        nrmse_metric=nrmse_metric,
        importance_mode=importance_mode,
        edge_weight=edge_weight,
    )
    run_repeat_convergence(
        hypergraph_name,
        min_r,
        max_r,
        repeat_values=repeat_values,
        k=base_k,
        importance_mode=importance_mode,
        edge_weight=edge_weight,
    )
    return

def run_core_submission_experiments(
    hypergraph_name: str,
    min_r: int = 100,
    max_r: int = 1000,
    num_runs: int = 50,
    k: int = 100,
    nrmse_metric: str = "node_degree_dist",
):
    # Stronger core run for manuscript-quality results on representative datasets.
    run_mainline_pipeline(
        hypergraph_name,
        min_r,
        max_r,
        num_runs,
        k=k,
        importance_mode="degree",
        edge_weight="inverse_size",
        alpha=1.0,
        beta=1.0,
        gamma=1.0,
        nrmse_metric=nrmse_metric,
        repeat_l=2,
    )
    export_mainline_summary(hypergraph_name, min_r, max_r)
    run_explanatory_analysis(hypergraph_name, min_r, max_r, primary_metric="phi", smooth_window=5, eps=1e-4)

    # Task-oriented proxy truth: one-step spread potential.
    sim_9_vital_node_identification(
        hypergraph_name,
        min_r,
        max_r,
        num_runs,
        k=k,
        importance_mode="spread",
        edge_weight="inverse_size",
    )
    _snapshot_outputs(hypergraph_name, f"task_spread_k{k}_runs{num_runs}")

    sim_11_dynamic_vital_node_identification(
        hypergraph_name,
        budgets=[min_r, int((min_r + max_r) / 2), max_r],
        num_runs=num_runs,
        k=k,
        diffusion_beta=0.1,
        diffusion_steps=3,
        diffusion_mc=8,
        candidate_size=300,
    )
    _snapshot_outputs(hypergraph_name, f"task_dynamic_k{k}_runs{num_runs}")
    return
