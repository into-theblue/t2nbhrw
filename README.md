1 T2NB-HRW Package

This folder is a compact, manuscript-oriented package for the **Two-Stage Task-Oriented Non-Backtracking Higher-Order Random Walk (T2NB-HRW)** project.

It keeps only the code and documentation that are most useful for:

- understanding the proposed method
- rerunning the core experiments
- reproducing the main manuscript analyses

It intentionally **does not include raw datasets or result files**.

This package is adapted from the original `hrw_sampling` codebase, but is reorganized here as a standalone T2NB-HRW package. Before running the code, place the required datasets under the local `data/` folder and let the experiments write outputs to the local `results/` folder.

2 Included files

- `hrw.py`  
  Core random-walk samplers, including HO-RW, NB-HO-RW, and the T2NB-HRW method.

- `hypergraph.py`  
  Hypergraph data structures, readers, statistics, and helper functions.

- `sim.py`  
  Main experimental pipeline, statistical analysis, structure-effect analysis, and manuscript-oriented experiment entry points.

- `plot_mainline_figures.py`  
  Utility script for plotting result summaries into figure files.

- `t2nbhrw.ipynb`  
  Minimal reproduction notebook for:
  - environment and dataset checks,
  - the seven real-world main experiments,
  - structural profile export,
  - structural-boundary analysis.

3 How to use

1. Put the required datasets into the local `data/` folder.
2. Open `t2nbhrw.ipynb`.
3. Run the environment and dataset check cells first.
4. Use the real-dataset experiment entry cell for main reproduction.
5. Use the structure-analysis cells for the structural-boundary part of the paper.

4 Datasets

The empirical datasets used in this project are drawn from Austin R. Benson's hypergraph data collection:

- Data portal: <https://www.cs.cornell.edu/~arb/data/>

Download the datasets below and place them under the local `data/` folder with the indicated directory names.

- `mag-history`
  Download: <https://drive.google.com/open?id=1KBSQyz6BVO1HM6tjCGh8aLcugNW9pDjA>
  Directory name: `coauth-MAG-History-full`

- `mag-geology`
  Download: <https://drive.google.com/open?id=1bk5uTnuijgHEAOi5sA-sM8Cxyg3Ejr43>
  Directory name: `coauth-MAG-Geology-full`

- `dblp`
  Download: <https://drive.google.com/open?id=1tC0TdzV_IMTzhkIN_4P8y9M1a3lH-ScK>
  Directory name: `coauth-DBLP-full`

- `stack-overflow`
  Download: <https://drive.google.com/open?id=1aUwsvAhse-5tfbVZ494y9Z3cGm5lhXPX>
  Original thread archive: <https://archive.org/details/stackexchange>
  Directory name: `threads-stack-overflow-full`

- `contact-primary-school`
  Download page: <https://www.cs.cornell.edu/~arb/data/contact-primary-school-labeled/>
  Directory name: `contact-primary-school`

- `phs-email-Enron`
  Download page: <https://www.cs.cornell.edu/~arb/data/phs-email-Enron/>
  Directory name: `phs-email-Enron`

- `senate-bills`
  Download page: <https://www.cs.cornell.edu/~arb/data/senate-bills/>
  Directory name: `senate-bills`
