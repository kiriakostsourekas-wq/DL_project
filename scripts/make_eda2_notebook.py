"""Build and execute notebooks/03_deep_eda.ipynb from the round-2 EDA outputs (no recomputation)."""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# 03 — Round-2 deep EDA\n\nReads the outputs of `scripts/run_eda2.py` (`results/eda2/`) and "
       "`scripts/run_eda2_experiments.py` (`results/eda2_experiment_log.csv`). Nothing here touches the test labels. "
       "Narrative and recommendations: `eda/FINDINGS.md`, `eda/FEATURE_RECOMMENDATIONS.md`."),
    code("import json\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image, display\n"
         "R = Path('..') / 'results'\nE = R / 'eda2'\nS = json.load(open(E / 'summary.json'))\n"
         "def fig(name):\n    display(Image(filename=str(R / 'figures' / f'eda2_{name}.png')))\n"
         "pd.set_option('display.precision', 4)"),
    md("## 1. Lengths and overview"),
    code("print(json.dumps(S['overview'], indent=1))\nfig('lengths')"),
    md("## 2. Class mix by regime and drift along the history"),
    code("display(pd.read_csv(E / 'class_freq_by_regime.csv', index_col=0))\nfig('class_freq_by_regime')"),
    code("print(S['position_drift'])\nfig('position_drift')"),
    md("## 3. How much does recent history explain? (held-out n-grams)"),
    code("display(pd.read_csv(E / 'ngram_heldout.csv'))\nfig('ngram_curve')"),
    md("## 4. Long-range dependence"),
    code("display(pd.read_csv(E / 'lag_mutual_information.csv'))\nfig('lag_mi')"),
    md("## 5. Runs and repeats"),
    code("display(pd.read_csv(E / 'run_length_repeat.csv'))\ndisplay(pd.read_csv(E / 'self_transition_rate.csv'))\nfig('run_length')"),
    md("## 6. Time gaps"),
    code("print(S['gaps'])\ndisplay(pd.read_csv(E / 'gap_into_event.csv'))\nfig('gap_by_next')"),
    md("## 7. Sensors"),
    code("display(pd.read_csv(E / 'sensor_mutual_information.csv'))\nfig('sensor_mi')"),
    md("## 8. Systems and context variables"),
    code("print(json.dumps(S['systems'], indent=1))\ndisplay(pd.read_csv(E / 'system_heterogeneity.csv'))\nfig('system_mix')"),
    md("## 9. Where the loss is"),
    code("print(S['novelty'])\ndisplay(pd.read_csv(E / 'loss_by_target_class.csv'))\n"
         "display(pd.read_csv(E / 'rare_class_precursors.csv'))\nfig('loss_by_target')"),
    md("## 10. Train vs test shift (test features only)"),
    code("print(json.dumps(S['shift'], indent=1))\ndisplay(pd.read_csv(E / 'shift_sensors_ks.csv'))\nfig('shift')"),
    md("## 11. Feature-group screening (5-fold whole-sequence CV)"),
    code("log = pd.read_csv(R / 'eda2_experiment_log.csv')\nimport numpy as np\nrows = []\n"
         "for _, r in log.iterrows():\n    base = 'E2H00' if r.exp_id.startswith('E2H') else 'E2L00'\n"
         "    b = log.set_index('exp_id').loc[base]\n    d = np.array(json.loads(r.fold_scores)) - np.array(json.loads(b.fold_scores))\n"
         "    rows.append({'exp_id': r.exp_id, 'model': r.model, 'features': r.notes.split(';')[0], 'val_logloss': r.val_logloss,\n"
         "                 'delta_vs_baseline': d.mean().round(4), 'folds_improved': int((d < 0).sum())})\n"
         "display(pd.DataFrame(rows))"),
    code("for f in ['eda2_feature_groups']:\n    p = R / 'figures' / f'{f}.png'\n    if p.exists(): display(Image(filename=str(p)))"),
]
nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "03_deep_eda.ipynb"
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, out)
print("wrote", out)
