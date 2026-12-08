"""Write descriptive paper tables only after the full study has completed."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

METRICS = [
    ('traffic', 'acceptance_ratio_pct', 'Request acceptance', '%'),
    ('mobility', 'continuity_satisfaction_ratio_pct', 'Resolved-cohort SFC continuity', '%'),
    ('mobility', 'migration_mb_per_admitted_sfc', 'Transferred payload per admitted SFC', 'MB'),
    ('mobility', 'failures_per_service_hour', 'Continuity failures per service-hour', 'failures/hour'),
    ('scalability', 'p95_decision_runtime_ms', '95th-percentile decision runtime', 'ms'),
]
LABELS = {'stg_ddqn': 'STG-DDQN', 'im': 'IM', 'dlapm': 'DLAPM'}


def require_completed(results):
    marker = results / 'FULL_STUDY_COMPLETE.json'
    if not marker.is_file():
        raise ValueError('Completed full-study results are required; no final paper tables were written')
    status = json.loads(marker.read_text())
    if (status.get('status'), status.get('main_runs'), status.get('extended_runs')) != ('complete', 450, 240):
        raise ValueError('Full-study completion marker does not match the paper protocol')


def write_report(results, output, config):
    import pandas as pd
    from stg_ddqn.full_audit import audit
    require_completed(results)
    # Recheck the data and model rather than trusting a standalone marker.
    audit(config, results, results / 'audit')
    summary = pd.read_csv(results / 'evaluation_summary.csv')
    output.mkdir(parents=True, exist_ok=True)
    text = ['# Audited full-duration results', '',
        'All entries below are measured means over ten paired evaluation seeds, '
        'with 95% Student-t confidence intervals. Main-sweep intervals describe '
        'evaluation variability conditional on one trained STG-DDQN policy; '
        'they do not measure training-seed uncertainty. No values are interpolated.', '',
        'The following tables are descriptive. Overlap or non-overlap of these '
        'individual intervals is not a paired significance test, and the tables '
        'alone do not establish universal superiority.', '']
    latex = ['% Generated from audited full-duration CSVs; descriptive means and 95% CIs.',
        '% Include with \\input{Paper_Results_Tables.tex}. No extra packages required.']
    for experiment, metric, label, unit in METRICS:
        rows = summary[(summary.experiment == experiment) & (summary.metric == metric)]
        if rows.empty or not rows.n.eq(10).all():
            raise ValueError(f'Incomplete metric: {metric}')
        pivot = rows.pivot(index='x_value', columns='algorithm', values=['mean', 'ci95_low', 'ci95_high'])
        text += [f'## {label} ({unit})', '',
                 '| Condition | STG-DDQN | IM | DLAPM |',
                 '|---|---:|---:|---:|']
        texlabel = label.replace('%', r'\%').replace('_', r'\_')
        texunit = unit.replace('%', r'\%')
        latex += [r'\begin{table}[t]', r'\centering',
            '\\caption{' + texlabel + ' (' + texunit + '). Mean [95\\% CI] across ten evaluation seeds.}',
            r'\begin{tabular}{rccc}', r'\hline', r'Condition & STG-DDQN & IM & DLAPM \\', r'\hline']
        for x, row in pivot.iterrows():
            cells = []
            for algorithm in LABELS:
                value, lo, hi = (float(row[(name, algorithm)]) for name in ('mean', 'ci95_low', 'ci95_high'))
                cells.append(f'{value:.3f} [{lo:.3f}, {hi:.3f}]')
            text.append('| ' + f'{x:g}' + ' | ' + ' | '.join(cells) + ' |')
            latex.append(f'{x:g} & ' + ' & '.join(cells) + r' \\')
        text.append('')
        latex += [r'\hline', r'\end{tabular}', r'\end{table}', '']
    text += ['## Continuity interpretation', '',
        'The denominator includes resolved admitted services; measurement-end '
        'censoring is disclosed separately. Use audit/continuity_counts_by_point.csv '
        'for admitted, resolved, failed, censored and departure counts and service '
        'exposure. Use audit/failure_reasons.csv for failure mechanisms and '
        'audit/actual_speed_conditions.csv for observed speeds. A speed cap is '
        'not an observed mean speed.', '',
        'Results apply to this generated grid, resource model, training budget '
        'and bounded candidate search. The nominal cutover penalty is not '
        'a measured packet outage. Scalability changes coverage and offered '
        'load per fog node as well as graph size.', '']
    (output / 'Paper_Results_Tables.md').write_text('\n'.join(text))
    (output / 'Paper_Results_Tables.tex').write_text('\n'.join(latex))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default='configs/sumo_paper_corrected.yaml')
    args = parser.parse_args()
    write_report(Path(args.results), Path(args.output), args.config)


if __name__ == '__main__':
    main()
