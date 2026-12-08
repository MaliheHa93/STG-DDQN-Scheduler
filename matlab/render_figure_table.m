function render_figure_table(summary_csv, output_dir, show_ci)
%RENDER_FIGURE_TABLE Render the release's Figure_Means_and_Intervals.csv.
% MATLAB R2020a+, base MATLAB only. Means/intervals are read, never recomputed.
% No shaded bands. Optional error bars display the supplied interval columns.
% Example from repository root:
% addpath('matlab'); render_figure_table('results/Figure_Means_and_Intervals.csv','plots/matlab',false)
if nargin < 2, output_dir = fullfile('plots','matlab'); end
if nargin < 3, show_ci = false; end
T = readtable(summary_csv,'TextType','string');
required = ["figure","mode","x","algorithm","metric","n","mean","ci95_low","ci95_high"];
missing = setdiff(required,string(T.Properties.VariableNames));
assert(isempty(missing),'Missing figure-table columns: %s',strjoin(missing,', '));
assert(all(isfinite(T.x) & isfinite(T.mean) & isfinite(T.n) & T.n >= 1), ...
    'Nonfinite figure values or invalid realization counts.');
if ~isfolder(output_dir), mkdir(output_dir); end
algorithms = ["stg_ddqn","im","dlapm"];
labels = {'Spatio-Temporal Graph DDQN','Iterative VNF Migration', ...
    sprintf('Dynamic Latency-Aware\nPartial Migration')};
colors = [.09 .49 .57; .76 .48 .11; .53 .31 .55];
markers = {'o','s','^'}; styles = {'-','--','-.'};
figures = unique(T.figure,'stable');
for index = 1:numel(figures)
    R = T(T.figure == figures(index),:);
    assert(numel(unique(R.metric)) == 1 && numel(unique(R.mode)) == 1, ...
        'Each figure must use one metric and one sweep mode.');
    assert(isequal(sort(unique(R.algorithm)),sort(algorithms(:))), ...
        'Each figure must contain STG-DDQN, IM and DLAPM.');
    fig = figure('Visible','off','Color','w','Units','inches','Position',[1 1 7 7]);
    cleaner = onCleanup(@() close(fig));
    ax = axes(fig); hold(ax,'on'); reference = [];
    for a = 1:numel(algorithms)
        S = sortrows(R(R.algorithm == algorithms(a),:),'x');
        assert(height(S) == numel(unique(S.x)),'Duplicate operating point.');
        if isempty(reference), reference = S.x;
        else, assert(isequal(reference,S.x),'Algorithms have different operating grids.'); end
        plot(ax,S.x,S.mean,'Color',colors(a,:),'LineStyle',styles{a}, ...
            'Marker',markers{a},'LineWidth',1.8,'MarkerSize',6,'DisplayName',labels{a});
        if show_ci
            assert(all(S.n >= 2 & isfinite(S.ci95_low) & isfinite(S.ci95_high)), ...
                'Error bars require finite supplied intervals and at least two realizations.');
            assert(all(S.ci95_low <= S.mean & S.mean <= S.ci95_high),'Invalid supplied interval.');
            errorbar(ax,S.x,S.mean,S.mean-S.ci95_low,S.ci95_high-S.mean, ...
                'LineStyle','none','Color',colors(a,:),'HandleVisibility','off','CapSize',4);
        end
    end
    switch R.mode(1)
        case "traffic", x_label = 'Poisson SFC arrival rate (requests/s)';
        case "mobility", x_label = 'Maximum vehicle speed cap (m/s)';
        case "runtime", x_label = 'Number of fog nodes';
        otherwise, x_label = 'Operating point';
    end
    xlabel(ax,x_label); ylabel(ax,metric_label(R.metric(1)));
    xticks(ax,reference); grid(ax,'on'); box(ax,'on');
    set(ax,'FontName','Times New Roman','FontSize',11,'LineWidth',1, ...
        'XMinorGrid','on','YMinorGrid','on','GridAlpha',.25,'MinorGridAlpha',.12);
    legend(ax,'show','Location','best','FontSize',8,'Box','on','Interpreter','none');
    filename = regexprep(char(figures(index)),'[^A-Za-z0-9_.-]','_');
    exportgraphics(fig,fullfile(output_dir,[filename '.png']),'Resolution',300);
    exportgraphics(fig,fullfile(output_dir,[filename '.pdf']),'ContentType','vector');
    clear cleaner
end
fid = fopen(fullfile(output_dir,'PROVENANCE.txt'),'w');
assert(fid >= 0,'Cannot write renderer provenance.');
fprintf(fid,'Source: %s\nRenderer: render_figure_table, MATLAB %s\n',summary_csv,version);
fprintf(fid,'Means and intervals supplied by upstream analysis; sampling unit defined there.\n');
fprintf(fid,'No smoothing, resampling, ranking-based selection, shaded bands or recomputed intervals.\n');
fprintf(fid,'Supplied interval error bars enabled: %d\n',show_ci);
fclose(fid);
end


function label = metric_label(metric)
switch metric
    case "acceptance_ratio_pct", label = 'Request acceptance (%)';
    case "continuity_satisfaction_ratio_pct", label = 'Continuity satisfaction (%)';
    case "migration_mb_per_admitted_sfc", label = 'Transferred volume per admitted SFC (MB)';
    case "p95_e2e_delay_ms", label = 'P95 one-way service delay (ms)';
    case "p95_decision_runtime_ms", label = 'Mean per-run P95 decision-stage runtime (ms)';
    case "CRU_pct", label = 'Composite resource utilization (%)';
    case "resolved_satisfied_generated_pct", label = 'Resolved satisfied / generated (%)';
    case "route_updates_per_admitted", label = 'Route updates per admitted SFC';
    case "completed_per_admitted", label = 'Completed migrations per admitted SFC';
    case "canceled_per_admitted", label = 'Canceled migrations per admitted SFC';
    case "canceled_MB_per_admitted", label = 'Canceled transfer per admitted SFC (MB)';
    otherwise, label = char(replace(metric,'_',' '));
end
end
