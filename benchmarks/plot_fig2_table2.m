function fig = plot_fig2_table2(savePdfPath)
%PLOT_FIG2_TABLE2 Reproduce Table II and Figure 2 from Salinas summary CSVs.
%   PLOT_FIG2_TABLE2() prints Table II (p = L = 200, N = 10^4 stage-wise
%   runtime breakdown) to the command window and plots the 3-panel scaling
%   and cumulative runtime figure (Figure 2 in the paper).
%
%   PLOT_FIG2_TABLE2(savePdfPath) additionally exports the figure to the
%   specified PDF or PNG file path.

arguments
    savePdfPath (1,1) string = ""
end

benchDir = fileparts(mfilename('fullpath'));
sumFile = fullfile(benchDir, 'salinas_summary.csv');
cumFile = fullfile(benchDir, 'salinas_cumulative_L200.csv');

Tsum = readtable(sumFile, 'TextType', 'string');
Tcum = readtable(cumFile, 'TextType', 'string');

% -------------------------------------------------------------------------
% 1. Print Table II (Full extraction p = L = 200, N = 10000, 30 trials)
% -------------------------------------------------------------------------
T200 = Tsum(Tsum.L == 200 & Tsum.N == 10000, :);
methods = ["PSA", "FastPSA", "RPSA", "MPSA", "FastMPSA", "RMPSA"];

getRow = @(m) T200(T200.method == m, :);
rPSA  = getRow("PSA");   rFPSA  = getRow("FastPSA");
rMPSA = getRow("MPSA");  rFMPSA = getRow("FastMPSA");

fprintf('\n=========================================================================================\n');
fprintf('  Table II: Full-Extraction Stage-Wise Search Time (s) on Salinas (p=L=200, N=10^4)\n');
fprintf('=========================================================================================\n');
fprintf('  %-14s %10s %10s %10s %18s %18s\n', ...
    'Method', 'Basis W_d', 'Core T_d', 'Solver', 'Total (Mean+-Std)', 'Speedup(Amb/Fast)');
fprintf('  %s\n', repmat('-', 1, 85));

for m = methods
    r = getRow(m);
    totStr = sprintf('%.2f +- %.2f', r.totalMean, r.totalStd);
    if ismember(m, ["PSA", "FastPSA", "RPSA"])
        ambRef = rPSA.totalMean;
        fastRef = rFPSA.totalMean;
    else
        ambRef = rMPSA.totalMean;
        fastRef = rFMPSA.totalMean;
    end
    if ismember(m, ["PSA", "MPSA"])
        spStr = sprintf('%.2fx /  --- ', ambRef / r.totalMean);
    else
        spStr = sprintf('%.2fx / %.2fx', ambRef / r.totalMean, fastRef / r.totalMean);
    end
    label = m;
    if ismember(m, ["RPSA", "RMPSA"])
        label = m + " (Ours)";
    end
    fprintf('  %-14s %10.2f %10.2f %10.2f %18s %18s\n', ...
        label, r.basisMean, r.coreMean, r.solverMean, totStr, spStr);
    if m == "RPSA"
        fprintf('  %s\n', repmat('-', 1, 85));
    end
end
fprintf('  Shared preprocessing at L=200, N=10^4: whiten = %.2f s, coskewness S = %.2f s\n', ...
    rPSA.whitenMean, rPSA.tensorMean);
fprintf('=========================================================================================\n\n');

% -------------------------------------------------------------------------
% 2. Plot Figure 2: (a) Varying L, (b) Varying N, (c) Cumulative p
% -------------------------------------------------------------------------
styles = struct( ...
    'name',   {"PSA",         "FastPSA",     "RPSA",        "MPSA",        "FastMPSA",    "RMPSA"}, ...
    'label',  {"PSA",         "FastPSA",     "RPSA (Ours)", "MPSA",        "FastMPSA",    "RMPSA (Ours)"}, ...
    'color',  {[0.30 0.30 0.30], [0.80 0.16 0.14], [0.12 0.45 0.71], [0.50 0.50 0.50], [0.93 0.50 0.09], [0.05 0.60 0.42]}, ...
    'line',   {'-',           '-',           '-',           '--',          '--',          '--'}, ...
    'marker', {'s',           '^',           'o',           's',           '^',           'o'}, ...
    'filled', {true,          true,          true,          false,         false,         false});

fig = figure('Color', 'w', 'Units', 'inches', 'Position', [1, 1, 10.5, 3.1]);
tl = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

% --- Panel (a): Varying L (p = L, N = 10^4) ---
ax1 = nexttile(tl, 1);
hold(ax1, 'on');
TL = Tsum(Tsum.N == 10000, :);
hLeg = gobjects(1, numel(styles));
for k = 1:numel(styles)
    st = styles(k);
    sub = sortrows(TL(TL.method == st.name, :), 'L');
    mfc = 'w';
    if st.filled, mfc = st.color; end
    hLeg(k) = plot(ax1, sub.L, sub.totalMean, ...
        'LineStyle', st.line, 'Color', st.color, 'LineWidth', 1.6, ...
        'Marker', st.marker, 'MarkerSize', 5.5, 'MarkerFaceColor', mfc);
end
set(ax1, 'YScale', 'log', 'Box', 'on', 'FontSize', 9.5, ...
    'XLim', [15, 205], 'XTick', 40:40:200, 'YLim', [8e-4, 3e2], ...
    'YTick', 10.^(-3:2));
grid(ax1, 'on'); ax1.GridAlpha = 0.25; ax1.MinorGridAlpha = 0.1;
xlabel(ax1, 'Number of bands L');
ylabel(ax1, 'Search time (s)');
title(ax1, '(a) Varying L (p=L, N=10^4)', 'FontWeight', 'normal');

% --- Panel (b): Varying N (p = L = 120) ---
ax2 = nexttile(tl, 2);
hold(ax2, 'on');
TN = Tsum(Tsum.L == 120, :);
for k = 1:numel(styles)
    st = styles(k);
    sub = sortrows(TN(TN.method == st.name, :), 'N');
    mfc = 'w';
    if st.filled, mfc = st.color; end
    plot(ax2, sub.N / 1e4, sub.totalMean, ...
        'LineStyle', st.line, 'Color', st.color, 'LineWidth', 1.6, ...
        'Marker', st.marker, 'MarkerIndices', 1:2:height(sub), ...
        'MarkerSize', 5.5, 'MarkerFaceColor', mfc);
end
set(ax2, 'YScale', 'log', 'Box', 'on', 'FontSize', 9.5, ...
    'XLim', [0.15, 3.15], 'XTick', 0.5:0.5:3.0, 'YLim', [3e-1, 3e1]);
grid(ax2, 'on'); ax2.GridAlpha = 0.25; ax2.MinorGridAlpha = 0.1;
xlabel(ax2, 'Number of pixels N (\times10^4)');
ylabel(ax2, 'Search time (s)');
title(ax2, '(b) Varying N (p=L=120)', 'FontWeight', 'normal');

% --- Panel (c): Cumulative runtime vs p (L = 200, N = 10^4) ---
ax3 = nexttile(tl, 3);
hold(ax3, 'on');
for k = 1:numel(styles)
    st = styles(k);
    sub = sortrows(Tcum(Tcum.method == st.name, :), 'stage');
    mfc = 'w';
    if st.filled, mfc = st.color; end
    plot(ax3, sub.stage, sub.prefixMean, ...
        'LineStyle', st.line, 'Color', st.color, 'LineWidth', 1.6, ...
        'Marker', st.marker, 'MarkerIndices', 25:25:175, ...
        'MarkerSize', 5.5, 'MarkerFaceColor', mfc);
end
set(ax3, 'Box', 'on', 'FontSize', 9.5, ...
    'XLim', [1, 200], 'XTick', [1, 50, 100, 150, 200], 'YLim', [0, 17.5]);
grid(ax3, 'on'); ax3.GridAlpha = 0.25;
text(ax3, 22, 16.0, sprintf('PSA (%.1f s)', rPSA.totalMean), ...
    'Color', [0.25 0.25 0.25], 'FontSize', 8.5);
text(ax3, 118, 16.0, sprintf('MPSA (%.1f s)', rMPSA.totalMean), ...
    'Color', [0.40 0.40 0.40], 'FontSize', 8.5);
xlabel(ax3, 'Extracted components p');
ylabel(ax3, 'Cumulative time (s)');
title(ax3, '(c) Cumulative time (L=200, N=10^4)', 'FontWeight', 'normal');

lgd = legend(hLeg, {styles.label}, 'Orientation', 'horizontal', 'FontSize', 9);
lgd.Layout.Tile = 'north';

if strlength(savePdfPath) > 0
    exportgraphics(fig, savePdfPath, 'Resolution', 300);
    fprintf('Saved figure to %s\n', savePdfPath);
end
end
