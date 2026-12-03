function run_salinas_timings(matFile, outDir)
%RUN_SALINAS_TIMINGS Run the full 30-trial Salinas scaling suite from scratch.
%   RUN_SALINAS_TIMINGS() looks for data/Salinas.mat (224-band AVIRIS
%   Salinas scene) and writes resumable per-trial CSV logs to
%   runs/salinas-timing-repro/.
%
%   RUN_SALINAS_TIMINGS(matFile, outDir) uses custom input/output paths.
%
%   Note: Pre-aggregated 30-trial results are already provided in
%   benchmarks/salinas_summary.csv and benchmarks/salinas_cumulative_L200.csv.
%   Run benchmarks/plot_fig2_table2.m to reproduce Figure 2 and Table II
%   immediately without re-running this multi-hour benchmark.

arguments
    matFile (1,1) string = ""
    outDir (1,1) string = ""
end

benchDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(benchDir);

if strlength(matFile) == 0
    matFile = fullfile(projectRoot, 'data', 'Salinas.mat');
end
if strlength(outDir) == 0
    outDir = fullfile(projectRoot, 'runs', 'salinas-timing-repro');
end

assert(isfile(matFile), 'run_salinas_timings:MissingDataset', ...
    ['Salinas dataset not found at: %s\n' ...
     'Download Salinas.mat (512x217x224 raw AVIRIS Salinas scene) from:\n' ...
     '  https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes\n' ...
     'and place it at data/Salinas.mat (or pass its path to run_salinas_timings).'], ...
    matFile);

if ~isfolder(outDir)
    mkdir(outDir);
end

% Exclude Salinas water-absorption bands (108:112, 154:167) and band 224 -> 204 bands
available = setdiff(1:224, [108:112, 154:167, 224]);
settings = unique([ ...
    (20:20:200)', repmat(10000, 10, 1); ...
    repmat(120, 12, 1), (2500:2500:30000)'], 'rows', 'stable');

for rep = 1:30
    for i = 1:size(settings, 1)
        L = settings(i, 1);
        N = settings(i, 2);
        dest = fullfile(outDir, sprintf('L%03d_N%05d_trial%02d.csv', L, N, rep));
        if isfile(dest)
            continue;
        end
        bands = available(round(linspace(1, numel(available), L)));
        fprintf('Running L=%3d, N=%5d, trial=%2d/30 ...\n', L, N, rep);
        rows = run_salinas(matFile, bands, N, L, rep);
        tmpFile = dest + ".part";
        writetable(rows, tmpFile, 'FileType', 'text', 'Delimiter', ',');
        movefile(tmpFile, dest);
    end
end
fprintf('All trials saved to %s\n', outDir);
end
