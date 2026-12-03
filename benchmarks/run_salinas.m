function rows = run_salinas(matFile, bands, nPixels, p, seed)
%RUN_SALINAS Run one paired AVIRIS Salinas trial across all 6 solvers.
%   Supports Salinas .mat files storing the 3-D cube under 'salinas',
%   'him', 'salinas_corrected', or any single 3-D numeric array.
%
%   Example:
%     rows = run_salinas('data/Salinas.mat', 1:20, 10000, 20, 1);

arguments
    matFile (1,1) string
    bands (1,:) double {mustBePositive, mustBeInteger}
    nPixels (1,1) double {mustBePositive, mustBeInteger}
    p (1,1) double {mustBePositive, mustBeInteger}
    seed (1,1) double {mustBeNonnegative, mustBeInteger}
end

assert(isfile(matFile), 'run_salinas:FileNotFound', ...
    'Salinas MAT file not found: %s', matFile);
assert(numel(unique(bands)) == numel(bands), 'Repeated band index.');

cube = loadHyperspectralCube(matFile);
pixels = reshape(cube, [], size(cube, 3));

stream = RandStream('mt19937ar', 'Seed', seed);
indices = randperm(stream, size(pixels, 1), nPixels);
rows = benchmark_rpsa(double(pixels(indices, bands)), p, seed);
end

function cube = loadHyperspectralCube(matFile)
s = load(matFile);
preferred = {'him', 'salinas', 'salinas_corrected'};
for k = 1:numel(preferred)
    if isfield(s, preferred{k}) && isnumeric(s.(preferred{k})) && ndims(s.(preferred{k})) == 3
        cube = s.(preferred{k});
        return;
    end
end
fields = fieldnames(s);
for k = 1:numel(fields)
    val = s.(fields{k});
    if isnumeric(val) && ndims(val) == 3
        cube = val;
        return;
    end
end
error('run_salinas:InvalidMat', 'No 3-D hyperspectral array found in %s.', matFile);
end
