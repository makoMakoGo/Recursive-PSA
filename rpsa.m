function [U, Y, gamma, info] = rpsa(X, p, opts)
%RPSA Recursive Principal Skewness Analysis via Householder Elimination.
%   [U, Y, gamma, info] = RPSA(X) extracts all L orthonormal principal
%   skewness directions from the N-by-L observation matrix X (N samples/
%   pixels by L bands/features, N > L) using Recursive Principal Skewness
%   Analysis (RPSA) with the higher-order power method (HOPM).
%
%   [U, Y, gamma, info] = RPSA(X, p) extracts the leading p <= L
%   orthonormal directions.
%
%   [U, Y, gamma, info] = RPSA(X, p, Name=Value) specifies options:
%     Solver   - Inner fixed-point solver:
%                  "hopm"     : RPSA with standard HOPM (default)
%                  "momentum" : RMPSA with momentum-accelerated HOPM
%     Tol      - Stopping tolerance on ||a^{(k+1)} - a^{(k)}||_2 (1e-4)
%     MaxIter  - Maximum inner iterations per stage (default: 2000 for
%                "hopm", 200 for "momentum")
%     Whiten   - Center and whiten X before forming coskewness (true)
%     Input    - Input mode:
%                  "data"   : X is an N-by-L sample matrix (default)
%                  "tensor" : X is a precomputed L-by-L-by-L coskewness S
%     Seed     - Nonnegative integer random seed for initialization (1)
%     Seeds    - Optional L-by-p ambient initial vectors (overrides Seed)
%
%   Outputs:
%     U     - L-by-p orthonormal projection matrix in whitened space
%             (satisfies U' * U = I_p).
%     Y     - N-by-p extracted skewness features (Xw * U), or [] when
%             Input="tensor".
%     gamma - p-by-1 skewness values S(u_m, u_m, u_m) along each u_m.
%     info  - Struct with timing breakdown, iteration counts, convergence
%             flags, mean vector, and whitening matrix.
%
%   Reference:
%     RPSA: Recursive Principal Skewness Analysis via Householder
%     Orthogonal Elimination (Algorithm 1, Proposition 1, and Theorem 1).

arguments
    X double {mustBeFinite, mustBeReal}
    p (1,1) double {mustBeInteger, mustBePositive} = defaultP(X)
    opts.Solver (1,1) string {mustBeMember(opts.Solver, ["hopm", "momentum"])} = "hopm"
    opts.Tol (1,1) double {mustBePositive} = 1e-4
    opts.MaxIter (1,1) double = NaN
    opts.Whiten (1,1) logical = true
    opts.Input (1,1) string {mustBeMember(opts.Input, ["data", "tensor"])} = "data"
    opts.Seed (1,1) double {mustBeInteger, mustBeNonnegative} = 1
    opts.Seeds double = []
end

momentum = (opts.Solver == "momentum");
if isnan(opts.MaxIter)
    maxIter = 2000;
    if momentum
        maxIter = 200;
    end
else
    assert(opts.MaxIter >= 1 && floor(opts.MaxIter) == opts.MaxIter, ...
        'rpsa:InvalidMaxIter', 'MaxIter must be a positive integer.');
    maxIter = opts.MaxIter;
end

% -------------------------------------------------------------------------
% 1. Preprocessing (centering, whitening, and coskewness tensor Eq. (1))
% -------------------------------------------------------------------------
whitenTime = 0;
tensorTime = 0;
mu = [];
W_whiten = [];

if opts.Input == "data"
    assert(ismatrix(X), 'rpsa:InvalidData', ...
        'When Input="data", X must be a 2-D N-by-L matrix (samples by features).');
    [N, L] = size(X);
    assert(p <= L, 'rpsa:InvalidP', 'Require p <= L (got p=%d, L=%d).', p, L);

    if opts.Whiten
        assert(N > L, 'rpsa:InsufficientSamples', ...
            'Whitening requires N > L (got N=%d, L=%d).', N, L);
        t0 = tic;
        mu = mean(X, 1);
        Xc = X - mu;
        [V, dVec] = eig((Xc' * Xc) / N, 'vector');
        assert(min(dVec) > L * eps(max(dVec)), 'rpsa:RankDeficient', ...
            'Input data covariance is numerically rank deficient.');
        Xw = ((Xc * V) ./ sqrt(dVec')) * V';
        if nargout >= 4
            W_whiten = (V ./ sqrt(dVec')) * V';
        end
        whitenTime = toc(t0);
    else
        Xw = X;
        mu = zeros(1, L);
        if nargout >= 4
            W_whiten = eye(L);
        end
    end

    t0 = tic;
    S = formCoskewness(Xw);
    tensorTime = toc(t0);
else
    assert(ndims(X) == 3 && size(X,1) == size(X,2) && size(X,2) == size(X,3), ...
        'rpsa:InvalidTensor', ...
        'When Input="tensor", X must be an L-by-L-by-L supersymmetric tensor.');
    L = size(X, 1);
    assert(p <= L, 'rpsa:InvalidP', 'Require p <= L (got p=%d, L=%d).', p, L);
    S = X;
    Xw = [];
end

if isempty(opts.Seeds)
    stream = RandStream('mt19937ar', 'Seed', opts.Seed);
    seeds = randn(stream, L, p);
else
    assert(isequal(size(opts.Seeds), [L, p]), 'rpsa:InvalidSeeds', ...
        'Seeds must have size L-by-p (%d-by-%d).', L, p);
    seeds = opts.Seeds;
end

% -------------------------------------------------------------------------
% 2. Recursive Householder Orthogonal Elimination (Algorithm 1)
% -------------------------------------------------------------------------
T = S;
W = eye(L);
U = zeros(L, p);
gamma = zeros(p, 1);
iterations = zeros(p, 1);
converged = false(p, 1);
basisTime = zeros(p, 1);
coreTime = zeros(p, 1);
solverTime = zeros(p, 1);

tSearchStart = tic;
for m = 1:p
    d = L - m + 1;
    tStage = tic;

    if d == 1
        % Final 1x1x1 residual tensor: no iteration or deflation needed
        sgn = 1 - 2 * (T(1) < 0);   % sign(T_1) with sign(0) := 1
        U(:, m) = sgn * W;
        gamma(m) = sgn * T(1);
        converged(m) = true;
        solverTime(m) = toc(tStage);
        break;
    end

    % Project ambient seed into current d-dimensional subspace
    a = normalizeUnit(W' * seeds(:, m));

    % Inner solver on reduced d x d x d core tensor T_d
    prev = a;
    if momentum
        a = innerStep(T, a, a);
    end
    for k = 1:maxIter
        if ~momentum
            prev = a;
        end
        next = innerStep(T, prev, a);
        converged(m) = (norm(next - a) < opts.Tol);
        prev = a;
        a = next;
        if converged(m)
            break;
        end
    end
    iterations(m) = k;

    % Lift direction back to R^L and record skewness gamma_m
    U(:, m) = W * a;
    Ta = reshape(reshape(T, d * d, d) * a, d, d) * a;
    gamma(m) = a' * Ta;
    solverTime(m) = toc(tStage);

    if m == p
        break;
    end

    % Householder vector v aligning a with -s * e_d (Eq. (2))
    tBasis = tic;
    v = a;
    v(d) = v(d) + (1 - 2 * (a(d) < 0));
    v = normalizeUnit(v);
    sz = d - 1;
    I = 1:sz;
    w = v(I);

    % Orthonormal basis update W_{d-1} in 4Ld flops (Eq. (7))
    W = W(:, I) - 2 * (W * v) * w';
    basisTime(m) = toc(tBasis);

    % Fused supersymmetric rank-one core update T_{d-1} in 8d^3 flops (Eqs. (4)-(6))
    tCore = tic;
    M = reshape(reshape(T, d * d, d) * v, d, d);
    q = M * v;
    c = v' * q;
    A = -2 * M(I, I) + 2 * (w * q(I)' + q(I) * w') - (8 / 3) * c * (w * w');
    T = T(I, I, I);
    T = T + w .* reshape(A, 1, sz, sz);
    T = T + reshape(w, 1, sz) .* reshape(A, sz, 1, sz);
    T = T + reshape(w, 1, 1, sz) .* A;
    coreTime(m) = toc(tCore);
end
totalSearchTime = toc(tSearchStart);

% -------------------------------------------------------------------------
% 3. Output projection and diagnostics
% -------------------------------------------------------------------------
if nargout >= 2
    if opts.Input == "data"
        Y = Xw * U;
    else
        Y = [];
    end
end

if nargout >= 4
    info = struct( ...
        'solver', opts.Solver, ...
        'iterations', iterations, ...
        'converged', converged, ...
        'whitenSeconds', whitenTime, ...
        'tensorSeconds', tensorTime, ...
        'basisSeconds', sum(basisTime), ...
        'coreSeconds', sum(coreTime), ...
        'innerSolverSeconds', sum(solverTime), ...
        'searchSeconds', totalSearchTime, ...
        'mean', mu, ...
        'whitenMatrix', W_whiten);
end
end

% =========================================================================
% Local helper functions
% =========================================================================
function p = defaultP(X)
if ndims(X) == 3
    p = size(X, 1);
else
    p = size(X, 2);
end
end

function S = formCoskewness(Xw)
[N, L] = size(Xw);
S = zeros(L, L, L);
for j = 1:L
    Z = Xw(:, 1:j);
    Mj = (Z .* Xw(:, j))' * Z / N;
    Mj = 0.5 * (Mj + Mj');
    S(j, 1:j, 1:j) = reshape(Mj, 1, j, j);
    S(1:j, j, 1:j) = reshape(Mj, j, 1, j);
    S(1:j, 1:j, j) = Mj;
end
end

function x = innerStep(T, prev, a)
d = numel(a);
x = reshape(reshape(T, d * d, d) * prev, d, d) * a;
x = normalizeUnit(x);
end

function x = normalizeUnit(x)
n = norm(x);
assert(isfinite(n) && n > 0, 'rpsa:DegenerateContraction', ...
    'Encountered zero or non-finite vector norm during iteration.');
x = x / n;
end
