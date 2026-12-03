function rows = benchmark_rpsa(X, p, seed, momentumCap, names)
%BENCHMARK_RPSA Paired single-trial runtime comparison across 6 PSA solvers.
%   rows = BENCHMARK_RPSA(X, p, seed) runs PSA, FastPSA, RPSA, MPSA,
%   FastMPSA, and RMPSA in randomized order on the exact same N-by-L
%   observation matrix X and paired stage-wise initial seeds.

arguments
    X (:,:) double {mustBeFinite, mustBeReal}
    p (1,1) double {mustBeInteger, mustBePositive}
    seed (1,1) double {mustBeInteger, mustBeNonnegative}
    momentumCap (1,1) double {mustBeInteger, mustBePositive} = 200
    names (1,:) string = ["PSA", "FastPSA", "RPSA", "MPSA", "FastMPSA", "RMPSA"]
end

[N, L] = size(X);
assert(N > L && p <= L, 'Require N > L and p <= L.');

clock = tic;
X = X - mean(X, 1);
[V, D] = eig(X' * X / N, 'vector');
assert(min(D) > L * eps(max(D)), 'Selected bands are numerically rank deficient.');
X = ((X * V) ./ sqrt(D')) * V';
pre = toc(clock);

clock = tic;
S = zeros(L, L, L);
for j = 1:L
    Z = X(:, 1:j);
    M = (Z .* X(:, j))' * Z / N;
    M = (M + M') / 2;
    S(j, 1:j, 1:j) = reshape(M, 1, j, j);
    S(1:j, j, 1:j) = reshape(M, j, 1, j);
    S(1:j, 1:j, j) = M;
end
formation = toc(clock);

stream = RandStream('mt19937ar', 'Seed', seed);
seeds = randn(stream, L, p);
order = randperm(stream, numel(names));
part = cell(1, numel(names));

for idx = order
    name = names(idx);
    ambient = ismember(name, ["PSA", "MPSA"]);
    momentum = ismember(name, ["MPSA", "FastMPSA", "RMPSA"]);
    cap = 2000;
    if momentum
        cap = momentumCap;
    end

    U = zeros(L, p);
    B = eye(L);
    P = eye(L);
    T = S;
    count = zeros(p, 1);
    converged = false(p, 1);
    basis = zeros(p, 1);
    core = basis;
    search = basis;

    for m = 1:p
        timer = tic;
        if ambient
            a = unit(P * seeds(:, m));
        else
            a = unit(B' * seeds(:, m));
        end
        if L - m + 1 > 1
            prev = a;
            if momentum
                a = step(T, a, a, P, ambient);
            end
            for k = 1:cap
                if ~momentum
                    prev = a;
                end
                next = step(T, prev, a, P, ambient);
                converged(m) = norm(next - a) < 1e-4;
                prev = a;
                a = next;
                if converged(m)
                    break;
                end
            end
            count(m) = k;
        else
            if ~ambient
                a = 1 - 2 * (T(1) < 0);
            end
            converged(m) = true;
        end
        if ambient
            U(:, m) = a;
        else
            U(:, m) = B * a;
        end
        search(m) = toc(timer);
        if m == p
            break;
        end

        timer = tic;
        if ambient
            P = eye(L) - U(:, 1:m) * U(:, 1:m)';
            basis(m) = toc(timer);
            continue
        elseif ismember(name, ["FastPSA", "FastMPSA"])
            B = null(U(:, 1:m)');
            basis(m) = toc(timer);
            timer = tic;
            T = reduce(S, B');
        else
            v = a;
            v(end) = v(end) + (1 - 2 * (a(end) < 0));
            v = unit(v);
            w = v(1:end-1);
            B = B(:, 1:end-1) - 2 * (B * v) * w';
            basis(m) = toc(timer);
            timer = tic;
            d = numel(v);
            sz = d - 1;
            I = 1:sz;
            M = reshape(reshape(T, d * d, d) * v, d, d);
            h = M * v;
            A = -2 * M(I, I) + 2 * (w * h(I)' + h(I) * w') - (8 / 3) * (v' * h) * (w * w');
            T = T(I, I, I);
            T = T + w .* reshape(A, 1, sz, sz);
            T = T + reshape(w, 1, sz) .* reshape(A, sz, 1, sz);
            T = T + reshape(w, 1, 1, sz) .* A;
        end
        core(m) = toc(timer);
    end

    % Deflation after stage m is needed only to obtain component m + 1.
    prefix = cumsum(search) + [0; cumsum(basis(1:end-1) + core(1:end-1))];
    part{idx} = table(repmat(name, p, 1), (1:p)', count, converged, basis, core, search, prefix, ...
        'VariableNames', {'method', 'stage', 'iterations', 'converged', ...
        'basisAfter', 'coreAfter', 'solver', 'prefixSeconds'});
end

rows = vertcat(part{:});
rows.N(:) = N;
rows.L(:) = L;
rows.seed(:) = seed;
rows.whitenSeconds(:) = pre;
rows.tensorSeconds(:) = formation;
end

function x = unit(x)
n = norm(x);
assert(isfinite(n) && n > 0, 'Degenerate seed or zero tensor contraction.');
x = x / n;
end

function x = step(T, prev, a, P, ambient)
d = numel(a);
x = reshape(reshape(T, d * d, d) * prev, d, d) * a;
if ambient
    x = P * x;
end
x = unit(x);
end

function T = reduce(T, R)
% Rotate modes cyclically so each contraction is a matrix product.
for k = 1:3
    b = size(T, 2);
    c = size(T, 3);
    T = permute(reshape(R * reshape(T, size(T, 1), []), size(R, 1), b, c), [2 3 1]);
end
end
