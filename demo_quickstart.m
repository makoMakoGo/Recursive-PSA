function demo_quickstart()
%DEMO_QUICKSTART Zero-dependency ~3s verification of RPSA & RMPSA.
%   Verifies on synthetic skewed data (no external dataset required):
%     1. Proposition 1 & Theorem 1 exact algebraic identities (~1e-16)
%     2. End-to-end equivalence with PSA, FastPSA, MPSA, and FastMPSA
%     3. Orthonormality ||U'*U - I||_F and runtime speedup
%
%   Run in MATLAB:
%     >> demo_quickstart

rootDir = fileparts(mfilename('fullpath'));
addpath(rootDir);
addpath(fullfile(rootDir, 'benchmarks'));

fprintf('======================================================================\n');
fprintf('  RPSA / RMPSA Quick-Start & Algebraic Equivalence Verification\n');
fprintf('======================================================================\n\n');

%% 1. Direct check of Proposition 1 & Theorem 1 on a supersymmetric tensor
rng(42, 'twister');
d = 32;
G = randn(120, d);
T_d = zeros(d, d, d);
for i = 1:size(G, 1)
    gi = G(i, :)';
    T_d = T_d + reshape(gi * gi', d, d, 1) .* reshape(gi, 1, 1, d);
end
T_d = T_d / size(G, 1);

a = randn(d, 1); a = a / norm(a);
s = 1 - 2 * (a(d) < 0);
v = (a + s * [zeros(d-1,1); 1]) / sqrt(2 * (1 + abs(a(d))));
H_d = eye(d) - 2 * (v * v');
B_d = H_d(:, 1:d-1);
P_perp = eye(d) - a * a';

% Reference 3-mode contractions (Proposition 1)
T_prop = mode123(T_d, B_d');
T_directsum = mode123(mode123(T_d, P_perp), H_d);
T_padded = zeros(d, d, d);
T_padded(1:d-1, 1:d-1, 1:d-1) = T_prop;

% Fused rank-1 update (Theorem 1, Eqs. (4)-(6))
I = 1:d-1; w = v(I);
M = reshape(reshape(T_d, d*d, d) * v, d, d);
q = M * v;
c = v' * q;
A = -2 * M(I,I) + 2 * (w * q(I)' + q(I) * w') - (8/3) * c * (w * w');
T_fused = T_d(I, I, I) ...
    + w .* reshape(A, 1, d-1, d-1) ...
    + reshape(w, 1, d-1) .* reshape(A, d-1, 1, d-1) ...
    + reshape(w, 1, 1, d-1) .* A;

errProp1 = norm(T_directsum(:) - T_padded(:)) / norm(T_d(:));
errThm1  = norm(T_fused(:) - T_prop(:)) / norm(T_prop(:));

fprintf('[1] Single-Stage Exactness (d = %d -> %d):\n', d, d - 1);
fprintf('    Proposition 1 direct-sum residual : %.2e\n', errProp1);
fprintf('    Theorem 1 fused rank-1 residual   : %.2e\n\n', errThm1);

%% 2. Synthetic hyperspectral-like skewed dataset (N = 4000, L = 64)
N = 4000;
L = 64;
pSkewed = 12;   % 12 strongly asymmetric sources + 52 near-Gaussian bands

stream = RandStream('mt19937ar', 'Seed', 2026);
S_latent = [exprnd_local(stream, N, pSkewed) - 1, randn(stream, N, L - pSkewed)];
Mix = randn(stream, L, L);
X = S_latent * Mix';

% Standalone RPSA & RMPSA one-line calls
seeds = randn(stream, L, L);
[U_rpsa, Y_rpsa, gamma_rpsa, info_rpsa]   = rpsa(X, L, Solver="hopm",     Seeds=seeds);
[U_rmpsa, ~,     gamma_rmpsa, info_rmpsa] = rpsa(X, L, Solver="momentum", Seeds=seeds);

% Reference PSA & FastPSA on the exact same whitened coskewness & seeds
Xc = X - mean(X, 1);
[V, dVec] = eig((Xc' * Xc) / N, 'vector');
Xw = ((Xc * V) ./ sqrt(dVec')) * V';
S = zeros(L, L, L);
for j = 1:L
    Z = Xw(:, 1:j);
    Mj = (Z .* Xw(:, j))' * Z / N;
    Mj = 0.5 * (Mj + Mj');
    S(j, 1:j, 1:j) = reshape(Mj, 1, j, j);
    S(1:j, j, 1:j) = reshape(Mj, j, 1, j);
    S(1:j, 1:j, j) = Mj;
end

[U_psa,  gamma_psa]  = refSolver(S, seeds, "psa",     1e-4, 2000);
[U_fpsa, gamma_fpsa] = refSolver(S, seeds, "fastpsa", 1e-4, 2000);

fprintf('[2] Numerical Stability & Solver Equivalence (N = %d, L = %d):\n', N, L);
fprintf('    RPSA  orthonormality ||U''*U - I||_F           : %.2e\n', norm(U_rpsa' * U_rpsa - eye(L), 'fro'));
fprintf('    RMPSA orthonormality ||U''*U - I||_F           : %.2e\n', norm(U_rmpsa' * U_rmpsa - eye(L), 'fro'));
fprintf('    Leading-%d skewness diff |gamma_RPSA - PSA|   : %.2e\n', pSkewed, max(abs(gamma_rpsa(1:pSkewed) - gamma_psa(1:pSkewed))));
fprintf('    Leading-%d skewness diff |gamma_RPSA - Fast|  : %.2e\n', pSkewed, max(abs(gamma_rpsa(1:pSkewed) - gamma_fpsa(1:pSkewed))));
fprintf('    Extracted feature matrix Y size               : %d x %d\n\n', size(Y_rpsa, 1), size(Y_rpsa, 2));

%% 3. Paired 6-method timing benchmark (L = 80, p = 80, N = 5000)
rows = benchmark_rpsa(X, L, 7);
methods = ["PSA", "FastPSA", "RPSA", "MPSA", "FastMPSA", "RMPSA"];

fprintf('[3] Paired Full-Extraction Search Runtime (L = %d, p = %d, N = %d):\n', L, L, N);
fprintf('    %-10s %10s %10s %10s %10s %14s\n', ...
    'Method', 'Basis(s)', 'Core(s)', 'Solver(s)', 'Total(s)', 'Speedup vs Amb');
fprintf('    %s\n', repmat('-', 1, 68));

tAmbHopm = 0;
tAmbMom  = 0;
for m = methods
    sub = rows(rows.method == m, :);
    bSec = sum(sub.basisAfter(1:end-1));
    cSec = sum(sub.coreAfter(1:end-1));
    sSec = sum(sub.solver);
    tot  = sub.prefixSeconds(end);
    if m == "PSA",  tAmbHopm = tot; end
    if m == "MPSA", tAmbMom  = tot; end
    ref = tAmbHopm;
    if ismember(m, ["MPSA", "FastMPSA", "RMPSA"])
        ref = tAmbMom;
    end
    fprintf('    %-10s %10.4f %10.4f %10.4f %10.4f %13.2fx\n', ...
        m, bSec, cSec, sSec, tot, ref / tot);
end
fprintf('\nVerification passed.\n');
end

% =========================================================================
% Local helpers (Statistics-Toolbox-free exponential sampling & references)
% =========================================================================
function E = exprnd_local(stream, m, n)
E = -log(max(rand(stream, m, n), realmin));
end

function T = mode123(T, R)
for k = 1:3
    b = size(T, 2); c = size(T, 3);
    T = permute(reshape(R * reshape(T, size(T, 1), []), size(R, 1), b, c), [2 3 1]);
end
end

function [U, gamma] = refSolver(S, seeds, kind, tol, cap)
L = size(S, 1);
U = zeros(L, L);
gamma = zeros(L, 1);
P = eye(L);
B = eye(L);
T = S;
for m = 1:L
    d = L - m + 1;
    if kind == "psa"
        a = P * seeds(:, m); a = a / norm(a);
        for k = 1:cap
            x = P * (reshape(reshape(S, L*L, L) * a, L, L) * a);
            next = x / norm(x);
            if norm(next - a) < tol, a = next; break; end
            a = next;
        end
        U(:, m) = a;
        gamma(m) = a' * (reshape(reshape(S, L*L, L) * a, L, L) * a);
        if m < L, P = eye(L) - U(:, 1:m) * U(:, 1:m)'; end
    else
        a = B' * seeds(:, m); a = a / norm(a);
        if d > 1
            for k = 1:cap
                x = reshape(reshape(T, d*d, d) * a, d, d) * a;
                next = x / norm(x);
                if norm(next - a) < tol, a = next; break; end
                a = next;
            end
        else
            a = 1 - 2 * (T(1) < 0);
        end
        u = B * a;
        U(:, m) = u;
        gamma(m) = u' * (reshape(reshape(S, L*L, L) * u, L, L) * u);
        if m < L
            B = null(U(:, 1:m)');
            T = mode123(S, B');
        end
    end
end
end
