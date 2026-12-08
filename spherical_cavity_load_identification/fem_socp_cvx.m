function summaries = fem_socp_cvx(inputFile, weights, systemFile)
% FEM_SOCP_CVX Identify a tensile traction from a shared set of noisy displacements.
%
% SYNOPSIS:
%   summaries = fem_socp_cvx()
%   summaries = fem_socp_cvx(inputFile, weights)
%   summaries = fem_socp_cvx(inputFile, weights, systemFile)
%
% PARAMETERS:
%   inputFile  - MAT file with observed DOFs, dimensionless readings and scales.
%   weights    - Positive equilibrium weights, default [1, 5].
%   systemFile - Common FE system, default results/hex8_system.mat. An input
%                file that also contains A and f can serve as its own system.
%
% RETURNS:
%   summaries - One row per weight with load, residual and solver diagnostics.
%
% NOTE:
%   The unknown displacements are the free DOFs in the order used by A.
%   Eliminated symmetry-normal displacement components are exactly zero.

resultsDir = fullfile(fileparts(mfilename('fullpath')), 'results');
if nargin < 1 || isempty(inputFile)
    inputFile = fullfile(resultsDir, 'noise_03pct', 'group01', 'observations.mat');
end
if nargin < 2
    weights = [1, 5];
end
validateattributes(weights, {'numeric'}, {'vector', 'finite', 'real', 'positive'});
input = load(inputFile, 'obs_idx', 'obs_nd', 'p_ref_pa', 'u_ref_m');
if nargin < 3 || isempty(systemFile)
    fields = whos('-file', inputFile);
    if all(ismember({'A', 'f'}, {fields.name}))
        systemFile = inputFile;
    else
        systemFile = fullfile(resultsDir, 'hex8_system.mat');
    end
end
system = load(systemFile, 'A', 'f', 'p_ref_pa', 'u_ref_m');
assert(system.p_ref_pa == input.p_ref_pa && system.u_ref_m == input.u_ref_m, ...
    'The common FE equations and observation group require the same reference scales.');
A = system.A;
f = system.f(:);
observed = double(input.obs_idx(:));
measured = input.obs_nd(:);
n = size(A, 1);
assert(issparse(A) && size(A, 2) == n && numel(f) == n);
assert(numel(observed) == numel(measured) && numel(unique(observed)) == numel(observed));
assert(all(observed >= 1 & observed <= n & observed == floor(observed)));
results = cell(numel(weights), 1);
outputDir = fileparts(inputFile);
if strlength(outputDir) == 0
    outputDir = pwd;
end
if any(weights >= 1000)
    unitResponse = A \ f;
end

for k = 1:numel(weights)
    weight = weights(k);
    startTime = tic;
    cvx_begin
        cvx_solver sdpt3
        cvx_precision best
        variables v(n) p_nd
        if weight >= 1000
            % Recover the free displacement as unitResponse * p_nd + v / weight.
            minimize(norm(A * v, 2) ...
                + norm(v(observed) / weight + unitResponse(observed) * p_nd - measured, 2))
        else
            minimize(weight * norm(A * v - p_nd * f, 2) + norm(v(observed) - measured, 2))
        end
        subject to
            p_nd >= 0;
    cvx_end
    elapsed = toc(startTime);
    assert(strcmp(cvx_status, 'Solved'), 'CVX returned %s for weight %g.', cvx_status, weight);

    if weight >= 1000
        free_u_nd = unitResponse * p_nd + v / weight;
        coordinates = 'u=h*p+v/weight';
    else
        free_u_nd = v;
        coordinates = 'u';
    end
    eq = norm(A * free_u_nd - p_nd * f, 2);
    data = norm(free_u_nd(observed) - measured, 2);
    objective = weight * eq + data;
    assert(isfinite(objective) && p_nd >= 0);
    assert(abs(objective - cvx_optval) <= 1e-6 * max(1, abs(objective)), ...
        'Independent objective and CVX objective disagree.');
    report = struct('equilibrium_weight', weight, 'p_nd', p_nd, ...
        'p_hat_pa', p_nd * input.p_ref_pa, 'equilibrium_norm', eq, ...
        'data_norm', data, 'loss', objective, 'relative_free_equilibrium_residual', ...
        eq / norm(p_nd * f, 2), 'observation_fit_rms_m', ...
        input.u_ref_m * data / sqrt(numel(measured)), 'solver', 'SDPT3', ...
        'coordinates', coordinates, 'cvx_status', cvx_status, 'cvx_optval', cvx_optval, ...
        'cvx_slvtol', cvx_slvtol, 'solve_seconds', elapsed);
    output = fullfile(outputDir, sprintf('socp_w%g.mat', weight));
    staged = [tempname(outputDir), '.mat'];
    save(staged, 'free_u_nd', 'report', 'observed', 'measured');
    movefile(staged, output, 'f');
    fprintf('Equilibrium weight %g: p_nd = %.10g, P = %.9g Pa, objective = %.10g, time = %.2f s\n', ...
        weight, p_nd, report.p_hat_pa, objective, elapsed);
    results{k} = report;
end
summaries = struct2table(vertcat(results{:}));
end
