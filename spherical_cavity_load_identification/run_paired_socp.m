function run_paired_socp(noisePercent)
% RUN_PAIRED_SOCP Solve the paired load inversions for one or both noise levels.
%
% SYNOPSIS:
%   run_paired_socp()
%   run_paired_socp(3)
%   run_paired_socp(9)
%
% PARAMETERS:
%   noisePercent - Noise standard deviation as a percentage of U_ref (3 or 9).
%
% NOTE:
%   Reuse saved solutions after checking their observations and FE residuals.

if nargin == 0
    noiseLevels = [3, 9];
else
    validateattributes(noisePercent, {'numeric'}, {'real', 'scalar', 'finite'});
    assert(ismember(noisePercent, [3, 9]), 'Choose 3 or 9 percent noise.');
    noiseLevels = noisePercent;
end
root = fullfile(fileparts(mfilename('fullpath')), 'results');
systemFile = fullfile(root, 'hex8_system.mat');
system = load(systemFile, 'A', 'f', 'u_ref_m', 'p_ref_pa');
for noise = noiseLevels
    groups = 2:6;
    if noise == 3
        groups = 1:20;
    end
    for group = groups
        folder = fullfile(root, sprintf('noise_%02dpct', noise), sprintf('group%02d', group));
        inputFile = fullfile(folder, 'observations.mat');
        obs = load(inputFile);
        assert(obs.group_id == group && abs(obs.noise_fraction - noise / 100) < eps ...
            && obs.u_ref_m == system.u_ref_m && obs.p_ref_pa == system.p_ref_pa, ...
            'Observation group, noise level or reference scale mismatch in %s.', inputFile);
        weights = [1, 5];
        if group >= 2 && group <= 6
            weights = [1, 5, 10, 1000, 3000];
            if noise == 3
                weights(end + 1) = 5000;
            end
        end
        for weight = weights
            output = fullfile(folder, sprintf('socp_w%g.mat', weight));
            if isfile(output)
                saved = load(output);
                report = saved.report;
                assert(strcmp(report.cvx_status, 'Solved') && strcmp(report.solver, 'SDPT3') ...
                    && report.equilibrium_weight == weight && isfinite(report.p_nd) && report.p_nd >= 0);
                assert(isequal(saved.observed(:), double(obs.obs_idx(:))) ...
                    && isequal(saved.measured(:), obs.obs_nd(:)), 'Observation mismatch in %s.', output);
                dataNorm = norm(saved.free_u_nd(obs.obs_idx) - obs.obs_nd(:));
                eqNorm = norm(system.A * saved.free_u_nd - system.f(:) * report.p_nd);
                objective = weight * eqNorm + dataNorm;
                assert(abs(dataNorm - report.data_norm) < 1e-10 && abs(eqNorm - report.equilibrium_norm) < 1e-10 ...
                    && abs(objective - report.loss) < 1e-8 * max(1, objective) ...
                    && abs(objective - report.cvx_optval) <= 1e-6 * max(1, objective), ...
                    'Saved solution does not reproduce the original objective in %s.', output);
            else
                fprintf('Noise %g%%, group %02d, equilibrium weight %g\n', noise, group, weight);
                fem_socp_cvx(inputFile, weight, systemFile);
            end
        end
    end
end
end
