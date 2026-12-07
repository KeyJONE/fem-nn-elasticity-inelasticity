function run_paired_socp()
% RUN_PAIRED_SOCP Solve the two positive traction inversions for each observation group.
%
% SYNOPSIS:
%   run_paired_socp()
%
% NOTE:
%   Reuse completed solutions after checking them against the group observations.

root = fullfile(fileparts(mfilename('fullpath')), 'results', 'graded_20_groups');
systemFile = fullfile(root, 'group01', 'inverse_input.mat');
system = load(systemFile, 'A', 'f');
for group = 1:20
    folder = fullfile(root, sprintf('group%02d', group));
    if group == 1
        inputFile = systemFile;
        obs = load(inputFile, 'obs_idx', 'obs_nd');
    else
        inputFile = fullfile(folder, 'observations.mat');
        obs = load(inputFile, 'obs_idx', 'obs_nd', 'group_id');
        assert(obs.group_id == group);
    end
    for weight = [1, 5]
        fprintf('Group %02d, equilibrium weight %g\n', group, weight);
        output = fullfile(folder, sprintf('socp_eq%g.mat', weight));
        if isfile(output)
            saved = load(output);
            report = saved.report;
            assert(strcmp(report.cvx_status, 'Solved') && report.equilibrium_weight == weight);
            if group > 1 || isfield(saved, 'observed')
                assert(isequal(saved.observed(:), double(obs.obs_idx(:))) && isequal(saved.measured(:), obs.obs_nd(:)));
            end
            dataNorm = norm(saved.free_u_nd(obs.obs_idx) - obs.obs_nd(:));
            eqNorm = norm(system.A * saved.free_u_nd - system.f * report.p_nd);
            assert(abs(dataNorm - report.data_norm) < 1e-10 && abs(eqNorm - report.equilibrium_norm) < 1e-10, ...
                'Saved solution does not reproduce the residuals for group %d, weight %g.', group, weight);
            continue
        end
        fem_socp_cvx(inputFile, weight, systemFile);
    end
end
end
