function results = solve_refined_q4_reference(outputFile)
% SOLVE_REFINED_Q4_REFERENCE Solve the perforated plate using small-strain Q4 elements.
%
% SYNOPSIS:
%   results = solve_refined_q4_reference(outputFile)
%
% PARAMETERS:
%   outputFile - Optional MAT file. The default is data/refined_q4_reference.mat.
%
% RETURNS:
%   results - Fine-mesh displacement, strain, stress, reactions and checks.
%
% NOTE:
%   E = 1000 Pa, nu = 0.3, plane stress, and unit thickness are used.
%   The left edge has u = 0 and the bottom edge has u = v = 0.
%   Top traction is [tx, ty] = [-10*x, 0] Pa; other edges are traction-free.
%   Strain arrays store [epsilon_xx, epsilon_yy, gamma_xy]; gamma_xy = 2*epsilon_xy.
%   Two uniform Q4 refinements of the training mesh give the reference mesh.

caseRoot = fileparts(fileparts(mfilename('fullpath')));
if nargin < 1
    outputFile = fullfile(caseRoot, 'data', 'refined_q4_reference.mat');
end
mesh = load(fullfile(caseRoot, 'data', 'coarse_system.mat'), 'node_coord', 'element');
nodes = double(mesh.node_coord);
elements = double(mesh.element) + 1; % Stored connectivity is zero-based.
[nodes, elements] = refine_q4(nodes, elements);
coarse = solve_q4(nodes, elements, 1000, 0.3);
[nodes, elements] = refine_q4(nodes, elements);
results = solve_q4(nodes, elements, 1000, 0.3);
results.coarseChecks = coarse.checks;
results.checks.energyRelativeChange = abs(results.checks.strainEnergy - coarse.checks.strainEnergy)/results.checks.strainEnergy;
results.checks.topDisplacementRelativeChange = norm(results.topDisplacement - coarse.topDisplacement, 'fro')/norm(results.topDisplacement, 'fro');
results.strainTensorNodal = results.strainEngineeringNodal;
results.strainTensorNodal(:, 3) = results.strainTensorNodal(:, 3)/2;
save(outputFile, '-struct', 'results', '-v7');
disp(results.checks);
disp('Top boundary samples: x, u, v');
disp([results.topSampleX, results.topDisplacement]);
end

function [newNodes, newElements] = refine_q4(nodes, elements)
% REFINE_Q4 Split every quadrilateral into four and project hole midpoints.
nNode = size(nodes, 1); nElement = size(elements, 1);
edges = [elements(:, [1, 2]); elements(:, [2, 3]); elements(:, [3, 4]); elements(:, [4, 1])];
[uniqueEdges, ~, edgeIndex] = unique(sort(edges, 2), 'rows');
midpoints = (nodes(uniqueEdges(:, 1), :) + nodes(uniqueEdges(:, 2), :))/2;
count = accumarray(edgeIndex, 1);
radius1 = vecnorm(nodes(uniqueEdges(:, 1), :) - [0.5, 0.5], 2, 2);
radius2 = vecnorm(nodes(uniqueEdges(:, 2), :) - [0.5, 0.5], 2, 2);
hole = count == 1 & abs(radius1 - 0.1) < 1e-6 & abs(radius2 - 0.1) < 1e-6;
radial = midpoints(hole, :) - [0.5, 0.5];
midpoints(hole, :) = [0.5, 0.5] + 0.1*radial./vecnorm(radial, 2, 2);
centers = (nodes(elements(:, 1), :) + nodes(elements(:, 2), :) + nodes(elements(:, 3), :) + nodes(elements(:, 4), :))/4;
newNodes = [nodes; midpoints; centers];
mid = reshape(edgeIndex, nElement, 4) + nNode;
center = (1:nElement)' + nNode + size(uniqueEdges, 1);
newElements = [elements(:, 1), mid(:, 1), center, mid(:, 4); mid(:, 1), elements(:, 2), mid(:, 2), center; center, mid(:, 2), elements(:, 3), mid(:, 3); mid(:, 4), center, mid(:, 3), elements(:, 4)];
end

function result = solve_q4(nodes, elements, E, nu)
% SOLVE_Q4 Assemble fully integrated displacement-based plane-stress Q4 FEM.
nNode = size(nodes, 1); nElement = size(elements, 1); nDof = 2*nNode;
thickness = 1;
D = E/(1 - nu^2)*[1, nu, 0; nu, 1, 0; 0, 0, (1 - nu)/2];
a = 1/sqrt(3); gauss = [-a, -a; a, -a; a, a; -a, a];
rows = zeros(64*nElement, 1); cols = rows; values = rows;
area = zeros(nElement, 1); minJacobian = inf; patchError = 0;
for e = 1:nElement
    ids = elements(e, :); xy = nodes(ids, :);
    dofs = reshape([2*ids - 1; 2*ids], 8, 1); Ke = zeros(8);
    affine = reshape([0.013*xy(:, 1) - 0.007*xy(:, 2) + 0.1, 0.005*xy(:, 1) + 0.009*xy(:, 2) - 0.2]', [], 1);
    for q = 1:4
        [~, B, detJ] = q4_kinematics(xy, gauss(q, 1), gauss(q, 2));
        Ke = Ke + B'*D*B*detJ*thickness;
        area(e) = area(e) + detJ;
        minJacobian = min(minJacobian, detJ);
        patchError = max(patchError, norm(B*affine - [0.013; 0.009; -0.002], inf));
    end
    [rr, cc] = ndgrid(dofs, dofs); index = (e - 1)*64 + (1:64);
    rows(index) = rr(:); cols(index) = cc(:); values(index) = Ke(:);
end
K = sparse(rows, cols, values, nDof, nDof);
edges = [elements(:, [1, 2]); elements(:, [2, 3]); elements(:, [3, 4]); elements(:, [4, 1])];
[edges, ~, edgeIndex] = unique(sort(edges, 2), 'rows');
edges = edges(accumarray(edgeIndex, 1) == 1, :);
topEdges = edges(all(abs(reshape(nodes(edges, 2), size(edges)) - 1) < 1e-7, 2), :);
force = zeros(nDof, 1);
for e = 1:size(topEdges, 1)
    ids = topEdges(e, :); xy = nodes(ids, :);
    jacobian = norm(xy(2, :) - xy(1, :))/2;
    for s = [-a, a]
        N = [(1 - s)/2, (1 + s)/2]; x = N*xy(:, 1);
        force(2*ids - 1) = force(2*ids - 1) + N'*(-10*x)*jacobian*thickness;
    end
end
bottom = find(abs(nodes(:, 2)) < 1e-7); left = find(abs(nodes(:, 1)) < 1e-7);
fixed = unique([2*bottom - 1; 2*bottom; 2*left - 1]);
free = setdiff((1:nDof)', fixed); U = zeros(nDof, 1);
U(free) = K(free, free)\force(free);
residual = K*U - force;
reaction = zeros(nDof, 1); reaction(fixed) = residual(fixed);
strainGP = zeros(nElement, 4, 3); gaussCoordinates = zeros(nElement, 4, 2);
strainSum = zeros(nNode, 3); nodeWeight = zeros(nNode, 1);
for e = 1:nElement
    ids = elements(e, :); xy = nodes(ids, :);
    dofs = reshape([2*ids - 1; 2*ids], 8, 1);
    Ng = zeros(4); strain = zeros(4, 3);
    for q = 1:4
        [N, B] = q4_kinematics(xy, gauss(q, 1), gauss(q, 2));
        Ng(q, :) = N; strain(q, :) = (B*U(dofs))';
        gaussCoordinates(e, q, :) = N*xy;
    end
    strainGP(e, :, :) = strain;
    extrapolated = Ng\strain;
    strainSum(ids, :) = strainSum(ids, :) + area(e)*extrapolated;
    nodeWeight(ids) = nodeWeight(ids) + area(e);
end
strainNodal = strainSum./nodeWeight;
displacement = reshape(U, 2, [])';
top = find(abs(nodes(:, 2) - 1) < 1e-7); [~, order] = sort(nodes(top, 1)); top = top(order);
sampleX = (0:0.5:2)'; sampleU = interp1(nodes(top, 1), displacement(top, :), sampleX);
nodalForces = reshape(force, 2, [])'; nodalReaction = reshape(reaction, 2, [])';
moment = @(f) sum(nodes(:, 1).*f(:, 2) - nodes(:, 2).*f(:, 1));
checks = struct('nNodes', nNode, 'nElements', nElement, 'minimumGaussJacobian', minJacobian, 'area', sum(area), 'exactArea', 2 - pi*0.1^2, 'affineStrainError', patchError, 'relativeFreeResidual', norm(residual(free))/norm(force(free)), 'appliedForce', sum(nodalForces), 'reactionForce', sum(nodalReaction), 'forceBalance', sum(nodalForces + nodalReaction), 'appliedMoment', moment(nodalForces), 'reactionMoment', moment(nodalReaction), 'strainEnergy', 0.5*U'*K*U, 'externalWork', U'*force, 'maxDisplacementMagnitude', max(vecnorm(displacement, 2, 2)));
assert(patchError < 1e-10 && checks.relativeFreeResidual < 1e-8);
assert(norm(checks.appliedForce - [-20, 0]) < 1e-7 && abs(checks.appliedMoment - 20) < 1e-7);
assert(norm(checks.forceBalance) < 1e-6 && abs(checks.appliedMoment + checks.reactionMoment) < 1e-6);
assert(abs(2*checks.strainEnergy - checks.externalWork) < 1e-8);
result = struct('nodes', nodes, 'elements', elements, 'displacement', displacement, 'strainEngineeringNodal', strainNodal, 'strainEngineeringGauss', strainGP, 'gaussCoordinates', gaussCoordinates, 'stressNodal', strainNodal*D', 'force', force, 'reaction', reaction, 'fixedDofs', fixed, 'E', E, 'nu', nu, 'thickness', thickness, 'checks', checks, 'topSampleX', sampleX, 'topDisplacement', sampleU);
fprintf('Solved %d Q4 elements, %d nodes.\n', nElement, nNode);
end

function [N, B, detJ] = q4_kinematics(xy, xi, eta)
% Q4_KINEMATICS Return shape functions and the engineering-strain B matrix.
N = [(1 - xi)*(1 - eta), (1 + xi)*(1 - eta), (1 + xi)*(1 + eta), (1 - xi)*(1 + eta)]/4;
dN = [-(1 - eta), 1 - eta, 1 + eta, -(1 + eta); -(1 - xi), -(1 + xi), 1 + xi, 1 - xi]/4;
J = dN*xy; detJ = det(J);
assert(detJ > 0, 'Non-positive Q4 Jacobian.');
gradient = J\dN;
B = zeros(3, 8);
B(1, 1:2:end) = gradient(1, :); B(2, 2:2:end) = gradient(2, :);
B(3, 1:2:end) = gradient(2, :); B(3, 2:2:end) = gradient(1, :);
end
