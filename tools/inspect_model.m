%% inspect_model.m
% Probe COMSOL 6.4 model tags, parameters, study/dataset structure,
% and test extracting eigenfrequencies and localization ratio at m = -0.68.

clear; clc;

%% 1. Initialize COMSOL LiveLink for MATLAB
mli_path = 'D:\COMSOL\COMSOL64\Multiphysics\mli';
if exist(mli_path, 'dir') && isempty(which('mphload'))
    addpath(mli_path);
end

try
    % Check if already connected by calling mphversion
    mphversion;
catch
    try
        mphstart(2036);
    catch
        fprintf('No active COMSOL server on port 2036. Starting comsolmphserver...\n');
        server_exe = 'D:\COMSOL\COMSOL64\Multiphysics\bin\win64\comsolmphserver.exe';
        if ~exist(server_exe, 'file')
            error('Cannot find comsolmphserver.exe at %s', server_exe);
        end
        system(sprintf('start "" "%s" -port 2036 -silent', server_exe));
        connected = false;
        for attempt = 1:30
            pause(1.5);
            try
                mphstart(2036);
                connected = true;
                break;
            catch
            end
        end
        if ~connected
            error('Failed to connect to COMSOL mphserver on port 2036.');
        end
    end
end

import com.comsol.model.*
import com.comsol.model.util.*

%% 2. Locate and load model
script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    work_dir = 'D:\project\2Dband';
else
    work_dir = fileparts(script_dir);
end

mph_candidates = {
    fullfile(work_dir, 'model', 'band2_2D.mph')
    fullfile(work_dir, 'model', '2Dband.mph')
    fullfile(work_dir, 'band2_2D.mph')
    fullfile(work_dir, '2Dband.mph')
};
mph_path = '';
for i = 1:numel(mph_candidates)
    if exist(mph_candidates{i}, 'file')
        mph_path = mph_candidates{i};
        break;
    end
end
if isempty(mph_path)
    error('Neither band2_2D.mph nor 2Dband.mph found in %s or %s', work_dir, fullfile(work_dir, 'model'));
end

fprintf('Loading model: %s\n', mph_path);
t_load = tic;
model = mphload(mph_path);
fprintf('Model loaded in %.2f s.\n\n', toc(t_load));

%% 3. Print Component, Physics, Geometry, Mesh, Operator, Study, Solution, Dataset Tags
fprintf('=== Model Structure ===\n');

comp_tags = cell(model.component().tags());
fprintf('Components (%d): %s\n', numel(comp_tags), strjoin(comp_tags, ', '));

for i = 1:numel(comp_tags)
    ctag = comp_tags{i};
    fprintf('\n--- Component: %s ---\n', ctag);
    comp = model.component(ctag);

    geom_tags = cell(comp.geom().tags());
    fprintf('  Geometry tags: %s\n', strjoin(geom_tags, ', '));

    mesh_tags = cell(comp.mesh().tags());
    fprintf('  Mesh tags    : %s\n', strjoin(mesh_tags, ', '));

    phys_tags = cell(comp.physics().tags());
    phys_desc = cell(size(phys_tags));
    for j = 1:numel(phys_tags)
        ptag = phys_tags{j};
        ptype = char(comp.physics(ptag).getType());
        phys_desc{j} = sprintf('%s (%s)', ptag, ptype);
    end
    fprintf('  Physics tags : %s\n', strjoin(phys_desc, ', '));

    cpl_tags = cell(comp.cpl().tags());
    cpl_desc = cell(size(cpl_tags));
    for j = 1:numel(cpl_tags)
        otag = cpl_tags{j};
        otype = char(comp.cpl(otag).getType());
        cpl_desc{j} = sprintf('%s (%s)', otag, otype);
    end
    fprintf('  Operators    : %s\n', strjoin(cpl_desc, ', '));
end

study_tags = cell(model.study().tags());
fprintf('\nStudies (%d): %s\n', numel(study_tags), strjoin(study_tags, ', '));
for i = 1:numel(study_tags)
    stag = study_tags{i};
    feat_tags = cell(model.study(stag).feature().tags());
    fprintf('  Study %s features: %s\n', stag, strjoin(feat_tags, ', '));
    for j = 1:numel(feat_tags)
        ftag = feat_tags{j};
        ftype = char(model.study(stag).feature(ftag).getType());
        fprintf('    - %s (%s)\n', ftag, ftype);
        if strcmpi(ftype, 'Eigenfrequency')
            try
                neigs_val = char(model.study(stag).feature(ftag).getString('neigs'));
                shift_val = char(model.study(stag).feature(ftag).getString('shift'));
                fprintf('      neigs=%s, shift=%s\n', neigs_val, shift_val);
            catch
            end
        end
    end
end

sol_tags = cell(model.sol().tags());
fprintf('\nSolutions (%d): %s\n', numel(sol_tags), strjoin(sol_tags, ', '));

dset_tags = cell(model.result().dataset().tags());
fprintf('Datasets (%d): %s\n', numel(dset_tags), strjoin(dset_tags, ', '));
for i = 1:numel(dset_tags)
    dtag = dset_tags{i};
    dtype = char(model.result().dataset(dtag).getType());
    sol_ref = '';
    try
        sol_ref = char(model.result().dataset(dtag).getString('solution'));
    catch
    end
    fprintf('  - %s (type=%s, solution=%s)\n', dtag, dtype, sol_ref);
end

%% 4. Check Parameters
fprintf('\n=== Parameters ===\n');
pnames = cell(model.param().varnames());
fprintf('Total parameters: %d\n', numel(pnames));
for k = 1:numel(pnames)
    key = pnames{k};
    fprintf('  %-12s = %s\n', key, char(model.param().get(key)));
end

%% 4b. Check Solver Structure
fprintf('\n=== Solver Structure ===\n');
for i = 1:numel(sol_tags)
    stag = sol_tags{i};
    sfeats = cell(model.sol(stag).feature().tags());
    fprintf('  Sol %s features: %s\n', stag, strjoin(sfeats, ', '));
end

%% 5. Test extracting m = -0.68 from existing or newly solved dataset
fprintf('\n=== Test Extraction at m = -0.68 ===\n');

% Pick first available solution dataset (prefer Solution type)
target_dset = '';
for i = 1:numel(dset_tags)
    dtag = dset_tags{i};
    if strcmpi(char(model.result().dataset(dtag).getType()), 'Solution')
        target_dset = dtag;
        break;
    end
end
if isempty(target_dset) && ~isempty(dset_tags)
    target_dset = dset_tags{1};
end

% Pick first integration operator
target_intop = '';
for i = 1:numel(comp_tags)
    cpl_tags = cell(model.component(comp_tags{i}).cpl().tags());
    for j = 1:numel(cpl_tags)
        if contains(cpl_tags{j}, 'intop')
            target_intop = cpl_tags{j};
            break;
        end
    end
    if ~isempty(target_intop), break; end
end
if isempty(target_intop)
    target_intop = 'intop1';
end

fprintf('Using dataset: %s, integration operator: %s\n', target_dset, target_intop);

ratio_expr = sprintf('%s(abs(w)^2*(abs(x)<=13*dxrow)) / %s(abs(u)^2+abs(v)^2+abs(w)^2)', ...
    target_intop, target_intop);

% Check mesh stats
try
    mstats = mphmeshstats(model, mesh_tags{1});
    fprintf('\nMesh %s stats: %d elements, %d vertices\n', mesh_tags{1}, mstats.numelem(end), mstats.numvertex);
catch ME
    fprintf('\nMesh stats unavailable: %s\n', ME.message);
end

% Try reading existing solution info first
need_solve = false;
has_outer = false;
try
    sinfo = mphsolutioninfo(model, 'dataset', target_dset);
    if isempty(sinfo.solutions)
        need_solve = true;
    else
        has_outer = numel(sinfo.solutions) > 1;
    end
catch
    need_solve = true;
end

if need_solve
    fprintf('No stored solution found in %s; running study %s...\n', target_dset, study_tags{1});
    t_solve = tic;
    model.study(study_tags{1}).run();
    fprintf('Study solved in %.2f s.\n', toc(t_solve));
    try
        sinfo = mphsolutioninfo(model, 'dataset', target_dset);
        has_outer = numel(sinfo.solutions) > 1;
    catch
    end
end

% Evaluate frequency, m, and ratio
if has_outer
    n_outer = numel(sinfo.solutions);
    freq_hz_all = [];
    m_val_all = [];
    ratio_val_all = [];
    for outer = 1:n_outer
        [f_o, m_o, r_o] = mphglobal(model, {'freq', 'm', ratio_expr}, ...
            'dataset', target_dset, 'outersolnum', outer, 'solnum', 'all', 'complexout', 'off');
        freq_hz_all = [freq_hz_all; f_o(:)]; %#ok<AGROW>
        m_val_all = [m_val_all; m_o(:)]; %#ok<AGROW>
        ratio_val_all = [ratio_val_all; r_o(:)]; %#ok<AGROW>
    end
    freq_hz = freq_hz_all;
    m_val = m_val_all;
    ratio_val = ratio_val_all;
else
    [freq_hz, m_val, ratio_val] = mphglobal(model, {'freq', 'm', ratio_expr}, ...
        'dataset', target_dset, 'solnum', 'all', 'complexout', 'off');
end

freq_khz = real(freq_hz) / 1e3;
ratio_val = real(ratio_val);
m_val = real(m_val);

fprintf('Total eigenmodes returned: %d\n', numel(freq_khz));
unique_m = unique(round(m_val, 6));
fprintf('Unique m values (%d): [%.4f ... %.4f]\n', numel(unique_m), min(unique_m), max(unique_m));

idx_center = abs(m_val - (-0.68)) < 1e-5;
if any(idx_center)
    f_c = freq_khz(idx_center);
    r_c = ratio_val(idx_center);
    [f_c, order] = sort(f_c);
    r_c = r_c(order);
    fprintf('\nModes at m = -0.68 (count=%d):\n', numel(f_c));
    fprintf('  %-6s  %-12s  %-10s  %-8s\n', 'Idx', 'Freq (kHz)', 'Ratio', 'Pass>0.65');
    for k = 1:numel(f_c)
        pass_str = 'no';
        if r_c(k) > 0.65, pass_str = 'YES'; end
        fprintf('  %-6d  %-12.4f  %-10.4f  %-8s\n', k, f_c(k), r_c(k), pass_str);
    end
else
    fprintf('[WARN] m = -0.68 not found in evaluated results.\n');
end

fprintf('\ninspect_model.m completed successfully.\n');
