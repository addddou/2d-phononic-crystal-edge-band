%% verify_candidates.m
% Independent COMSOL 2D FEM verification for GA inverse-design candidates.
% Loads output/candidates/ga_candidates.csv, runs 2Dband.mph eigenfrequency
% analysis for each candidate s*, extracts the 25-point edge-state branch
% via src/extract_branch.m, and saves output/candidates/fem_verified.csv/.mat.

clear; clc;

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    work_dir = 'D:\project\2Dband';
else
    work_dir = fileparts(script_dir);
end

src_dir = fullfile(work_dir, 'src');
if exist(src_dir, 'dir')
    addpath(src_dir);
end

cand_dir = fullfile(work_dir, 'output', 'candidates');
cand_csv = fullfile(cand_dir, 'ga_candidates.csv');
if ~exist(cand_csv, 'file')
    error('Candidates CSV not found: %s', cand_csv);
end

T = readtable(cand_csv, 'TextType', 'string');
N_cand = height(T);
sd_cols = arrayfun(@(k) sprintf('sd%02d', k), 1:21, 'UniformOutput', false);
SD_candidates = table2array(T(:, sd_cols));

m_target = -0.74:0.005:-0.62;
n_m = numel(m_target);
neigs_fast = '12';
neigs_safe = '20';

%% 1. Locate COMSOL model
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
    error('Model file not found in %s', work_dir);
end

%% 2. Connect COMSOL LiveLink
mli_path = 'D:\COMSOL\COMSOL64\Multiphysics\mli';
if exist(mli_path, 'dir') && isempty(which('mphload'))
    addpath(mli_path);
end

try
    mphversion;
    fprintf('Using existing COMSOL LiveLink connection.\n');
catch
    port = 2036;
    try
        mphstart(port);
    catch
        server_exe = 'D:\COMSOL\COMSOL64\Multiphysics\bin\win64\comsolmphserver.exe';
        system(sprintf('start "" "%s" -port %d -silent', server_exe, port));
        connected = false;
        for attempt = 1:30
            pause(1.5);
            try
                mphstart(port);
                connected = true;
                break;
            catch
            end
        end
        if ~connected
            error('Failed to connect to COMSOL mphserver on port %d.', port);
        end
    end
end

import com.comsol.model.*
import com.comsol.model.util.*

%% 3. Load model and detect tags
ModelUtil.clear;
fprintf('Loading model: %s\n', mph_path);
model = mphload(mph_path, 'Verify2D');

comp_tags = cell(model.component().tags());
ctag = comp_tags{1};
geom_tags = cell(model.component(ctag).geom().tags());
gtag = geom_tags{1};
mesh_tags = cell(model.component(ctag).mesh().tags());
mtag = mesh_tags{1};
study_tags = cell(model.study().tags());
stag = study_tags{1};
dset_tags = cell(model.result().dataset().tags());
dtag = dset_tags{1};
for i = 1:numel(dset_tags)
    if strcmpi(char(model.result().dataset(dset_tags{i}).getType()), 'Solution')
        dtag = dset_tags{i};
        break;
    end
end

ratio_expr = 'intop1(abs(w)^2*(abs(x)<=13*dxrow)) / intop1(abs(u)^2+abs(v)^2+abs(w)^2)';
fprintf('Verifying %d inverse-design candidates...\n', N_cand);

%% 4. Evaluate each candidate in COMSOL
F_fem = nan(N_cand, n_m);
is_valid = false(N_cand, 1);
elapsed_s = nan(N_cand, 1);
neigs_used = nan(N_cand, 1);
status_msg = strings(N_cand, 1);

for idx = 1:N_cand
    t_iter = tic;
    used_n = str2double(neigs_fast);
    try
        for k = 1:21
            model.param().set(sprintf('sd%02d', k), num2str(SD_candidates(idx, k), '%.8g'));
        end

        model.study(stag).feature('eig').set('neigs', neigs_fast);
        model.component(ctag).geom(gtag).run();
        model.component(ctag).mesh(mtag).run();
        model.study(stag).run();

        [f_branch, ok, info] = extract_from_dset(model, dtag, ratio_expr, m_target);
        if ~ok
            fprintf('[%d/%d %s] neigs=%s failed (%s) -> retrying neigs=%s...\n', ...
                idx, N_cand, T.task_id(idx), neigs_fast, info.reason, neigs_safe);
            model.study(stag).feature('eig').set('neigs', neigs_safe);
            model.study(stag).run();
            [f_branch, ok, info] = extract_from_dset(model, dtag, ratio_expr, m_target);
            used_n = str2double(neigs_safe);
            model.study(stag).feature('eig').set('neigs', neigs_fast);
        end

        dt = toc(t_iter);
        F_fem(idx, :) = f_branch(:).';
        is_valid(idx) = ok;
        elapsed_s(idx) = dt;
        neigs_used(idx) = used_n;
        status_msg(idx) = string(info.reason);

        fprintf('[%d/%d %s] valid=%d | neigs=%d | f=[%.3f, %.3f, %.3f] kHz | %.2f s\n', ...
            idx, N_cand, T.task_id(idx), ok, used_n, f_branch(1), f_branch(13), f_branch(25), dt);
    catch ME
        dt = toc(t_iter);
        elapsed_s(idx) = dt;
        neigs_used(idx) = used_n;
        status_msg(idx) = "ERROR: " + string(ME.message);
        fprintf('[%d/%d %s] ERROR (%.2f s): %s\n', idx, N_cand, T.task_id(idx), dt, ME.message);
    end
end

%% 5. Save FEM verification results
f_cols = arrayfun(@(k) sprintf('f_m%02d', k), 1:n_m, 'UniformOutput', false);
T_out = T(:, {'task_id', 'objective_type', 'beta0_pct'});
T_out.is_valid = double(is_valid);
T_out.elapsed_s = elapsed_s;
T_out.neigs_used = neigs_used;
T_out.status_msg = status_msg;
for k = 1:21
    T_out.(sd_cols{k}) = SD_candidates(:, k);
end
for k = 1:n_m
    T_out.(f_cols{k}) = F_fem(:, k);
end

out_csv = fullfile(cand_dir, 'fem_verified.csv');
out_mat = fullfile(cand_dir, 'fem_verified.mat');
writetable(T_out, out_csv);
save(out_mat, 'SD_candidates', 'F_fem', 'is_valid', 'elapsed_s', 'neigs_used', 'm_target');

fprintf('\nSaved FEM verification CSV: %s\nSaved FEM verification MAT: %s\n', out_csv, out_mat);

function [f_branch, ok, info] = extract_from_dset(model, dtag, ratio_expr, m_target)
    [freq_hz, m_val, ratio_val] = mphglobal(model, {'freq', 'm', ratio_expr}, ...
        'dataset', dtag, 'solnum', 'all', 'complexout', 'off');

    freq_kHz = real(freq_hz(:)) / 1e3;
    m_val    = real(m_val(:));
    ratio    = real(ratio_val(:));

    m_idx = zeros(size(m_val));
    for i = 1:numel(m_val)
        [~, m_idx(i)] = min(abs(m_target - m_val(i)));
    end

    [f_branch, ok, info] = extract_branch(m_idx, freq_kHz, ratio);
end
