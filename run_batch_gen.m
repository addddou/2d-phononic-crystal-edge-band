function run_batch_gen(worker_id, num_workers)
%% run_batch_gen.m
% Parallel-safe batch dataset generation for 2D phononic crystal plate (2Dband.mph).
% Usage:
%   run_batch_gen(1)   % Worker 1: samples 1..1500
%   run_batch_gen(2)   % Worker 2: samples 1501..3000
%
% Features:
%   - Unified deterministic LHS sampling in [-0.1, 0.1]^21 (N_total = 3000)
%   - Sharded checkpointing & resume every 10 samples to dataset_2D_part<id>.mat/.csv
%   - Default neigs = 12 for ~22% speedup; automatic single-sample fallback to
%     neigs = 20 if extraction returns ok == false, then restores neigs = 12
%   - try-catch protection per sample with detailed error & timing logging

if nargin < 1 || isempty(worker_id)
    worker_id = 1;
end
if nargin < 2 || isempty(num_workers)
    num_workers = 2;
end
if worker_id < 1 || worker_id > num_workers
    error('worker_id (%d) must be in 1..%d', worker_id, num_workers);
end

%% ==================== 1. User Configuration ====================
N_total      = 3000;       % Total LHS samples across all workers
rng_seed     = 20261128;   % Fixed seed for reproducible LHS & resume
sd_limit     = 0.10;       % Sampling range [-0.1, 0.1] for sd01~sd21
neigs_fast   = '12';       % Default fast eigenvalue count
neigs_safe   = '20';       % Fallback eigenvalue count when ok == false
save_every   = 10;         % Checkpoint interval
reload_every = 25;         % Reload model periodically to avoid Java heap bloat

work_dir = fileparts(mfilename('fullpath'));
if isempty(work_dir)
    work_dir = 'D:\project\2Dband';
end

src_dir = fullfile(work_dir, 'src');
if exist(src_dir, 'dir')
    addpath(src_dir);
end

out_dir = fullfile(work_dir, 'output');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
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
    error('Model file not found in %s or %s', work_dir, fullfile(work_dir, 'model'));
end

mat_file = fullfile(out_dir, sprintf('dataset_2D_part%d.mat', worker_id));
csv_file = fullfile(out_dir, sprintf('dataset_2D_part%d.csv', worker_id));
log_file = fullfile(out_dir, sprintf('batch_log_part%d.txt', worker_id));

m_target = -0.74:0.005:-0.62;
n_m      = numel(m_target); % 25 points

%% ==================== 2. Connect COMSOL LiveLink ====================
mli_path = 'D:\COMSOL\COMSOL64\Multiphysics\mli';
if exist(mli_path, 'dir') && isempty(which('mphload'))
    addpath(mli_path);
end

try
    % If launched via "COMSOL with MATLAB", it is already connected
    mphversion;
    fprintf('[Worker %d] Using existing COMSOL LiveLink connection.\n', worker_id);
catch
    port = 2036 + (worker_id - 1);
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

%% ==================== 3. Generate Unified LHS & Shard ====================
rng(rng_seed);
if exist('lhsdesign', 'file')
    U = lhsdesign(N_total, 21);
else
    U = local_lhs(N_total, 21);
end
SD_all = (2 * U - 1) * sd_limit;

base_chunk = floor(N_total / num_workers);
rem_chunk  = mod(N_total, num_workers);
start_idx  = (worker_id - 1) * base_chunk + min(worker_id - 1, rem_chunk) + 1;
end_idx    = start_idx + base_chunk + (worker_id <= rem_chunk) - 1;
global_indices = (start_idx:end_idx).';
SD_samples = SD_all(global_indices, :);
N_local    = numel(global_indices);

fprintf('[Worker %d/%d] Assigned global samples %d..%d (%d samples)\n', ...
    worker_id, num_workers, start_idx, end_idx, N_local);

%% ==================== 4. Resume / Initialize State ====================
resumed = false;
if exist(mat_file, 'file')
    S = load(mat_file);
    if isfield(S, 'SD_samples') && isfield(S, 'done_mask') && ...
       size(S.SD_samples, 1) == N_local && size(S.SD_samples, 2) == 21 && ...
       max(abs(S.SD_samples(:) - SD_samples(:))) < 1e-12
        F_bands    = S.F_bands;
        is_valid   = S.is_valid;
        elapsed_s  = S.elapsed_s;
        neigs_used = S.neigs_used;
        done_mask  = S.done_mask;
        status_msg = S.status_msg;
        resumed = true;
        fprintf('[Worker %d RESUME] Loaded checkpoint: %d / %d samples already done.\n', ...
            worker_id, sum(done_mask), N_local);
    else
        fprintf('[Worker %d NOTE] Existing %s does not match; starting fresh.\n', worker_id, mat_file);
    end
end

if ~resumed
    F_bands    = nan(N_local, n_m);
    is_valid   = false(N_local, 1);
    elapsed_s  = nan(N_local, 1);
    neigs_used = nan(N_local, 1);
    done_mask  = false(N_local, 1);
    status_msg = repmat({''}, N_local, 1);
end

%% ==================== 5. Load Model & Detect Tags ====================
ModelUtil.clear;
model_tag = sprintf('Batch2D_W%d', worker_id);
fprintf('[Worker %d] Loading model: %s\n', worker_id, mph_path);
model = mphload(mph_path, model_tag);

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

model.study(stag).feature('eig').set('neigs', neigs_fast);
ratio_expr = 'intop1(abs(w)^2*(abs(x)<=13*dxrow)) / intop1(abs(u)^2+abs(v)^2+abs(w)^2)';
fprintf('[Worker %d] Tags: comp=%s, geom=%s, mesh=%s, study=%s, dset=%s | default neigs=%s\n', ...
    worker_id, ctag, gtag, mtag, stag, dtag, neigs_fast);

%% ==================== 6. Main Batch Loop ====================
fid_log = fopen(log_file, 'a');
fprintf(fid_log, '\n--- Worker %d started at %s (global %d..%d) ---\n', ...
    worker_id, datestr(now, 'yyyy-mm-dd HH:MM:SS'), start_idx, end_idx);
fclose(fid_log);

n_since_save   = 0;
n_since_reload = 0;

for idx = 1:N_local
    if done_mask(idx)
        continue;
    end

    if n_since_reload >= reload_every
        ModelUtil.clear;
        model = mphload(mph_path, model_tag);
        model.study(stag).feature('eig').set('neigs', neigs_fast);
        n_since_reload = 0;
    end

    g_idx = global_indices(idx);
    t_iter = tic;
    used_n = str2double(neigs_fast);

    try
        for k = 1:21
            model.param().set(sprintf('sd%02d', k), num2str(SD_samples(idx, k), '%.8g'));
        end

        % Ensure neigs_fast before solving
        model.study(stag).feature('eig').set('neigs', neigs_fast);
        model.component(ctag).geom(gtag).run();
        model.component(ctag).mesh(mtag).run();
        model.study(stag).run();

        [f_branch, ok, info] = extract_from_dset(model, dtag, ratio_expr, m_target);

        % Adaptive fallback: retry this sample with neigs = 20 if ok == false
        if ~ok
            fprintf('[W%d %4d/%d (G:%d)] neigs=%s failed (%s) -> retrying with neigs=%s...\n', ...
                worker_id, idx, N_local, g_idx, neigs_fast, info.reason, neigs_safe);
            fid_log = fopen(log_file, 'a');
            fprintf(fid_log, '[%s] Sample %d (G:%d) neigs=%s failed (%s), retrying neigs=%s\n', ...
                datestr(now, 'yyyy-mm-dd HH:MM:SS'), idx, g_idx, neigs_fast, info.reason, neigs_safe);
            fclose(fid_log);

            model.study(stag).feature('eig').set('neigs', neigs_safe);
            model.study(stag).run();
            [f_branch, ok, info] = extract_from_dset(model, dtag, ratio_expr, m_target);
            used_n = str2double(neigs_safe);
            model.study(stag).feature('eig').set('neigs', neigs_fast);
        end

        dt = toc(t_iter);
        F_bands(idx, :) = f_branch(:).';
        is_valid(idx)   = ok;
        elapsed_s(idx)  = dt;
        neigs_used(idx) = used_n;
        done_mask(idx)  = true;
        status_msg{idx} = info.reason;

        fprintf('[W%d %4d/%d (G:%d)] valid=%d | neigs=%d | f=[%.2f, %.2f, %.2f] | %.2f s | %s\n', ...
            worker_id, idx, N_local, g_idx, ok, used_n, f_branch(1), f_branch(13), f_branch(25), dt, info.reason);
    catch ME
        % Always restore neigs_fast on error
        try model.study(stag).feature('eig').set('neigs', neigs_fast); catch, end

        dt = toc(t_iter);
        F_bands(idx, :) = nan(1, n_m);
        is_valid(idx)   = false;
        elapsed_s(idx)  = dt;
        neigs_used(idx) = used_n;
        done_mask(idx)  = true;
        status_msg{idx} = sprintf('ERROR: %s', ME.message);

        fprintf('[W%d %4d/%d (G:%d)] FAILED (%.2f s): %s\n', worker_id, idx, N_local, g_idx, dt, ME.message);
        fid_log = fopen(log_file, 'a');
        fprintf(fid_log, '[%s] Sample %d (G:%d) FAILED (%.2fs): %s\n', ...
            datestr(now, 'yyyy-mm-dd HH:MM:SS'), idx, g_idx, dt, ME.message);
        fclose(fid_log);
    end

    n_since_save   = n_since_save + 1;
    n_since_reload = n_since_reload + 1;

    if n_since_save >= save_every || idx == N_local
        save_checkpoint(mat_file, csv_file, global_indices, SD_samples, F_bands, ...
            is_valid, elapsed_s, neigs_used, done_mask, status_msg, m_target, worker_id);
        n_since_save = 0;
    end
end

fprintf('\n[Worker %d] Finished! Valid: %d / %d (%.1f%%) | Fallbacks(neigs=20): %d\n', ...
    worker_id, sum(is_valid), N_local, 100 * sum(is_valid) / N_local, sum(neigs_used == 20));
fprintf('[Worker %d] Saved MAT: %s\n[Worker %d] Saved CSV: %s\n', worker_id, mat_file, worker_id, csv_file);
end

%% ==================== Local Helper Functions ====================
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

function save_checkpoint(mat_file, csv_file, global_indices, SD_samples, F_bands, ...
    is_valid, elapsed_s, neigs_used, done_mask, status_msg, m_target, worker_id)
    save(mat_file, 'global_indices', 'SD_samples', 'F_bands', 'is_valid', ...
        'elapsed_s', 'neigs_used', 'done_mask', 'status_msg', 'm_target');

    N = size(SD_samples, 1);
    n_m = size(F_bands, 2);
    sd_cols = arrayfun(@(k) sprintf('sd%02d', k), 1:21, 'UniformOutput', false);
    f_cols  = arrayfun(@(k) sprintf('f_m%02d', k), 1:n_m, 'UniformOutput', false);
    headers = [sd_cols, f_cols, {'is_valid', 'elapsed_s', 'neigs_used'}];

    data_mat = [SD_samples, F_bands, double(is_valid(:)), elapsed_s(:), neigs_used(:)];
    T = array2table(data_mat(1:N, :), 'VariableNames', headers);
    writetable(T, csv_file);
    fprintf('  [Worker %d Checkpoint saved: %d / %d done]\n', worker_id, sum(done_mask), N);
end

function U = local_lhs(n, d)
    U = zeros(n, d);
    for j = 1:d
        perm = randperm(n).';
        U(:, j) = (perm - rand(n, 1)) / n;
    end
end
