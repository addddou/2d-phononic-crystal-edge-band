%% merge_dataset.m
% Merge dataset_2D_part1.mat and dataset_2D_part2.mat into dataset_2D.mat and dataset_2D.csv.

clear; clc;

work_dir = fileparts(mfilename('fullpath'));
if isempty(work_dir)
    work_dir = 'D:\project\2Dband';
end

out_dir = fullfile(work_dir, 'output');
if ~exist(out_dir, 'dir')
    out_dir = work_dir;
end

part_files = dir(fullfile(out_dir, 'dataset_2D_part*.mat'));
if isempty(part_files) && ~strcmp(out_dir, work_dir)
    out_dir = work_dir;
    part_files = dir(fullfile(out_dir, 'dataset_2D_part*.mat'));
end
if isempty(part_files)
    error('No dataset_2D_part*.mat files found in %s', out_dir);
end

fprintf('Found %d part files:\n', numel(part_files));
parts = cell(numel(part_files), 1);
for i = 1:numel(part_files)
    fpath = fullfile(out_dir, part_files(i).name);
    fprintf('  - %s\n', fpath);
    parts{i} = load(fpath);
end

% Concatenate and sort by global_indices
global_indices = vertcat(parts{1}.global_indices);
SD_samples     = parts{1}.SD_samples;
F_bands        = parts{1}.F_bands;
is_valid       = parts{1}.is_valid;
elapsed_s      = parts{1}.elapsed_s;
neigs_used     = parts{1}.neigs_used;
done_mask      = parts{1}.done_mask;
status_msg     = parts{1}.status_msg;
m_target       = parts{1}.m_target;

for i = 2:numel(parts)
    global_indices = [global_indices; parts{i}.global_indices]; %#ok<AGROW>
    SD_samples     = [SD_samples; parts{i}.SD_samples]; %#ok<AGROW>
    F_bands        = [F_bands; parts{i}.F_bands]; %#ok<AGROW>
    is_valid       = [is_valid; parts{i}.is_valid]; %#ok<AGROW>
    elapsed_s      = [elapsed_s; parts{i}.elapsed_s]; %#ok<AGROW>
    neigs_used     = [neigs_used; parts{i}.neigs_used]; %#ok<AGROW>
    done_mask      = [done_mask; parts{i}.done_mask]; %#ok<AGROW>
    status_msg     = [status_msg; parts{i}.status_msg]; %#ok<AGROW>
end

[global_indices, order] = sort(global_indices);
SD_samples = SD_samples(order, :);
F_bands    = F_bands(order, :);
is_valid   = is_valid(order);
elapsed_s  = elapsed_s(order);
neigs_used = neigs_used(order);
done_mask  = done_mask(order);
status_msg = status_msg(order);

mat_out = fullfile(out_dir, 'dataset_2D.mat');
csv_out = fullfile(out_dir, 'dataset_2D.csv');

save(mat_out, 'global_indices', 'SD_samples', 'F_bands', 'is_valid', ...
    'elapsed_s', 'neigs_used', 'done_mask', 'status_msg', 'm_target');

sd_cols = arrayfun(@(k) sprintf('sd%02d', k), 1:21, 'UniformOutput', false);
f_cols  = arrayfun(@(k) sprintf('f_m%02d', k), 1:numel(m_target), 'UniformOutput', false);
headers = [sd_cols, f_cols, {'is_valid', 'elapsed_s', 'neigs_used'}];
T = array2table([SD_samples, F_bands, double(is_valid(:)), elapsed_s(:), neigs_used(:)], ...
    'VariableNames', headers);
writetable(T, csv_out);

fprintf('\nMerged %d total rows (%d done, %d valid = %.1f%%, neigs=20 fallbacks: %d)\n', ...
    numel(global_indices), sum(done_mask), sum(is_valid), ...
    100 * sum(is_valid) / max(sum(done_mask), 1), sum(neigs_used == 20));
fprintf('Saved: %s\nSaved: %s\n', mat_out, csv_out);
