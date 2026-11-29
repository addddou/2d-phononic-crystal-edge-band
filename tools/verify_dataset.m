%% verify_dataset.m
% Read dataset_2D.csv, report valid sample rate & timing statistics,
% and overlay the first 10~20 extracted 25-point dispersion curves to preview_bands.png.

clear; clc;

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    work_dir = 'D:\project\2Dband';
else
    work_dir = fileparts(script_dir);
end

data_dir = fullfile(work_dir, 'output');
csv_file = fullfile(data_dir, 'dataset_2D.csv');
if ~exist(csv_file, 'file')
    data_dir = fullfile(work_dir, 'test_results');
    csv_file = fullfile(data_dir, 'dataset_2D.csv');
end
png_file = fullfile(data_dir, 'preview_bands.png');

if ~exist(csv_file, 'file')
    error('Dataset CSV not found: %s', csv_file);
end

T = readtable(csv_file);
n_total = height(T);

% Extract frequency columns f_m01 .. f_m25
f_cols = arrayfun(@(k) sprintf('f_m%02d', k), 1:25, 'UniformOutput', false);
F_bands = table2array(T(:, f_cols));
is_valid = logical(T.is_valid);
elapsed_s = T.elapsed_s;

m_target = -0.74:0.005:-0.62;

n_valid = sum(is_valid);
valid_rate = 100 * n_valid / max(n_total, 1);

fprintf('=== Dataset Verification Summary ===\n');
fprintf('File         : %s\n', csv_file);
fprintf('Total rows   : %d\n', n_total);
fprintf('Valid samples: %d / %d (%.1f%%)\n', n_valid, n_total, valid_rate);
if any(isfinite(elapsed_s))
    fprintf('Elapsed time : mean=%.2f s, min=%.2f s, max=%.2f s\n', ...
        mean(elapsed_s, 'omitnan'), min(elapsed_s, [], 'omitnan'), max(elapsed_s, [], 'omitnan'));
end

if n_valid > 0
    F_v = F_bands(is_valid, :);
    fprintf('Freq at m=-0.74: [%.3f, %.3f] kHz\n', min(F_v(:, 1)), max(F_v(:, 1)));
    fprintf('Freq at m=-0.68: [%.3f, %.3f] kHz\n', min(F_v(:, 13)), max(F_v(:, 13)));
    fprintf('Freq at m=-0.62: [%.3f, %.3f] kHz\n', min(F_v(:, 25)), max(F_v(:, 25)));
end

%% Plot first 20 samples (or all if < 20)
n_plot = min(20, n_total);
fig = figure('Visible', 'off', 'Position', [100, 100, 900, 600], 'Color', 'w');
hold on; grid on; box on;

cmap = lines(n_plot);
for i = 1:n_plot
    f_i = F_bands(i, :);
    if is_valid(i)
        plot(m_target, f_i, '-o', 'LineWidth', 1.6, 'MarkerSize', 4, ...
            'Color', cmap(i, :), 'DisplayName', sprintf('Sample %d (valid)', i));
    else
        plot(m_target, f_i, '--x', 'LineWidth', 1.2, 'MarkerSize', 5, ...
            'Color', [0.85, 0.2, 0.2], 'DisplayName', sprintf('Sample %d (INVALID)', i));
    end
end

xlabel('Wavevector parameter m (k_y = m \pi / a)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Frequency (kHz)', 'FontSize', 12, 'FontWeight', 'bold');
title(sprintf('2D Plate Edge-State Dispersion Preview (First %d Samples | Valid: %d/%d = %.1f%%)', ...
    n_plot, n_valid, n_total, valid_rate), 'FontSize', 13, 'FontWeight', 'bold');
xlim([-0.745, -0.615]);
legend('Location', 'eastoutside', 'FontSize', 8);

exportgraphics(fig, png_file, 'Resolution', 150);
close(fig);

fprintf('Saved preview plot to: %s\n', png_file);
