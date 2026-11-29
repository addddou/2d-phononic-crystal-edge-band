function [f_branch, is_valid, info] = extract_branch(m_idx, freq_kHz, ratio, varargin)
% EXTRACT_BRANCH Extract the unique 25-point topological edge-state branch.
%
%   [f_branch, is_valid, info] = extract_branch(m_idx, freq_kHz, ratio)
%
% Inputs:
%   m_idx    - Wavevector index (1..25) for each eigenmode
%   freq_kHz - Eigenfrequency in kHz for each eigenmode
%   ratio    - Localization ratio for each eigenmode
%
% Optional Name-Value pairs:
%   'n_m'             (25)
%   'center_idx'      (13)
%   'ratio_th'        (0.65)
%   'center_freq_win' ([74.0, 79.0])
%   'center_freq_ref' (76.86)
%   'nom_step_df'     ((79.5 - 73.6) / 24)
%   'min_step_df'     (0.02)
%   'max_step_df'     (0.65)
%   'max_pred_err'    (0.50)
%   'max_curv'        (0.45)
%
% Outputs:
%   f_branch - 25x1 vector of extracted frequencies in kHz (NaN if missing)
%   is_valid - logical scalar indicating whether the full 25-point branch is valid
%   info     - struct with diagnostics (reason, seed_freq, seed_ratio, min_df, max_df, max_curv)

p = inputParser;
addParameter(p, 'n_m', 25);
addParameter(p, 'center_idx', 13);
addParameter(p, 'ratio_th', 0.65);
addParameter(p, 'center_freq_win', [74.0, 79.0]);
addParameter(p, 'center_freq_ref', 76.86);
addParameter(p, 'nom_step_df', (79.5 - 73.6) / 24);
addParameter(p, 'min_step_df', 0.02);
addParameter(p, 'max_step_df', 0.65);
addParameter(p, 'max_pred_err', 0.50);
addParameter(p, 'max_curv', 0.45);
parse(p, varargin{:});
opt = p.Results;

n_m = opt.n_m;
c_idx = opt.center_idx;
f_branch = nan(n_m, 1);
r_branch = nan(n_m, 1);
is_valid = false;
info = struct('reason', 'ok', 'seed_freq', NaN, 'seed_ratio', NaN, ...
              'min_df', NaN, 'max_df', NaN, 'max_curv', NaN, 'n_found', 0);

m_idx = m_idx(:);
freq_kHz = freq_kHz(:);
ratio = ratio(:);

% 1. Filter by localization ratio > 0.65 and finite values
keep = isfinite(m_idx) & isfinite(freq_kHz) & isfinite(ratio) & (ratio > opt.ratio_th);
m_cand_all = m_idx(keep);
f_cand_all = freq_kHz(keep);
r_cand_all = ratio(keep);

% 2. Select seed at center point (m = -0.68, idx = 13)
mask_c = (m_cand_all == c_idx) & ...
         (f_cand_all >= opt.center_freq_win(1)) & ...
         (f_cand_all <= opt.center_freq_win(2));

if ~any(mask_c)
    info.reason = 'no_seed_in_window';
    return;
end

fc = f_cand_all(mask_c);
rc = r_cand_all(mask_c);
% Prefer closest to center_freq_ref with highest localization ratio
seed_score = abs(fc - opt.center_freq_ref) + 3.0 * (1.0 - rc);
[~, best_c] = min(seed_score);

f_branch(c_idx) = fc(best_c);
r_branch(c_idx) = rc(best_c);
info.seed_freq = f_branch(c_idx);
info.seed_ratio = r_branch(c_idx);

% 3. Track leftward (12 -> 1)
for k = (c_idx - 1):-1:1
    f_prev = f_branch(k + 1);
    if k == c_idx - 1
        df_est = opt.nom_step_df;
    elseif k == c_idx - 2
        df_est = f_branch(k + 2) - f_branch(k + 1);
    else
        df_est = 0.65 * (f_branch(k + 2) - f_branch(k + 1)) + ...
                 0.35 * (f_branch(k + 3) - f_branch(k + 2));
    end
    df_est = min(max(df_est, 0.08), 0.50);
    f_pred = f_prev - df_est;

    mk = (m_cand_all == k);
    if ~any(mk)
        info.reason = sprintf('no_candidates_at_m_%d', k);
        break;
    end
    fk = f_cand_all(mk);
    rk = r_cand_all(mk);

    df_actual = f_prev - fk; % Positive slope means f decreases going left
    ok = (df_actual >= opt.min_step_df) & ...
         (df_actual <= opt.max_step_df) & ...
         (abs(fk - f_pred) <= opt.max_pred_err);
    if ~any(ok)
        info.reason = sprintf('no_valid_step_at_m_%d', k);
        break;
    end
    fk = fk(ok);
    rk = rk(ok);
    step_score = abs(fk - f_pred) + 0.5 * (1.0 - rk);
    [~, best_k] = min(step_score);
    f_branch(k) = fk(best_k);
    r_branch(k) = rk(best_k);
end

% 4. Track rightward (14 -> 25)
for k = (c_idx + 1):n_m
    f_prev = f_branch(k - 1);
    if k == c_idx + 1
        df_est = opt.nom_step_df;
    elseif k == c_idx + 2
        df_est = f_branch(k - 1) - f_branch(k - 2);
    else
        df_est = 0.65 * (f_branch(k - 1) - f_branch(k - 2)) + ...
                 0.35 * (f_branch(k - 2) - f_branch(k - 3));
    end
    df_est = min(max(df_est, 0.08), 0.50);
    f_pred = f_prev + df_est;

    mk = (m_cand_all == k);
    if ~any(mk)
        if strcmp(info.reason, 'ok')
            info.reason = sprintf('no_candidates_at_m_%d', k);
        end
        break;
    end
    fk = f_cand_all(mk);
    rk = r_cand_all(mk);

    df_actual = fk - f_prev; % Positive slope means f increases going right
    ok = (df_actual >= opt.min_step_df) & ...
         (df_actual <= opt.max_step_df) & ...
         (abs(fk - f_pred) <= opt.max_pred_err);
    if ~any(ok)
        if strcmp(info.reason, 'ok')
            info.reason = sprintf('no_valid_step_at_m_%d', k);
        end
        break;
    end
    fk = fk(ok);
    rk = rk(ok);
    step_score = abs(fk - f_pred) + 0.5 * (1.0 - rk);
    [~, best_k] = min(step_score);
    f_branch(k) = fk(best_k);
    r_branch(k) = rk(best_k);
end

% 5. Final completeness and smoothness validation
info.n_found = sum(~isnan(f_branch));
if info.n_found < n_m
    is_valid = false;
    return;
end

diffs = diff(f_branch);
curvs = abs(diff(f_branch, 2));
info.min_df = min(diffs);
info.max_df = max(diffs);
info.max_curv = max(curvs);

if any(diffs < opt.min_step_df) || any(diffs > opt.max_step_df)
    is_valid = false;
    info.reason = 'slope_out_of_bounds';
    return;
end

if info.max_curv > opt.max_curv
    is_valid = false;
    info.reason = 'curvature_jump_detected';
    return;
end

if (f_branch(end) - f_branch(1)) < 2.0
    is_valid = false;
    info.reason = 'span_too_small';
    return;
end

is_valid = true;
info.reason = 'ok';
end
