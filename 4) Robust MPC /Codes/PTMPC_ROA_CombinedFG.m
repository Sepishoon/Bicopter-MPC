%% Mini-Project 4 - Task 2.2: ROA Analysis for Closed-Loop PTMPC (Combined F,G)
% =========================================================================
% Numerically estimates the Region of Attraction (feasible set F_N) for:
%   1) PTMPC:  Closed-loop PTMPC with combined F_cl, G_cl
%              State tightening = h_i (same as RMPC)
%              Input tightening = 0  (PTMPC advantage: optimized vertex inputs)
%   2) RMPC:   Open-loop RMPC with fixed tightening h_i for BOTH state & input
%   3) SLMPC:  No tightening (baseline)
%
% KEY THEORETICAL FINDING:
%   In PTMPC with combined F_cl, G_cl, the tube vertex inputs uv are
%   optimized. Choosing uv = -K*xv cancels the input-constraint contribution
%   of the tube (G_cl*uv ≈ -F_cl_input*xv). Therefore:
%     - State tightening: same as RMPC (h_state_i)
%     - Input tightening: ZERO (vs h_input_i in RMPC)
%     - Terminal: same as RMPC (h_inf for state, 0 for input)
%   Result: ROA(SLMPC) >= ROA(PTMPC) >= ROA(RMPC)
%
% Approach:
%   - Linearize ONCE at hover
%   - Build constraint matrices: A_c * dc <= b - A_x * xi_0
%   - For each grid point xi_0: test linprog feasibility
%   - Plot convex hull of feasible points as F_N polygons
%
% Projections: (p_n, theta), (p_n, p_e)
% Horizons: N = 5, 10, 20, 40
%
% Uses: bicopterEOM.m, linearize_bicopter_fast.m
% =========================================================================

clear; clc; close all;
warning('off', 'all');

%% ======================== System Parameters ============================
P.m   = 0.296;          P.g   = 9.81;
P.a   = 0.225;          P.h   = 0.0225;
P.S   = 0.25;           P.CD  = 0.32;
P.rho = 1.2682;
P.b   = 2.98e-6;        P.d   = 1.14e-7;
P.Ixx = 0.0049;         P.Iyy = 0.0049;
P.Izz = 0.0088;         P.Ixz = 0.0026;
P.Ts  = 0.01;

%% ======================= Hover / Dimensions ============================
Omega_h = sqrt((P.m * P.g) / (2 * P.b));
u_hover = [Omega_h; Omega_h; 0; 0];
nx = 12;  nu = 4;

%% ======================== Constraints ==================================
Omega_min = 0;           Omega_max = Omega_h * 1.3;
delta_max = 15*pi/180;   delta_min = -delta_max;
U_MAX = [Omega_max; Omega_max;  delta_max;  delta_max];
U_MIN = [Omega_min; Omega_min;  delta_min;  delta_min];

% State constraint: p_n position deviation only (state 1)
con_idx = [1];
n_con   = 1;
pos_bound = 0.2;                      % p_n deviation bound (m)
bound_vec = pos_bound;

% Selection matrix: picks p_n from x
Select = zeros(n_con, nx);
Select(1, 1) = 1;   % p_n

%% ======================== Disturbance Set W ============================
nw = 4;
D_dist = zeros(nx, nw);
D_dist(1, 1)     = 0.001;             % p_n disturbance (m/step)
D_dist(7:9, 2:4) = 0.0018 * eye(3);   % angle disturbance
w_max_vec = ones(nw, 1);               % W = {w : |w_j| <= 1}

%% ======================== MPC Parameters ===============================
Q = diag([10 10 10,  1 1 1,  50 50 10,  5 5 1]);
R = diag([1e-4 1e-4 1e-2 1e-2]);

%% ========================================================================
%                    PRE-COMPUTE SYMBOLIC JACOBIANS
% =========================================================================
fprintf('Pre-computing symbolic Jacobians...\n'); tic;

syms pn pe pd u_body v_body w_body phi theta psi p_ang q_ang r_ang real
syms Omega1 Omega2 delta1 delta2 real

x_sym = [pn; pe; pd; u_body; v_body; w_body; phi; theta; psi; p_ang; q_ang; r_ang];
u_sym = [Omega1; Omega2; delta1; delta2];

T1 = P.b*Omega1^2;  T2 = P.b*Omega2^2;

pndot = cos(theta)*cos(psi)*u_body ...
      + (sin(phi)*sin(theta)*cos(psi)-cos(phi)*sin(psi))*v_body ...
      + (cos(phi)*sin(theta)*cos(psi)+sin(phi)*sin(psi))*w_body;
pedot = cos(theta)*sin(psi)*u_body ...
      + (sin(phi)*sin(theta)*sin(psi)+cos(phi)*cos(psi))*v_body ...
      + (cos(phi)*sin(theta)*sin(psi)-sin(phi)*cos(psi))*w_body;
pddot = -sin(theta)*u_body + sin(phi)*cos(theta)*v_body + cos(phi)*cos(theta)*w_body;

E_mat = [1, sin(phi)*tan(theta), cos(phi)*tan(theta);
         0, cos(phi),           -sin(phi);
         0, sin(phi)/cos(theta), cos(phi)/cos(theta)];
angdot = E_mat * [p_ang; q_ang; r_ang];

fg = [-P.m*P.g*sin(theta); P.m*P.g*cos(theta)*sin(phi); P.m*P.g*cos(theta)*cos(phi)];
V_mag = sqrt(u_body^2 + v_body^2 + w_body^2 + 1e-10);
fd = -0.5*P.rho*P.S*P.CD*[u_body; v_body; w_body]*V_mag;
ft = [T1*sin(delta1)+T2*sin(delta2); 0; -(T1*cos(delta1)+T2*cos(delta2))];
fB = fg + fd + ft;
vdot_sym = (1/P.m)*fB - cross([p_ang;q_ang;r_ang],[u_body;v_body;w_body]);

mt = [P.a*(T1*cos(delta1)-T2*cos(delta2)); -P.h*(T1*sin(delta1)+T2*sin(delta2)); P.a*(T1*sin(delta1)-T2*sin(delta2))];
md = [-P.d*(Omega1^2*sin(delta1)-Omega2^2*sin(delta2)); 0; P.d*(Omega1^2*cos(delta1)-Omega2^2*cos(delta2))];
IB = [P.Ixx 0 -P.Ixz; 0 P.Iyy 0; -P.Ixz 0 P.Izz];
omegadot = IB\(mt+md - cross([p_ang;q_ang;r_ang], IB*[p_ang;q_ang;r_ang]));

f_sym = [pndot; pedot; pddot; vdot_sym; angdot; omegadot];

A_func = matlabFunction(jacobian(f_sym, x_sym), 'Vars', {x_sym, u_sym});
B_func = matlabFunction(jacobian(f_sym, u_sym), 'Vars', {x_sym, u_sym});
f_func = matlabFunction(f_sym, 'Vars', {x_sym, u_sym});

fprintf('  Done (%.1f s)\n', toc);

%% ========================================================================
%  LINEARIZE AT HOVER, COMPUTE K, Phi, TIGHTENING
% =========================================================================
fprintf('\n--- Linearizing at hover, computing K, Phi, tightening ---\n');

[Ad_h, Bd_h, ~] = linearize_bicopter_fast(P, zeros(nx,1), u_hover, ...
                                            A_func, B_func, f_func);
[W_s, ~, K_dare_raw] = dare(Ad_h, Bd_h, Q, R);
W_s = (W_s + W_s') / 2;
K_dare = -K_dare_raw;
Phi = Ad_h + Bd_h * K_dare;
fprintf('  ||W_s|| = %.2f,  max|eig(Phi)| = %.6f\n', ...
    norm(W_s, 'fro'), max(abs(eig(Phi))));

% Compute full h_i sequence until convergence -> N_term
max_iter = 5000;
eps_conv = 1e-6;
h_state_all = zeros(n_con, max_iter+1);
h_input_all = zeros(nu,    max_iter+1);
Phi_pow = eye(nx);
N_term = max_iter;
for i = 1:max_iter
    PD = Phi_pow * D_dist;
    dh = abs(Select * PD) * w_max_vec;
    h_state_all(:, i+1) = h_state_all(:, i) + dh;
    h_input_all(:, i+1) = h_input_all(:, i) + abs(K_dare * PD) * w_max_vec;
    Phi_pow = Phi_pow * Phi;
    if max(dh) < eps_conv
        N_term = i;
        break;
    end
end
h_state_all = h_state_all(:, 1:N_term+1);
h_input_all = h_input_all(:, 1:N_term+1);
h_state_inf = h_state_all(:, end);
h_input_inf = h_input_all(:, end);
margin_vec = bound_vec - h_state_inf;
fprintf('  N_term = %d\n', N_term);
fprintf('  h_inf(p_n)  = %.6f m\n', h_state_inf(1));
fprintf('  Margin(p_n) = %.6f m  (bound=%.2f m)\n', margin_vec(1), bound_vec(1));
if any(margin_vec <= 0)
    error('h_inf >= bound for some constraint! Terminal set is empty.');
end

%% ========================================================================
%  PRECOMPUTE Phi POWERS
% =========================================================================
N_max = 40;
Phi_powers = cell(N_max+1, 1);
Phi_powers{1} = eye(nx);
for i = 1:N_max
    Phi_powers{i+1} = Phi * Phi_powers{i};
end

%% ========================================================================
%  ROA ESTIMATION SETTINGS
% =========================================================================
N_values = [5, 10, 20, 40];
n_N = length(N_values);
grid_N = 41;   % grid resolution per dimension

% LP options
lp_opts = optimoptions('linprog','Display','off','Algorithm','dual-simplex');

% 2D projection planes
planes = struct();
planes(1).s1 = 1;   planes(1).s2 = 8;
planes(1).name = '(p_n, \theta)';
planes(1).range1 = [-0.3, 0.3];
planes(1).range2 = [-10, 10]*pi/180;
planes(1).xlabel = '\theta (deg)';
planes(1).ylabel = 'p_n (m)';
planes(1).unit2_scale = 180/pi;

planes(2).s1 = 1;   planes(2).s2 = 2;
planes(2).name = '(p_n, p_e)';
planes(2).range1 = [-0.3, 0.3];
planes(2).range2 = [-0.3, 0.3];
planes(2).xlabel = 'p_e (m)';
planes(2).ylabel = 'p_n (m)';
planes(2).unit2_scale = 1;

n_planes = length(planes);

% Storage: 3 controllers
feas_rmpc  = zeros(grid_N, grid_N, n_N, n_planes);
feas_ptmpc = zeros(grid_N, grid_N, n_N, n_planes);
feas_slmpc = zeros(grid_N, grid_N, n_N, n_planes);

%% ========================================================================
%  MAIN LOOP: For each N, build constraints and test grid
% =========================================================================
total_start = tic;

for n_idx = 1:n_N
    N = N_values(n_idx);
    n_dc = nu * N;

    fprintf('\n====================================================\n');
    fprintf('  ROA Analysis: N = %d  (n_dc = %d)\n', N, n_dc);
    fprintf('====================================================\n');

    % Print tightening at this N
    for cc = 1:n_con
        h_idx = min(N, N_term) + 1;
        eff = max(bound_vec(cc) - h_state_all(cc, h_idx), 0);
        fprintf('  h_%d = %.4f m, eff_bound = %.4f m (%.1f%% tightened)\n', ...
            N, h_state_all(cc, h_idx), eff, 100*h_state_all(cc,h_idx)/bound_vec(cc));
    end

    % --- Build RMPC constraints (state + input tightening) ---
    [A_x_rmpc, A_c_rmpc, b_rmpc] = build_roa_constraints(...
        N, Phi_powers, Bd_h, Select, K_dare, u_hover, U_MIN, U_MAX, ...
        h_state_all, h_input_all, h_state_inf, h_input_inf, bound_vec, N_term, ...
        nx, nu, n_con, 'rmpc');

    % --- Build PTMPC constraints (state tightening only, NO input tightening) ---
    [A_x_ptmpc, A_c_ptmpc, b_ptmpc] = build_roa_constraints(...
        N, Phi_powers, Bd_h, Select, K_dare, u_hover, U_MIN, U_MAX, ...
        h_state_all, h_input_all, h_state_inf, h_input_inf, bound_vec, N_term, ...
        nx, nu, n_con, 'ptmpc');

    % --- Build SLMPC constraints (no tightening) ---
    [A_x_slmpc, A_c_slmpc, b_slmpc] = build_roa_constraints(...
        N, Phi_powers, Bd_h, Select, K_dare, u_hover, U_MIN, U_MAX, ...
        h_state_all, h_input_all, h_state_inf, h_input_inf, bound_vec, N_term, ...
        nx, nu, n_con, 'slmpc');

    % --- Grid test for each plane ---
    for pp = 1:n_planes
        s1 = planes(pp).s1;
        s2 = planes(pp).s2;

        grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N);
        grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N);

        fprintf('  Plane %d %s [%dx%d]...', pp, planes(pp).name, grid_N, grid_N);
        plane_tic = tic;

        for ii = 1:grid_N
            for jj = 1:grid_N
                xi_0 = zeros(nx, 1);
                xi_0(s1) = grid1(ii);
                xi_0(s2) = grid2(jj);

                % --- RMPC feasibility ---
                rhs = b_rmpc - A_x_rmpc * xi_0;
                [~, ~, ef] = linprog(zeros(1, n_dc), A_c_rmpc, rhs, ...
                    [], [], [], [], lp_opts);
                feas_rmpc(ii, jj, n_idx, pp) = (ef == 1);

                % --- PTMPC feasibility ---
                rhs = b_ptmpc - A_x_ptmpc * xi_0;
                [~, ~, ef] = linprog(zeros(1, n_dc), A_c_ptmpc, rhs, ...
                    [], [], [], [], lp_opts);
                feas_ptmpc(ii, jj, n_idx, pp) = (ef == 1);

                % --- SLMPC feasibility ---
                rhs = b_slmpc - A_x_slmpc * xi_0;
                [~, ~, ef] = linprog(zeros(1, n_dc), A_c_slmpc, rhs, ...
                    [], [], [], [], lp_opts);
                feas_slmpc(ii, jj, n_idx, pp) = (ef == 1);
            end
        end

        cnt_r = sum(feas_rmpc(:,:,n_idx,pp), 'all');
        cnt_p = sum(feas_ptmpc(:,:,n_idx,pp), 'all');
        cnt_s = sum(feas_slmpc(:,:,n_idx,pp), 'all');
        fprintf(' done (%.1fs): RMPC=%d, PTMPC=%d, SLMPC=%d\n', ...
            toc(plane_tic), cnt_r, cnt_p, cnt_s);
    end
end

fprintf('\n  Total ROA computation time: %.1f s\n', toc(total_start));

%% ========================================================================
%  SUMMARY TABLE
% =========================================================================
total_pts = grid_N^2;

fprintf('\n======================================================================================\n');
fprintf('  ROA SIZE (feasible grid points / total = %d)\n', total_pts);
fprintf('======================================================================================\n');

for pp = 1:n_planes
    fprintf('\n  --- %s plane ---\n', planes(pp).name);
    fprintf('  %-6s  %14s  %14s  %14s\n', 'N', 'RMPC', 'PTMPC', 'SLMPC');
    fprintf('  %s\n', repmat('-', 1, 52));
    for n_idx = 1:n_N
        cnt_r = sum(feas_rmpc(:,:,n_idx,pp), 'all');
        cnt_p = sum(feas_ptmpc(:,:,n_idx,pp), 'all');
        cnt_s = sum(feas_slmpc(:,:,n_idx,pp), 'all');
        fprintf('  N=%-3d  %4d (%5.1f%%)  %4d (%5.1f%%)  %4d (%5.1f%%)\n', ...
            N_values(n_idx), cnt_r, 100*cnt_r/total_pts, ...
            cnt_p, 100*cnt_p/total_pts, cnt_s, 100*cnt_s/total_pts);
    end
end

fprintf('\n======================================================================================\n');
fprintf('  THEORETICAL NOTE:\n');
fprintf('  PTMPC with combined F_cl, G_cl optimizes tube vertex inputs.\n');
fprintf('  This eliminates input tightening (h_input_i = 0), while RMPC\n');
fprintf('  must tighten input bounds by h_input_i at each step.\n');
fprintf('  Therefore: ROA(SLMPC) >= ROA(PTMPC) >= ROA(RMPC)\n');
fprintf('======================================================================================\n');

%% ========================================================================
%  PLOTS
% =========================================================================
colors_map = lines(n_N);
lw_map = linspace(2.5, 1.0, n_N);

%% ---------- Figure Set 1: PTMPC F_N polygons ----------
for pp = 1:n_planes
    grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N);
    grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N);
    sc = planes(pp).unit2_scale;

    figure('Position', [50+40*pp 50 800 650], ...
        'Name', sprintf('PTMPC F_N: %s', planes(pp).name));
    hold on; grid on; box on;

    for n_idx = n_N:-1:1
        feas_map = feas_ptmpc(:,:,n_idx,pp);
        [row, col] = find(feas_map);
        lbl = sprintf('F_{%d}', N_values(n_idx));
        safe_plot_hull(grid2*sc, grid1, col, row, colors_map(n_idx,:), lw_map(n_idx), lbl);
    end

    yline( pos_bound, 'k--', 'LineWidth', 1.5, 'HandleVisibility', 'off');
    yline(-pos_bound, 'k--', 'LineWidth', 1.5, 'DisplayName', ...
        sprintf('p_n bound (\\pm%.2f m)', pos_bound));
    plot(0, 0, 'kx', 'MarkerSize', 14, 'LineWidth', 2.5, 'HandleVisibility', 'off');

    xlabel(planes(pp).xlabel, 'FontSize', 13);
    ylabel(planes(pp).ylabel, 'FontSize', 13);
    title(sprintf('PTMPC Feasible Sets $F_N$ --- %s', planes(pp).name), ...
        'FontSize', 14, 'FontWeight', 'bold', 'Interpreter', 'latex');
    legend('Location', 'bestoutside', 'FontSize', 9);
end

%% ---------- Figure Set 2: RMPC vs PTMPC vs SLMPC comparison ----------
compare_N = [5, 10, 20, 40];
n_cmp = length(compare_N);

for pp = 1:n_planes
    grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N);
    grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N);
    sc = planes(pp).unit2_scale;

    figure('Position', [200+40*pp 50 400*n_cmp 550], ...
        'Name', sprintf('RMPC vs PTMPC vs SLMPC: %s', planes(pp).name));

    for ci = 1:n_cmp
        N_cmp = compare_N(ci);
        n_idx_cmp = find(N_values == N_cmp, 1);
        if isempty(n_idx_cmp), continue; end

        subplot(1, n_cmp, ci);
        hold on; grid on; box on;

        % SLMPC (background - largest)
        feas_s = feas_slmpc(:,:,n_idx_cmp,pp);
        [r, c] = find(feas_s);
        safe_plot_hull(grid2*sc, grid1, c, r, [0.3 0.7 0.1], 2.0, 'SLMPC');

        % PTMPC (middle)
        feas_p = feas_ptmpc(:,:,n_idx_cmp,pp);
        [r, c] = find(feas_p);
        safe_plot_hull(grid2*sc, grid1, c, r, [0.85 0.33 0.1], 2.0, 'PTMPC');

        % RMPC (foreground - smallest)
        feas_r = feas_rmpc(:,:,n_idx_cmp,pp);
        [r, c] = find(feas_r);
        safe_plot_hull(grid2*sc, grid1, c, r, [0 0.3 0.8], 2.0, 'RMPC');

        yline( pos_bound, 'k--', 'LineWidth', 1.5, 'HandleVisibility', 'off');
        yline(-pos_bound, 'k--', 'LineWidth', 1.5, 'HandleVisibility', 'off');
        plot(0, 0, 'kx', 'MarkerSize', 10, 'LineWidth', 2, 'HandleVisibility', 'off');

        xlabel(planes(pp).xlabel, 'FontSize', 11);
        ylabel(planes(pp).ylabel, 'FontSize', 11);
        title(sprintf('N = %d', N_cmp), 'FontSize', 13, 'FontWeight', 'bold');
        if ci == 1, legend('Location', 'best', 'FontSize', 8); end
    end

    sgtitle(sprintf('SLMPC vs PTMPC vs RMPC --- %s', planes(pp).name), ...
        'FontSize', 15, 'FontWeight', 'bold');
end

%% ---------- Figure: ROA Area vs N ----------
figure('Position', [50 50 1400 500], 'Name', 'ROA Area vs N');

for pp = 1:n_planes
    grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N);
    grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N);
    dx1 = grid1(2) - grid1(1);
    dx2 = grid2(2) - grid2(1);
    cell_area = dx1 * dx2;

    subplot(1, n_planes, pp); hold on; grid on; box on;
    area_r = zeros(n_N, 1);
    area_p = zeros(n_N, 1);
    area_s = zeros(n_N, 1);
    for n_idx = 1:n_N
        area_r(n_idx) = sum(feas_rmpc(:,:,n_idx,pp), 'all') * cell_area;
        area_p(n_idx) = sum(feas_ptmpc(:,:,n_idx,pp), 'all') * cell_area;
        area_s(n_idx) = sum(feas_slmpc(:,:,n_idx,pp), 'all') * cell_area;
    end
    plot(N_values, area_r,  'b-o', 'LineWidth', 2, 'MarkerSize', 7, ...
        'MarkerFaceColor', [0 0.45 0.74], 'DisplayName', 'RMPC');
    plot(N_values, area_p,  'r-s', 'LineWidth', 2, 'MarkerSize', 7, ...
        'MarkerFaceColor', [0.85 0.33 0.1], 'DisplayName', 'PTMPC');
    plot(N_values, area_s,  'g-^', 'LineWidth', 2, 'MarkerSize', 7, ...
        'MarkerFaceColor', [0.47 0.67 0.19], 'DisplayName', 'SLMPC');
    ylabel('ROA Area', 'FontSize', 12);
    xlabel('Prediction Horizon N', 'FontSize', 12);
    title(sprintf('%s', planes(pp).name), 'FontSize', 13, 'FontWeight', 'bold');
    legend('Location', 'best', 'FontSize', 10);
    xticks(N_values);
end
sgtitle('ROA Area vs Prediction Horizon: RMPC vs PTMPC vs SLMPC', ...
    'FontSize', 15, 'FontWeight', 'bold');

%% ---------- Nesting Check ----------
fprintf('\nNumerical nesting check F_N subset F_{N+1} (PTMPC):\n');
for pp = 1:n_planes
    fprintf('  Plane %d %s:\n', pp, planes(pp).name);
    for n_idx = 1:(n_N-1)
        feas_curr = feas_ptmpc(:,:,n_idx,pp);
        feas_next = feas_ptmpc(:,:,n_idx+1,pp);
        n_curr = sum(feas_curr(:));
        n_nested = sum(feas_curr(:) & feas_next(:));
        if n_curr > 0
            fprintf('    F_%d (%d pts) subset F_%d: %d/%d (%.1f%%)\n', ...
                N_values(n_idx), n_curr, N_values(n_idx+1), ...
                n_nested, n_curr, 100*n_nested/n_curr);
        end
    end
end

fprintf('\nAll ROA plots generated.\n');

%% ======================== LOCAL FUNCTIONS ===============================

function [A_x, A_c, b] = build_roa_constraints(N, Phi_powers, Bd_h, ...
    Select, K_dare, u_hover, U_MIN, U_MAX, ...
    h_state_all, h_input_all, h_state_inf, h_input_inf, bound_vec, N_term, ...
    nx, nu, n_con, mode)
% BUILD_ROA_CONSTRAINTS  Build constraint matrices for ROA feasibility test.
%
%   Constraint system: A_c * dc <= b - A_x * xi_0
%   where dc = [dc_0; ...; dc_{N-1}] in R^{nu*N}
%
%   mode:
%     'rmpc'  -> state + input tightening + terminal with h_inf
%     'ptmpc' -> state tightening only + terminal (no input tightening)
%     'slmpc' -> no tightening, no terminal

is_rmpc  = strcmp(mode, 'rmpc');
is_ptmpc = strcmp(mode, 'ptmpc');
is_slmpc = strcmp(mode, 'slmpc');
has_terminal = is_rmpc || is_ptmpc;

n_dc = nu * N;

% Count total constraint rows
n_state_rows = 2 * n_con * (N + 1);
n_term_rows  = 2 * n_con * has_terminal;
n_input_rows = 2 * nu * N;
n_total = n_state_rows + n_term_rows + n_input_rows;

A_x = zeros(n_total, nx);
A_c = zeros(n_total, n_dc);
b   = zeros(n_total, 1);
row = 0;

% --- State constraints: steps 0..N ---
for i = 0:N
    Ax_i = Select * Phi_powers{i+1};
    Ac_i = zeros(n_con, n_dc);
    for j = 0:i-1
        col_s = j*nu + 1;
        col_e = (j+1)*nu;
        Ac_i(:, col_s:col_e) = Select * Phi_powers{i-j} * Bd_h;
    end

    % Tightened bound
    if is_rmpc || is_ptmpc
        h_idx = min(i, N_term) + 1;
        bound_i = max(bound_vec - h_state_all(:, h_idx), 0);
    else
        bound_i = bound_vec;   % no tightening
    end

    % Upper
    A_x(row+1:row+n_con, :) = Ax_i;
    A_c(row+1:row+n_con, :) = Ac_i;
    b(row+1:row+n_con)      = bound_i;
    row = row + n_con;

    % Lower
    A_x(row+1:row+n_con, :) = -Ax_i;
    A_c(row+1:row+n_con, :) = -Ac_i;
    b(row+1:row+n_con)      = bound_i;
    row = row + n_con;
end

% --- Terminal constraint: |Select * sigma_N| <= bound - h_inf ---
if has_terminal
    Ax_N = Select * Phi_powers{N+1};
    Ac_N = zeros(n_con, n_dc);
    for j = 0:N-1
        col_s = j*nu + 1;
        col_e = (j+1)*nu;
        Ac_N(:, col_s:col_e) = Select * Phi_powers{N-j} * Bd_h;
    end
    bound_term = max(bound_vec - h_state_inf, 0);

    % Upper
    A_x(row+1:row+n_con, :) = Ax_N;
    A_c(row+1:row+n_con, :) = Ac_N;
    b(row+1:row+n_con)      = bound_term;
    row = row + n_con;

    % Lower
    A_x(row+1:row+n_con, :) = -Ax_N;
    A_c(row+1:row+n_con, :) = -Ac_N;
    b(row+1:row+n_con)      = bound_term;
    row = row + n_con;
end

% --- Input constraints: steps 0..N-1 ---
for i = 0:N-1
    Ax_u = K_dare * Phi_powers{i+1};
    Ac_u = zeros(nu, n_dc);
    for j = 0:i-1
        col_s = j*nu + 1;
        col_e = (j+1)*nu;
        Ac_u(:, col_s:col_e) = K_dare * Phi_powers{i-j} * Bd_h;
    end
    Ac_u(:, i*nu+1:(i+1)*nu) = Ac_u(:, i*nu+1:(i+1)*nu) + eye(nu);

    if is_rmpc
        % RMPC: tighten BOTH state and input
        h_idx = min(i, N_term) + 1;
        u_max_t = U_MAX - u_hover - h_input_all(:, h_idx);
        u_min_t = U_MIN - u_hover + h_input_all(:, h_idx);
    elseif is_ptmpc
        % PTMPC: NO input tightening (optimized vertex inputs cancel it)
        u_max_t = U_MAX - u_hover;
        u_min_t = U_MIN - u_hover;
    else
        % SLMPC: no tightening
        u_max_t = U_MAX - u_hover;
        u_min_t = U_MIN - u_hover;
    end

    % Upper
    A_x(row+1:row+nu, :) = Ax_u;
    A_c(row+1:row+nu, :) = Ac_u;
    b(row+1:row+nu)      = u_max_t;
    row = row + nu;

    % Lower
    A_x(row+1:row+nu, :) = -Ax_u;
    A_c(row+1:row+nu, :) = -Ac_u;
    b(row+1:row+nu)      = -u_min_t;
    row = row + nu;
end

% Trim
A_x = A_x(1:row, :);
A_c = A_c(1:row, :);
b   = b(1:row);
end

%% --- Safe convhull plot ---
function safe_plot_hull(grid_x, grid_y, col_idx, row_idx, color, line_w, label)
    if isempty(row_idx) || isempty(col_idx)
        return;
    end
    pts = [grid_x(col_idx)', grid_y(row_idx)'];
    pts = unique(pts, 'rows');
    if size(pts, 1) < 3
        plot(pts(:,1), pts(:,2), 'o', 'Color', color, 'MarkerSize', 4, ...
            'MarkerFaceColor', color, 'DisplayName', label);
        return;
    end
    try
        k = convhull(pts(:,1), pts(:,2), 'Simplify', true);
        patch(pts(k,1), pts(k,2), color, 'FaceAlpha', 0.08, ...
            'EdgeColor', color, 'LineWidth', line_w, 'DisplayName', label);
    catch
        [~, si] = sort(pts(:,1));
        plot(pts(si,1), pts(si,2), '-', 'Color', color, 'LineWidth', line_w, ...
            'DisplayName', label);
    end
end
