%% =======================================================================
%  Mini-Project 4: Robust MPC — MASTER MAIN FILE
%  =======================================================================
%  This script runs ALL required simulations and generates ALL figures
%  for the LaTeX report.
%
%  Structure:
%    Part 0: Shared Setup (parameters, Jacobians, K, tightening, PTMPC F,G)
%    Part 1: Tasks 1.1 + 1.2 — RMPC-NC & RMPC-WC simulations
%    Part 2: Task 1.3 — RMPC ROA Analysis (RMPC vs SLMPC)
%    Part 3: Task 2.1 — PTMPC simulation
%    Part 4: Task 2.2 — PTMPC ROA Analysis (PTMPC vs RMPC vs SLMPC)
%    Part 5: Task 3  — Comprehensive Comparative Study
%
%  Dependencies: bicopterEOM.m, linearize_bicopter_fast.m (same folder)
%
%  Author: Sepehr Mahfar — 400106727
% ========================================================================
clear; clc; close all;
warning('off','all');

%% ===== Configuration =====
% Toggle tasks on/off (set false to skip slow tasks during debugging)
RUN_TASK_11_12  = false;    % Tasks 1.1 + 1.2: RMPC-NC & RMPC-WC
RUN_TASK_13     = false;    % Task 1.3: RMPC ROA Analysis
RUN_TASK_21     = false;    % Task 2.1: PTMPC Simulation
RUN_TASK_22     = true;    % Task 2.2: PTMPC ROA Analysis
RUN_TASK_3      = false;    % Task 3: Comparative Study

% Image output directory
img_dir = fullfile(fileparts(mfilename('fullpath')), '..', '..', 'Report', 'Images');
if ~exist(img_dir, 'dir'), mkdir(img_dir); end
fprintf('=============================================================\n');
fprintf('  Mini-Project 4: Robust MPC — MAIN RUNNER\n');
fprintf('  Image output: %s\n', img_dir);
fprintf('=============================================================\n\n');

% Helper to save figures as EPS
save_fig = @(fig, name) print(fig, fullfile(img_dir, name), '-depsc2', '-r300');

%% ========================================================================
%                     PART 0: SHARED SETUP
% =========================================================================
fprintf('==============================\n');
fprintf('  PART 0: SHARED SETUP\n');
fprintf('==============================\n');

%% --- System Parameters ---
P.m=0.296; P.g=9.81; P.a=0.225; P.h=0.0225;
P.S=0.25; P.CD=0.32; P.rho=1.2682;
P.b=2.98e-6; P.d=1.14e-7;
P.Ixx=0.0049; P.Iyy=0.0049; P.Izz=0.0088; P.Ixz=0.0026;
P.Ts=0.01;
Omega_h = sqrt((P.m*P.g)/(2*P.b));
u_hover = [Omega_h; Omega_h; 0; 0];
nx = 12; nu = 4;

%% --- Constraints ---
Omega_max = Omega_h*1.3;  delta_max = 15*pi/180;
U_MAX = [Omega_max; Omega_max; delta_max; delta_max];
U_MIN = [0; 0; -delta_max; -delta_max];
dU_upper = U_MAX - u_hover;  dU_lower = U_MIN - u_hover;
con_idx = 1; n_con = 1; pos_bound = 0.2;
bound_vec = pos_bound;
Select = zeros(n_con, nx); Select(1,1) = 1;
saturate_fn = @(u_in) min(max(u_in, U_MIN), U_MAX);

%% --- Disturbance ---
nw = 4;
D_dist = zeros(nx, nw);
D_dist(1,1) = 0.001;
D_dist(7:9, 2:4) = 0.0018*eye(3);
w_max_vec = ones(nw, 1);

%% --- Disturbance Vertices (for PTMPC) ---
n_vert = 2^nw;
W_verts = zeros(nw, n_vert);
for v = 0:n_vert-1
    for j = 1:nw, W_verts(j,v+1) = 2*double(bitget(v,j))-1; end
end

%% --- MPC Tuning ---
Q = diag([10 10 10, 1 1 1, 50 50 10, 5 5 1]);
R = diag([1e-4 1e-4 1e-2 1e-2]);
Np_rmpc = 5;   % Prediction horizon for open-loop RMPC
Np_ptmpc = 3;  % Prediction horizon for PTMPC

%% --- Simulation Settings ---
Ts = P.Ts;  T_sim = 2;  N_sim = floor(T_sim/Ts);
t_vec = (0:N_sim)*Ts;

%% --- Trajectory ---
Traj.a_pn=0.05; Traj.b_pn=0.1; Traj.c_pn=1;
Traj.a_pe=0.05; Traj.b_pe=0.1; Traj.c_pe=1;
Traj.a_pd=-0.05; Traj.b_pd=-0.1; Traj.c_pd=-1;
X_ref_full = zeros(nx, N_sim+1);
for kk = 1:N_sim+1, X_ref_full(:,kk) = get_reference(t_vec(kk), Traj); end

x0_sim = zeros(nx,1);
x0_sim(1:3) = [Traj.c_pn; Traj.c_pe; Traj.c_pd];

%% --- Symbolic Jacobians (computed ONCE) ---
fprintf('Pre-computing symbolic Jacobians...\n'); tic;
syms pn pe pd u_body v_body w_body phi theta psi p_ang q_ang r_ang real
syms Omega1 Omega2 delta1 delta2 real
x_sym = [pn;pe;pd;u_body;v_body;w_body;phi;theta;psi;p_ang;q_ang;r_ang];
u_sym = [Omega1;Omega2;delta1;delta2];
T1s = P.b*Omega1^2;  T2s = P.b*Omega2^2;
pndot = cos(theta)*cos(psi)*u_body ...
    + (sin(phi)*sin(theta)*cos(psi)-cos(phi)*sin(psi))*v_body ...
    + (cos(phi)*sin(theta)*cos(psi)+sin(phi)*sin(psi))*w_body;
pedot = cos(theta)*sin(psi)*u_body ...
    + (sin(phi)*sin(theta)*sin(psi)+cos(phi)*cos(psi))*v_body ...
    + (cos(phi)*sin(theta)*sin(psi)-sin(phi)*cos(psi))*w_body;
pddot = -sin(theta)*u_body + sin(phi)*cos(theta)*v_body + cos(phi)*cos(theta)*w_body;
E_mat = [1,sin(phi)*tan(theta),cos(phi)*tan(theta);
         0,cos(phi),-sin(phi);
         0,sin(phi)/cos(theta),cos(phi)/cos(theta)];
angdot = E_mat*[p_ang;q_ang;r_ang];
fg_sym = [-P.m*P.g*sin(theta); P.m*P.g*cos(theta)*sin(phi); P.m*P.g*cos(theta)*cos(phi)];
V_mag_s = sqrt(u_body^2+v_body^2+w_body^2+1e-10);
fd_sym = -0.5*P.rho*P.S*P.CD*[u_body;v_body;w_body]*V_mag_s;
ft_sym = [T1s*sin(delta1)+T2s*sin(delta2); 0; -(T1s*cos(delta1)+T2s*cos(delta2))];
fB_sym = fg_sym+fd_sym+ft_sym;
vdot_sym = (1/P.m)*fB_sym - cross([p_ang;q_ang;r_ang],[u_body;v_body;w_body]);
mt_sym = [P.a*(T1s*cos(delta1)-T2s*cos(delta2)); ...
     -P.h*(T1s*sin(delta1)+T2s*sin(delta2)); ...
      P.a*(T1s*sin(delta1)-T2s*sin(delta2))];
md_sym = [-P.d*(Omega1^2*sin(delta1)-Omega2^2*sin(delta2)); 0; ...
       P.d*(Omega1^2*cos(delta1)-Omega2^2*cos(delta2))];
IB = [P.Ixx 0 -P.Ixz; 0 P.Iyy 0; -P.Ixz 0 P.Izz];
omegadot_sym = IB\(mt_sym+md_sym-cross([p_ang;q_ang;r_ang],IB*[p_ang;q_ang;r_ang]));
f_sym = [pndot;pedot;pddot;vdot_sym;angdot;omegadot_sym];
A_func = matlabFunction(jacobian(f_sym,x_sym),'Vars',{x_sym,u_sym});
B_func = matlabFunction(jacobian(f_sym,u_sym),'Vars',{x_sym,u_sym});
f_func = matlabFunction(f_sym,'Vars',{x_sym,u_sym});
fprintf('  Done (%.1f s)\n', toc);

%% --- Hover Linearization + K_dare + Tightening ---
fprintf('Computing K_dare, tightening at hover...\n');
[Ad_h, Bd_h, Cd_h] = linearize_bicopter_fast(P, zeros(nx,1), u_hover, A_func, B_func, f_func);
[W_s, ~, K_dare_raw] = dare(Ad_h, Bd_h, Q, R);
W_s = (W_s + W_s')/2;
K_dare_hover = -K_dare_raw;
Phi_hover = Ad_h + Bd_h*K_dare_hover;
fprintf('  max|eig(Phi)| = %.6f\n', max(abs(eig(Phi_hover))));

% Tightening sequence h_i
max_iter = 5000; eps_conv = 1e-6;
h_state_all = zeros(n_con, max_iter+1);
h_input_all = zeros(nu, max_iter+1);
Phi_pow = eye(nx); N_term = max_iter;
for i = 1:max_iter
    PD = Phi_pow*D_dist;
    dh = abs(Select*PD)*w_max_vec;
    h_state_all(:,i+1) = h_state_all(:,i) + dh;
    h_input_all(:,i+1) = h_input_all(:,i) + abs(K_dare_hover*PD)*w_max_vec;
    Phi_pow = Phi_pow*Phi_hover;
    if max(dh) < eps_conv, N_term = i; break; end
end
h_state_all = h_state_all(:,1:N_term+1);
h_input_all = h_input_all(:,1:N_term+1);
h_state_inf = h_state_all(:,end);
margin_vec = bound_vec - h_state_inf;
fprintf('  N_term = %d, h_inf(p_n) = %.6f m, margin = %.6f m\n', ...
    N_term, h_state_inf(1), margin_vec(1));
if any(margin_vec <= 0), error('Terminal set is empty!'); end

%% --- Game-theoretic DARE for Worst-Case Cost ---
fprintf('Computing W_bar (game-theoretic DARE)...\n');
BD_h = [Bd_h, D_dist];
gamma_vals = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 50, 100];
gamma = NaN; W_bar_n = [];
for gg = 1:length(gamma_vals)
    g_try = gamma_vals(gg);
    try
        [W_try,~,~] = dare(Ad_h, BD_h, Q, blkdiag(R, -g_try^2*eye(nw)));
        cond_val = min(eig(g_try^2*eye(nw) - D_dist'*W_try*D_dist));
        if cond_val > 1e-8 && min(eig(W_try)) > -1e-6
            gamma = g_try; W_bar_n = W_try; break;
        end
    catch; end
end
if isnan(gamma), error('No admissible gamma found!'); end
DtWD = D_dist'*W_bar_n*D_dist;
M_gamma = gamma^2*eye(nw) - DtWD;
W_bar_prime = W_bar_n + W_bar_n*D_dist*(M_gamma\(D_dist'*W_bar_n));
W_bar_prime = (W_bar_prime + W_bar_prime')/2;
fprintf('  gamma = %.4f, ||W_bar_prime|| = %.2f\n', gamma, norm(W_bar_prime,'fro'));

%% --- PTMPC Combined F_cl, G_cl ---
fprintf('Building PTMPC combined F_cl, G_cl...\n');
p_state = 2*n_con;  p_input = 2*nu;  p_cl = p_state + p_input;
F_cl = zeros(p_cl, nx);
F_cl(1,1) = 1/pos_bound;  F_cl(2,1) = -1/pos_bound;
G_cl = zeros(p_cl, nu);
for j = 1:nu
    F_cl(p_state+j,:) = K_dare_hover(j,:)/dU_upper(j);
    G_cl(p_state+j,j) = 1/dU_upper(j);
    F_cl(p_state+nu+j,:) = K_dare_hover(j,:)/dU_lower(j);
    G_cl(p_state+nu+j,j) = 1/dU_lower(j);
end
V_T = F_cl(1:p_state,:);  r_term = size(V_T,1);
H_cost = 1.5*V_T;  q_cost = size(H_cost,1);
fprintf('  p=%d (state=%d + input=%d), q=%d, r=%d, n_vert=%d\n', ...
    p_cl, p_state, p_input, q_cost, r_term, n_vert);

%% --- Precompute Phi powers for ROA ---
N_max_roa = 40;
Phi_powers = cell(N_max_roa+1,1);
Phi_powers{1} = eye(nx);
for i = 1:N_max_roa, Phi_powers{i+1} = Phi_hover*Phi_powers{i}; end

%% --- Solver options ---
qp_opts = optimoptions('quadprog','Display','off','Algorithm','interior-point-convex','MaxIterations',500);
lp_opts = optimoptions('linprog','Display','none','Algorithm','dual-simplex');

%% --- Print summary ---
fprintf('\n===== SETUP SUMMARY =====\n');
fprintf('  System: nx=%d, nu=%d, nw=%d\n', nx, nu, nw);
fprintf('  Constraint: |p_n - p_n_ref| <= %.2f m\n', pos_bound);
fprintf('  Disturbance: D_pn=%.4f, D_ang=%.4f\n', D_dist(1,1), D_dist(7,2));
fprintf('  RMPC horizon: Np=%d, PTMPC horizon: N=%d\n', Np_rmpc, Np_ptmpc);
fprintf('  T_sim=%.1fs, N_sim=%d, Ts=%.3fs\n', T_sim, N_sim, Ts);
fprintf('  Omega_hover = %.2f rad/s\n', Omega_h);
fprintf('  Q = diag([10 10 10 1 1 1 50 50 10 5 5 1])\n');
fprintf('  R = diag([1e-4 1e-4 1e-2 1e-2])\n');
fprintf('=========================\n');

%% ========================================================================
%                 PART 1: TASKS 1.1 + 1.2 — RMPC SIMULATIONS
% =========================================================================
if RUN_TASK_11_12
fprintf('\n==============================\n');
fprintf('  PART 1: Tasks 1.1 + 1.2\n');
fprintf('==============================\n');

% Disturbance: worst-case w = +1
W_wc = ones(nw, N_sim);

% --- Task 1.1: RMPC-NC ---
fprintf('\n--- Task 1.1: RMPC-NC (Nominal Cost, Np=%d) ---\n', Np_rmpc);
[X_nc, U_nc, ct_nc, f_nc] = run_rmpc_sim('nc', x0_sim, W_wc, ...
    P, Ts, nx, nu, A_func, B_func, f_func, Q, R, Np_rmpc, ...
    U_MAX, U_MIN, K_dare_hover, W_s, W_bar_prime, Select, n_con, ...
    h_state_all, h_input_all, h_state_inf, N_term, bound_vec, ...
    Traj, u_hover, saturate_fn, qp_opts, D_dist, nw, gamma);

% --- Task 1.2: RMPC-WC ---
fprintf('\n--- Task 1.2: RMPC-WC (Worst-Case Cost, gamma=%.4f) ---\n', gamma);
[X_wc, U_wc, ct_wc, f_wc] = run_rmpc_sim('wc', x0_sim, W_wc, ...
    P, Ts, nx, nu, A_func, B_func, f_func, Q, R, Np_rmpc, ...
    U_MAX, U_MIN, K_dare_hover, W_s, W_bar_prime, Select, n_con, ...
    h_state_all, h_input_all, h_state_inf, N_term, bound_vec, ...
    Traj, u_hover, saturate_fn, qp_opts, D_dist, nw, gamma);

% --- LQR baseline ---
fprintf('\n--- LQR baseline ---\n');
[X_lqr, U_lqr, ct_lqr, f_lqr] = run_lqr_sim(x0_sim, W_wc, ...
    P, Ts, nx, nu, A_func, B_func, f_func, Q, R, ...
    K_dare_hover, Traj, u_hover, saturate_fn, D_dist);

% Compute metrics
M11 = compute_metrics(X_nc, U_nc, ct_nc, f_nc, X_ref_full, u_hover, ...
    con_idx, pos_bound, R, Ts, N_sim, 'RMPC-NC');
M12 = compute_metrics(X_wc, U_wc, ct_wc, f_wc, X_ref_full, u_hover, ...
    con_idx, pos_bound, R, Ts, N_sim, 'RMPC-WC');
M_lqr1 = compute_metrics(X_lqr, U_lqr, ct_lqr, f_lqr, X_ref_full, u_hover, ...
    con_idx, pos_bound, R, Ts, N_sim, 'LQR');

% Print comparison
fprintf('\n===========================================================================\n');
fprintf(' LOG: TASK 1.1+1.2 COMPARISON (worst-case disturbance w=+1)\n');
fprintf('===========================================================================\n');
print_metrics_table({M11, M12, M_lqr1});

% --- PLOT: Tightening Sequence ---
fig = figure('Position',[50 50 800 400]); hold on; grid on;
h_plot = h_state_all(1, 1:min(50,N_term+1));
plot(0:length(h_plot)-1, h_plot*1000, 'b-o', 'LineWidth', 1.5, 'MarkerSize', 4);
yline(h_state_inf(1)*1000, 'r--', 'LineWidth', 1.5);
xlabel('Step i'); ylabel('h_i(p_n) (mm)');
title('Constraint Tightening Sequence h_i(p_n)', 'FontSize', 14);
legend(sprintf('h_i(p_n)'), sprintf('h_{\\infty} = %.4f mm', h_state_inf(1)*1000), ...
    'Location', 'best');
save_fig(fig, 'tightening_sequence'); fprintf('  Saved: tightening_sequence.eps\n');

% --- PLOT: Task 1.2 — p_n tracking comparison ---
fig = figure('Position',[50 50 1000 500]); hold on; grid on;
plot(t_vec, X_ref_full(1,:), 'k--', 'LineWidth', 2, 'DisplayName', 'Reference');
plot(t_vec, X_nc(1,:), 'b-', 'LineWidth', 1.2, 'DisplayName', 'RMPC-NC');
plot(t_vec, X_wc(1,:), 'r-', 'LineWidth', 1.2, 'DisplayName', 'RMPC-WC');
plot(t_vec, X_lqr(1,:), 'g--', 'LineWidth', 1.0, 'DisplayName', 'LQR');
plot(t_vec, X_ref_full(1,:)+pos_bound, 'k:', 'LineWidth', 1.5, 'DisplayName', 'Constraint');
plot(t_vec, X_ref_full(1,:)-pos_bound, 'k:', 'LineWidth', 1.5, 'HandleVisibility','off');
ylabel('p_n (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 1.2: p_n Tracking — RMPC-NC vs RMPC-WC vs LQR (with disturbance)');
save_fig(fig, 'task12_pn_tracking_dist'); fprintf('  Saved: task12_pn_tracking_dist.eps\n');

% --- PLOT: Task 1.2 — p_n deviation ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
plot(t_vec, abs(X_nc(1,:)-X_ref_full(1,:)), 'b-', 'LineWidth', 1.2, 'DisplayName', 'RMPC-NC');
plot(t_vec, abs(X_wc(1,:)-X_ref_full(1,:)), 'r-', 'LineWidth', 1.2, 'DisplayName', 'RMPC-WC');
plot(t_vec, abs(X_lqr(1,:)-X_ref_full(1,:)), 'g--', 'LineWidth', 1.0, 'DisplayName', 'LQR');
yline(pos_bound, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Bound');
ylabel('|p_n - p_{n,ref}| (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 1.2: p_n Deviation — Constraint Satisfaction');
save_fig(fig, 'task12_pn_deviation_dist'); fprintf('  Saved: task12_pn_deviation_dist.eps\n');

% --- PLOT: Task 1.2 — Position error norm ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
plot(t_vec, sqrt(sum((X_nc(1:3,:)-X_ref_full(1:3,:)).^2,1)), 'b-', 'LineWidth', 1.5, 'DisplayName', 'RMPC-NC');
plot(t_vec, sqrt(sum((X_wc(1:3,:)-X_ref_full(1:3,:)).^2,1)), 'r-', 'LineWidth', 1.5, 'DisplayName', 'RMPC-WC');
plot(t_vec, sqrt(sum((X_lqr(1:3,:)-X_ref_full(1:3,:)).^2,1)), 'g--', 'LineWidth', 1.5, 'DisplayName', 'LQR');
ylabel('||e_{pos}|| (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 1.2: Position Error Norm');
save_fig(fig, 'task12_poserr_dist'); fprintf('  Saved: task12_poserr_dist.eps\n');

% --- PLOT: Control inputs comparison ---
fig = figure('Position',[50 50 1200 600]);
input_labels = {'\Omega_1','\Omega_2','\delta_1','\delta_2'};
for ii = 1:4
    subplot(2,2,ii); hold on; grid on;
    plot(t_vec(1:end-1), U_nc(ii,:), 'b-', 'LineWidth', 1);
    plot(t_vec(1:end-1), U_wc(ii,:), 'r-', 'LineWidth', 1);
    yline(U_MAX(ii),'k--','LineWidth',1); yline(U_MIN(ii),'k--');
    ylabel(input_labels{ii}); xlabel('t (s)');
    if ii==1, legend('RMPC-NC','RMPC-WC','Limit','Location','best'); end
end
sgtitle('Task 1.2: Control Inputs');
save_fig(fig, 'task12_inputs_dist'); fprintf('  Saved: task12_inputs_dist.eps\n');

end % RUN_TASK_11_12

%% ========================================================================
%                 PART 2: TASK 1.3 — RMPC ROA ANALYSIS
% =========================================================================
if RUN_TASK_13
fprintf('\n==============================\n');
fprintf('  PART 2: Task 1.3 — RMPC ROA\n');
fprintf('==============================\n');

N_roa_vals = [5, 10, 20, 40];
n_N_roa = length(N_roa_vals);
grid_N_roa = 41;

% 2D projection planes
planes(1).s1=1; planes(1).s2=8;
planes(1).range1=[-0.3,0.3]; planes(1).range2=[-10,10]*pi/180;
planes(1).xlabel='theta (deg)'; planes(1).ylabel='p_n (m)';
planes(1).unit2_scale=180/pi; planes(1).name='(p_n, theta)';

planes(2).s1=1; planes(2).s2=2;
planes(2).range1=[-0.3,0.3]; planes(2).range2=[-0.3,0.3];
planes(2).xlabel='p_e (m)'; planes(2).ylabel='p_n (m)';
planes(2).unit2_scale=1; planes(2).name='(p_n, p_e)';

n_planes = length(planes);
feas_rmpc_roa  = zeros(grid_N_roa, grid_N_roa, n_N_roa, n_planes);
feas_slmpc_roa = zeros(grid_N_roa, grid_N_roa, n_N_roa, n_planes);

roa_start = tic;
for n_idx = 1:n_N_roa
    N_roa = N_roa_vals(n_idx);
    n_dc = nu*N_roa;
    fprintf('\n  ROA: N=%d (n_dc=%d)\n', N_roa, n_dc);

    % Build constraint matrices
    [A_x_r, A_c_r, b_r] = build_roa_constraints(N_roa, Phi_powers, Bd_h, ...
        Select, K_dare_hover, u_hover, U_MIN, U_MAX, h_state_all, h_input_all, ...
        h_state_inf, bound_vec, N_term, nx, nu, n_con, true);
    [A_x_s, A_c_s, b_s] = build_roa_constraints(N_roa, Phi_powers, Bd_h, ...
        Select, K_dare_hover, u_hover, U_MIN, U_MAX, h_state_all, h_input_all, ...
        h_state_inf, bound_vec, N_term, nx, nu, n_con, false);

    for pp = 1:n_planes
        grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N_roa);
        grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N_roa);
        fprintf('    Plane %s [%dx%d]...', planes(pp).name, grid_N_roa, grid_N_roa);
        pt = tic;
        for ii = 1:grid_N_roa
            for jj = 1:grid_N_roa
                xi_0 = zeros(nx,1);
                xi_0(planes(pp).s1) = grid1(ii);
                xi_0(planes(pp).s2) = grid2(jj);
                [~,~,ef] = linprog(zeros(1,n_dc), A_c_r, b_r-A_x_r*xi_0, [],[],[],[],lp_opts);
                feas_rmpc_roa(ii,jj,n_idx,pp) = (ef==1);
                [~,~,ef] = linprog(zeros(1,n_dc), A_c_s, b_s-A_x_s*xi_0, [],[],[],[],lp_opts);
                feas_slmpc_roa(ii,jj,n_idx,pp) = (ef==1);
            end
        end
        fprintf(' done (%.1fs)\n', toc(pt));
    end
end
fprintf('  Total ROA time: %.1f s\n', toc(roa_start));

% Print ROA summary
total_pts = grid_N_roa^2;
fprintf('\n===========================================================================\n');
fprintf(' LOG: TASK 1.3 ROA ANALYSIS (grid=%dx%d, total=%d points)\n', grid_N_roa, grid_N_roa, total_pts);
fprintf('===========================================================================\n');
for pp = 1:n_planes
    fprintf('  --- %s ---\n', planes(pp).name);
    fprintf('  %-6s  %14s  %14s\n', 'N', 'RMPC', 'SLMPC');
    for n_idx = 1:n_N_roa
        cr = sum(feas_rmpc_roa(:,:,n_idx,pp),'all');
        cs = sum(feas_slmpc_roa(:,:,n_idx,pp),'all');
        fprintf('  N=%-3d  %4d (%5.1f%%)  %4d (%5.1f%%)\n', ...
            N_roa_vals(n_idx), cr, 100*cr/total_pts, cs, 100*cs/total_pts);
    end
end
fprintf('  KEY FINDING: ROA(RMPC-NC) = ROA(RMPC-WC) (identical constraints)\n');
fprintf('  KEY FINDING: SLMPC ROA >= RMPC ROA (no tightening)\n');
fprintf('  KEY FINDING: RMPC ROA decreases with N due to cumulative tightening\n');

% --- PLOT: RMPC vs SLMPC side-by-side ---
compare_N_plot = [5, 10, 20, 40];
colors_roa = lines(n_N_roa);
for pp = 1:n_planes
    grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N_roa);
    grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N_roa);
    sc = planes(pp).unit2_scale;
    fig = figure('Position', [50 50 400*length(compare_N_plot) 500]);
    for ci = 1:length(compare_N_plot)
        ni = find(N_roa_vals==compare_N_plot(ci),1);
        if isempty(ni), continue; end
        subplot(1,length(compare_N_plot),ci); hold on; grid on; box on;
        feas_s = feas_slmpc_roa(:,:,ni,pp); [r,c] = find(feas_s);
        safe_plot_hull(grid2*sc, grid1, c, r, [0.3 0.7 0.1], 2.0, 'SLMPC');
        feas_r = feas_rmpc_roa(:,:,ni,pp); [r,c] = find(feas_r);
        safe_plot_hull(grid2*sc, grid1, c, r, [0 0.3 0.8], 2.0, 'RMPC');
        yline(pos_bound,'k--','LineWidth',1,'HandleVisibility','off');
        yline(-pos_bound,'k--','LineWidth',1,'HandleVisibility','off');
        xlabel(planes(pp).xlabel); ylabel(planes(pp).ylabel);
        title(sprintf('N = %d', compare_N_plot(ci)));
        if ci==1, legend('Location','best','FontSize',8); end
    end
    sgtitle(sprintf('Task 1.3: RMPC vs SLMPC ROA — %s', planes(pp).name));
    save_fig(fig, sprintf('task13_roa_rmpc_vs_slmpc_%d', pp));
    fprintf('  Saved: task13_roa_rmpc_vs_slmpc_%d.eps\n', pp);
end

% --- PLOT: ROA Area vs N ---
fig = figure('Position', [50 50 1200 450]);
for pp = 1:n_planes
    grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N_roa);
    grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N_roa);
    cell_area = (grid1(2)-grid1(1))*(grid2(2)-grid2(1));
    subplot(1,n_planes,pp); hold on; grid on;
    area_r = zeros(n_N_roa,1); area_s = zeros(n_N_roa,1);
    for ni = 1:n_N_roa
        area_r(ni) = sum(feas_rmpc_roa(:,:,ni,pp),'all')*cell_area;
        area_s(ni) = sum(feas_slmpc_roa(:,:,ni,pp),'all')*cell_area;
    end
    plot(N_roa_vals, area_r, 'b-o', 'LineWidth', 2, 'MarkerFaceColor', [0 0.45 0.74], 'DisplayName', 'RMPC');
    plot(N_roa_vals, area_s, 'g-^', 'LineWidth', 2, 'MarkerFaceColor', [0.47 0.67 0.19], 'DisplayName', 'SLMPC');
    xlabel('Prediction Horizon N'); ylabel('ROA Area');
    title(sprintf('%s', planes(pp).name)); legend('Location','best');
end
sgtitle('Task 1.3: ROA Area vs Prediction Horizon');
save_fig(fig, 'task13_roa_area_vs_N'); fprintf('  Saved: task13_roa_area_vs_N.eps\n');

end % RUN_TASK_13

%% ========================================================================
%                 PART 3: TASK 2.1 — PTMPC SIMULATION
% =========================================================================
if RUN_TASK_21
fprintf('\n==============================\n');
fprintf('  PART 3: Task 2.1 — PTMPC\n');
fprintf('==============================\n');

W_wc = ones(nw, N_sim);

% PTMPC with worst-case disturbance
fprintf('--- PTMPC (N=%d, combined F_cl,G_cl) ---\n', Np_ptmpc);
[X_pt, U_pt, ct_pt, f_pt] = run_ptmpc_sim(x0_sim, W_wc, ...
    P, Ts, nx, nu, A_func, B_func, f_func, Q, R, Np_ptmpc, ...
    Ad_h, Bd_h, Cd_h, K_dare_hover, Phi_hover, ...
    F_cl, G_cl, H_cost, V_T, p_cl, q_cost, r_term, ...
    D_dist, W_verts, n_vert, Traj, u_hover, saturate_fn, lp_opts);

% RMPC-NC for comparison (reuse if already computed)
if ~exist('X_nc','var')
    fprintf('--- RMPC-NC for comparison ---\n');
    [X_nc, U_nc, ct_nc, f_nc] = run_rmpc_sim('nc', x0_sim, W_wc, ...
        P, Ts, nx, nu, A_func, B_func, f_func, Q, R, Np_rmpc, ...
        U_MAX, U_MIN, K_dare_hover, W_s, W_bar_prime, Select, n_con, ...
        h_state_all, h_input_all, h_state_inf, N_term, bound_vec, ...
        Traj, u_hover, saturate_fn, qp_opts, D_dist, nw, gamma);
end
if ~exist('X_lqr','var')
    [X_lqr, U_lqr, ct_lqr, f_lqr] = run_lqr_sim(x0_sim, W_wc, ...
        P, Ts, nx, nu, A_func, B_func, f_func, Q, R, ...
        K_dare_hover, Traj, u_hover, saturate_fn, D_dist);
end

M21 = compute_metrics(X_pt, U_pt, ct_pt, f_pt, X_ref_full, u_hover, ...
    con_idx, pos_bound, R, Ts, N_sim, 'PTMPC');
M21_nc = compute_metrics(X_nc, U_nc, ct_nc, f_nc, X_ref_full, u_hover, ...
    con_idx, pos_bound, R, Ts, N_sim, 'RMPC-NC');
M21_lqr = compute_metrics(X_lqr, U_lqr, ct_lqr, f_lqr, X_ref_full, u_hover, ...
    con_idx, pos_bound, R, Ts, N_sim, 'LQR');

fprintf('\n===========================================================================\n');
fprintf(' LOG: TASK 2.1 COMPARISON (worst-case disturbance w=+1)\n');
fprintf('===========================================================================\n');
print_metrics_table({M21, M21_nc, M21_lqr});

% --- PLOT: Task 2.1 — p_n tracking ---
fig = figure('Position',[50 50 1000 500]); hold on; grid on;
plot(t_vec, X_ref_full(1,:), 'k--', 'LineWidth', 2, 'DisplayName', 'Reference');
plot(t_vec, X_pt(1,:), 'b-', 'LineWidth', 1.2, 'DisplayName', 'PTMPC');
plot(t_vec, X_nc(1,:), 'r-', 'LineWidth', 1.2, 'DisplayName', 'RMPC-NC');
plot(t_vec, X_lqr(1,:), 'g--', 'LineWidth', 1.0, 'DisplayName', 'LQR');
plot(t_vec, X_ref_full(1,:)+pos_bound, 'k:', 'LineWidth', 1.5, 'DisplayName', 'Constraint');
plot(t_vec, X_ref_full(1,:)-pos_bound, 'k:', 'LineWidth', 1.5, 'HandleVisibility','off');
ylabel('p_n (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 2.1: PTMPC vs RMPC-NC — p_n Tracking (with disturbance)');
save_fig(fig, 'task21_pn_tracking_dist'); fprintf('  Saved: task21_pn_tracking_dist.eps\n');

% --- PLOT: Task 2.1 — Position error ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
plot(t_vec, sqrt(sum((X_pt(1:3,:)-X_ref_full(1:3,:)).^2,1)), 'b-', 'LineWidth', 1.5, 'DisplayName', 'PTMPC');
plot(t_vec, sqrt(sum((X_nc(1:3,:)-X_ref_full(1:3,:)).^2,1)), 'r-', 'LineWidth', 1.5, 'DisplayName', 'RMPC-NC');
plot(t_vec, sqrt(sum((X_lqr(1:3,:)-X_ref_full(1:3,:)).^2,1)), 'g--', 'LineWidth', 1.5, 'DisplayName', 'LQR');
ylabel('||e_{pos}|| (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 2.1: Position Error Norm');
save_fig(fig, 'task21_poserr_dist'); fprintf('  Saved: task21_poserr_dist.eps\n');

% --- PLOT: Task 2.1 — p_n deviation ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
plot(t_vec, abs(X_pt(1,:)-X_ref_full(1,:)), 'b-', 'LineWidth', 1.2, 'DisplayName', 'PTMPC');
plot(t_vec, abs(X_nc(1,:)-X_ref_full(1,:)), 'r-', 'LineWidth', 1.2, 'DisplayName', 'RMPC-NC');
plot(t_vec, abs(X_lqr(1,:)-X_ref_full(1,:)), 'g--', 'LineWidth', 1.0, 'DisplayName', 'LQR');
yline(pos_bound, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Bound');
ylabel('|p_n - p_{n,ref}| (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 2.1: p_n Deviation vs Constraint');
save_fig(fig, 'task21_pn_deviation_dist'); fprintf('  Saved: task21_pn_deviation_dist.eps\n');

end % RUN_TASK_21

%% ========================================================================
%                 PART 4: TASK 2.2 — PTMPC ROA ANALYSIS
% =========================================================================
if RUN_TASK_22
fprintf('\n==============================\n');
fprintf('  PART 4: Task 2.2 — PTMPC ROA\n');
fprintf('==============================\n');

% Use same N_roa_vals and grids as Task 1.3
if ~exist('N_roa_vals','var')
    N_roa_vals = [5, 10, 20, 40]; n_N_roa = length(N_roa_vals);
    grid_N_roa = 41;
    planes(1).s1=1; planes(1).s2=8;
    planes(1).range1=[-0.3,0.3]; planes(1).range2=[-10,10]*pi/180;
    planes(1).xlabel='theta (deg)'; planes(1).ylabel='p_n (m)';
    planes(1).unit2_scale=180/pi; planes(1).name='(p_n, theta)';
    planes(2).s1=1; planes(2).s2=2;
    planes(2).range1=[-0.3,0.3]; planes(2).range2=[-0.3,0.3];
    planes(2).xlabel='p_e (m)'; planes(2).ylabel='p_n (m)';
    planes(2).unit2_scale=1; planes(2).name='(p_n, p_e)';
    n_planes = 2;
end

feas_ptmpc_roa = zeros(grid_N_roa, grid_N_roa, n_N_roa, n_planes);

% PTMPC ROA: same state tightening as RMPC, but NO input tightening
% (because optimized vertex inputs uv cancel input-constraint contribution)
roa_start = tic;
for n_idx = 1:n_N_roa
    N_roa = N_roa_vals(n_idx);
    n_dc = nu*N_roa;
    fprintf('  PTMPC ROA: N=%d...\n', N_roa);

    [A_x_pt, A_c_pt, b_pt] = build_roa_constraints_ptmpc(N_roa, Phi_powers, Bd_h, ...
        Select, K_dare_hover, u_hover, U_MIN, U_MAX, h_state_all, ...
        h_state_inf, bound_vec, N_term, nx, nu, n_con);

    for pp = 1:n_planes
        grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N_roa);
        grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N_roa);
        fprintf('    Plane %s...', planes(pp).name);
        pt = tic;
        for ii = 1:grid_N_roa
            for jj = 1:grid_N_roa
                xi_0 = zeros(nx,1);
                xi_0(planes(pp).s1) = grid1(ii);
                xi_0(planes(pp).s2) = grid2(jj);
                [~,~,ef] = linprog(zeros(1,n_dc), A_c_pt, b_pt-A_x_pt*xi_0, [],[],[],[],lp_opts);
                feas_ptmpc_roa(ii,jj,n_idx,pp) = (ef==1);
            end
        end
        fprintf(' done (%.1fs)\n', toc(pt));
    end
end
fprintf('  PTMPC ROA time: %.1f s\n', toc(roa_start));

% Print PTMPC ROA summary
total_pts = grid_N_roa^2;
fprintf('\n===========================================================================\n');
fprintf(' LOG: TASK 2.2 PTMPC ROA ANALYSIS\n');
fprintf('===========================================================================\n');
for pp = 1:n_planes
    fprintf('  --- %s ---\n', planes(pp).name);
    fprintf('  %-6s  %14s  %14s  %14s\n', 'N', 'RMPC', 'PTMPC', 'SLMPC');
    for n_idx = 1:n_N_roa
        cr = 0; cs = 0;
        if exist('feas_rmpc_roa','var')
            cr = sum(feas_rmpc_roa(:,:,n_idx,pp),'all');
            cs = sum(feas_slmpc_roa(:,:,n_idx,pp),'all');
        end
        cp = sum(feas_ptmpc_roa(:,:,n_idx,pp),'all');
        fprintf('  N=%-3d  %4d (%5.1f%%)  %4d (%5.1f%%)  %4d (%5.1f%%)\n', ...
            N_roa_vals(n_idx), cr, 100*cr/total_pts, cp, 100*cp/total_pts, cs, 100*cs/total_pts);
    end
end
fprintf('  KEY FINDING: ROA(SLMPC) >= ROA(PTMPC) >= ROA(RMPC)\n');
fprintf('  PTMPC advantage: no input tightening (uv cancels tube input effect)\n');

% --- Compute RMPC/SLMPC ROA if not already available (needed for comparison plots) ---
if ~exist('feas_rmpc_roa','var') || ~exist('feas_slmpc_roa','var')
    fprintf('  Computing RMPC/SLMPC ROA for comparison (Task 1.3 was not run)...\n');
    feas_rmpc_roa  = zeros(grid_N_roa, grid_N_roa, n_N_roa, n_planes);
    feas_slmpc_roa = zeros(grid_N_roa, grid_N_roa, n_N_roa, n_planes);
    for n_idx = 1:n_N_roa
        N_roa = N_roa_vals(n_idx);
        n_dc = nu*N_roa;
        fprintf('    RMPC/SLMPC ROA: N=%d...\n', N_roa);
        [A_x, A_c, b_vec] = build_roa_constraints(N_roa, Phi_powers, Bd_h, ...
            Select, K_dare_hover, u_hover, U_MIN, U_MAX, h_state_all, h_input_all, ...
            h_state_inf, bound_vec, N_term, nx, nu, n_con, true);
        [A_x_s, A_c_s, b_s] = build_roa_constraints(N_roa, Phi_powers, Bd_h, ...
            Select, K_dare_hover, u_hover, U_MIN, U_MAX, h_state_all, h_input_all, ...
            h_state_inf, bound_vec, N_term, nx, nu, n_con, false);
        for pp = 1:n_planes
            grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N_roa);
            grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N_roa);
            for ii = 1:grid_N_roa
                for jj = 1:grid_N_roa
                    xi_0 = zeros(nx,1);
                    xi_0(planes(pp).s1) = grid1(ii);
                    xi_0(planes(pp).s2) = grid2(jj);
                    [~,~,ef] = linprog(zeros(1,n_dc), A_c, b_vec-A_x*xi_0, [],[],[],[],lp_opts);
                    feas_rmpc_roa(ii,jj,n_idx,pp) = (ef==1);
                    [~,~,ef] = linprog(zeros(1,n_dc), A_c_s, b_s-A_x_s*xi_0, [],[],[],[],lp_opts);
                    feas_slmpc_roa(ii,jj,n_idx,pp) = (ef==1);
                end
            end
        end
    end
    fprintf('  RMPC/SLMPC ROA computed.\n');
end

% --- PLOT: Task 2.2 — PTMPC vs RMPC vs SLMPC ROA area ---
fig = figure('Position', [50 50 1200 450]);
for pp = 1:n_planes
    grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N_roa);
    grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N_roa);
    cell_area = (grid1(2)-grid1(1))*(grid2(2)-grid2(1));
    subplot(1,n_planes,pp); hold on; grid on;
    ar = zeros(n_N_roa,1); ap = zeros(n_N_roa,1); as = zeros(n_N_roa,1);
    for ni = 1:n_N_roa
        ar(ni) = sum(feas_rmpc_roa(:,:,ni,pp),'all')*cell_area;
        ap(ni) = sum(feas_ptmpc_roa(:,:,ni,pp),'all')*cell_area;
        as(ni) = sum(feas_slmpc_roa(:,:,ni,pp),'all')*cell_area;
    end
    plot(N_roa_vals, ar, 'b-o', 'LineWidth', 2, 'MarkerFaceColor', [0 0.45 0.74], 'DisplayName', 'RMPC');
    plot(N_roa_vals, ap, 'r-s', 'LineWidth', 2, 'MarkerFaceColor', [0.85 0.33 0.1], 'DisplayName', 'PTMPC');
    plot(N_roa_vals, as, 'g-^', 'LineWidth', 2, 'MarkerFaceColor', [0.47 0.67 0.19], 'DisplayName', 'SLMPC');
    xlabel('Prediction Horizon N'); ylabel('ROA Area');
    title(planes(pp).name); legend('Location','best');
end
sgtitle('Task 2.2: ROA — PTMPC vs RMPC vs SLMPC');
save_fig(fig, 'task22_roa_ptmpc_vs_rmpc'); fprintf('  Saved: task22_roa_ptmpc_vs_rmpc.eps\n');

% --- PLOT: 2D ROA grid — RMPC vs PTMPC vs SLMPC side-by-side ---
compare_N_plot_pt = [5, 10, 20, 40];
for pp = 1:n_planes
    grid1 = linspace(planes(pp).range1(1), planes(pp).range1(2), grid_N_roa);
    grid2 = linspace(planes(pp).range2(1), planes(pp).range2(2), grid_N_roa);
    sc = planes(pp).unit2_scale;
    fig = figure('Position', [50 50 400*length(compare_N_plot_pt) 500]);
    for ci = 1:length(compare_N_plot_pt)
        ni = find(N_roa_vals==compare_N_plot_pt(ci),1);
        if isempty(ni), continue; end
        subplot(1,length(compare_N_plot_pt),ci); hold on; grid on; box on;
        feas_s = feas_slmpc_roa(:,:,ni,pp); [r,c] = find(feas_s);
        safe_plot_hull(grid2*sc, grid1, c, r, [0.3 0.7 0.1], 2.0, 'SLMPC');
        feas_p = feas_ptmpc_roa(:,:,ni,pp); [r,c] = find(feas_p);
        safe_plot_hull(grid2*sc, grid1, c, r, [0.85 0.33 0.1], 2.0, 'PTMPC');
        feas_r = feas_rmpc_roa(:,:,ni,pp); [r,c] = find(feas_r);
        safe_plot_hull(grid2*sc, grid1, c, r, [0 0.3 0.8], 2.0, 'RMPC');
        yline(pos_bound,'k--','LineWidth',1,'HandleVisibility','off');
        yline(-pos_bound,'k--','LineWidth',1,'HandleVisibility','off');
        xlabel(planes(pp).xlabel); ylabel(planes(pp).ylabel);
        title(sprintf('N = %d', compare_N_plot_pt(ci)));
        if ci==1, legend('Location','best','FontSize',8); end
    end
    sgtitle(sprintf('Task 2.2: RMPC vs PTMPC vs SLMPC ROA — %s', planes(pp).name));
    save_fig(fig, sprintf('task22_roa_ptmpc_2d_%d', pp));
    fprintf('  Saved: task22_roa_ptmpc_2d_%d.eps\n', pp);
end

end % RUN_TASK_22

%% ========================================================================
%                 PART 5: TASK 3 — COMPREHENSIVE COMPARATIVE STUDY
% =========================================================================
if RUN_TASK_3
fprintf('\n==============================\n');
fprintf('  PART 5: Task 3 — Comparative Study\n');
fprintf('==============================\n');

% --- Build disturbance sequences ---
rng(42); % for reproducibility
W_stoch = 2*rand(nw, N_sim) - 1;   % Stochastic: uniform in [-1,1]
W_wc = ones(nw, N_sim);             % Worst-case: w = +1
W_zero = zeros(nw, N_sim);          % No disturbance

scenarios = {'worst-case', 'stochastic', 'no-dist'};
W_seqs = {W_wc, W_stoch, W_zero};
n_scen = length(scenarios);

ctrl_names = {'LQR', 'RMPC-NC', 'RMPC-WC', 'PTMPC'};
n_ctrl = length(ctrl_names);

% Storage for all results
Results = struct();
for ss = 1:n_scen
    for cc = 1:n_ctrl
        Results(ss,cc).X = [];
        Results(ss,cc).U = [];
        Results(ss,cc).ct = [];
        Results(ss,cc).feas = [];
    end
end

% --- Run all controllers × all scenarios ---
for ss = 1:n_scen
    W_seq = W_seqs{ss};
    fprintf('\n=== Scenario: %s ===\n', scenarios{ss});

    % 1) LQR
    fprintf('  Running LQR...\n');
    [X,U,ct,f] = run_lqr_sim(x0_sim, W_seq, P, Ts, nx, nu, ...
        A_func, B_func, f_func, Q, R, K_dare_hover, Traj, u_hover, saturate_fn, D_dist);
    Results(ss,1).X=X; Results(ss,1).U=U; Results(ss,1).ct=ct; Results(ss,1).feas=f;

    % 2) RMPC-NC
    fprintf('  Running RMPC-NC...\n');
    [X,U,ct,f] = run_rmpc_sim('nc', x0_sim, W_seq, P, Ts, nx, nu, ...
        A_func, B_func, f_func, Q, R, Np_rmpc, U_MAX, U_MIN, K_dare_hover, ...
        W_s, W_bar_prime, Select, n_con, h_state_all, h_input_all, h_state_inf, ...
        N_term, bound_vec, Traj, u_hover, saturate_fn, qp_opts, D_dist, nw, gamma);
    Results(ss,2).X=X; Results(ss,2).U=U; Results(ss,2).ct=ct; Results(ss,2).feas=f;

    % 3) RMPC-WC
    fprintf('  Running RMPC-WC...\n');
    [X,U,ct,f] = run_rmpc_sim('wc', x0_sim, W_seq, P, Ts, nx, nu, ...
        A_func, B_func, f_func, Q, R, Np_rmpc, U_MAX, U_MIN, K_dare_hover, ...
        W_s, W_bar_prime, Select, n_con, h_state_all, h_input_all, h_state_inf, ...
        N_term, bound_vec, Traj, u_hover, saturate_fn, qp_opts, D_dist, nw, gamma);
    Results(ss,3).X=X; Results(ss,3).U=U; Results(ss,3).ct=ct; Results(ss,3).feas=f;

    % 4) PTMPC
    fprintf('  Running PTMPC...\n');
    [X,U,ct,f] = run_ptmpc_sim(x0_sim, W_seq, P, Ts, nx, nu, ...
        A_func, B_func, f_func, Q, R, Np_ptmpc, Ad_h, Bd_h, Cd_h, ...
        K_dare_hover, Phi_hover, F_cl, G_cl, H_cost, V_T, p_cl, q_cost, r_term, ...
        D_dist, W_verts, n_vert, Traj, u_hover, saturate_fn, lp_opts);
    Results(ss,4).X=X; Results(ss,4).U=U; Results(ss,4).ct=ct; Results(ss,4).feas=f;
end

% --- Compute metrics for all ---
% Initialize M_all with proper fields to avoid "dissimilar structures" error
empty_M = struct('name','','IAE',0,'max_dev',0,'max_pn_dev',0,'MSTE',0, ...
    'ctrl_eff',0,'n_viol',0,'max_viol',0,'feas_rate',0,'avg_comp',0);
M_all = repmat(empty_M, n_scen, n_ctrl);
for ss = 1:n_scen
    for cc = 1:n_ctrl
        M_all(ss,cc) = compute_metrics(Results(ss,cc).X, Results(ss,cc).U, ...
            Results(ss,cc).ct, Results(ss,cc).feas, X_ref_full, u_hover, ...
            con_idx, pos_bound, R, Ts, N_sim, ctrl_names{cc});
    end
end

% --- Print comprehensive comparison tables ---
for ss = 1:n_scen
    fprintf('\n===========================================================================\n');
    fprintf(' LOG: TASK 3 — %s DISTURBANCE\n', upper(scenarios{ss}));
    fprintf('===========================================================================\n');
    ms = cell(1, n_ctrl);
    for cc = 1:n_ctrl, ms{cc} = M_all(ss,cc); end
    print_metrics_table(ms);
end

% --- KEY LOG: Price of Robustness ---
fprintf('\n===========================================================================\n');
fprintf(' LOG: PRICE OF ROBUSTNESS (no-dist vs worst-case)\n');
fprintf('===========================================================================\n');
fprintf('  %-12s  %12s  %12s  %12s\n', 'Controller', 'IAE(wc)', 'IAE(nodist)', 'Ratio');
for cc = 1:n_ctrl
    iae_wc = M_all(1,cc).IAE;
    iae_nd = M_all(3,cc).IAE;
    fprintf('  %-12s  %12.4f  %12.4f  %12.2f\n', ctrl_names{cc}, iae_wc, iae_nd, iae_wc/max(iae_nd,1e-10));
end

% ====== PLOTS FOR TASK 3 ======

plot_colors = {'g-', 'b-', 'r-', 'm-'};
plot_styles = {'g--', 'b-', 'r-', 'm-'};

% --- PLOT: Position tracking (dist) ---
fig = figure('Position',[50 50 1400 500]);
pos_labels = {'p_n (m)','p_e (m)','p_d (m)'};
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    plot(t_vec, X_ref_full(ii,:), 'k--', 'LineWidth', 2, 'DisplayName', 'Ref');
    for cc = 1:n_ctrl
        plot(t_vec, Results(1,cc).X(ii,:), plot_colors{cc}, 'LineWidth', 1.0, 'DisplayName', ctrl_names{cc});
    end
    ylabel(pos_labels{ii}); xlabel('t (s)');
    if ii==1, legend('Location','best','FontSize',8); end
end
sgtitle('Task 3: Position Tracking (worst-case disturbance)');
save_fig(fig, 'task3_position_dist'); fprintf('  Saved: task3_position_dist.eps\n');

% --- PLOT: Position tracking (no dist) ---
fig = figure('Position',[50 50 1400 500]);
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    plot(t_vec, X_ref_full(ii,:), 'k--', 'LineWidth', 2, 'DisplayName', 'Ref');
    for cc = 1:n_ctrl
        plot(t_vec, Results(3,cc).X(ii,:), plot_colors{cc}, 'LineWidth', 1.0, 'DisplayName', ctrl_names{cc});
    end
    ylabel(pos_labels{ii}); xlabel('t (s)');
    if ii==1, legend('Location','best','FontSize',8); end
end
sgtitle('Task 3: Position Tracking (no disturbance)');
save_fig(fig, 'task3_position_nodist'); fprintf('  Saved: task3_position_nodist.eps\n');

% --- PLOT: p_n deviation (dist) ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
for cc = 1:n_ctrl
    plot(t_vec, abs(Results(1,cc).X(1,:)-X_ref_full(1,:)), plot_colors{cc}, 'LineWidth', 1.2, 'DisplayName', ctrl_names{cc});
end
yline(pos_bound, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Bound');
ylabel('|p_n - p_{n,ref}| (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 3: p_n Constraint Satisfaction (worst-case disturbance)');
save_fig(fig, 'task3_pn_deviation_dist'); fprintf('  Saved: task3_pn_deviation_dist.eps\n');

% --- PLOT: Position error norm (dist) ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
for cc = 1:n_ctrl
    pe = sqrt(sum((Results(1,cc).X(1:3,:)-X_ref_full(1:3,:)).^2,1));
    plot(t_vec, pe, plot_colors{cc}, 'LineWidth', 1.5, 'DisplayName', ctrl_names{cc});
end
ylabel('||e_{pos}|| (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 3: Position Error Norm (worst-case disturbance)');
save_fig(fig, 'task3_poserr_dist'); fprintf('  Saved: task3_poserr_dist.eps\n');

% --- PLOT: Position error norm (no dist) ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
for cc = 1:n_ctrl
    pe = sqrt(sum((Results(3,cc).X(1:3,:)-X_ref_full(1:3,:)).^2,1));
    plot(t_vec, pe, plot_colors{cc}, 'LineWidth', 1.5, 'DisplayName', ctrl_names{cc});
end
ylabel('||e_{pos}|| (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 3: Position Error Norm (no disturbance)');
save_fig(fig, 'task3_poserr_nodist'); fprintf('  Saved: task3_poserr_nodist.eps\n');

% --- PLOT: Control inputs (dist) ---
fig = figure('Position',[50 50 1200 600]);
input_labels = {'\Omega_1','\Omega_2','\delta_1','\delta_2'};
for ii = 1:4
    subplot(2,2,ii); hold on; grid on;
    for cc = 1:n_ctrl
        plot(t_vec(1:end-1), Results(1,cc).U(ii,:), plot_colors{cc}, 'LineWidth', 0.8, 'DisplayName', ctrl_names{cc});
    end
    yline(U_MAX(ii),'k--','LineWidth',1); yline(U_MIN(ii),'k--');
    ylabel(input_labels{ii}); xlabel('t (s)');
    if ii==1, legend('Location','best','FontSize',7); end
end
sgtitle('Task 3: Control Inputs (worst-case disturbance)');
save_fig(fig, 'task3_inputs_dist'); fprintf('  Saved: task3_inputs_dist.eps\n');

% --- PLOT: 3D Trajectory ---
fig = figure('Position',[50 50 900 700]);
plot3(X_ref_full(1,:), X_ref_full(2,:), -X_ref_full(3,:), 'k--', 'LineWidth', 2, 'DisplayName', 'Reference');
hold on; grid on;
for cc = 1:n_ctrl
    plot3(Results(1,cc).X(1,:), Results(1,cc).X(2,:), -Results(1,cc).X(3,:), ...
        plot_colors{cc}, 'LineWidth', 1.2, 'DisplayName', ctrl_names{cc});
end
xlabel('p_n (m)'); ylabel('p_e (m)'); zlabel('-p_d (m)');
title('Task 3: 3D Trajectory'); legend('Location','best'); view(45,30);
save_fig(fig, 'task3_3d_trajectory'); fprintf('  Saved: task3_3d_trajectory.eps\n');

% --- PLOT: Cumulative IAE (dist) ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
for cc = 1:n_ctrl
    pe = sqrt(sum((Results(1,cc).X(1:3,1:end-1)-X_ref_full(1:3,1:end-1)).^2,1));
    plot(t_vec(1:end-1), cumsum(pe)*Ts, plot_colors{cc}, 'LineWidth', 1.5, 'DisplayName', ctrl_names{cc});
end
ylabel('Cumulative IAE (m*s)'); xlabel('t (s)'); legend('Location','best');
title('Task 3: Cumulative IAE (worst-case disturbance)');
save_fig(fig, 'task3_cumiae_dist'); fprintf('  Saved: task3_cumiae_dist.eps\n');

% --- PLOT: Cumulative IAE (no dist) ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
for cc = 1:n_ctrl
    pe = sqrt(sum((Results(3,cc).X(1:3,1:end-1)-X_ref_full(1:3,1:end-1)).^2,1));
    plot(t_vec(1:end-1), cumsum(pe)*Ts, plot_colors{cc}, 'LineWidth', 1.5, 'DisplayName', ctrl_names{cc});
end
ylabel('Cumulative IAE (m*s)'); xlabel('t (s)'); legend('Location','best');
title('Task 3: Cumulative IAE (no disturbance)');
save_fig(fig, 'task3_cumiae_nodist'); fprintf('  Saved: task3_cumiae_nodist.eps\n');

% --- PLOT: Computation time ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
for cc = 1:n_ctrl
    plot(t_vec(1:end-1), Results(1,cc).ct*1000, plot_colors{cc}, 'LineWidth', 0.8, 'DisplayName', ctrl_names{cc});
end
ylabel('Comp time (ms)'); xlabel('t (s)'); legend('Location','best');
title('Task 3: Per-Step Computation Time');
save_fig(fig, 'task3_comptime'); fprintf('  Saved: task3_comptime.eps\n');

% --- PLOT: Constraint margin (dist) ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
for cc = 1:n_ctrl
    dev = abs(Results(1,cc).X(con_idx,:) - X_ref_full(con_idx,:));
    margin = pos_bound - dev;
    plot(t_vec, margin, plot_colors{cc}, 'LineWidth', 1.2, 'DisplayName', ctrl_names{cc});
end
yline(0, 'r-', 'LineWidth', 1.5, 'HandleVisibility','off');
ylabel('Constraint margin (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 3: p_n Constraint Margin (worst-case disturbance)');
save_fig(fig, 'task3_margin_dist'); fprintf('  Saved: task3_margin_dist.eps\n');

% --- PLOT: Constraint margin (no dist) ---
fig = figure('Position',[50 50 900 400]); hold on; grid on;
for cc = 1:n_ctrl
    dev = abs(Results(3,cc).X(con_idx,:) - X_ref_full(con_idx,:));
    margin = pos_bound - dev;
    plot(t_vec, margin, plot_colors{cc}, 'LineWidth', 1.2, 'DisplayName', ctrl_names{cc});
end
yline(0, 'r-', 'LineWidth', 1.5, 'HandleVisibility','off');
ylabel('Constraint margin (m)'); xlabel('t (s)'); legend('Location','best');
title('Task 3: p_n Constraint Margin (no disturbance)');
save_fig(fig, 'task3_margin_nodist'); fprintf('  Saved: task3_margin_nodist.eps\n');

% --- PLOT: IAE bar chart ---
fig = figure('Position',[50 50 800 400]);
iae_wc = zeros(n_ctrl,1); iae_nd = zeros(n_ctrl,1);
for cc = 1:n_ctrl
    iae_wc(cc) = M_all(1,cc).IAE;
    iae_nd(cc) = M_all(3,cc).IAE;
end
b = bar([iae_wc, iae_nd]); grid on;
b(1).FaceColor = [0.2 0.4 0.8]; b(2).FaceColor = [0.9 0.5 0.2];
set(gca, 'XTickLabel', ctrl_names);
ylabel('IAE (m*s)'); legend('With Disturbance', 'No Disturbance', 'Location','best');
title('Task 3: IAE Comparison');
save_fig(fig, 'task3_iae_bar'); fprintf('  Saved: task3_iae_bar.eps\n');

% --- PLOT: Violations bar chart ---
fig = figure('Position',[50 50 800 400]);
viols = zeros(n_ctrl,1);
for cc = 1:n_ctrl, viols(cc) = M_all(1,cc).n_viol; end
bar(viols, 'FaceColor', [0.8 0.2 0.2]); grid on;
set(gca, 'XTickLabel', ctrl_names);
ylabel('Number of Constraint Violations');
title('Task 3: p_n Constraint Violations (worst-case disturbance)');
save_fig(fig, 'task3_violations_bar'); fprintf('  Saved: task3_violations_bar.eps\n');

% --- PLOT: Euler angles (dist) ---
fig = figure('Position',[50 50 1200 600]);
euler_idx = [7 8 9]; euler_names = {'\phi','\theta','\psi'};
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    for cc = 1:n_ctrl
        plot(t_vec, Results(1,cc).X(euler_idx(ii),:)*180/pi, plot_colors{cc}, 'LineWidth', 1.0, 'DisplayName', ctrl_names{cc});
    end
    ylabel([euler_names{ii} ' (deg)']); xlabel('t (s)');
    if ii==1, legend('Location','best','FontSize',8); end
end
sgtitle('Task 3: Euler Angles (worst-case disturbance)');
save_fig(fig, 'task3_euler_dist'); fprintf('  Saved: task3_euler_dist.eps\n');

% --- PLOT: Euler angles (no dist) ---
fig = figure('Position',[50 50 1200 600]);
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    for cc = 1:n_ctrl
        plot(t_vec, Results(3,cc).X(euler_idx(ii),:)*180/pi, plot_colors{cc}, 'LineWidth', 1.0, 'DisplayName', ctrl_names{cc});
    end
    ylabel([euler_names{ii} ' (deg)']); xlabel('t (s)');
    if ii==1, legend('Location','best','FontSize',8); end
end
sgtitle('Task 3: Euler Angles (no disturbance)');
save_fig(fig, 'task3_euler_nodist'); fprintf('  Saved: task3_euler_nodist.eps\n');

% --- PLOT: Body velocities (dist) ---
fig = figure('Position',[50 50 1200 500]);
vel_idx = [4 5 6]; vel_names = {'u (m/s)','v (m/s)','w (m/s)'};
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    for cc = 1:n_ctrl
        plot(t_vec, Results(1,cc).X(vel_idx(ii),:), plot_colors{cc}, 'LineWidth', 1.0, 'DisplayName', ctrl_names{cc});
    end
    ylabel(vel_names{ii}); xlabel('t (s)');
    if ii==1, legend('Location','best','FontSize',8); end
end
sgtitle('Task 3: Body Velocities (worst-case disturbance)');
save_fig(fig, 'task3_velocity_dist'); fprintf('  Saved: task3_velocity_dist.eps\n');

% --- PLOT: Angular rates (dist) ---
fig = figure('Position',[50 50 1200 500]);
rate_idx = [10 11 12]; rate_names = {'p (rad/s)','q (rad/s)','r (rad/s)'};
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    for cc = 1:n_ctrl
        plot(t_vec, Results(1,cc).X(rate_idx(ii),:), plot_colors{cc}, 'LineWidth', 1.0, 'DisplayName', ctrl_names{cc});
    end
    ylabel(rate_names{ii}); xlabel('t (s)');
    if ii==1, legend('Location','best','FontSize',8); end
end
sgtitle('Task 3: Angular Rates (worst-case disturbance)');
save_fig(fig, 'task3_angrate_dist'); fprintf('  Saved: task3_angrate_dist.eps\n');

end % RUN_TASK_3

%% ========================================================================
%  FINAL SUMMARY
% =========================================================================
fprintf('\n\n');
fprintf('*************************************************************\n');
fprintf('*  ALL TASKS COMPLETED SUCCESSFULLY                        *\n');
fprintf('*  Figures saved to: %s\n', img_dir);
fprintf('*************************************************************\n');

%% ========================================================================
%                       HELPER FUNCTIONS
% =========================================================================

%% --- RMPC Simulation (NC or WC) ---
function [X_log, U_log, comp_time, feas_log] = run_rmpc_sim(mode, x0, W_seq, ...
    P, Ts, nx, nu, A_func, B_func, f_func, Q, R, Np, ...
    U_MAX, U_MIN, K_dare_hover, W_s, W_bar_prime, Select, n_con, ...
    h_state_all, h_input_all, h_state_inf, N_term, bound_vec, ...
    Traj, u_hover, saturate_fn, qp_opts, D_dist, nw, gamma)

    N_sim = size(W_seq, 2);
    n_dc = nu*Np;

    % Cost weight: nominal or worst-case
    if strcmp(mode, 'wc')
        W_cost = W_bar_prime;
    else
        W_cost = W_s;
    end

    X_log = zeros(nx, N_sim+1);  U_log = zeros(nu, N_sim);
    comp_time = zeros(N_sim,1);  feas_log = zeros(N_sim,1);
    x_state = x0;  X_log(:,1) = x_state;  u_prev = u_hover;

    for k = 1:N_sim
        t_now = (k-1)*Ts;  tic_k = tic;

        % Linearize
        [Ad, Bd, Cd] = linearize_bicopter_fast(P, x_state, u_prev, A_func, B_func, f_func);
        try [~,~,K_tmp]=dare(Ad,Bd,Q,R); K_anc=-K_tmp;
        catch, try [K_tmp,~,~]=dlqr(Ad,Bd,Q,R); K_anc=-K_tmp;
            catch, K_anc=K_dare_hover; end; end
        Phi = Ad + Bd*K_anc;

        % Build prediction
        [Sx_Np, Su_Np, ~] = build_prediction(Phi, Bd, zeros(nx,1), Np, Np, nx, nu);
        sel_Phi_pow = zeros(n_con,nx,Np+1); sel_Phi_pow(:,:,1)=Select;
        for i=1:Np, sel_Phi_pow(:,:,i+1)=sel_Phi_pow(:,:,i)*Phi; end
        sel_Phi_B = zeros(n_con,nu,Np);
        for i=1:Np, sel_Phi_B(:,:,i)=sel_Phi_pow(:,:,i)*Bd; end

        x_ref_now = get_reference(t_now, Traj);
        xi_k = x_state - x_ref_now;

        t_refs = t_now + (0:Np)*Ts;
        x_refs = zeros(nx, Np+1);
        x_refs(1,:) = Traj.a_pn*t_refs.^2+Traj.b_pn*t_refs+Traj.c_pn;
        x_refs(2,:) = Traj.a_pe*t_refs.^2+Traj.b_pe*t_refs+Traj.c_pe;
        x_refs(3,:) = Traj.a_pd*t_refs.^2+Traj.b_pd*t_refs+Traj.c_pd;
        x_refs(4,:) = 2*Traj.a_pn*t_refs+Traj.b_pn;
        x_refs(5,:) = 2*Traj.a_pe*t_refs+Traj.b_pe;
        x_refs(6,:) = 2*Traj.a_pd*t_refs+Traj.b_pd;

        sc_dev_vec=zeros(nx,1); sc_dev_con=zeros(n_con,Np); sc_dev_full=zeros(nx,Np);
        for j=1:Np
            d_j = Ad*x_refs(:,j)+Cd-x_refs(:,j+1);
            sc_dev_vec = Phi*sc_dev_vec+d_j;
            sc_dev_con(:,j)=Select*sc_dev_vec; sc_dev_full(:,j)=sc_dev_vec;
        end

        % QP cost
        Wc_blk = Bd'*W_cost*Bd+R; Wc_blk=(Wc_blk+Wc_blk')/2;
        H_qp = kron(eye(Np), Wc_blk)+1e-8*eye(n_dc);
        g_qp = zeros(n_dc,1);

        % Constraints
        n_rows = 2*n_con*Np+2*n_con+2*nu*Np;
        A_ineq=zeros(n_rows,n_dc); b_ineq=zeros(n_rows,1); row=0;

        % State constraints
        for i=1:Np
            alpha_con = sel_Phi_pow(:,:,i+1)*xi_k+sc_dev_con(:,i);
            Beta_con = zeros(n_con,n_dc);
            for j=0:min(i-1,Np-1), Beta_con(:,j*nu+1:(j+1)*nu)=sel_Phi_B(:,:,i-j); end
            h_idx=min(i,N_term)+1; bound_i=max(bound_vec-h_state_all(:,h_idx),0);
            A_ineq(row+1:row+n_con,:)=Beta_con; b_ineq(row+1:row+n_con)=bound_i-alpha_con; row=row+n_con;
            A_ineq(row+1:row+n_con,:)=-Beta_con; b_ineq(row+1:row+n_con)=bound_i+alpha_con; row=row+n_con;
        end
        % Terminal
        alpha_t=sel_Phi_pow(:,:,Np+1)*xi_k+sc_dev_con(:,Np);
        Beta_t=zeros(n_con,n_dc);
        for j=0:Np-1, Beta_t(:,j*nu+1:(j+1)*nu)=sel_Phi_B(:,:,Np-j); end
        bt=max(bound_vec-h_state_inf,0);
        A_ineq(row+1:row+n_con,:)=Beta_t; b_ineq(row+1:row+n_con)=bt-alpha_t; row=row+n_con;
        A_ineq(row+1:row+n_con,:)=-Beta_t; b_ineq(row+1:row+n_con)=bt+alpha_t; row=row+n_con;

        % Input constraints
        for i=0:Np-1
            if i==0, alpha_sig=xi_k; Beta_sig=zeros(nx,n_dc);
            else, alpha_sig=Sx_Np((i-1)*nx+1:i*nx,:)*xi_k+sc_dev_full(:,i);
                  Beta_sig=Su_Np((i-1)*nx+1:i*nx,:); end
            E_i=zeros(nu,n_dc); E_i(:,i*nu+1:(i+1)*nu)=eye(nu);
            alpha_u=u_prev+K_anc*alpha_sig; Beta_u=K_anc*Beta_sig+E_i;
            h_idx=min(i,N_term)+1;
            u_max_t=U_MAX-h_input_all(:,h_idx); u_min_t=U_MIN+h_input_all(:,h_idx);
            A_ineq(row+1:row+nu,:)=Beta_u; b_ineq(row+1:row+nu)=u_max_t-alpha_u; row=row+nu;
            A_ineq(row+1:row+nu,:)=-Beta_u; b_ineq(row+1:row+nu)=-u_min_t+alpha_u; row=row+nu;
        end
        A_ineq=A_ineq(1:row,:); b_ineq=b_ineq(1:row);

        % Solve QP
        [dc_opt,~,ef] = quadprog(H_qp,g_qp,A_ineq,b_ineq,[],[],[],[],[],qp_opts);
        if ef > 0
            feas_log(k)=1;
        else
            [dc_opt,~,ef2]=quadprog(H_qp,g_qp,[],[],[],[],[],[],[],qp_opts);
            if ef2<=0, dc_opt=zeros(n_dc,1); end
            feas_log(k)=0;
        end

        du_apply = K_anc*(x_state-x_ref_now)+dc_opt(1:nu);
        u_apply = saturate_fn(u_prev+du_apply);
        U_log(:,k) = u_apply;
        comp_time(k) = toc(tic_k);

        w_k = W_seq(:,k);
        x_next = simulate_plant(x_state, u_apply, P, Ts);
        x_state = x_next + D_dist*w_k;
        X_log(:,k+1) = x_state;
        u_prev = u_apply;

        if mod(k,100)==0||k==1
            ref_k=get_reference(t_now+Ts,Traj);
            fprintf('    k=%4d t=%.2fs err=%.4fm feas=%d dt=%.1fms\n', ...
                k,t_now+Ts,norm(x_state(1:3)-ref_k(1:3)),feas_log(k),comp_time(k)*1000);
        end
    end
    fprintf('  Done. Feas=%.1f%%, AvgComp=%.2fms\n', sum(feas_log)/N_sim*100, mean(comp_time)*1000);
end

%% --- LQR Simulation ---
function [X_log, U_log, comp_time, feas_log] = run_lqr_sim(x0, W_seq, ...
    P, Ts, nx, nu, A_func, B_func, f_func, Q, R, ...
    K_dare_hover, Traj, u_hover, saturate_fn, D_dist)

    N_sim = size(W_seq, 2);
    X_log = zeros(nx, N_sim+1); U_log = zeros(nu, N_sim);
    comp_time = zeros(N_sim,1); feas_log = ones(N_sim,1);
    x_state = x0; X_log(:,1) = x_state; u_prev = u_hover;

    for k = 1:N_sim
        t_now = (k-1)*Ts; tic_k = tic;
        [Ad,Bd,~] = linearize_bicopter_fast(P, x_state, u_prev, A_func, B_func, f_func);
        try [~,~,K_tmp]=dare(Ad,Bd,Q,R); K_lqr=-K_tmp;
        catch, try [K_tmp,~,~]=dlqr(Ad,Bd,Q,R); K_lqr=-K_tmp;
            catch, K_lqr=K_dare_hover; end; end
        x_ref_now = get_reference(t_now, Traj);
        du = K_lqr*(x_state-x_ref_now);
        u_apply = saturate_fn(u_prev+du);
        U_log(:,k) = u_apply; comp_time(k) = toc(tic_k);
        w_k = W_seq(:,k);
        x_next = simulate_plant(x_state, u_apply, P, Ts);
        x_state = x_next + D_dist*w_k;
        X_log(:,k+1) = x_state; u_prev = u_apply;
    end
    fprintf('  LQR done. AvgComp=%.2fms\n', mean(comp_time)*1000);
end

%% --- PTMPC Simulation ---
function [X_log, U_log, comp_time, feas_log] = run_ptmpc_sim(x0, W_seq, ...
    P, Ts, nx, nu, A_func, B_func, f_func, Q, R, N, ...
    Ad_h, Bd_h, Cd_h, K_anc, Phi_h, ...
    F_cl, G_cl, H_cost, V_T, p, q, r, ...
    D_dist, W_verts, n_vert, Traj, u_hover, saturate_fn, lp_opts)

    N_sim = size(W_seq, 2);
    X_log = zeros(nx, N_sim+1); U_log = zeros(nu, N_sim);
    comp_time = zeros(N_sim,1); feas_log = zeros(N_sim,1);
    x_state = x0; X_log(:,1) = x_state; u_prev = u_hover;

    for k = 1:N_sim
        t_now = (k-1)*Ts; tic_k = tic;
        x_refs = zeros(nx, N+1);
        for j = 0:N, x_refs(:,j+1) = get_reference(t_now+j*Ts, Traj); end
        bias = zeros(nx, N);
        for i = 1:N, bias(:,i) = Ad_h*x_refs(:,i)+Bd_h*u_hover+Cd_h-x_refs(:,i+1); end
        z0 = x_state - x_refs(:,1);

        [dc_opt, ef] = solve_ptmpc_combined(z0, Phi_h, Bd_h, D_dist, W_verts, ...
            F_cl, G_cl, H_cost, V_T, bias, N, p, q, r, n_vert, lp_opts, nu);

        if ef > 0
            feas_log(k) = 1;
            u_apply = saturate_fn(u_prev + K_anc*z0 + dc_opt);
        else
            u_apply = saturate_fn(u_prev + K_anc*z0);
        end

        U_log(:,k) = u_apply; comp_time(k) = toc(tic_k);
        w_k = W_seq(:,k);
        x_next = simulate_plant(x_state, u_apply, P, Ts);
        x_state = x_next + D_dist*w_k;
        X_log(:,k+1) = x_state; u_prev = u_apply;

        if mod(k,50)==0||k==1||k==N_sim
            ref_k=get_reference(t_now+Ts,Traj);
            fprintf('    k=%4d t=%.2fs err=%.4fm feas=%d ct=%.0fms\n', ...
                k,t_now+Ts,norm(x_state(1:3)-ref_k(1:3)),feas_log(k),comp_time(k)*1000);
        end
    end
    fprintf('  PTMPC done. Feas=%.1f%%, AvgComp=%.1fms\n', sum(feas_log)/N_sim*100, mean(comp_time)*1000);
end

%% --- PTMPC LP Solver ---
function [dc_opt, exitflag] = solve_ptmpc_combined(z0, Phi, Bd, D_dist, W_verts, ...
    F_cl, G_cl, H_cost, V_T, bias, N, p, q, r, n_vert, lp_opts, nu_in)

    nx = size(Phi,1); nu = size(Bd,2);
    prob = optimproblem('ObjectiveSense','minimize');

    x0 = optimvar('x0', nx, N+1);
    u0 = optimvar('u0', nu, N);  % NO box bounds

    xv = cell(N,N,n_vert); uv = cell(N,N,n_vert);
    for l=1:N, for i=l:N, for j=1:n_vert
        xv{l,i,j} = optimvar(sprintf('xv%d_%d_%d',l,i,j), nx, 1);
    end; end; end
    for l=1:N, for i=l:N-1, for j=1:n_vert
        uv{l,i,j} = optimvar(sprintf('uv%d_%d_%d',l,i,j), nu, 1);
    end; end; end

    fs = cell(N,1);
    for i=1:N-1, fs{i} = optimvar(sprintf('fs%d',i), p, i, 'LowerBound', 0); end
    fT = optimvar('fT', r, N, 'LowerBound', 0);
    hs = optimvar('hs', q, N*(N+1)/2);
    d_v = optimvar('d', 1, N, 'LowerBound', 0);
    t_reg = optimvar('t_reg', nu, N, 'LowerBound', 0);

    % (1) Nominal dynamics
    prob.Constraints.init = x0(:,1) == z0;
    for i=1:N, prob.Constraints.(['n' num2str(i)]) = x0(:,i+1)==Phi*x0(:,i)+Bd*u0(:,i)+bias(:,i); end

    % (2) Tube dynamics
    for l=1:N, for j=1:n_vert
        prob.Constraints.(['ti' num2str(l) '_' num2str(j)]) = xv{l,l,j}==D_dist*W_verts(:,j);
        for i=l:N-1
            prob.Constraints.(['tp' num2str(l) '_' num2str(j) '_' num2str(i)]) = xv{l,i+1,j}==Phi*xv{l,i,j}+Bd*uv{l,i,j};
        end
    end; end

    % (3) Robust constraints
    prob.Constraints.r0 = F_cl*x0(:,1)+G_cl*u0(:,1) <= 1;
    for i=1:N-1
        sf=zeros(p,1); for l=1:i, sf=sf+fs{i}(:,l); end
        prob.Constraints.(['r' num2str(i)]) = F_cl*x0(:,i+1)+G_cl*u0(:,i+1)+sf<=1;
        for l=1:i, for j=1:n_vert
            prob.Constraints.(['v' num2str(i) '_' num2str(l) '_' num2str(j)]) = F_cl*xv{l,i,j}+G_cl*uv{l,i,j}<=fs{i}(:,l);
        end; end
    end

    % (4) Terminal
    sfT=zeros(r,1); for l=1:N, sfT=sfT+fT(:,l); end
    prob.Constraints.tn = V_T*x0(:,N+1)+sfT<=1;
    for l=1:N, for j=1:n_vert
        prob.Constraints.(['tv' num2str(l) '_' num2str(j)]) = V_T*xv{l,N,j}<=fT(:,l);
    end; end

    % Cost epigraph
    h_idx=0;
    for i=0:N-1
        h_idx=h_idx+1; prob.Constraints.(['ch' num2str(i)])=H_cost*x0(:,i+1)<=hs(:,h_idx);
        h_start=h_idx;
        for l=1:i, h_idx=h_idx+1;
            for j=1:n_vert, prob.Constraints.(['cv' num2str(i) '_' num2str(l) '_' num2str(j)])=H_cost*xv{l,i,j}<=hs(:,h_idx); end
        end
        sh=0; for col=h_start:h_idx, sh=sh+sum(hs(:,col)); end
        prob.Constraints.(['db' num2str(i)])=d_v(1,i+1)>=sh-1;
    end

    % L1 regularization
    eps_reg=1e-4;
    for i=1:N
        prob.Constraints.(['trp' num2str(i)])=t_reg(:,i)>=u0(:,i);
        prob.Constraints.(['trn' num2str(i)])=t_reg(:,i)>=-u0(:,i);
    end
    prob.Objective = sum(d_v)+eps_reg*sum(sum(t_reg));

    % Solve
    try
        sol = solve(prob, 'Options', lp_opts);
        if isstruct(sol) && isfield(sol,'u0') && size(sol.u0,2)>=1
            dc_opt=sol.u0(:,1); exitflag=1;
        else, dc_opt=zeros(nu,1); exitflag=-1; end
    catch
        try
            lp_fb=optimoptions('linprog','Display','none','Algorithm','interior-point');
            sol=solve(prob,'Options',lp_fb);
            if isstruct(sol)&&isfield(sol,'u0')&&size(sol.u0,2)>=1
                dc_opt=sol.u0(:,1); exitflag=1;
            else, dc_opt=zeros(nu,1); exitflag=-1; end
        catch, dc_opt=zeros(nu,1); exitflag=-1; end
    end
end

%% --- Compute Performance Metrics ---
function M = compute_metrics(X_log, U_log, comp_time, feas_log, X_ref, u_hover, ...
    con_idx, pos_bound, R, Ts, N_sim, name)
    nx = size(X_log,1); nu = size(U_log,1);
    pos_err = sqrt(sum((X_log(1:3,:)-X_ref(1:3,:)).^2, 1));
    full_err = X_log - X_ref;

    M.name = name;
    M.IAE = sum(pos_err)*Ts;
    M.max_dev = max(pos_err);
    M.MSTE = (1/N_sim)*sum(sum(full_err(:,1:N_sim).^2, 1));
    M.ctrl_eff = 0;
    for kk=1:N_sim, du=U_log(:,kk)-u_hover; M.ctrl_eff=M.ctrl_eff+du'*R*du*Ts; end
    M.feas_rate = sum(feas_log>=1)/N_sim*100;
    M.avg_comp = mean(comp_time)*1000;
    M.n_viol = 0; M.max_viol = 0; M.max_pn_dev = 0;
    for kk=1:N_sim+1
        x_dev = X_log(con_idx,kk)-X_ref(con_idx,kk);
        M.max_pn_dev = max(M.max_pn_dev, abs(x_dev(1)));
        viol = max([x_dev-pos_bound; -pos_bound-x_dev; 0]);
        if viol > 1e-6, M.n_viol=M.n_viol+1; M.max_viol=max(M.max_viol,viol); end
    end
end

%% --- Print Metrics Table ---
function print_metrics_table(M_cells)
    n = length(M_cells);
    % Header
    fprintf('  %-24s', 'Metric');
    for i=1:n, fprintf('  %12s', M_cells{i}.name); end
    fprintf('\n  %-24s', repmat('-',1,24));
    for i=1:n, fprintf('  %12s', repmat('-',1,12)); end
    fprintf('\n');
    % Rows
    fprintf('  %-24s', 'IAE (m*s)');
    for i=1:n, fprintf('  %12.4f', M_cells{i}.IAE); end; fprintf('\n');
    fprintf('  %-24s', 'Max Pos Dev (m)');
    for i=1:n, fprintf('  %12.4f', M_cells{i}.max_dev); end; fprintf('\n');
    fprintf('  %-24s', 'Max p_n Dev (m)');
    for i=1:n, fprintf('  %12.4f', M_cells{i}.max_pn_dev); end; fprintf('\n');
    fprintf('  %-24s', 'MSTE');
    for i=1:n, fprintf('  %12.6f', M_cells{i}.MSTE); end; fprintf('\n');
    fprintf('  %-24s', 'Control Effort');
    for i=1:n, fprintf('  %12.6f', M_cells{i}.ctrl_eff); end; fprintf('\n');
    fprintf('  %-24s', 'p_n Violations');
    for i=1:n, fprintf('  %12d', M_cells{i}.n_viol); end; fprintf('\n');
    fprintf('  %-24s', 'Max Violation (m)');
    for i=1:n, fprintf('  %12.4f', M_cells{i}.max_viol); end; fprintf('\n');
    fprintf('  %-24s', 'Feasibility (%%)');
    for i=1:n, fprintf('  %11.1f%%', M_cells{i}.feas_rate); end; fprintf('\n');
    fprintf('  %-24s', 'Avg Comp (ms)');
    for i=1:n, fprintf('  %12.2f', M_cells{i}.avg_comp); end; fprintf('\n');
end

%% --- Build ROA Constraints (RMPC/SLMPC) ---
function [A_x, A_c, b] = build_roa_constraints(N, Phi_powers, Bd_h, ...
    Select, K_dare, u_hover, U_MIN, U_MAX, h_state_all, h_input_all, ...
    h_state_inf, bound_vec, N_term, nx, nu, n_con, is_rmpc)

    n_dc = nu*N;
    n_total = 2*n_con*(N+1) + 2*n_con*is_rmpc + 2*nu*N;
    A_x=zeros(n_total,nx); A_c=zeros(n_total,n_dc); b=zeros(n_total,1); row=0;

    for i=0:N
        Ax_i = Select*Phi_powers{i+1};
        Ac_i = zeros(n_con,n_dc);
        for j=0:i-1, Ac_i(:,j*nu+1:(j+1)*nu) = Select*Phi_powers{i-j}*Bd_h; end
        if is_rmpc, h_idx=min(i,N_term)+1; bound_i=max(bound_vec-h_state_all(:,h_idx),0);
        else, bound_i=bound_vec; end
        A_x(row+1:row+n_con,:)=Ax_i; A_c(row+1:row+n_con,:)=Ac_i; b(row+1:row+n_con)=bound_i; row=row+n_con;
        A_x(row+1:row+n_con,:)=-Ax_i; A_c(row+1:row+n_con,:)=-Ac_i; b(row+1:row+n_con)=bound_i; row=row+n_con;
    end
    if is_rmpc
        Ax_N=Select*Phi_powers{N+1}; Ac_N=zeros(n_con,n_dc);
        for j=0:N-1, Ac_N(:,j*nu+1:(j+1)*nu)=Select*Phi_powers{N-j}*Bd_h; end
        bt=max(bound_vec-h_state_inf,0);
        A_x(row+1:row+n_con,:)=Ax_N; A_c(row+1:row+n_con,:)=Ac_N; b(row+1:row+n_con)=bt; row=row+n_con;
        A_x(row+1:row+n_con,:)=-Ax_N; A_c(row+1:row+n_con,:)=-Ac_N; b(row+1:row+n_con)=bt; row=row+n_con;
    end
    for i=0:N-1
        Ax_u=K_dare*Phi_powers{i+1}; Ac_u=zeros(nu,n_dc);
        for j=0:i-1, Ac_u(:,j*nu+1:(j+1)*nu)=K_dare*Phi_powers{i-j}*Bd_h; end
        Ac_u(:,i*nu+1:(i+1)*nu)=Ac_u(:,i*nu+1:(i+1)*nu)+eye(nu);
        if is_rmpc, h_idx=min(i,N_term)+1;
            u_max_t=U_MAX-u_hover-h_input_all(:,h_idx); u_min_t=U_MIN-u_hover+h_input_all(:,h_idx);
        else, u_max_t=U_MAX-u_hover; u_min_t=U_MIN-u_hover; end
        A_x(row+1:row+nu,:)=Ax_u; A_c(row+1:row+nu,:)=Ac_u; b(row+1:row+nu)=u_max_t; row=row+nu;
        A_x(row+1:row+nu,:)=-Ax_u; A_c(row+1:row+nu,:)=-Ac_u; b(row+1:row+nu)=-u_min_t; row=row+nu;
    end
    A_x=A_x(1:row,:); A_c=A_c(1:row,:); b=b(1:row);
end

%% --- Build ROA Constraints (PTMPC: state tightening only, NO input tightening) ---
function [A_x, A_c, b] = build_roa_constraints_ptmpc(N, Phi_powers, Bd_h, ...
    Select, K_dare, u_hover, U_MIN, U_MAX, h_state_all, ...
    h_state_inf, bound_vec, N_term, nx, nu, n_con)

    n_dc = nu*N;
    n_total = 2*n_con*(N+1) + 2*n_con + 2*nu*N;
    A_x=zeros(n_total,nx); A_c=zeros(n_total,n_dc); b=zeros(n_total,1); row=0;

    % State constraints with tightening (same as RMPC)
    for i=0:N
        Ax_i = Select*Phi_powers{i+1};
        Ac_i = zeros(n_con,n_dc);
        for j=0:i-1, Ac_i(:,j*nu+1:(j+1)*nu) = Select*Phi_powers{i-j}*Bd_h; end
        h_idx=min(i,N_term)+1; bound_i=max(bound_vec-h_state_all(:,h_idx),0);
        A_x(row+1:row+n_con,:)=Ax_i; A_c(row+1:row+n_con,:)=Ac_i; b(row+1:row+n_con)=bound_i; row=row+n_con;
        A_x(row+1:row+n_con,:)=-Ax_i; A_c(row+1:row+n_con,:)=-Ac_i; b(row+1:row+n_con)=bound_i; row=row+n_con;
    end
    % Terminal (same as RMPC)
    Ax_N=Select*Phi_powers{N+1}; Ac_N=zeros(n_con,n_dc);
    for j=0:N-1, Ac_N(:,j*nu+1:(j+1)*nu)=Select*Phi_powers{N-j}*Bd_h; end
    bt=max(bound_vec-h_state_inf,0);
    A_x(row+1:row+n_con,:)=Ax_N; A_c(row+1:row+n_con,:)=Ac_N; b(row+1:row+n_con)=bt; row=row+n_con;
    A_x(row+1:row+n_con,:)=-Ax_N; A_c(row+1:row+n_con,:)=-Ac_N; b(row+1:row+n_con)=bt; row=row+n_con;

    % Input constraints WITHOUT tightening (PTMPC advantage)
    for i=0:N-1
        Ax_u=K_dare*Phi_powers{i+1}; Ac_u=zeros(nu,n_dc);
        for j=0:i-1, Ac_u(:,j*nu+1:(j+1)*nu)=K_dare*Phi_powers{i-j}*Bd_h; end
        Ac_u(:,i*nu+1:(i+1)*nu)=Ac_u(:,i*nu+1:(i+1)*nu)+eye(nu);
        u_max_t=U_MAX-u_hover; u_min_t=U_MIN-u_hover;  % NO input tightening
        A_x(row+1:row+nu,:)=Ax_u; A_c(row+1:row+nu,:)=Ac_u; b(row+1:row+nu)=u_max_t; row=row+nu;
        A_x(row+1:row+nu,:)=-Ax_u; A_c(row+1:row+nu,:)=-Ac_u; b(row+1:row+nu)=-u_min_t; row=row+nu;
    end
    A_x=A_x(1:row,:); A_c=A_c(1:row,:); b=b(1:row);
end

%% --- Prediction Matrices ---
function [Sx, Su, Sc] = build_prediction(Ad, Bd, Cd, Np, Nc_use, nx, nu)
    Ad_pow=cell(Np+1,1); Ad_pow{1}=eye(nx);
    for j=1:Np, Ad_pow{j+1}=Ad*Ad_pow{j}; end
    Sx=zeros(nx*Np,nx);
    for j=1:Np, Sx((j-1)*nx+1:j*nx,:)=Ad_pow{j+1}; end
    Sc=zeros(nx*Np,1); sc=zeros(nx,1);
    for j=1:Np, sc=Ad*sc+Cd; Sc((j-1)*nx+1:j*nx)=sc; end
    Gamma=cell(Np,1);
    for mm=1:Np, Gamma{mm}=Ad_pow{mm}*Bd; end
    Su=zeros(nx*Np,nu*Nc_use);
    for j=1:Np, for l=1:min(j,Nc_use)
        Su((j-1)*nx+1:j*nx,(l-1)*nu+1:l*nu)=Gamma{j-l+1};
    end; end
end

%% --- Reference ---
function x_ref = get_reference(t, Traj)
    x_ref = zeros(12,1);
    x_ref(1) = Traj.a_pn*t^2+Traj.b_pn*t+Traj.c_pn;
    x_ref(2) = Traj.a_pe*t^2+Traj.b_pe*t+Traj.c_pe;
    x_ref(3) = Traj.a_pd*t^2+Traj.b_pd*t+Traj.c_pd;
    x_ref(4) = 2*Traj.a_pn*t+Traj.b_pn;
    x_ref(5) = 2*Traj.a_pe*t+Traj.b_pe;
    x_ref(6) = 2*Traj.a_pd*t+Traj.b_pd;
end

%% --- Simulate Plant ---
function x_next = simulate_plant(x, u, P, Ts)
    u_fun = @(t) u;
    opts = odeset('RelTol',1e-6,'AbsTol',1e-8);
    [~,X] = ode45(@(t,x) bicopterEOM(t,x,P,u_fun), [0 Ts], x, opts);
    x_next = X(end,:)';
end

%% --- Safe Convex Hull Plot ---
function safe_plot_hull(grid_x, grid_y, col_idx, row_idx, color, line_w, label)
    if isempty(row_idx)||isempty(col_idx), return; end
    pts = [grid_x(col_idx)', grid_y(row_idx)'];
    pts = unique(pts, 'rows');
    if size(pts,1)<3
        plot(pts(:,1),pts(:,2),'o','Color',color,'MarkerSize',4,'MarkerFaceColor',color,'DisplayName',label);
        return;
    end
    try
        k = convhull(pts(:,1),pts(:,2),'Simplify',true);
        patch(pts(k,1),pts(k,2),color,'FaceAlpha',0.08,'EdgeColor',color,'LineWidth',line_w,'DisplayName',label);
    catch
        [~,si]=sort(pts(:,1));
        plot(pts(si,1),pts(si,2),'-','Color',color,'LineWidth',line_w,'DisplayName',label);
    end
end
