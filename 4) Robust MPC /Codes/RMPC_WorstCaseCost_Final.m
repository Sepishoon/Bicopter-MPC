%% Mini-Project 4 - Task 1.2: Open-Loop RMPC with Worst-Case Cost
% =========================================================================
% IDENTICAL to Task 1.1 (Nominal Cost) except the QP cost function:
%
%   Nominal:    H = kron(I_N, B^T W_s B + R)           (standard DARE)
%   Worst-Case: H = kron(I_N, B^T W_bar_prime B + R)   (game-theoretic DARE)
%
%   W_bar from game-theoretic DARE (handout eq. 3.42):
%     dare(A, [B D], Q, blkdiag(R, -gamma^2 I))
%   Condition: gamma^2 I - D^T W_bar D > 0
%   Modified:  W_bar_prime = W_bar + W_bar D (gamma^2 I - D^T W_bar D)^{-1} D^T W_bar
%   Cost:      W_c = kron(I_N, B^T W_bar_prime B + R)
%
% Everything else (constraints, tightening, terminal) is identical to Task 1.1.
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
pos_bound = 0.20;                      % p_n deviation bound (m)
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

%% ====================== Simulation Settings ============================
Ts = P.Ts;  T_sim = 2;  N_sim = floor(T_sim / Ts);
t_vec = (0:N_sim) * Ts;

%% =================== Trajectory ========================================
Traj.a_pn = 0.05;  Traj.b_pn = 0.1;  Traj.c_pn = 1;
Traj.a_pe = 0.05;  Traj.b_pe = 0.1;  Traj.c_pe = 1;
Traj.a_pd = -0.05; Traj.b_pd = -0.1; Traj.c_pd = -1;

%% ======================== MPC Parameters ===============================
Np    = 5;        % Prediction horizon (reduced for speed)

Q = diag([10 10 10,  1 1 1,  50 50 10,  5 5 1]);
R = diag([1e-4 1e-4 1e-2 1e-2]);

n_dc = nu * Np;               % Decision variable dimension

saturate = @(u_in) min(max(u_in, U_MIN), U_MAX);

%% ========================================================================
%                    PRE-COMPUTE SYMBOLIC JACOBIANS (once)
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
%  COMPUTE K_dare, h_inf, W_bar (game-theoretic DARE) at hover
% =========================================================================
fprintf('\n--- Computing K_dare, h_inf, W_bar at hover ---\n');

[Ad_h, Bd_h, ~] = linearize_bicopter_fast(P, zeros(nx,1), u_hover, ...
                                            A_func, B_func, f_func);

% K_dare from standard DARE (same as nominal — used for tightening & control)
[W_s, ~, K_dare_raw] = dare(Ad_h, Bd_h, Q, R);
W_s = (W_s + W_s') / 2;
K_dare_hover = -K_dare_raw;
Phi_hover = Ad_h + Bd_h * K_dare_hover;
fprintf('  ||W_s|| = %.2f,  |eig(Phi_hover)| = %.6f\n', ...
    norm(W_s, 'fro'), max(abs(eig(Phi_hover))));

% Compute full h_i sequence until convergence -> N_term
max_iter = 5000;
eps_conv = 1e-6;
h_state_all = zeros(n_con, max_iter+1);   % h_state_all(:,i+1) = h_i
h_input_all = zeros(nu,    max_iter+1);
Phi_pow = eye(nx);
N_term = max_iter;
for i = 1:max_iter
    PD = Phi_pow * D_dist;
    dh = abs(Select * PD) * w_max_vec;
    h_state_all(:, i+1) = h_state_all(:, i) + dh;
    h_input_all(:, i+1) = h_input_all(:, i) + abs(K_dare_hover * PD) * w_max_vec;
    Phi_pow = Phi_pow * Phi_hover;
    if max(dh) < eps_conv
        N_term = i;
        break;
    end
end
h_state_all = h_state_all(:, 1:N_term+1);
h_input_all = h_input_all(:, 1:N_term+1);
h_state_inf = h_state_all(:, end);
margin_vec = bound_vec - h_state_inf;
fprintf('  N_term = %d\n', N_term);
fprintf('  h_inf(p_n)  = %.6f m\n', h_state_inf(1));
fprintf('  Margin(p_n) = %.6f m  (bound=%.2f m)\n', margin_vec(1), bound_vec(1));
if any(margin_vec <= 0)
    error('h_inf >= bound for some constraint! Terminal set is empty.');
end

% ---- WORST-CASE COST: W_bar from game-theoretic DARE ----
% dare(A, [B D], Q, blkdiag(R, -gamma^2 I))
% Search for smallest admissible gamma
BD_h = [Bd_h, D_dist];
gamma_vals = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 50, 100];
gamma = NaN;  W_bar_n = [];
for gg = 1:length(gamma_vals)
    g_try = gamma_vals(gg);
    Lambda_try = blkdiag(R, -g_try^2 * eye(nw));
    try
        [W_try, ~, ~] = dare(Ad_h, BD_h, Q, Lambda_try);
        cond_val = min(eig(g_try^2*eye(nw) - D_dist'*W_try*D_dist));
        if cond_val > 1e-8 && min(eig(W_try)) > -1e-6
            gamma = g_try;
            W_bar_n = W_try;
            break;
        end
    catch
    end
end
if isnan(gamma)
    error('Could not find admissible gamma for game-theoretic DARE.');
end

gamma_cond = min(eig(gamma^2*eye(nw) - D_dist'*W_bar_n*D_dist));
fprintf('  gamma = %.4f,  gamma condition = %.6f\n', gamma, gamma_cond);

% W_bar_prime = W_bar + W_bar D (gamma^2 I - D^T W_bar D)^{-1} D^T W_bar
DtWD         = D_dist' * W_bar_n * D_dist;
M_gamma      = gamma^2 * eye(nw) - DtWD;
W_bar_prime  = W_bar_n + W_bar_n * D_dist * (M_gamma \ (D_dist' * W_bar_n));
W_bar_prime  = (W_bar_prime + W_bar_prime') / 2;

fprintf('  ||W_bar_n|| = %.2f,  ||W_bar_prime|| = %.2f\n', ...
    norm(W_bar_n, 'fro'), norm(W_bar_prime, 'fro'));

%% ========================================================================
%  REFERENCE (pre-compute)
% =========================================================================
X_ref_full = zeros(nx, N_sim+1);
for kk = 1:N_sim+1
    X_ref_full(:,kk) = get_reference(t_vec(kk), Traj);
end

%% ========================================================================
%  DISTURBANCE SEQUENCE (same for both controllers)
% =========================================================================
% Worst-case: constant at corner of disturbance set (w = +1 for all channels)
W_sequence = ones(nw, N_sim);

fprintf('\n--- Disturbance ---\n');
fprintf('  D_pn  = %.4f m/step\n', D_dist(1,1));
fprintf('  D_ang = %.4f rad/step\n', D_dist(7,2));
fprintf('  W = constant +1 (worst-case corner)\n');
fprintf('  pos_bound = %.2f m\n', pos_bound);

%% ========================================================================
%                    RMPC SIMULATION — WORST-CASE COST
% =========================================================================
% Same constraint formulation as nominal cost (Task 1.1):
%   Steps 1..Np:  tighten by actual h_1..h_Np
%   Step Np:      terminal constraint using h_inf
% Only the QP cost changes: W_bar_prime instead of W_s
fprintf('\n====================================================\n');
fprintf('  RMPC - Worst-Case Cost (gamma=%.4f, N_term=%d)\n', gamma, N_term);
fprintf('  Np=%d, terminal via h_inf, constraint=p_n position\n', Np);
fprintf('====================================================\n');

x0 = zeros(nx,1);
x0(1:3) = [Traj.c_pn; Traj.c_pe; Traj.c_pd];

x_state = x0;
X_log_rmpc  = zeros(nx, N_sim+1);   U_log_rmpc = zeros(nu, N_sim);
X_log_rmpc(:,1) = x_state;
comp_time_rmpc  = zeros(N_sim, 1);
feas_log_rmpc   = zeros(N_sim, 1);
u_prev = u_hover;

qp_opts = optimoptions('quadprog','Display','off', ...
    'Algorithm','interior-point-convex','MaxIterations',500);

for k = 1:N_sim
    t_now = (k-1)*Ts;
    tic_k = tic;

    % ---- 1. Linearize around (x_k, u_{k-1}) ----
    [Ad, Bd, Cd] = linearize_bicopter_fast(P, x_state, u_prev, ...
                                            A_func, B_func, f_func);

    % ---- 2. K from DARE (LQR, per handout) ----
    try
        [~, ~, K_tmp] = dare(Ad, Bd, Q, R);
        K_anc = -K_tmp;
    catch
        try
            [K_tmp, ~, ~] = dlqr(Ad, Bd, Q, R);
            K_anc = -K_tmp;
        catch
            K_anc = K_dare_hover;
        end
    end
    Phi = Ad + Bd * K_anc;

    if k == 1
        fprintf('  |eig(Phi)| = %.6f\n', max(abs(eig(Phi))));
    end

    % ---- 3. Prediction (Np steps only) ----
    x_ref_now = get_reference(t_now, Traj);
    xi_k = x_state - x_ref_now;

    % Build Np-step prediction matrices
    [Sx_Np, Su_Np, ~] = build_prediction(Phi, Bd, zeros(nx,1), Np, Np, nx, nu);

    % Precompute Select*Phi^i
    sel_Phi_pow = zeros(n_con, nx, Np+1);
    sel_Phi_pow(:,:,1) = Select;
    for i = 1:Np
        sel_Phi_pow(:,:,i+1) = sel_Phi_pow(:,:,i) * Phi;
    end
    sel_Phi_B = zeros(n_con, nu, Np);
    for i = 1:Np
        sel_Phi_B(:,:,i) = sel_Phi_pow(:,:,i) * Bd;
    end

    % Vectorized reference computation for Np steps
    t_refs = t_now + (0:Np)*Ts;
    x_refs = zeros(nx, Np+1);
    x_refs(1,:) = Traj.a_pn*t_refs.^2 + Traj.b_pn*t_refs + Traj.c_pn;
    x_refs(2,:) = Traj.a_pe*t_refs.^2 + Traj.b_pe*t_refs + Traj.c_pe;
    x_refs(3,:) = Traj.a_pd*t_refs.^2 + Traj.b_pd*t_refs + Traj.c_pd;
    x_refs(4,:) = 2*Traj.a_pn*t_refs + Traj.b_pn;
    x_refs(5,:) = 2*Traj.a_pe*t_refs + Traj.b_pe;
    x_refs(6,:) = 2*Traj.a_pd*t_refs + Traj.b_pd;

    % Incremental Sc_dev for Np steps
    sc_dev_vec  = zeros(nx, 1);
    sc_dev_con  = zeros(n_con, Np);
    sc_dev_full = zeros(nx, Np);
    for j = 1:Np
        d_j = Ad * x_refs(:, j) + Cd - x_refs(:, j+1);
        sc_dev_vec = Phi * sc_dev_vec + d_j;
        sc_dev_con(:, j) = Select * sc_dev_vec;
        sc_dev_full(:, j) = sc_dev_vec;
    end

    % ---- 4. QP cost: WORST-CASE (game-theoretic DARE) ----
    %  H = kron(I_N, B^T W_bar_prime B + R)   (uses per-step Bd, fixed W_bar_prime)
    %  g = 0   (purely quadratic, same as nominal but different weight)
    Wc_blk = Bd' * W_bar_prime * Bd + R;
    Wc_blk = (Wc_blk + Wc_blk') / 2;
    H_qp   = kron(eye(Np), Wc_blk) + 1e-8 * eye(n_dc);
    g_qp   = zeros(n_dc, 1);

    % ---- 5. Constraints (IDENTICAL to nominal cost) ----
    n_rows = 2*n_con*Np + 2*n_con + 2*nu*Np;
    A_ineq = zeros(n_rows, n_dc);
    b_ineq = zeros(n_rows, 1);
    row = 0;

    % 5a. State constraints for open-loop steps 1..Np (actual h_i values)
    for i = 1:Np
        alpha_con = sel_Phi_pow(:,:,i+1) * xi_k + sc_dev_con(:, i);
        Beta_con = zeros(n_con, n_dc);
        for j = 0:min(i-1, Np-1)
            Beta_con(:, j*nu+1:(j+1)*nu) = sel_Phi_B(:,:,i-j);
        end

        h_idx = min(i, N_term) + 1;
        bound_i = max(bound_vec - h_state_all(:, h_idx), 0);

        A_ineq(row+1:row+n_con, :) = Beta_con;
        b_ineq(row+1:row+n_con)    = bound_i - alpha_con;
        row = row + n_con;
        A_ineq(row+1:row+n_con, :) = -Beta_con;
        b_ineq(row+1:row+n_con)    = bound_i + alpha_con;
        row = row + n_con;
    end

    % 5b. Terminal constraint using h_inf
    alpha_term = sel_Phi_pow(:,:,Np+1) * xi_k + sc_dev_con(:, Np);
    Beta_term = zeros(n_con, n_dc);
    for j = 0:Np-1
        Beta_term(:, j*nu+1:(j+1)*nu) = sel_Phi_B(:,:,Np-j);
    end
    bound_term = max(bound_vec - h_state_inf, 0);

    A_ineq(row+1:row+n_con, :) = Beta_term;
    b_ineq(row+1:row+n_con)    = bound_term - alpha_term;
    row = row + n_con;
    A_ineq(row+1:row+n_con, :) = -Beta_term;
    b_ineq(row+1:row+n_con)    = bound_term + alpha_term;
    row = row + n_con;

    % 5c. Input constraints for steps 0..Np-1
    for i = 0:Np-1
        if i == 0
            alpha_sig = xi_k;
            Beta_sig  = zeros(nx, n_dc);
        else
            alpha_sig = Sx_Np((i-1)*nx+1:i*nx,:) * xi_k + sc_dev_full(:, i);
            Beta_sig  = Su_Np((i-1)*nx+1:i*nx,:);
        end

        E_i = zeros(nu, n_dc);
        E_i(:, i*nu+1:(i+1)*nu) = eye(nu);

        alpha_u = u_prev + K_anc * alpha_sig;
        Beta_u  = K_anc * Beta_sig + E_i;

        h_idx = min(i, N_term) + 1;
        u_max_t = U_MAX - h_input_all(:, h_idx);
        u_min_t = U_MIN + h_input_all(:, h_idx);

        A_ineq(row+1:row+nu, :) = Beta_u;
        b_ineq(row+1:row+nu)    = u_max_t - alpha_u;
        row = row + nu;
        A_ineq(row+1:row+nu, :) = -Beta_u;
        b_ineq(row+1:row+nu)    = -u_min_t + alpha_u;
        row = row + nu;
    end

    A_ineq = A_ineq(1:row, :);
    b_ineq = b_ineq(1:row);

    % ---- 6. Solve QP ----
    [dc_opt, ~, exitflag] = quadprog(H_qp, g_qp, A_ineq, b_ineq, ...
                                      [], [], [], [], [], qp_opts);
    if exitflag > 0
        feas_log_rmpc(k) = 1;
    else
        % Fallback: unconstrained
        [dc_opt, ~, ef2] = quadprog(H_qp, g_qp, [], [], ...
            [], [], [], [], [], qp_opts);
        if ef2 <= 0, dc_opt = zeros(n_dc, 1); end
        feas_log_rmpc(k) = 0;
    end

    % ---- 8. Apply control: u = u_op + K*(x - x_ref) + dc_0 ----
    du_apply = K_anc * (x_state - x_ref_now) + dc_opt(1:nu);
    u_apply  = saturate(u_prev + du_apply);
    U_log_rmpc(:, k) = u_apply;
    comp_time_rmpc(k) = toc(tic_k);

    % ---- 9. Propagate with disturbance ----
    w_k     = W_sequence(:, k);
    x_next  = simulate_plant(x_state, u_apply, P, Ts);
    x_state = x_next + D_dist * w_k;
    X_log_rmpc(:, k+1) = x_state;
    u_prev = u_apply;

    if mod(k, 100) == 0 || k == 1
        ref_k = get_reference(t_now+Ts, Traj);
        fprintf('  k=%4d  t=%5.2fs  pos_err=%.4fm  feas=%d  eig=%.3f  dt=%.1fms\n', ...
            k, t_now+Ts, norm(x_state(1:3)-ref_k(1:3)), feas_log_rmpc(k), ...
            max(abs(eig(Phi))), comp_time_rmpc(k)*1000);
    end
end

%% ========================================================================
%  CONTROLLER 2: NOMINAL — Pure LQR (linearize each step, no QP)
% =========================================================================
fprintf('\n====================================================\n');
fprintf('  NOMINAL — Pure LQR (successive linearization)\n');
fprintf('====================================================\n');

x_state = x0;
X_log_nom  = zeros(nx, N_sim+1);   U_log_nom = zeros(nu, N_sim);
X_log_nom(:,1) = x_state;
comp_time_nom  = zeros(N_sim, 1);
feas_log_nom   = ones(N_sim, 1);
u_prev = u_hover;

for k = 1:N_sim
    t_now = (k-1)*Ts;
    tic_k = tic;

    [Ad, Bd, ~] = linearize_bicopter_fast(P, x_state, u_prev, ...
                                           A_func, B_func, f_func);
    try
        [~, ~, K_tmp] = dare(Ad, Bd, Q, R);
        K_lqr = -K_tmp;
    catch
        try
            [K_tmp,~,~] = dlqr(Ad, Bd, Q, R);
            K_lqr = -K_tmp;
        catch
            K_lqr = K_dare_hover;
        end
    end

    x_ref_now = get_reference(t_now, Traj);
    du_apply  = K_lqr * (x_state - x_ref_now);
    u_apply   = saturate(u_prev + du_apply);
    U_log_nom(:, k) = u_apply;
    comp_time_nom(k) = toc(tic_k);

    w_k     = W_sequence(:, k);
    x_next  = simulate_plant(x_state, u_apply, P, Ts);
    x_state = x_next + D_dist * w_k;
    X_log_nom(:, k+1) = x_state;
    u_prev = u_apply;

    if mod(k, 100) == 0 || k == 1
        ref_k = get_reference(t_now+Ts, Traj);
        fprintf('  k=%4d  t=%5.2fs  pos_err=%.4fm  dt=%.2fms\n', ...
            k, t_now+Ts, norm(x_state(1:3)-ref_k(1:3)), comp_time_nom(k)*1000);
    end
end

%% ========================================================================
%  METRICS
% =========================================================================
controllers = {'RMPC-WC','Nominal LQR'};
X_logs = {X_log_rmpc, X_log_nom};
U_logs = {U_log_rmpc, U_log_nom};
comp_logs = {comp_time_rmpc, comp_time_nom};
feas_logs = {feas_log_rmpc, feas_log_nom};

for cc = 1:2
    X_log = X_logs{cc};  U_log = U_logs{cc};
    pos_err  = sqrt(sum((X_log(1:3,:) - X_ref_full(1:3,:)).^2, 1));
    full_err = X_log - X_ref_full;

    M(cc).name      = controllers{cc};
    M(cc).IAE       = sum(pos_err) * Ts;
    M(cc).max_dev   = max(pos_err);
    M(cc).MSTE      = (1/N_sim) * sum(sum(full_err(:,1:N_sim).^2, 1));
    M(cc).ctrl_eff  = 0;
    for kk = 1:N_sim
        du_kk = U_log(:,kk) - u_hover;
        M(cc).ctrl_eff = M(cc).ctrl_eff + du_kk'*R*du_kk*Ts;
    end
    M(cc).feas_rate = sum(feas_logs{cc} >= 1) / N_sim * 100;
    M(cc).avg_comp  = mean(comp_logs{cc}) * 1000;

    M(cc).n_viol = 0;  M(cc).max_viol = 0;
    M(cc).max_pn_dev = 0;
    for kk = 1:N_sim+1
        x_dev = X_log(con_idx, kk) - X_ref_full(con_idx, kk);
        M(cc).max_pn_dev = max(M(cc).max_pn_dev, abs(x_dev(1)));
        viol  = max([x_dev - bound_vec; -bound_vec - x_dev; 0]);
        if viol > 1e-6
            M(cc).n_viol   = M(cc).n_viol + 1;
            M(cc).max_viol = max(M(cc).max_viol, viol);
        end
    end
end

%% ========================================================================
%  COMPARISON TABLE
% =========================================================================
fprintf('\n============================================================\n');
fprintf('  COMPARISON: RMPC Worst-Case vs Nominal (gamma=%.4f)\n', gamma);
fprintf('  Constraint: |p_n - p_n_ref| <= %.2f m\n', pos_bound);
fprintf('============================================================\n');
fprintf('  %-28s  %12s  %12s\n', 'Metric', 'RMPC-WC', 'Nom LQR');
fprintf('  %-28s  %12s  %12s\n', '------', '-------', '-------');
fprintf('  %-28s  %12.4f  %12.4f\n', 'IAE (m*s)',       M(1).IAE,      M(2).IAE);
fprintf('  %-28s  %12.4f  %12.4f\n', 'Max Pos Dev 3D (m)', M(1).max_dev,  M(2).max_dev);
fprintf('  %-28s  %12.4f  %12.4f\n', 'Max p_n Dev (m)',    M(1).max_pn_dev, M(2).max_pn_dev);
fprintf('  %-28s  %12.6f  %12.6f\n', 'MSTE',            M(1).MSTE,     M(2).MSTE);
fprintf('  %-28s  %12.6f  %12.6f\n', 'Control Effort',  M(1).ctrl_eff, M(2).ctrl_eff);
fprintf('  %-28s  %12d  %12d\n',     'p_n Viol (steps)', M(1).n_viol, M(2).n_viol);
fprintf('  %-28s  %12.4f  %12.4f\n', 'Max p_n Viol (m)', ...
    M(1).max_viol, M(2).max_viol);
fprintf('  %-28s  %11.1f%%  %11.1f%%\n', 'QP Feasibility', M(1).feas_rate, M(2).feas_rate);
fprintf('  %-28s  %12.2f  %12.2f\n', 'Avg Comp (ms)', M(1).avg_comp, M(2).avg_comp);
fprintf('============================================================\n');
if M(2).n_viol > 0 && M(1).n_viol == 0
    fprintf('  >> RMPC-WC satisfies ALL p_n constraints.\n');
    fprintf('  >> Nominal violates %d steps (max %.4f m over bound)\n', ...
        M(2).n_viol, M(2).max_viol);
elseif M(1).n_viol == 0 && M(2).n_viol == 0
    fprintf('  >> Both satisfy -- try tighter bounds or larger disturbance.\n');
else
    fprintf('  >> RMPC-WC violations: %d. Nominal violations: %d.\n', M(1).n_viol, M(2).n_viol);
end
fprintf('============================================================\n');

%% ========================================================================
%  PLOTS
% =========================================================================

%% Figure 1: p_n tracking with constraint bounds
figure('Position',[50 50 1000 500],'Name','p_n Tracking with Constraint (Worst-Case Cost)');
hold on; grid on;
plot(t_vec, X_ref_full(1,:), 'k--', 'LineWidth', 2, 'DisplayName', 'Reference');
plot(t_vec, X_log_rmpc(1,:), 'b-', 'LineWidth', 1.2, 'DisplayName', 'RMPC-WC');
plot(t_vec, X_log_nom(1,:),  'r--','LineWidth', 1.0, 'DisplayName', 'Nominal LQR');
plot(t_vec, X_ref_full(1,:) + pos_bound, 'k:', 'LineWidth', 1.5, 'DisplayName', 'Constraint');
plot(t_vec, X_ref_full(1,:) - pos_bound, 'k:', 'LineWidth', 1.5, 'HandleVisibility', 'off');
ylabel('$p_n$ (m)', 'Interpreter', 'latex', 'FontSize', 13);
xlabel('t (s)'); legend('Location', 'best', 'FontSize', 10);
title(sprintf('$p_n$ Tracking (Worst-Case Cost, $\\gamma=%.2f$)', gamma), ...
    'Interpreter', 'latex', 'FontSize', 14);

%% Figure 2: p_n deviation vs bound
figure('Position',[50 50 800 400],'Name','p_n Deviation vs Bound (Worst-Case Cost)');
hold on; grid on;
abs_rmpc = abs(X_log_rmpc(1,:) - X_ref_full(1,:));
abs_nom  = abs(X_log_nom(1,:)  - X_ref_full(1,:));
plot(t_vec, abs_rmpc, 'b-', 'LineWidth', 1.2, 'DisplayName', 'RMPC-WC');
plot(t_vec, abs_nom,  'r--', 'LineWidth', 1.0, 'DisplayName', 'Nominal LQR');
yline(pos_bound, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Bound');
ylabel('$|p_n - p_{n,ref}|$ (m)', 'Interpreter', 'latex', 'FontSize', 12);
xlabel('t (s)'); legend('Location', 'best', 'FontSize', 10);
title('$p_n$ Deviation vs Constraint (Worst-Case Cost)', 'Interpreter', 'latex', 'FontSize', 14);

%% Figure 3: Position tracking
pos_labels = {'$p_n$ (m)','$p_e$ (m)','$p_d$ (m)'};
figure('Position',[50 50 1400 500],'Name','Position Tracking (Worst-Case Cost)');
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    plot(t_vec, X_ref_full(ii,:),'k--','LineWidth',2,'DisplayName','Reference');
    plot(t_vec, X_log_rmpc(ii,:),'b-','LineWidth',1.2,'DisplayName','RMPC-WC');
    plot(t_vec, X_log_nom(ii,:), 'r--','LineWidth',1.2,'DisplayName','Nominal');
    ylabel(pos_labels{ii},'Interpreter','latex','FontSize',13);
    xlabel('t (s)'); legend('Location','best','FontSize',9);
end
sgtitle('Position Tracking (Worst-Case Cost)','FontSize',15,'FontWeight','bold');

%% Figure 4: Position error
figure('Position',[50 50 1000 500],'Name','Position Error (Worst-Case Cost)');
hold on; grid on;
pos_err_rmpc = sqrt(sum((X_log_rmpc(1:3,:)-X_ref_full(1:3,:)).^2,1));
pos_err_nom  = sqrt(sum((X_log_nom(1:3,:) -X_ref_full(1:3,:)).^2,1));
plot(t_vec, pos_err_rmpc, 'b-','LineWidth',1.5,'DisplayName','RMPC-WC');
plot(t_vec, pos_err_nom,  'r--','LineWidth',1.5,'DisplayName','Nominal');
ylabel('$\|e_{pos}\|$ (m)','Interpreter','latex','FontSize',13);
xlabel('t (s)'); legend('FontSize',11);
title('Position Error Norm (Worst-Case Cost)','FontSize',15,'FontWeight','bold');

%% Figure 5: Control inputs
input_labels = {'$\Omega_1$','$\Omega_2$','$\delta_1$','$\delta_2$'};
figure('Position',[50 50 1400 600],'Name','Control Inputs (Worst-Case Cost)');
for ii = 1:4
    subplot(2,2,ii); hold on; grid on;
    plot(t_vec(1:end-1), U_log_rmpc(ii,:),'b-','LineWidth',1,'DisplayName','RMPC-WC');
    plot(t_vec(1:end-1), U_log_nom(ii,:), 'r--','LineWidth',1,'DisplayName','Nominal');
    yline(U_MAX(ii),'k--','LineWidth',1.5,'DisplayName','Limit');
    yline(U_MIN(ii),'k--','HandleVisibility','off');
    ylabel(input_labels{ii},'Interpreter','latex','FontSize',12);
    xlabel('t (s)'); legend('Location','best','FontSize',8);
end
sgtitle('Control Inputs (Worst-Case Cost)','FontSize',15,'FontWeight','bold');

%% Figure 6: Computation time
figure('Position',[50 50 1000 400],'Name','Computation Time (Worst-Case Cost)');
hold on; grid on;
plot(t_vec(1:end-1), comp_time_rmpc*1000, 'b-','LineWidth',0.8,'DisplayName','RMPC-WC');
plot(t_vec(1:end-1), comp_time_nom*1000,  'r-','LineWidth',0.8,'DisplayName','Nominal');
ylabel('Comp time (ms)'); xlabel('t (s)');
legend('FontSize',10); title('Per-Step Computation Time (Worst-Case Cost)','FontSize',14,'FontWeight','bold');

%% Figure 7: 3D trajectory
figure('Position',[50 50 900 700],'Name','3D Trajectory (Worst-Case Cost)');
plot3(X_ref_full(1,:), X_ref_full(2,:), -X_ref_full(3,:), 'k--','LineWidth',2,'DisplayName','Reference');
hold on; grid on;
plot3(X_log_rmpc(1,:), X_log_rmpc(2,:), -X_log_rmpc(3,:), 'b-','LineWidth',1.5,'DisplayName','RMPC-WC');
plot3(X_log_nom(1,:),  X_log_nom(2,:),  -X_log_nom(3,:),  'r--','LineWidth',1.5,'DisplayName','Nominal');
xlabel('$p_n$','Interpreter','latex'); ylabel('$p_e$','Interpreter','latex');
zlabel('$-p_d$','Interpreter','latex');
title('3D Trajectory (Worst-Case Cost)','FontSize',15,'FontWeight','bold');
legend('FontSize',10); view(45,30);

fprintf('\nAll plots generated.\n');

%% ======================== LOCAL FUNCTIONS ===============================

function x_ref = get_reference(t, Traj)
    x_ref = zeros(12,1);
    x_ref(1) = Traj.a_pn*t^2 + Traj.b_pn*t + Traj.c_pn;
    x_ref(2) = Traj.a_pe*t^2 + Traj.b_pe*t + Traj.c_pe;
    x_ref(3) = Traj.a_pd*t^2 + Traj.b_pd*t + Traj.c_pd;
    x_ref(4) = 2*Traj.a_pn*t + Traj.b_pn;
    x_ref(5) = 2*Traj.a_pe*t + Traj.b_pe;
    x_ref(6) = 2*Traj.a_pd*t + Traj.b_pd;
end

function x_next = simulate_plant(x, u, P, Ts)
    u_fun = @(t) u;
    opts  = odeset('RelTol',1e-6,'AbsTol',1e-8);
    [~,X] = ode45(@(t,x) bicopterEOM(t,x,P,u_fun), [0 Ts], x, opts);
    x_next = X(end,:)';
end

function [Sx, Su, Sc] = build_prediction(Ad, Bd, Cd, Np, Nc_use, nx, nu)
    Ad_pow = cell(Np+1,1);  Ad_pow{1} = eye(nx);
    for j = 1:Np, Ad_pow{j+1} = Ad * Ad_pow{j}; end

    Sx = zeros(nx*Np, nx);
    for j = 1:Np, Sx((j-1)*nx+1:j*nx, :) = Ad_pow{j+1}; end

    Sc = zeros(nx*Np, 1);  sc = zeros(nx,1);
    for j = 1:Np
        sc = Ad*sc + Cd;
        Sc((j-1)*nx+1:j*nx) = sc;
    end

    Gamma = cell(Np,1);
    for mm = 1:Np, Gamma{mm} = Ad_pow{mm} * Bd; end

    Su = zeros(nx*Np, nu*Nc_use);
    for j = 1:Np
        for l = 1:min(j, Nc_use)
            Su((j-1)*nx+1:j*nx, (l-1)*nu+1:l*nu) = Gamma{j-l+1};
        end
    end
end
