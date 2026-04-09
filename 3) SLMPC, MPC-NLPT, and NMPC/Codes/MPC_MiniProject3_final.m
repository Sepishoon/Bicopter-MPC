%% MPC Mini-Project 3: Comprehensive Run-All Script
% =========================================================================
% Runs ALL five MPC methods for bicopter trajectory tracking:
%   2.1 — SLMPC   (Sequential Linearization MPC with QP)
%   2.2 — MPC-NLPT (linearize along NL prediction + QP)
%   2.3 — NMPC-IP  (CasADi + IPOPT, multiple-shooting)
%   2.4 — NMPC-SQP (Custom SQP: pure MATLAB + quadprog)
%   2.5 — LQR      (Infinite-horizon baseline from Mini-Project 2)
%
% For each method, runs Np in [2, 10, 20, 30, 50].
% Per-method settings:
%   SLMPC    — Ts=0.01, Nc=5
%   MPC-NLPT — Ts=0.01, Nc=5
%   NMPC-IP  — Ts=0.1,  Nc=5
%   NMPC-SQP — Ts=0.1,  Nc=5
%   LQR      — Ts=0.01  (no Nc)
% Saves all figures as EPS to the report Images folder.
%
% Dependencies: bicopterEOM.m, linearize_bicopter_fast.m, casadi/ (IP only)
% =========================================================================

clear; clc; close all;
warning('off', 'all');

%% ======================== PATHS =========================================
code_dir   = fileparts(mfilename('fullpath'));
project_dir = fullfile(code_dir, '..');
img_dir    = fullfile(project_dir, 'Report', 'Images');
if ~exist(img_dir, 'dir'), mkdir(img_dir); end

% Add CasADi
casadi_path = fullfile(project_dir, 'casadi');
addpath(casadi_path);
import casadi.*

%% ======================== System Parameters ============================
P.m   = 0.296;          P.g   = 9.81;
P.a   = 0.225;          P.h   = 0.0225;
P.S   = 0.25;           P.CD  = 0.32;
P.rho = 1.2682;
P.b   = 2.98e-6;        P.d   = 1.14e-7;
P.Ixx = 0.0049;         P.Iyy = 0.0049;
P.Izz = 0.0088;         P.Ixz = 0.0026;
P.Ts  = 0.01;           % default (overridden per method)

%% ====================== Per-Method Settings ==============================
Ts_fine   = 0.01;   % for SLMPC, MPC-NLPT, LQR
Ts_coarse = 0.1;    % for NMPC-IP, NMPC-SQP

%% ======================= Hover / Dimensions ============================
Omega_h = sqrt((P.m * P.g) / (2 * P.b));
u_hover = [Omega_h; Omega_h; 0; 0];
nx = 12;  nu = 4;

%% ======================== Constraints ==================================
Omega_min = 0;           Omega_max = Omega_h * 1.3;
delta_max = 15*pi/180;   delta_min = -delta_max;
U_MAX = [Omega_max; Omega_max;  delta_max;  delta_max];
U_MIN = [Omega_min; Omega_min;  delta_min;  delta_min];
DU_MAX = [ 200;  200;  5*pi/180;  5*pi/180];
DU_MIN = [-200; -200; -5*pi/180; -5*pi/180];
saturate = @(u_in) min(max(u_in, U_MIN), U_MAX);

%% ====================== Simulation Settings ============================
T_sim = 40;
N_sim_fine   = floor(T_sim/Ts_fine);    % 4000 steps
N_sim_coarse = floor(T_sim/Ts_coarse);  %  400 steps
t_vec_fine   = (0:N_sim_fine)*Ts_fine;
t_vec_coarse = (0:N_sim_coarse)*Ts_coarse;

%% =================== Trajectory ========================================
Traj.a_pn = 0.05;  Traj.b_pn = 0.1;  Traj.c_pn = 1;
Traj.a_pe = 0.05;  Traj.b_pe = 0.1;  Traj.c_pe = 1;
Traj.a_pd = -0.05; Traj.b_pd = -0.1; Traj.c_pd = -1;

%% ======================== MPC Parameters ===============================
Np_list = [2, 10, 20, 30, 50];
n_runs = length(Np_list);

% Per-method control horizons
Nc_SLMPC = 5;   Nc_NLPT = 5;   Nc_IP = 5;   Nc_SQP = 5;

Q = diag([10 10 10,  1 1 1,  50 50 10,  5 5 1]);
R = diag([1e-4 1e-4 1e-2 1e-2]);
Q_terminal = Q;

%% ====================== Reference (computed once per Ts) ================
X_ref_fine = zeros(nx, N_sim_fine+1);
for kk = 1:N_sim_fine+1, X_ref_fine(:,kk) = get_reference(t_vec_fine(kk), Traj); end

X_ref_coarse = zeros(nx, N_sim_coarse+1);
for kk = 1:N_sim_coarse+1, X_ref_coarse(:,kk) = get_reference(t_vec_coarse(kk), Traj); end

x0_init = zeros(nx,1);
x0_init(1:3) = [Traj.c_pn; Traj.c_pe; Traj.c_pd];

%% ========================================================================
%        PRE-COMPUTE SYMBOLIC JACOBIANS (for 2.1 and 2.2)
% =========================================================================
fprintf('Pre-computing symbolic Jacobians...\n'); tic;

syms pn pe pd u_body v_body w_body phi theta psi p_ang q_ang r_ang real
syms Omega1s Omega2s delta1s delta2s real

x_sym = [pn; pe; pd; u_body; v_body; w_body; phi; theta; psi; p_ang; q_ang; r_ang];
u_sym = [Omega1s; Omega2s; delta1s; delta2s];

T1s = P.b*Omega1s^2;  T2s = P.b*Omega2s^2;

pndot_s = cos(theta)*cos(psi)*u_body ...
      + (sin(phi)*sin(theta)*cos(psi)-cos(phi)*sin(psi))*v_body ...
      + (cos(phi)*sin(theta)*cos(psi)+sin(phi)*sin(psi))*w_body;
pedot_s = cos(theta)*sin(psi)*u_body ...
      + (sin(phi)*sin(theta)*sin(psi)+cos(phi)*cos(psi))*v_body ...
      + (cos(phi)*sin(theta)*sin(psi)-sin(phi)*cos(psi))*w_body;
pddot_s = -sin(theta)*u_body + sin(phi)*cos(theta)*v_body + cos(phi)*cos(theta)*w_body;

E_mats = [1, sin(phi)*tan(theta), cos(phi)*tan(theta);
         0, cos(phi),           -sin(phi);
         0, sin(phi)/cos(theta), cos(phi)/cos(theta)];
angdot_s = E_mats * [p_ang; q_ang; r_ang];

fg_s = [-P.m*P.g*sin(theta); P.m*P.g*cos(theta)*sin(phi); P.m*P.g*cos(theta)*cos(phi)];
V_mags = sqrt(u_body^2 + v_body^2 + w_body^2 + 1e-10);
fd_s = -0.5*P.rho*P.S*P.CD*[u_body; v_body; w_body]*V_mags;
ft_s = [T1s*sin(delta1s)+T2s*sin(delta2s); 0; -(T1s*cos(delta1s)+T2s*cos(delta2s))];
fB_s = fg_s + fd_s + ft_s;
vdot_s = (1/P.m)*fB_s - cross([p_ang;q_ang;r_ang],[u_body;v_body;w_body]);

mt_s = [P.a*(T1s*cos(delta1s)-T2s*cos(delta2s)); -P.h*(T1s*sin(delta1s)+T2s*sin(delta2s)); P.a*(T1s*sin(delta1s)-T2s*sin(delta2s))];
md_s = [-P.d*(Omega1s^2*sin(delta1s)-Omega2s^2*sin(delta2s)); 0; P.d*(Omega1s^2*cos(delta1s)-Omega2s^2*cos(delta2s))];
IB_s = [P.Ixx 0 -P.Ixz; 0 P.Iyy 0; -P.Ixz 0 P.Izz];
omegadot_s = IB_s\(mt_s+md_s - cross([p_ang;q_ang;r_ang], IB_s*[p_ang;q_ang;r_ang]));

f_sym = [pndot_s; pedot_s; pddot_s; vdot_s; angdot_s; omegadot_s];

A_func = matlabFunction(jacobian(f_sym, x_sym), 'Vars', {x_sym, u_sym});
B_func = matlabFunction(jacobian(f_sym, u_sym), 'Vars', {x_sym, u_sym});
f_func = matlabFunction(f_sym, 'Vars', {x_sym, u_sym});

fprintf('  Symbolic Jacobians done (%.1f s)\n', toc);

%% ========================================================================
%              BUILD CASADI DYNAMICS MODEL (for 2.3 NMPC-IP only)
% =========================================================================
fprintf('Building CasADi dynamics model (NMPC-IP only)...\n'); tic;

x_cas = MX.sym('x', nx);
u_cas = MX.sym('u', nu);

pn_c = x_cas(1); pe_c = x_cas(2); pd_c = x_cas(3);
u_b = x_cas(4); v_b = x_cas(5); w_b = x_cas(6);
phi_c = x_cas(7); theta_c = x_cas(8); psi_c = x_cas(9);
p_c = x_cas(10); q_c = x_cas(11); r_c = x_cas(12);
Om1 = u_cas(1); Om2 = u_cas(2); d1 = u_cas(3); d2 = u_cas(4);

T1_c = P.b * Om1^2;  T2_c = P.b * Om2^2;

pndot_c = cos(theta_c)*cos(psi_c)*u_b ...
        + (sin(phi_c)*sin(theta_c)*cos(psi_c) - cos(phi_c)*sin(psi_c))*v_b ...
        + (cos(phi_c)*sin(theta_c)*cos(psi_c) + sin(phi_c)*sin(psi_c))*w_b;
pedot_c = cos(theta_c)*sin(psi_c)*u_b ...
        + (sin(phi_c)*sin(theta_c)*sin(psi_c) + cos(phi_c)*cos(psi_c))*v_b ...
        + (cos(phi_c)*sin(theta_c)*sin(psi_c) - sin(phi_c)*cos(psi_c))*w_b;
pddot_c = -sin(theta_c)*u_b + sin(phi_c)*cos(theta_c)*v_b + cos(phi_c)*cos(theta_c)*w_b;

E_matc = [1, sin(phi_c)*tan(theta_c), cos(phi_c)*tan(theta_c);
         0, cos(phi_c),             -sin(phi_c);
         0, sin(phi_c)/cos(theta_c), cos(phi_c)/cos(theta_c)];
ang_c = E_matc * [p_c; q_c; r_c];

fg_c = [-P.m*P.g*sin(theta_c); P.m*P.g*cos(theta_c)*sin(phi_c); P.m*P.g*cos(theta_c)*cos(phi_c)];
V_magc = sqrt(u_b^2 + v_b^2 + w_b^2 + 1e-10);
fd_c = -0.5*P.rho*P.S*P.CD*[u_b; v_b; w_b]*V_magc;
ft_c = [T1_c*sin(d1) + T2_c*sin(d2); 0; -(T1_c*cos(d1) + T2_c*cos(d2))];
fB_c = fg_c + fd_c + ft_c;
vdot_c = (1/P.m)*fB_c - cross([p_c; q_c; r_c], [u_b; v_b; w_b]);

mt_c = [P.a*(T1_c*cos(d1) - T2_c*cos(d2));
       -P.h*(T1_c*sin(d1) + T2_c*sin(d2));
        P.a*(T1_c*sin(d1) - T2_c*sin(d2))];
md_c = [-P.d*(Om1^2*sin(d1) - Om2^2*sin(d2));
         0;
         P.d*(Om1^2*cos(d1) - Om2^2*cos(d2))];
IB_c = [P.Ixx, 0, -P.Ixz; 0, P.Iyy, 0; -P.Ixz, 0, P.Izz];
omegadot_c = IB_c \ (mt_c + md_c - cross([p_c; q_c; r_c], IB_c*[p_c; q_c; r_c]));

f_expr = [pndot_c; pedot_c; pddot_c; vdot_c; ang_c; omegadot_c];
f_casadi = Function('f', {x_cas, u_cas}, {f_expr});

% RK4 integrator with Ts_coarse (used only by NMPC-IP)
k1 = f_casadi(x_cas, u_cas);
k2 = f_casadi(x_cas + Ts_coarse/2*k1, u_cas);
k3 = f_casadi(x_cas + Ts_coarse/2*k2, u_cas);
k4 = f_casadi(x_cas + Ts_coarse*k3, u_cas);
x_next_rk4 = x_cas + (Ts_coarse/6)*(k1 + 2*k2 + 2*k3 + k4);
F_rk4 = Function('F_rk4', {x_cas, u_cas}, {x_next_rk4});

fprintf('  CasADi model done (%.1f s)\n', toc);

%% ========================================================================
%                    LQR GAIN (for Part 2.5)
% =========================================================================
fprintf('Computing LQR gain...\n');
Ac_hover = A_func(zeros(nx,1), u_hover);
Bc_hover = B_func(zeros(nx,1), u_hover);
Ac_hover(~isfinite(Ac_hover)) = 0;
Bc_hover(~isfinite(Bc_hover)) = 0;
M_lqr = expm([Ac_hover*Ts_fine, Bc_hover*Ts_fine; zeros(nu, nx+nu)]);
Ad_hover = M_lqr(1:nx, 1:nx);
Bd_hover = M_lqr(1:nx, nx+1:end);
[K_lqr, ~, ~] = dlqr(Ad_hover, Bd_hover, Q, R);
fprintf('  LQR gain computed.\n');

%% ========================================================================
%       MASTER RESULTS STORAGE
% =========================================================================
method_names = {'SLMPC', 'MPC-NLPT', 'NMPC-IP', 'NMPC-SQP', 'LQR'};
n_methods = length(method_names);
AllResults = cell(n_methods, n_runs);

qp_opts = optimoptions('quadprog','Display','off','Algorithm','interior-point-convex','MaxIterations',500);

%% ########################################################################
%                    METHOD 1: SLMPC (Part 2.1)
% #########################################################################
fprintf('\n================================================================\n');
fprintf('  RUNNING METHOD 1: SLMPC (Sequential Linearization MPC)\n');
fprintf('================================================================\n');

% Method-specific settings
Ts = Ts_fine;  P.Ts = Ts;  Nc = Nc_SLMPC;
N_sim = N_sim_fine;  t_vec = t_vec_fine;  X_ref_full = X_ref_fine;

for run_idx = 1:n_runs
    Np = Np_list(run_idx);
    Nc_use = min(Nc, Np);
    fprintf('\n  --- SLMPC: Np=%d, Nc=%d ---\n', Np, Nc_use);

    x_state = x0_init;
    X_log = zeros(nx, N_sim+1); U_log = zeros(nu, N_sim);
    X_log(:,1) = x_state; comp_time = zeros(N_sim,1);
    u_prev = u_hover;
    Q_bar = kron(eye(Np), Q); R_bar = kron(eye(Nc_use), R);

    for k = 1:N_sim
        t_now = (k-1)*Ts; tic_k = tic;
        [Ad, Bd, Cd] = linearize_bicopter_fast(P, x_state, u_prev, A_func, B_func, f_func);

        X_ref = zeros(nx*Np, 1);
        for j = 1:Np, X_ref((j-1)*nx+1:j*nx) = get_reference(t_now + j*Ts, Traj); end

        Ad_pow = cell(Np+1,1); Ad_pow{1} = eye(nx);
        for j = 1:Np, Ad_pow{j+1} = Ad*Ad_pow{j}; end

        Sx = zeros(nx*Np, nx);
        for j = 1:Np, Sx((j-1)*nx+1:j*nx,:) = Ad_pow{j+1}; end

        Sc = zeros(nx*Np, 1); sc = zeros(nx,1);
        for j = 1:Np, sc = Ad*sc + Cd; Sc((j-1)*nx+1:j*nx) = sc; end

        Gamma = cell(Np,1);
        for m = 1:Np, Gamma{m} = Ad_pow{m}*Bd; end

        Su = zeros(nx*Np, nu*Nc_use);
        for j = 1:Np
            for l = 1:min(j,Nc_use)
                Su((j-1)*nx+1:j*nx, (l-1)*nu+1:l*nu) = Gamma{j-l+1};
            end
            for l_held = Nc_use:(j-1)
                Su((j-1)*nx+1:j*nx, (Nc_use-1)*nu+1:Nc_use*nu) = ...
                    Su((j-1)*nx+1:j*nx, (Nc_use-1)*nu+1:Nc_use*nu) + Gamma{j-l_held};
            end
        end

        d_free = Sx*x_state + Sc - X_ref;
        H_qp = Su'*Q_bar*Su + R_bar;
        H_qp = (H_qp+H_qp')/2 + 1e-8*eye(Nc_use*nu);
        g_qp = Su'*Q_bar*d_free;

        lb = max(repmat(U_MIN-u_prev, Nc_use, 1), repmat(DU_MIN, Nc_use, 1));
        ub = min(repmat(U_MAX-u_prev, Nc_use, 1), repmat(DU_MAX, Nc_use, 1));

        [dU_opt, ~, exitflag] = quadprog(H_qp, g_qp, [], [], [], [], lb, ub, [], qp_opts);
        if exitflag <= 0, dU_opt = zeros(Nc_use*nu, 1); end

        u_apply = saturate(u_prev + dU_opt(1:nu));
        U_log(:,k) = u_apply; comp_time(k) = toc(tic_k);
        x_state = simulate_plant(x_state, u_apply, P, Ts);
        X_log(:,k+1) = x_state; u_prev = u_apply;

        if mod(k,1000)==0
            fprintf('    k=%d/%d t=%.1fs\n', k, N_sim, t_now+Ts);
        end
    end

    S = compute_metrics(X_log, U_log, X_ref_full, R, Ts, N_sim);
    S.Np = Np; S.Nc = Nc_use; S.X_log = X_log; S.U_log = U_log;
    S.comp_time = comp_time; S.t_vec = t_vec; S.X_ref = X_ref_full; S.Ts = Ts;
    AllResults{1, run_idx} = S;
    fprintf('    IAE=%.2f  MaxDev=%.4f  AvgComp=%.2fms\n', S.IAE, S.max_dev, mean(comp_time)*1000);
end

%% ########################################################################
%                    METHOD 2: MPC-NLPT (Part 2.2)
% #########################################################################
fprintf('\n================================================================\n');
fprintf('  RUNNING METHOD 2: MPC-NLPT (Lawrynczuk)\n');
fprintf('================================================================\n');

% Method-specific settings
Ts = Ts_fine;  P.Ts = Ts;  Nc = Nc_NLPT;
N_sim = N_sim_fine;  t_vec = t_vec_fine;  X_ref_full = X_ref_fine;

for run_idx = 1:n_runs
    Np = Np_list(run_idx);
    Nc_use = min(Nc, Np);
    fprintf('\n  --- MPC-NLPT: Np=%d, Nc=%d ---\n', Np, Nc_use);

    x_state = x0_init;
    X_log = zeros(nx, N_sim+1); U_log = zeros(nu, N_sim);
    X_log(:,1) = x_state; comp_time = zeros(N_sim,1);
    u_prev = u_hover;
    Q_bar = kron(eye(Np), Q); R_bar = kron(eye(Nc_use), R);
    J_cum = kron(tril(ones(Nc_use)), eye(nu));

    for k = 1:N_sim
        t_now = (k-1)*Ts; tic_k = tic;

        % Free response
        x_free = zeros(nx, Np+1); x_free(:,1) = x_state;
        for i = 1:Np
            x_free(:,i+1) = simulate_plant(x_free(:,i), u_prev, P, Ts);
            x_free(7,i+1)  = max(min(x_free(7,i+1), pi/3), -pi/3);
            x_free(8,i+1)  = max(min(x_free(8,i+1), pi/3), -pi/3);
            x_free(9,i+1)  = max(min(x_free(9,i+1), pi), -pi);
            x_free(10:12,i+1) = max(min(x_free(10:12,i+1), 10), -10);
            x_free(4:6,i+1) = max(min(x_free(4:6,i+1), 20), -20);
        end

        X_free = zeros(nx*Np, 1); X_ref = zeros(nx*Np, 1);
        for j = 1:Np
            X_free((j-1)*nx+1:j*nx) = x_free(:,j+1);
            X_ref((j-1)*nx+1:j*nx) = get_reference(t_now + j*Ts, Traj);
        end

        % Dynamic matrix G
        Ad_all = zeros(nx, nx, Np); Bd_all = zeros(nx, nu, Np);
        for i = 1:Np
            Ac_i = A_func(x_free(:,i), u_prev);
            Bc_i = B_func(x_free(:,i), u_prev);
            Ac_i(~isfinite(Ac_i)) = 0; Bc_i(~isfinite(Bc_i)) = 0;
            M_exp = expm([Ac_i*Ts, Bc_i*Ts; zeros(nu, nx+nu)]);
            Ad_i = M_exp(1:nx, 1:nx); Bd_i = M_exp(1:nx, nx+1:end);
            if any(~isfinite(Ad_i(:))) || any(~isfinite(Bd_i(:)))
                Ad_i = eye(nx) + Ac_i*Ts; Bd_i = Bc_i*Ts;
                Ad_i(~isfinite(Ad_i)) = 0; Bd_i(~isfinite(Bd_i)) = 0;
            end
            Ad_all(:,:,i) = Ad_i; Bd_all(:,:,i) = Bd_i;
        end

        G = zeros(nx*Np, nu*Nc_use);
        for l = 1:Nc_use
            M_prev = zeros(nx, nu);
            for j = 1:Np
                if j < l, continue;
                elseif j == l, M_prev = Bd_all(:,:,j);
                else, M_prev = Ad_all(:,:,j) * M_prev + Bd_all(:,:,j);
                end
                G((j-1)*nx+1:j*nx, (l-1)*nu+1:l*nu) = M_prev;
            end
        end

        e_free = X_ref - X_free;
        H_qp = G'*Q_bar*G + R_bar;
        H_qp = (H_qp+H_qp')/2 + 1e-8*eye(Nc_use*nu);
        g_qp = -G'*Q_bar*e_free;

        lb = repmat(DU_MIN, Nc_use, 1); ub = repmat(DU_MAX, Nc_use, 1);
        u_prev_rep = repmat(u_prev, Nc_use, 1);
        A_ineq = [J_cum; -J_cum];
        b_ineq = [repmat(U_MAX, Nc_use, 1) - u_prev_rep;
                 -(repmat(U_MIN, Nc_use, 1) - u_prev_rep)];

        [DU_opt, ~, exitflag] = quadprog(H_qp, g_qp, A_ineq, b_ineq, [], [], lb, ub, [], qp_opts);
        if exitflag <= 0, DU_opt = zeros(Nc_use*nu, 1); end

        u_apply = saturate(u_prev + DU_opt(1:nu));
        U_log(:,k) = u_apply; comp_time(k) = toc(tic_k);
        x_state = simulate_plant(x_state, u_apply, P, Ts);
        X_log(:,k+1) = x_state; u_prev = u_apply;

        if mod(k,1000)==0
            fprintf('    k=%d/%d t=%.1fs\n', k, N_sim, t_now+Ts);
        end
    end

    S = compute_metrics(X_log, U_log, X_ref_full, R, Ts, N_sim);
    S.Np = Np; S.Nc = Nc_use; S.X_log = X_log; S.U_log = U_log;
    S.comp_time = comp_time; S.t_vec = t_vec; S.X_ref = X_ref_full; S.Ts = Ts;
    AllResults{2, run_idx} = S;
    fprintf('    IAE=%.2f  MaxDev=%.4f  AvgComp=%.2fms\n', S.IAE, S.max_dev, mean(comp_time)*1000);
end

%% ########################################################################
%                    METHOD 3: NMPC-IP (Part 2.3)
% #########################################################################
fprintf('\n================================================================\n');
fprintf('  RUNNING METHOD 3: NMPC-IP (CasADi + IPOPT)\n');
fprintf('================================================================\n');

% Method-specific settings
Ts = Ts_coarse;  P.Ts = Ts;  Nc = Nc_IP;
N_sim = N_sim_coarse;  t_vec = t_vec_coarse;  X_ref_full = X_ref_coarse;

for run_idx = 1:n_runs
    Np = Np_list(run_idx);
    Nc_use = min(Nc, Np);
    fprintf('\n  --- NMPC-IP: Np=%d, Nc=%d ---\n', Np, Nc_use);
    fprintf('    Building NLP...\n'); tic_build = tic;

    % Build parametric NLP
    p_x0 = MX.sym('p_x0', nx);
    X_vars = {}; U_vars = {}; P_ref = {};
    for i = 1:Np
        X_vars{i} = MX.sym(['X_' num2str(i)], nx);
        P_ref{i}  = MX.sym(['ref_' num2str(i)], nx);
    end
    for j = 1:Nc_use, U_vars{j} = MX.sym(['U_' num2str(j)], nu); end

    w_list = [X_vars, U_vars]; w_vec = vertcat(w_list{:});
    lbw = [repmat(-inf(nx,1), Np, 1); repmat(U_MIN, Nc_use, 1)];
    ubw = [repmat( inf(nx,1), Np, 1); repmat(U_MAX, Nc_use, 1)];
    p_list = [{p_x0}, P_ref]; p_vec = vertcat(p_list{:});

    J_nlp = 0;
    for i = 1:Np
        e_i = X_vars{i} - P_ref{i};
        if i < Np, J_nlp = J_nlp + e_i'*Q*e_i;
        else, J_nlp = J_nlp + e_i'*(Q + Q_terminal)*e_i; end
    end
    for j = 1:Nc_use
        du = U_vars{j} - u_hover; J_nlp = J_nlp + du'*R*du;
    end

    g_list = {};
    for i = 0:Np-1
        if i == 0, xi = p_x0; else, xi = X_vars{i}; end
        u_idx = min(i+1, Nc_use); ui = U_vars{u_idx};
        x_pred = F_rk4(xi, ui);
        g_list{end+1} = X_vars{i+1} - x_pred;
    end
    g_vec = vertcat(g_list{:}); n_g = Np*nx;
    lbg = zeros(n_g, 1); ubg = zeros(n_g, 1);

    nlp = struct('x', w_vec, 'f', J_nlp, 'g', g_vec, 'p', p_vec);
    ipopt_opts = struct;
    ipopt_opts.ipopt.max_iter = 200;
    ipopt_opts.ipopt.print_level = 0;
    ipopt_opts.print_time = 0;
    ipopt_opts.ipopt.tol = 1e-4;
    ipopt_opts.ipopt.acceptable_tol = 1e-3;
    ipopt_opts.ipopt.acceptable_iter = 5;
    ipopt_opts.ipopt.warm_start_init_point = 'yes';
    ipopt_opts.ipopt.mu_strategy = 'adaptive';
    ipopt_opts.ipopt.linear_solver = 'mumps';
    solver = nlpsol('solver', 'ipopt', nlp, ipopt_opts);
    fprintf('    NLP built in %.1f s\n', toc(tic_build));

    x_state = x0_init;
    X_log = zeros(nx, N_sim+1); U_log = zeros(nu, N_sim);
    X_log(:,1) = x_state; comp_time = zeros(N_sim,1);
    n_w = Np*nx + Nc_use*nu;

    z_warm = zeros(n_w, 1);
    x_prop = x_state;
    for i = 1:Np
        x_prop = full(F_rk4(x_prop, u_hover));
        z_warm((i-1)*nx+1:i*nx) = x_prop;
    end
    for j = 1:Nc_use, z_warm(Np*nx+(j-1)*nu+1:Np*nx+j*nu) = u_hover; end
    lam_g_warm = zeros(n_g, 1); lam_x_warm = zeros(n_w, 1);

    for k = 1:N_sim
        t_now = (k-1)*Ts; tic_k = tic;
        ref_vec = zeros(nx*Np, 1);
        for j = 1:Np, ref_vec((j-1)*nx+1:j*nx) = get_reference(t_now + j*Ts, Traj); end
        p_val = [x_state; ref_vec];

        sol = solver('x0', z_warm, 'lbx', lbw, 'ubx', ubw, ...
                      'lbg', lbg, 'ubg', ubg, 'p', p_val, ...
                      'lam_g0', lam_g_warm, 'lam_x0', lam_x_warm);
        z_opt = full(sol.x);

        u_apply = z_opt(Np*nx+1:Np*nx+nu);
        U_log(:,k) = u_apply; comp_time(k) = toc(tic_k);
        x_state = simulate_plant(x_state, u_apply, P, Ts);
        X_log(:,k+1) = x_state;

        % Warm start: shift
        z_new = zeros(n_w, 1);
        for i = 1:Np-1, z_new((i-1)*nx+1:i*nx) = z_opt(i*nx+1:(i+1)*nx); end
        x_last = z_opt((Np-1)*nx+1:Np*nx);
        u_last = z_opt(Np*nx+(Nc_use-1)*nu+1:Np*nx+Nc_use*nu);
        z_new((Np-1)*nx+1:Np*nx) = full(F_rk4(x_last, u_last));
        for j = 1:Nc_use-1, z_new(Np*nx+(j-1)*nu+1:Np*nx+j*nu) = z_opt(Np*nx+j*nu+1:Np*nx+(j+1)*nu); end
        z_new(Np*nx+(Nc_use-1)*nu+1:end) = z_opt(Np*nx+(Nc_use-1)*nu+1:Np*nx+Nc_use*nu);
        z_warm = z_new;

        lam_g_opt = full(sol.lam_g);
        lam_g_new = zeros(n_g, 1);
        for i = 1:Np-1, lam_g_new((i-1)*nx+1:i*nx) = lam_g_opt(i*nx+1:(i+1)*nx); end
        lam_g_warm = lam_g_new;
        lam_x_warm = full(sol.lam_x);

        if mod(k,1000)==0
            fprintf('    k=%d/%d t=%.1fs\n', k, N_sim, t_now+Ts);
        end
    end

    S = compute_metrics(X_log, U_log, X_ref_full, R, Ts, N_sim);
    S.Np = Np; S.Nc = Nc_use; S.X_log = X_log; S.U_log = U_log;
    S.comp_time = comp_time; S.t_vec = t_vec; S.X_ref = X_ref_full; S.Ts = Ts;
    AllResults{3, run_idx} = S;
    fprintf('    IAE=%.2f  MaxDev=%.4f  AvgComp=%.2fms\n', S.IAE, S.max_dev, mean(comp_time)*1000);
end

%% ########################################################################
%                    METHOD 4: NMPC-SQP (Part 2.4)
% #########################################################################
fprintf('\n================================================================\n');
fprintf('  RUNNING METHOD 4: NMPC-SQP (Custom SQP + quadprog)\n');
fprintf('================================================================\n');

% Method-specific settings
Ts = Ts_coarse;  P.Ts = Ts;  Nc = Nc_SQP;
N_sim = N_sim_coarse;  t_vec = t_vec_coarse;  X_ref_full = X_ref_coarse;

max_sqp_iter = 5;
line_search_beta = 0.5;
line_search_gamma = 1e-4;
merit_penalty = 100;

for run_idx = 1:n_runs
    Np = Np_list(run_idx);
    Nc_use = min(Nc, Np);
    fprintf('\n  --- NMPC-SQP: Np=%d, Nc=%d ---\n', Np, Nc_use);

    n_x_vars = Np*nx; n_u_vars = Nc_use*nu; n_w = n_x_vars + n_u_vars; n_g = Np*nx;
    idx_X = @(i) ((i-1)*nx+1:i*nx);
    idx_U = @(j) (n_x_vars+(j-1)*nu+1:n_x_vars+j*nu);
    w_lb = [-inf(n_x_vars, 1); repmat(U_MIN, Nc_use, 1)];
    w_ub = [ inf(n_x_vars, 1); repmat(U_MAX, Nc_use, 1)];

    B_gn = zeros(n_w);
    for i = 1:Np
        if i < Np, B_gn(idx_X(i), idx_X(i)) = 2*Q;
        else, B_gn(idx_X(i), idx_X(i)) = 2*(Q + Q_terminal); end
    end
    for j = 1:Nc_use, B_gn(idx_U(j), idx_U(j)) = 2*R; end

    x_state = x0_init;
    X_log = zeros(nx, N_sim+1); U_log = zeros(nu, N_sim);
    X_log(:,1) = x_state; comp_time = zeros(N_sim,1);
    sqp_iters_log = zeros(N_sim, 1);

    w_warm = zeros(n_w, 1);
    x_prop = x_state;
    for i = 1:Np, x_prop = rk4_step(x_prop, u_hover, f_func, Ts); w_warm(idx_X(i)) = x_prop; end
    for j = 1:Nc_use, w_warm(idx_U(j)) = u_hover; end
    lam_warm = zeros(n_g, 1); B_warm = B_gn;

    for k = 1:N_sim
        t_now = (k-1)*Ts; tic_k = tic;
        x0_k = x_state;
        x_ref_horizon = zeros(nx, Np);
        for j = 1:Np, x_ref_horizon(:,j) = get_reference(t_now + j*Ts, Traj); end

        w_cur = w_warm; lam_cur = lam_warm; B_cur = B_warm;

        for sqp_iter = 1:max_sqp_iter
            F_val = 0; grad_F = zeros(n_w, 1);
            for i = 1:Np
                xi = w_cur(idx_X(i)); ei = xi - x_ref_horizon(:,i);
                if i < Np, F_val = F_val + ei'*Q*ei; grad_F(idx_X(i)) = 2*Q*ei;
                else, F_val = F_val + ei'*(Q+Q_terminal)*ei; grad_F(idx_X(i)) = 2*(Q+Q_terminal)*ei; end
            end
            for j = 1:Nc_use
                uj = w_cur(idx_U(j)); duj = uj - u_hover;
                F_val = F_val + duj'*R*duj; grad_F(idx_U(j)) = 2*R*duj;
            end

            G_val = zeros(n_g, 1); A_eq = zeros(n_g, n_w);
            for i = 0:Np-1
                if i == 0, xi = x0_k; else, xi = w_cur(idx_X(i)); end
                u_idx = min(i+1, Nc_use); ui = w_cur(idx_U(u_idx));
                xi_next_pred = rk4_step(xi, ui, f_func, Ts);
                row_idx = (i*nx+1:(i+1)*nx);
                G_val(row_idx) = w_cur(idx_X(i+1)) - xi_next_pred;
                A_eq(row_idx, idx_X(i+1)) = eye(nx);
                [Ai, Bi] = linearize_bicopter_fast(P, xi, ui, A_func, B_func, f_func);
                if i > 0, A_eq(row_idx, idx_X(i)) = -Ai; end
                A_eq(row_idx, idx_U(u_idx)) = A_eq(row_idx, idx_U(u_idx)) - Bi;
            end

            kkt_grad = norm(grad_F + A_eq'*lam_cur, inf);
            kkt_feas = norm(G_val, inf);
            if kkt_grad < 1e-4 && kkt_feas < 1e-4, break; end

            B_sym = (B_cur + B_cur')/2 + 1e-6*eye(n_w);
            d_lb = w_lb - w_cur; d_ub = w_ub - w_cur;
            [d_opt, ~, qp_flag, ~, qp_lam] = quadprog(B_sym, grad_F, [], [], A_eq, -G_val, d_lb, d_ub, [], qp_opts);
            if qp_flag <= 0 || isempty(d_opt), break; end
            lam_qp = qp_lam.eqlin;

            merit_cur = F_val + merit_penalty*norm(G_val, 1);
            directional_deriv = grad_F'*d_opt - merit_penalty*norm(G_val, 1);
            alpha = 1.0;
            for ls = 1:10
                w_trial = w_cur + alpha*d_opt;
                F_trial = 0;
                for i = 1:Np
                    xi = w_trial(idx_X(i)); ei = xi - x_ref_horizon(:,i);
                    if i < Np, F_trial = F_trial + ei'*Q*ei;
                    else, F_trial = F_trial + ei'*(Q+Q_terminal)*ei; end
                end
                for j = 1:Nc_use
                    uj = w_trial(idx_U(j)); duj = uj - u_hover;
                    F_trial = F_trial + duj'*R*duj;
                end
                G_trial = zeros(n_g, 1);
                for i = 0:Np-1
                    if i == 0, xi = x0_k; else, xi = w_trial(idx_X(i)); end
                    u_idx = min(i+1, Nc_use); ui = w_trial(idx_U(u_idx));
                    xi_next_pred = rk4_step(xi, ui, f_func, Ts);
                    row_idx = (i*nx+1:(i+1)*nx);
                    G_trial(row_idx) = w_trial(idx_X(i+1)) - xi_next_pred;
                end
                merit_trial = F_trial + merit_penalty*norm(G_trial, 1);
                if merit_trial <= merit_cur + line_search_gamma*alpha*directional_deriv, break; end
                alpha = alpha * line_search_beta;
            end

            s_step = alpha*d_opt; w_new = w_cur + s_step;

            % BFGS update
            grad_F_new = zeros(n_w, 1);
            for i = 1:Np
                xi = w_new(idx_X(i)); ei = xi - x_ref_horizon(:,i);
                if i < Np, grad_F_new(idx_X(i)) = 2*Q*ei;
                else, grad_F_new(idx_X(i)) = 2*(Q+Q_terminal)*ei; end
            end
            for j = 1:Nc_use
                uj = w_new(idx_U(j)); duj = uj - u_hover;
                grad_F_new(idx_U(j)) = 2*R*duj;
            end

            A_eq_new = zeros(n_g, n_w);
            for i = 0:Np-1
                if i == 0, xi = x0_k; else, xi = w_new(idx_X(i)); end
                u_idx = min(i+1, Nc_use); ui = w_new(idx_U(u_idx));
                row_idx = (i*nx+1:(i+1)*nx);
                A_eq_new(row_idx, idx_X(i+1)) = eye(nx);
                [Ai, Bi] = linearize_bicopter_fast(P, xi, ui, A_func, B_func, f_func);
                if i > 0, A_eq_new(row_idx, idx_X(i)) = -Ai; end
                A_eq_new(row_idx, idx_U(u_idx)) = A_eq_new(row_idx, idx_U(u_idx)) - Bi;
            end

            lam_new = lam_qp;
            grad_L_new = grad_F_new + A_eq_new'*lam_new;
            grad_L_cur = grad_F + A_eq'*lam_new;
            y_bfgs = grad_L_new - grad_L_cur; s_bfgs = s_step;
            sBs = s_bfgs'*B_cur*s_bfgs; sy = s_bfgs'*y_bfgs;
            if sy >= 0.2*sBs, theta_damp = 1.0;
            else, theta_damp = (0.8*sBs)/(sBs - sy); end
            r_bfgs = theta_damp*y_bfgs + (1 - theta_damp)*(B_cur*s_bfgs);
            sr = s_bfgs'*r_bfgs;
            if abs(sBs) > 1e-12 && abs(sr) > 1e-12
                B_new = B_cur - (B_cur*(s_bfgs*s_bfgs')*B_cur)/sBs + (r_bfgs*r_bfgs')/sr;
            else, B_new = B_cur; end

            w_cur = w_new; lam_cur = lam_new; B_cur = B_new;
        end

        sqp_iters_log(k) = sqp_iter;
        u_apply = w_cur(idx_U(1));
        u_apply = min(max(u_apply, U_MIN), U_MAX);
        U_log(:,k) = u_apply; comp_time(k) = toc(tic_k);
        x_state = simulate_plant(x_state, u_apply, P, Ts);
        X_log(:,k+1) = x_state;

        % Warm start shift
        w_new_warm = zeros(n_w, 1);
        for i = 1:Np-1, w_new_warm(idx_X(i)) = w_cur(idx_X(i+1)); end
        x_last = w_cur(idx_X(Np)); u_last = w_cur(idx_U(Nc_use));
        w_new_warm(idx_X(Np)) = rk4_step(x_last, u_last, f_func, Ts);
        for j = 1:Nc_use-1, w_new_warm(idx_U(j)) = w_cur(idx_U(j+1)); end
        w_new_warm(idx_U(Nc_use)) = w_cur(idx_U(Nc_use));
        w_warm = w_new_warm;
        lam_new_warm = zeros(n_g, 1);
        for i = 1:Np-1, lam_new_warm((i-1)*nx+1:i*nx) = lam_cur(i*nx+1:(i+1)*nx); end
        lam_warm = lam_new_warm; B_warm = B_cur;

        if mod(k,1000)==0
            fprintf('    k=%d/%d t=%.1fs\n', k, N_sim, t_now+Ts);
        end
    end

    S = compute_metrics(X_log, U_log, X_ref_full, R, Ts, N_sim);
    S.Np = Np; S.Nc = Nc_use; S.X_log = X_log; S.U_log = U_log;
    S.comp_time = comp_time; S.sqp_iters = sqp_iters_log;
    S.t_vec = t_vec; S.X_ref = X_ref_full; S.Ts = Ts;
    AllResults{4, run_idx} = S;
    fprintf('    IAE=%.2f  MaxDev=%.4f  AvgComp=%.2fms  AvgSQP=%.1f\n', ...
        S.IAE, S.max_dev, mean(comp_time)*1000, mean(sqp_iters_log));
end

%% ########################################################################
%                    METHOD 5: LQR Baseline (Part 2.5)
% #########################################################################
fprintf('\n================================================================\n');
fprintf('  RUNNING METHOD 5: LQR Baseline (Infinite-Horizon)\n');
fprintf('================================================================\n');

% Method-specific settings
Ts = Ts_fine;  P.Ts = Ts;
N_sim = N_sim_fine;  t_vec = t_vec_fine;  X_ref_full = X_ref_fine;

for run_idx = 1:n_runs
    Np = Np_list(run_idx);  % LQR has no horizon but we run once per Np for fair comparison structure
    fprintf('\n  --- LQR: (run %d/%d, Np=%d label) ---\n', run_idx, n_runs, Np);

    x_state = x0_init;
    X_log = zeros(nx, N_sim+1); U_log = zeros(nu, N_sim);
    X_log(:,1) = x_state; comp_time = zeros(N_sim,1);

    for k = 1:N_sim
        t_now = (k-1)*Ts; tic_k = tic;

        x_ref_k = get_reference(t_now, Traj);
        dx = x_state - x_ref_k;
        du = -K_lqr * dx;
        u_apply = saturate(u_hover + du);

        U_log(:,k) = u_apply; comp_time(k) = toc(tic_k);
        x_state = simulate_plant(x_state, u_apply, P, Ts);
        X_log(:,k+1) = x_state;
    end

    S = compute_metrics(X_log, U_log, X_ref_full, R, Ts, N_sim);
    S.Np = Np; S.Nc = 0; S.X_log = X_log; S.U_log = U_log;
    S.comp_time = comp_time; S.t_vec = t_vec; S.X_ref = X_ref_full; S.Ts = Ts;
    AllResults{5, run_idx} = S;
    fprintf('    IAE=%.2f  MaxDev=%.4f  AvgComp=%.4fms\n', S.IAE, S.max_dev, mean(comp_time)*1000);
end

%% ########################################################################
%              GENERATE AND SAVE ALL FIGURES
% #########################################################################
fprintf('\n================================================================\n');
fprintf('  GENERATING AND SAVING FIGURES\n');
fprintf('================================================================\n');

colors_method = [0.0 0.45 0.74;   % SLMPC (blue)
                 0.85 0.33 0.10;   % MPC-NLPT (red-orange)
                 0.47 0.67 0.19;   % NMPC-IP (green)
                 0.49 0.18 0.56;   % NMPC-SQP (purple)
                 0.30 0.30 0.30];  % LQR (gray)

colors_Np = lines(n_runs);

%% --- Figure 1: Cross-method comparison at Np=20 (position tracking) ---
best_idx = 3;  % Np=20
fig1 = figure('Position',[50 50 1200 700],'Visible','off');
pos_labels = {'$p_n$ (m)','$p_e$ (m)','$p_d$ (m)'};
for ii = 1:3
    subplot(2,3,ii); hold on; grid on;
    plot(t_vec_fine, X_ref_fine(ii,:),'k--','LineWidth',2,'DisplayName','Ref');
    for m = 1:n_methods
        S = AllResults{m, best_idx};
        plot(S.t_vec, S.X_log(ii,:), 'Color', colors_method(m,:), 'LineWidth', 1.2, ...
            'DisplayName', method_names{m});
    end
    ylabel(pos_labels{ii},'Interpreter','latex','FontSize',12);
    xlabel('Time (s)','FontSize',10);
    if ii == 1, legend('Location','northwest','FontSize',7); end
    title(pos_labels{ii},'Interpreter','latex','FontSize',13);
end

% Position error norm
subplot(2,3,4:6); hold on; grid on;
for m = 1:n_methods
    S = AllResults{m, best_idx};
    pos_err = sqrt(sum((S.X_log(1:3,:) - S.X_ref(1:3,:)).^2, 1));
    plot(S.t_vec, pos_err, 'Color', colors_method(m,:), 'LineWidth', 1.5, ...
        'DisplayName', method_names{m});
end
ylabel('$\|e_{pos}\|$ (m)','Interpreter','latex','FontSize',12);
xlabel('Time (s)','FontSize',10);
legend('Location','northeast','FontSize',9);
title('Position Error Norm ($N_p=20$)','Interpreter','latex','FontSize',13);
sgtitle('All Methods Comparison ($N_p=20$)','Interpreter','latex','FontSize',15);
print(fig1, fullfile(img_dir, 'cross_method_Np20'), '-depsc2');
fprintf('  Saved: cross_method_Np20.eps\n');

%% --- Figure 2: Cross-method comparison at Np=50 (position tracking) ---
best_idx50 = 5;  % Np=50
fig2 = figure('Position',[50 50 1200 700],'Visible','off');
for ii = 1:3
    subplot(2,3,ii); hold on; grid on;
    plot(t_vec_fine, X_ref_fine(ii,:),'k--','LineWidth',2,'DisplayName','Ref');
    for m = 1:n_methods
        S = AllResults{m, best_idx50};
        plot(S.t_vec, S.X_log(ii,:), 'Color', colors_method(m,:), 'LineWidth', 1.2, ...
            'DisplayName', method_names{m});
    end
    ylabel(pos_labels{ii},'Interpreter','latex','FontSize',12);
    xlabel('Time (s)','FontSize',10);
    if ii == 1, legend('Location','northwest','FontSize',7); end
    title(pos_labels{ii},'Interpreter','latex','FontSize',13);
end
subplot(2,3,4:6); hold on; grid on;
for m = 1:n_methods
    S = AllResults{m, best_idx50};
    pos_err = sqrt(sum((S.X_log(1:3,:) - S.X_ref(1:3,:)).^2, 1));
    plot(S.t_vec, pos_err, 'Color', colors_method(m,:), 'LineWidth', 1.5, ...
        'DisplayName', method_names{m});
end
ylabel('$\|e_{pos}\|$ (m)','Interpreter','latex','FontSize',12);
xlabel('Time (s)','FontSize',10);
legend('Location','northeast','FontSize',9);
title('Position Error Norm ($N_p=50$)','Interpreter','latex','FontSize',13);
sgtitle('All Methods Comparison ($N_p=50$)','Interpreter','latex','FontSize',15);
print(fig2, fullfile(img_dir, 'cross_method_Np50'), '-depsc2');
fprintf('  Saved: cross_method_Np50.eps\n');

%% --- Figure 3: IAE vs Np for all methods ---
fig3 = figure('Position',[50 50 800 500],'Visible','off');
hold on; grid on;
for m = 1:n_methods
    IAE_vals = zeros(1, n_runs);
    for r = 1:n_runs, IAE_vals(r) = AllResults{m,r}.IAE; end
    plot(Np_list, IAE_vals, '-o', 'Color', colors_method(m,:), 'LineWidth', 2, ...
        'MarkerSize', 8, 'MarkerFaceColor', colors_method(m,:), 'DisplayName', method_names{m});
end
xlabel('Prediction Horizon $N_p$','Interpreter','latex','FontSize',13);
ylabel('IAE (m$\cdot$s)','Interpreter','latex','FontSize',13);
title('Integral Absolute Error vs Prediction Horizon','FontSize',14);
legend('Location','northeast','FontSize',10);
set(gca,'XTick',Np_list);
print(fig3, fullfile(img_dir, 'IAE_vs_Np'), '-depsc2');
fprintf('  Saved: IAE_vs_Np.eps\n');

%% --- Figure 4: Computation time histogram ---
fig4 = figure('Position',[50 50 1200 500],'Visible','off');
for m = 1:4  % exclude LQR (too fast to be meaningful)
    subplot(1,4,m);
    S20 = AllResults{m, best_idx};
    histogram(S20.comp_time*1000, 30, 'FaceColor', colors_method(m,:), 'EdgeColor', 'w');
    xlabel('Comp. Time (ms)','FontSize',10);
    ylabel('Count','FontSize',10);
    title(sprintf('%s ($N_p$=20)',method_names{m}),'Interpreter','latex','FontSize',11);
    grid on;
end
sgtitle('Computation Time Histograms ($N_p=20$)','Interpreter','latex','FontSize',14);
print(fig4, fullfile(img_dir, 'comp_time_hist'), '-depsc2');
fprintf('  Saved: comp_time_hist.eps\n');

%% --- Figure 5: Average computation time vs Np ---
fig5 = figure('Position',[50 50 800 500],'Visible','off');
hold on; grid on;
for m = 1:n_methods
    avg_comp = zeros(1, n_runs);
    for r = 1:n_runs, avg_comp(r) = mean(AllResults{m,r}.comp_time)*1000; end
    plot(Np_list, avg_comp, '-s', 'Color', colors_method(m,:), 'LineWidth', 2, ...
        'MarkerSize', 8, 'MarkerFaceColor', colors_method(m,:), 'DisplayName', method_names{m});
end
xlabel('Prediction Horizon $N_p$','Interpreter','latex','FontSize',13);
ylabel('Avg Computation Time (ms)','FontSize',13);
title('Average Computation Time vs Prediction Horizon','FontSize',14);
legend('Location','northwest','FontSize',10);
set(gca,'XTick',Np_list);
print(fig5, fullfile(img_dir, 'comp_time_vs_Np'), '-depsc2');
fprintf('  Saved: comp_time_vs_Np.eps\n');

%% --- Figure 6: Control inputs at Np=20 ---
fig6 = figure('Position',[50 50 1200 700],'Visible','off');
u_labels = {'$\Omega_1$ (rad/s)','$\Omega_2$ (rad/s)','$\delta_1$ (rad)','$\delta_2$ (rad)'};
u_limits = [U_MIN'; U_MAX'];
for ii = 1:4
    subplot(2,2,ii); hold on; grid on;
    for m = 1:n_methods
        S = AllResults{m, best_idx};
        plot(S.t_vec(1:end-1), S.U_log(ii,:), 'Color', colors_method(m,:), 'LineWidth', 1, ...
            'DisplayName', method_names{m});
    end
    yline(U_MIN(ii),'r--','LineWidth',1.5,'HandleVisibility','off');
    yline(U_MAX(ii),'r--','LineWidth',1.5,'HandleVisibility','off');
    ylabel(u_labels{ii},'Interpreter','latex','FontSize',11);
    xlabel('Time (s)','FontSize',10);
    if ii == 1, legend('Location','best','FontSize',7); end
    title(u_labels{ii},'Interpreter','latex','FontSize',12);
end
sgtitle('Control Inputs ($N_p=20$)','Interpreter','latex','FontSize',14);
print(fig6, fullfile(img_dir, 'control_inputs_Np20'), '-depsc2');
fprintf('  Saved: control_inputs_Np20.eps\n');

%% --- Figure 7: Attitude states at Np=20 ---
fig7 = figure('Position',[50 50 1200 500],'Visible','off');
att_labels = {'$\phi$ (rad)','$\theta$ (rad)','$\psi$ (rad)'};
att_idx = [7, 8, 9];
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    for m = 1:n_methods
        S = AllResults{m, best_idx};
        plot(S.t_vec, S.X_log(att_idx(ii),:), 'Color', colors_method(m,:), 'LineWidth', 1.2, ...
            'DisplayName', method_names{m});
    end
    yline(0,'k--','LineWidth',0.5,'HandleVisibility','off');
    ylabel(att_labels{ii},'Interpreter','latex','FontSize',12);
    xlabel('Time (s)','FontSize',10);
    if ii == 1, legend('Location','best','FontSize',7); end
    title(att_labels{ii},'Interpreter','latex','FontSize',13);
end
sgtitle('Attitude States ($N_p=20$)','Interpreter','latex','FontSize',14);
print(fig7, fullfile(img_dir, 'attitude_Np20'), '-depsc2');
fprintf('  Saved: attitude_Np20.eps\n');

%% --- Figure 8: 3D trajectory comparison at Np=20 ---
fig8 = figure('Position',[50 50 800 600],'Visible','off');
plot3(X_ref_fine(1,:), X_ref_fine(2,:), -X_ref_fine(3,:), 'k--', 'LineWidth', 2, 'DisplayName', 'Ref');
hold on; grid on;
for m = 1:n_methods
    S = AllResults{m, best_idx};
    plot3(S.X_log(1,:), S.X_log(2,:), -S.X_log(3,:), 'Color', colors_method(m,:), ...
        'LineWidth', 1.5, 'DisplayName', method_names{m});
end
xlabel('$p_n$ (m)','Interpreter','latex','FontSize',12);
ylabel('$p_e$ (m)','Interpreter','latex','FontSize',12);
zlabel('Altitude $-p_d$ (m)','Interpreter','latex','FontSize',12);
title('3D Trajectory ($N_p=20$)','Interpreter','latex','FontSize',14);
legend('Location','best','FontSize',9); view(45,30);
print(fig8, fullfile(img_dir, '3D_trajectory_Np20'), '-depsc2');
fprintf('  Saved: 3D_trajectory_Np20.eps\n');

%% --- Figure 9: Per-method horizon sweep (SLMPC) ---
fig9 = figure('Position',[50 50 1200 400],'Visible','off');
S_ref9 = AllResults{1, 1};  % all SLMPC runs share same Ts
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    plot(S_ref9.t_vec, S_ref9.X_ref(ii,:),'k--','LineWidth',2,'DisplayName','Ref');
    for r = 1:n_runs
        S = AllResults{1, r};
        plot(S.t_vec, S.X_log(ii,:), 'Color', colors_Np(r,:), 'LineWidth', 1.2, ...
            'DisplayName', sprintf('Np=%d',S.Np));
    end
    ylabel(pos_labels{ii},'Interpreter','latex','FontSize',12);
    xlabel('Time (s)','FontSize',10);
    if ii == 1, legend('Location','best','FontSize',7); end
end
sgtitle('SLMPC: Position vs Prediction Horizon','FontSize',14);
print(fig9, fullfile(img_dir, 'SLMPC_horizon_sweep'), '-depsc2');
fprintf('  Saved: SLMPC_horizon_sweep.eps\n');

%% --- Figure 9b: Per-method horizon sweep (MPC-NLPT) ---
fig9b = figure('Position',[50 50 1200 400],'Visible','off');
S_ref9b = AllResults{2, 1};  % all MPC-NLPT runs share same Ts
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    plot(S_ref9b.t_vec, S_ref9b.X_ref(ii,:),'k--','LineWidth',2,'DisplayName','Ref');
    for r = 1:n_runs
        S = AllResults{2, r};
        plot(S.t_vec, S.X_log(ii,:), 'Color', colors_Np(r,:), 'LineWidth', 1.2, ...
            'DisplayName', sprintf('Np=%d',S.Np));
    end
    ylabel(pos_labels{ii},'Interpreter','latex','FontSize',12);
    xlabel('Time (s)','FontSize',10);
    if ii == 1, legend('Location','best','FontSize',7); end
end
sgtitle('MPC-NLPT: Position vs Prediction Horizon','FontSize',14);
print(fig9b, fullfile(img_dir, 'MPC_NLPT_horizon_sweep'), '-depsc2');
fprintf('  Saved: MPC_NLPT_horizon_sweep.eps\n');

%% --- Figure 10: Per-method horizon sweep (NMPC-IP) ---
fig10 = figure('Position',[50 50 1200 400],'Visible','off');
S_ref10 = AllResults{3, 1};  % all NMPC-IP runs share same Ts
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    plot(S_ref10.t_vec, S_ref10.X_ref(ii,:),'k--','LineWidth',2,'DisplayName','Ref');
    for r = 1:n_runs
        S = AllResults{3, r};
        plot(S.t_vec, S.X_log(ii,:), 'Color', colors_Np(r,:), 'LineWidth', 1.2, ...
            'DisplayName', sprintf('Np=%d',S.Np));
    end
    ylabel(pos_labels{ii},'Interpreter','latex','FontSize',12);
    xlabel('Time (s)','FontSize',10);
    if ii == 1, legend('Location','best','FontSize',7); end
end
sgtitle('NMPC-IP: Position vs Prediction Horizon','FontSize',14);
print(fig10, fullfile(img_dir, 'NMPC_IP_horizon_sweep'), '-depsc2');
fprintf('  Saved: NMPC_IP_horizon_sweep.eps\n');

%% --- Figure 11: Per-method horizon sweep (NMPC-SQP) ---
fig11 = figure('Position',[50 50 1200 400],'Visible','off');
S_ref11 = AllResults{4, 1};  % all NMPC-SQP runs share same Ts
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    plot(S_ref11.t_vec, S_ref11.X_ref(ii,:),'k--','LineWidth',2,'DisplayName','Ref');
    for r = 1:n_runs
        S = AllResults{4, r};
        plot(S.t_vec, S.X_log(ii,:), 'Color', colors_Np(r,:), 'LineWidth', 1.2, ...
            'DisplayName', sprintf('Np=%d',S.Np));
    end
    ylabel(pos_labels{ii},'Interpreter','latex','FontSize',12);
    xlabel('Time (s)','FontSize',10);
    if ii == 1, legend('Location','best','FontSize',7); end
end
sgtitle('NMPC-SQP: Position vs Prediction Horizon','FontSize',14);
print(fig11, fullfile(img_dir, 'NMPC_SQP_horizon_sweep'), '-depsc2');
fprintf('  Saved: NMPC_SQP_horizon_sweep.eps\n');

%% --- Figure 12: MaxDev vs Np ---
fig12 = figure('Position',[50 50 800 500],'Visible','off');
hold on; grid on;
for m = 1:n_methods
    md_vals = zeros(1, n_runs);
    for r = 1:n_runs, md_vals(r) = AllResults{m,r}.max_dev; end
    plot(Np_list, md_vals, '-d', 'Color', colors_method(m,:), 'LineWidth', 2, ...
        'MarkerSize', 8, 'MarkerFaceColor', colors_method(m,:), 'DisplayName', method_names{m});
end
xlabel('Prediction Horizon $N_p$','Interpreter','latex','FontSize',13);
ylabel('Maximum Deviation (m)','FontSize',13);
title('Maximum Position Deviation vs Prediction Horizon','FontSize',14);
legend('Location','northeast','FontSize',10);
set(gca,'XTick',Np_list);
print(fig12, fullfile(img_dir, 'MaxDev_vs_Np'), '-depsc2');
fprintf('  Saved: MaxDev_vs_Np.eps\n');

%% --- Figure 13: Control effort vs Np ---
fig13 = figure('Position',[50 50 800 500],'Visible','off');
hold on; grid on;
for m = 1:n_methods
    ce_vals = zeros(1, n_runs);
    for r = 1:n_runs, ce_vals(r) = AllResults{m,r}.ctrl_eff; end
    plot(Np_list, ce_vals, '-^', 'Color', colors_method(m,:), 'LineWidth', 2, ...
        'MarkerSize', 8, 'MarkerFaceColor', colors_method(m,:), 'DisplayName', method_names{m});
end
xlabel('Prediction Horizon $N_p$','Interpreter','latex','FontSize',13);
ylabel('Control Effort $\int u^T R u \, dt$','Interpreter','latex','FontSize',13);
title('Control Effort vs Prediction Horizon','FontSize',14);
legend('Location','best','FontSize',10);
set(gca,'XTick',Np_list);
print(fig13, fullfile(img_dir, 'ctrl_effort_vs_Np'), '-depsc2');
fprintf('  Saved: ctrl_effort_vs_Np.eps\n');

%% ########################################################################
%              PRINT SUMMARY TABLES
% #########################################################################
fprintf('\n\n================================================================\n');
fprintf('              COMPREHENSIVE PERFORMANCE TABLE\n');
fprintf('================================================================\n');
fprintf('%-10s  Np   Nc   Ts      IAE(m*s)   MaxDev(m)  CtrlEff    AvgComp(ms)\n', 'Method');
fprintf('%-10s  ---  ---  -----   --------   ---------  --------   -----------\n', '------');
for m = 1:n_methods
    for r = 1:n_runs
        S = AllResults{m,r};
        fprintf('%-10s  %3d  %3d  %.3f   %8.2f   %9.4f  %8.4f   %11.2f\n', ...
            method_names{m}, S.Np, S.Nc, S.Ts, S.IAE, S.max_dev, S.ctrl_eff, mean(S.comp_time)*1000);
    end
    fprintf('\n');
end

%% Save workspace for later use
save(fullfile(code_dir, 'run_all_results.mat'), 'AllResults', 'method_names', ...
    'Np_list', 'n_runs', 'n_methods', ...
    't_vec_fine', 'X_ref_fine', 'Ts_fine', 'N_sim_fine', ...
    't_vec_coarse', 'X_ref_coarse', 'Ts_coarse', 'N_sim_coarse', ...
    'Nc_SLMPC', 'Nc_NLPT', 'Nc_IP', 'Nc_SQP', ...
    'U_MIN', 'U_MAX', 'Q', 'R', 'Omega_h', '-v7.3');
fprintf('\nResults saved to run_all_results.mat\n');
fprintf('\n===== NOMINAL RUNS DONE =====\n');

%% ########################################################################
%     SENSITIVITY ANALYSIS: Warm-Start vs Cold-Start (NMPC-IP, Np=20)
% #########################################################################
fprintf('\n================================================================\n');
fprintf('  SENSITIVITY ANALYSIS: Warm-Start vs Cold-Start (NMPC-IP)\n');
fprintf('================================================================\n');

% Use Np=20 for the analysis
Np_sens = 20;
Ts_sens = Ts_coarse;  P.Ts = Ts_sens;
N_sim_sens = N_sim_coarse;
t_vec_sens = t_vec_coarse;
X_ref_sens = X_ref_coarse;
Nc_sens = min(Nc_IP, Np_sens);
Traj_sens = Traj;

% --- Build NLP (reuse same structure as NMPC-IP) ---
fprintf('  Building CasADi NLP for sensitivity analysis (Np=%d)...\n', Np_sens);
import casadi.*
nx_s = 12; nu_s = 4;

x_cas_s = casadi.MX.sym('x', nx_s); u_cas_s = casadi.MX.sym('u', nu_s);
k1_s = f_func(x_cas_s, u_cas_s);
k2_s = f_func(x_cas_s + Ts_sens/2*k1_s, u_cas_s);
k3_s = f_func(x_cas_s + Ts_sens/2*k2_s, u_cas_s);
k4_s = f_func(x_cas_s + Ts_sens*k3_s, u_cas_s);
x_next_s = x_cas_s + Ts_sens/6*(k1_s + 2*k2_s + 2*k3_s + k4_s);
F_rk4_s = casadi.Function('F_rk4_s', {x_cas_s, u_cas_s}, {x_next_s});

Q_terminal_s = Q;
X_vars_s = {}; U_vars_s = {};
for i = 1:Np_sens, X_vars_s{i} = casadi.MX.sym(sprintf('X_%d',i), nx_s); end
for j = 1:Nc_sens, U_vars_s{j} = casadi.MX.sym(sprintf('U_%d',j), nu_s); end
w_vec_s = vertcat(X_vars_s{:}, U_vars_s{:});
n_w_s = Np_sens*nx_s + Nc_sens*nu_s;

p_x0_s = casadi.MX.sym('x0', nx_s);
p_ref_s = casadi.MX.sym('ref', nx_s*Np_sens);
p_vec_s = vertcat(p_x0_s, p_ref_s);

lbw_s = -inf(n_w_s,1); ubw_s = inf(n_w_s,1);
for j = 1:Nc_sens
    lbw_s(Np_sens*nx_s+(j-1)*nu_s+1:Np_sens*nx_s+j*nu_s) = U_MIN;
    ubw_s(Np_sens*nx_s+(j-1)*nu_s+1:Np_sens*nx_s+j*nu_s) = U_MAX;
end

J_s = 0;
for i = 1:Np_sens
    r_i = p_ref_s((i-1)*nx_s+1:i*nx_s);
    e_i = X_vars_s{i} - r_i;
    if i < Np_sens, J_s = J_s + e_i'*Q*e_i;
    else, J_s = J_s + e_i'*(Q + Q_terminal_s)*e_i; end
end
for j = 1:Nc_sens
    du = U_vars_s{j} - u_hover; J_s = J_s + du'*R*du;
end

g_list_s = {};
for i = 0:Np_sens-1
    if i == 0, xi = p_x0_s; else, xi = X_vars_s{i}; end
    u_idx = min(i+1, Nc_sens); ui = U_vars_s{u_idx};
    x_pred = F_rk4_s(xi, ui);
    g_list_s{end+1} = X_vars_s{i+1} - x_pred;
end
g_vec_s = vertcat(g_list_s{:}); n_g_s = Np_sens*nx_s;
lbg_s = zeros(n_g_s, 1); ubg_s = zeros(n_g_s, 1);

nlp_s = struct('x', w_vec_s, 'f', J_s, 'g', g_vec_s, 'p', p_vec_s);

% --- Warm-start solver ---
opts_warm = struct;
opts_warm.ipopt.max_iter = 200;   opts_warm.ipopt.print_level = 0;
opts_warm.print_time = 0;         opts_warm.ipopt.tol = 1e-4;
opts_warm.ipopt.acceptable_tol = 1e-3; opts_warm.ipopt.acceptable_iter = 5;
opts_warm.ipopt.warm_start_init_point = 'yes';
opts_warm.ipopt.mu_strategy = 'adaptive';
opts_warm.ipopt.linear_solver = 'mumps';
solver_warm = nlpsol('solver_warm', 'ipopt', nlp_s, opts_warm);

% --- Cold-start solver (no warm-start, reset barrier) ---
opts_cold = struct;
opts_cold.ipopt.max_iter = 200;   opts_cold.ipopt.print_level = 0;
opts_cold.print_time = 0;         opts_cold.ipopt.tol = 1e-4;
opts_cold.ipopt.acceptable_tol = 1e-3; opts_cold.ipopt.acceptable_iter = 5;
opts_cold.ipopt.warm_start_init_point = 'no';
opts_cold.ipopt.mu_strategy = 'adaptive';
opts_cold.ipopt.linear_solver = 'mumps';
solver_cold = nlpsol('solver_cold', 'ipopt', nlp_s, opts_cold);

% --- Run WARM-START simulation ---
fprintf('  Running NMPC-IP with WARM-START...\n');
x_state_w = x0_init;
X_log_w = zeros(nx_s, N_sim_sens+1); U_log_w = zeros(nu_s, N_sim_sens);
X_log_w(:,1) = x_state_w;
comp_w = zeros(N_sim_sens,1); iters_w = zeros(N_sim_sens,1);

z_w = zeros(n_w_s, 1);
x_prop = x_state_w;
for i = 1:Np_sens
    x_prop = full(F_rk4_s(x_prop, u_hover));
    z_w((i-1)*nx_s+1:i*nx_s) = x_prop;
end
for j = 1:Nc_sens, z_w(Np_sens*nx_s+(j-1)*nu_s+1:Np_sens*nx_s+j*nu_s) = u_hover; end
lam_g_w = zeros(n_g_s, 1); lam_x_w = zeros(n_w_s, 1);

for k = 1:N_sim_sens
    t_now = (k-1)*Ts_sens; tic_k = tic;
    ref_vec = zeros(nx_s*Np_sens, 1);
    for j = 1:Np_sens, ref_vec((j-1)*nx_s+1:j*nx_s) = get_reference(t_now + j*Ts_sens, Traj_sens); end
    p_val = [x_state_w; ref_vec];

    sol = solver_warm('x0', z_w, 'lbx', lbw_s, 'ubx', ubw_s, ...
                       'lbg', lbg_s, 'ubg', ubg_s, 'p', p_val, ...
                       'lam_g0', lam_g_w, 'lam_x0', lam_x_w);
    z_opt = full(sol.x);
    stats = solver_warm.stats();
    iters_w(k) = stats.iter_count;
    comp_w(k) = toc(tic_k);

    u_apply = z_opt(Np_sens*nx_s+1:Np_sens*nx_s+nu_s);
    U_log_w(:,k) = u_apply;
    x_state_w = simulate_plant(x_state_w, u_apply, P, Ts_sens);
    X_log_w(:,k+1) = x_state_w;

    % Shift warm-start
    z_new = zeros(n_w_s, 1);
    for i = 1:Np_sens-1, z_new((i-1)*nx_s+1:i*nx_s) = z_opt(i*nx_s+1:(i+1)*nx_s); end
    x_last = z_opt((Np_sens-1)*nx_s+1:Np_sens*nx_s);
    u_last = z_opt(Np_sens*nx_s+(Nc_sens-1)*nu_s+1:Np_sens*nx_s+Nc_sens*nu_s);
    z_new((Np_sens-1)*nx_s+1:Np_sens*nx_s) = full(F_rk4_s(x_last, u_last));
    for j = 1:Nc_sens-1, z_new(Np_sens*nx_s+(j-1)*nu_s+1:Np_sens*nx_s+j*nu_s) = z_opt(Np_sens*nx_s+j*nu_s+1:Np_sens*nx_s+(j+1)*nu_s); end
    z_new(Np_sens*nx_s+(Nc_sens-1)*nu_s+1:end) = z_opt(Np_sens*nx_s+(Nc_sens-1)*nu_s+1:Np_sens*nx_s+Nc_sens*nu_s);
    z_w = z_new;
    lam_g_opt = full(sol.lam_g);
    lam_g_new = zeros(n_g_s, 1);
    for i = 1:Np_sens-1, lam_g_new((i-1)*nx_s+1:i*nx_s) = lam_g_opt(i*nx_s+1:(i+1)*nx_s); end
    lam_g_w = lam_g_new;
    lam_x_w = full(sol.lam_x);
end
S_warm = compute_metrics(X_log_w, U_log_w, X_ref_sens, R, Ts_sens, N_sim_sens);
fprintf('  WARM-START: IAE=%.2f  MaxDev=%.4f  AvgComp=%.2fms  AvgIter=%.1f  MaxIter=%d\n', ...
    S_warm.IAE, S_warm.max_dev, mean(comp_w)*1000, mean(iters_w), max(iters_w));

% --- Run COLD-START simulation (hover initial guess every step) ---
fprintf('  Running NMPC-IP with COLD-START...\n');
x_state_c = x0_init;
X_log_c = zeros(nx_s, N_sim_sens+1); U_log_c = zeros(nu_s, N_sim_sens);
X_log_c(:,1) = x_state_c;
comp_c = zeros(N_sim_sens,1); iters_c = zeros(N_sim_sens,1);

for k = 1:N_sim_sens
    t_now = (k-1)*Ts_sens; tic_k = tic;
    ref_vec = zeros(nx_s*Np_sens, 1);
    for j = 1:Np_sens, ref_vec((j-1)*nx_s+1:j*nx_s) = get_reference(t_now + j*Ts_sens, Traj_sens); end
    p_val = [x_state_c; ref_vec];

    % Cold start: hover-based initial guess every step (no shift, no multipliers)
    z_cold = zeros(n_w_s, 1);
    x_prop = x_state_c;
    for i = 1:Np_sens
        x_prop = full(F_rk4_s(x_prop, u_hover));
        z_cold((i-1)*nx_s+1:i*nx_s) = x_prop;
    end
    for j = 1:Nc_sens, z_cold(Np_sens*nx_s+(j-1)*nu_s+1:Np_sens*nx_s+j*nu_s) = u_hover; end

    sol = solver_cold('x0', z_cold, 'lbx', lbw_s, 'ubx', ubw_s, ...
                       'lbg', lbg_s, 'ubg', ubg_s, 'p', p_val);
    z_opt = full(sol.x);
    stats = solver_cold.stats();
    iters_c(k) = stats.iter_count;
    comp_c(k) = toc(tic_k);

    u_apply = z_opt(Np_sens*nx_s+1:Np_sens*nx_s+nu_s);
    U_log_c(:,k) = u_apply;
    x_state_c = simulate_plant(x_state_c, u_apply, P, Ts_sens);
    X_log_c(:,k+1) = x_state_c;
end
S_cold = compute_metrics(X_log_c, U_log_c, X_ref_sens, R, Ts_sens, N_sim_sens);
fprintf('  COLD-START: IAE=%.2f  MaxDev=%.4f  AvgComp=%.2fms  AvgIter=%.1f  MaxIter=%d\n', ...
    S_cold.IAE, S_cold.max_dev, mean(comp_c)*1000, mean(iters_c), max(iters_c));

% --- Print comparison summary ---
fprintf('\n  --- Sensitivity Analysis Summary (Np=%d) ---\n', Np_sens);
fprintf('  %-12s %8s %8s %10s %10s %8s\n', 'Strategy', 'IAE', 'MaxDev', 'AvgComp', 'AvgIter', 'MaxIter');
fprintf('  %-12s %8.2f %8.4f %8.2fms %8.1f %8d\n', 'Warm-Start', ...
    S_warm.IAE, S_warm.max_dev, mean(comp_w)*1000, mean(iters_w), max(iters_w));
fprintf('  %-12s %8.2f %8.4f %8.2fms %8.1f %8d\n', 'Cold-Start', ...
    S_cold.IAE, S_cold.max_dev, mean(comp_c)*1000, mean(iters_c), max(iters_c));
fprintf('  Speedup (warm/cold): %.2fx\n', mean(comp_c)/mean(comp_w));
fprintf('  Iteration reduction: %.1f%% fewer iterations\n', (1 - mean(iters_w)/mean(iters_c))*100);

% Save sensitivity data
SensResults.warm.IAE = S_warm.IAE;  SensResults.warm.max_dev = S_warm.max_dev;
SensResults.warm.avg_comp = mean(comp_w)*1000;  SensResults.warm.avg_iter = mean(iters_w);
SensResults.warm.max_iter = max(iters_w); SensResults.warm.iters = iters_w;
SensResults.warm.comp = comp_w;
SensResults.cold.IAE = S_cold.IAE;  SensResults.cold.max_dev = S_cold.max_dev;
SensResults.cold.avg_comp = mean(comp_c)*1000;  SensResults.cold.avg_iter = mean(iters_c);
SensResults.cold.max_iter = max(iters_c); SensResults.cold.iters = iters_c;
SensResults.cold.comp = comp_c;

% --- Plot: IPOPT iteration count comparison ---
fig_sens = figure('Position',[50 50 900 400],'Visible','off');
subplot(1,2,1); hold on; grid on;
plot(t_vec_sens(1:N_sim_sens), iters_w, 'b-', 'LineWidth', 1.2, 'DisplayName', 'Warm-Start');
plot(t_vec_sens(1:N_sim_sens), iters_c, 'r-', 'LineWidth', 1.2, 'DisplayName', 'Cold-Start');
xlabel('Time (s)','FontSize',11); ylabel('IPOPT Iterations','FontSize',11);
title('Iteration Count per MPC Step','FontSize',12);
legend('Location','best','FontSize',9); ylim([0 max(max(iters_c),max(iters_w))+5]);

subplot(1,2,2); hold on; grid on;
plot(t_vec_sens(1:N_sim_sens), comp_w*1000, 'b-', 'LineWidth', 1.2, 'DisplayName', 'Warm-Start');
plot(t_vec_sens(1:N_sim_sens), comp_c*1000, 'r-', 'LineWidth', 1.2, 'DisplayName', 'Cold-Start');
xlabel('Time (s)','FontSize',11); ylabel('Computation Time (ms)','FontSize',11);
title('Computation Time per MPC Step','FontSize',12);
legend('Location','best','FontSize',9);

sgtitle('NMPC-IP: Warm-Start vs Cold-Start Sensitivity ($N_p=20$)', ...
    'Interpreter','latex','FontSize',14);
print(fig_sens, fullfile(img_dir, 'sensitivity_warmstart'), '-depsc2');
fprintf('  Saved: sensitivity_warmstart.eps\n');

% --- Auto-generate LaTeX table ---
fid = fopen(fullfile(img_dir, 'sensitivity_table.tex'), 'w');
fprintf(fid, '\\begin{table}[t]\n\\centering\n');
fprintf(fid, '\\caption{NMPC-IP Initial Guess Sensitivity at $N_p=20$.}\n');
fprintf(fid, '\\label{tab:sensitivity}\n\\scriptsize\n');
fprintf(fid, '\\begin{tabular}{@{}l r r r r r@{}}\n\\toprule\n');
fprintf(fid, 'Strategy & IAE & MaxDev & Avg Comp & Avg Iter & Max Iter \\\\\n');
fprintf(fid, '         & (m$\\cdot$s) & (m) & (ms) & & \\\\\n\\midrule\n');
fprintf(fid, 'Warm-Start & %.2f & %.4f & %.1f & %.1f & %d \\\\\n', ...
    S_warm.IAE, S_warm.max_dev, mean(comp_w)*1000, mean(iters_w), max(iters_w));
fprintf(fid, 'Cold-Start & %.2f & %.4f & %.1f & %.1f & %d \\\\\n', ...
    S_cold.IAE, S_cold.max_dev, mean(comp_c)*1000, mean(iters_c), max(iters_c));
fprintf(fid, '\\bottomrule\n\\end{tabular}\n\\end{table}\n');
fclose(fid);
fprintf('  Saved: sensitivity_table.tex\n');

fprintf('\n===== SENSITIVITY ANALYSIS DONE =====\n');

%% ########################################################################
%              ROBUSTNESS ANALYSIS: Wind Disturbance (Np=20)
% #########################################################################
fprintf('\n================================================================\n');
fprintf('  ROBUSTNESS ANALYSIS: Wind Disturbance at Np=20\n');
fprintf('================================================================\n');

% Constant body-frame wind force (~10% of vehicle weight ~ 2.9 N)
P.f_dist = [0.3; 0.2; -0.15];
P_nodist = P;  P_nodist.f_dist = zeros(3,1);  % disturbance-free model
fprintf('  Disturbance: f_dist = [%.2f, %.2f, %.2f] N (body frame)\n', P.f_dist);

Np_rob = 20;  Nc_rob = 5;
rob_idx = 3;  % Np=20 is the 3rd element in Np_list
DistResults = cell(n_methods, 1);

%% --- Disturbed SLMPC ---
fprintf('\n  [1/5] SLMPC with disturbance...\n');
Ts_r = Ts_fine;  P.Ts = Ts_r;  P_nodist.Ts = Ts_r;
Nc_use = min(Nc_rob, Np_rob);
N_sim_r = N_sim_fine;
x_st = x0_init;  u_prev = u_hover;
X_log_d = zeros(nx, N_sim_r+1);  U_log_d = zeros(nu, N_sim_r);
X_log_d(:,1) = x_st;
Q_bar_r = kron(eye(Np_rob), Q);  R_bar_r = kron(eye(Nc_use), R);

for k = 1:N_sim_r
    t_now = (k-1)*Ts_r;
    [Ad, Bd, Cd_l] = linearize_bicopter_fast(P, x_st, u_prev, A_func, B_func, f_func);
    Xr = zeros(nx*Np_rob, 1);
    for j = 1:Np_rob, Xr((j-1)*nx+1:j*nx) = get_reference(t_now + j*Ts_r, Traj); end
    Ap = cell(Np_rob+1, 1);  Ap{1} = eye(nx);
    for j = 1:Np_rob, Ap{j+1} = Ad*Ap{j}; end
    Sx = zeros(nx*Np_rob, nx);
    for j = 1:Np_rob, Sx((j-1)*nx+1:j*nx, :) = Ap{j+1}; end
    Sc_v = zeros(nx*Np_rob, 1);  sc_t = zeros(nx, 1);
    for j = 1:Np_rob, sc_t = Ad*sc_t + Cd_l;  Sc_v((j-1)*nx+1:j*nx) = sc_t; end
    Gam = cell(Np_rob, 1);
    for jg = 1:Np_rob, Gam{jg} = Ap{jg}*Bd; end
    Su = zeros(nx*Np_rob, nu*Nc_use);
    for j = 1:Np_rob
        for l = 1:min(j, Nc_use), Su((j-1)*nx+1:j*nx, (l-1)*nu+1:l*nu) = Gam{j-l+1}; end
        for lh = Nc_use:(j-1)
            Su((j-1)*nx+1:j*nx, (Nc_use-1)*nu+1:Nc_use*nu) = ...
                Su((j-1)*nx+1:j*nx, (Nc_use-1)*nu+1:Nc_use*nu) + Gam{j-lh};
        end
    end
    df = Sx*x_st + Sc_v - Xr;
    Hq = Su'*Q_bar_r*Su + R_bar_r;  Hq = (Hq+Hq')/2 + 1e-8*eye(Nc_use*nu);
    gq = Su'*Q_bar_r*df;
    lb_r = max(repmat(U_MIN-u_prev, Nc_use, 1), repmat(DU_MIN, Nc_use, 1));
    ub_r = min(repmat(U_MAX-u_prev, Nc_use, 1), repmat(DU_MAX, Nc_use, 1));
    [dU, ~, ef] = quadprog(Hq, gq, [], [], [], [], lb_r, ub_r, [], qp_opts);
    if ef <= 0, dU = zeros(Nc_use*nu, 1); end
    u_ap = saturate(u_prev + dU(1:nu));
    U_log_d(:,k) = u_ap;
    x_st = simulate_plant(x_st, u_ap, P, Ts_r);
    X_log_d(:,k+1) = x_st;  u_prev = u_ap;
    if mod(k, 1000) == 0, fprintf('    k=%d/%d\n', k, N_sim_r); end
end
Sd = compute_metrics(X_log_d, U_log_d, X_ref_fine, R, Ts_r, N_sim_r);
Sd.X_log = X_log_d;  Sd.U_log = U_log_d;  Sd.t_vec = t_vec_fine;  Sd.X_ref = X_ref_fine;
DistResults{1} = Sd;
fprintf('    IAE=%.2f  MaxDev=%.4f\n', Sd.IAE, Sd.max_dev);

%% --- Disturbed MPC-NLPT ---
fprintf('\n  [2/5] MPC-NLPT with disturbance...\n');
Ts_r = Ts_fine;  P.Ts = Ts_r;  P_nodist.Ts = Ts_r;
Nc_use = min(Nc_rob, Np_rob);
N_sim_r = N_sim_fine;
x_st = x0_init;  u_prev = u_hover;
X_log_d = zeros(nx, N_sim_r+1);  U_log_d = zeros(nu, N_sim_r);
X_log_d(:,1) = x_st;
Q_bar_r = kron(eye(Np_rob), Q);  R_bar_r = kron(eye(Nc_use), R);
J_cum_r = kron(tril(ones(Nc_use)), eye(nu));

for k = 1:N_sim_r
    t_now = (k-1)*Ts_r;
    % Free response using disturbance-free model
    x_free = zeros(nx, Np_rob+1);  x_free(:,1) = x_st;
    for i = 1:Np_rob
        x_free(:,i+1) = simulate_plant(x_free(:,i), u_prev, P_nodist, Ts_r);
        x_free(7,i+1) = max(min(x_free(7,i+1), pi/3), -pi/3);
        x_free(8,i+1) = max(min(x_free(8,i+1), pi/3), -pi/3);
        x_free(9,i+1) = max(min(x_free(9,i+1), pi), -pi);
        x_free(10:12,i+1) = max(min(x_free(10:12,i+1), 10), -10);
        x_free(4:6,i+1) = max(min(x_free(4:6,i+1), 20), -20);
    end
    Xfr = zeros(nx*Np_rob, 1);  Xr = zeros(nx*Np_rob, 1);
    for j = 1:Np_rob
        Xfr((j-1)*nx+1:j*nx) = x_free(:,j+1);
        Xr((j-1)*nx+1:j*nx) = get_reference(t_now + j*Ts_r, Traj);
    end
    Ad_all = zeros(nx, nx, Np_rob);  Bd_all = zeros(nx, nu, Np_rob);
    for i = 1:Np_rob
        Ac_i = A_func(x_free(:,i), u_prev);  Bc_i = B_func(x_free(:,i), u_prev);
        Ac_i(~isfinite(Ac_i)) = 0;  Bc_i(~isfinite(Bc_i)) = 0;
        Me = expm([Ac_i*Ts_r, Bc_i*Ts_r; zeros(nu, nx+nu)]);
        Adi = Me(1:nx, 1:nx);  Bdi = Me(1:nx, nx+1:end);
        if any(~isfinite(Adi(:))) || any(~isfinite(Bdi(:)))
            Adi = eye(nx) + Ac_i*Ts_r;  Bdi = Bc_i*Ts_r;
            Adi(~isfinite(Adi)) = 0;  Bdi(~isfinite(Bdi)) = 0;
        end
        Ad_all(:,:,i) = Adi;  Bd_all(:,:,i) = Bdi;
    end
    G_mat = zeros(nx*Np_rob, nu*Nc_use);
    for l = 1:Nc_use
        Mp = zeros(nx, nu);
        for j = 1:Np_rob
            if j < l, continue;
            elseif j == l, Mp = Bd_all(:,:,j);
            else, Mp = Ad_all(:,:,j)*Mp + Bd_all(:,:,j); end
            G_mat((j-1)*nx+1:j*nx, (l-1)*nu+1:l*nu) = Mp;
        end
    end
    ef_vec = Xr - Xfr;
    Hq = G_mat'*Q_bar_r*G_mat + R_bar_r;  Hq = (Hq+Hq')/2 + 1e-8*eye(Nc_use*nu);
    gq = -G_mat'*Q_bar_r*ef_vec;
    lb_r = repmat(DU_MIN, Nc_use, 1);  ub_r = repmat(DU_MAX, Nc_use, 1);
    uprep = repmat(u_prev, Nc_use, 1);
    A_ineq = [J_cum_r; -J_cum_r];
    b_ineq = [repmat(U_MAX, Nc_use, 1) - uprep; -(repmat(U_MIN, Nc_use, 1) - uprep)];
    [DU_opt, ~, ef] = quadprog(Hq, gq, A_ineq, b_ineq, [], [], lb_r, ub_r, [], qp_opts);
    if ef <= 0, DU_opt = zeros(Nc_use*nu, 1); end
    u_ap = saturate(u_prev + DU_opt(1:nu));
    U_log_d(:,k) = u_ap;
    x_st = simulate_plant(x_st, u_ap, P, Ts_r);
    X_log_d(:,k+1) = x_st;  u_prev = u_ap;
    if mod(k, 1000) == 0, fprintf('    k=%d/%d\n', k, N_sim_r); end
end
Sd = compute_metrics(X_log_d, U_log_d, X_ref_fine, R, Ts_r, N_sim_r);
Sd.X_log = X_log_d;  Sd.U_log = U_log_d;  Sd.t_vec = t_vec_fine;  Sd.X_ref = X_ref_fine;
DistResults{2} = Sd;
fprintf('    IAE=%.2f  MaxDev=%.4f\n', Sd.IAE, Sd.max_dev);

%% --- Disturbed NMPC-IP ---
fprintf('\n  [3/5] NMPC-IP with disturbance...\n');
Ts_r = Ts_coarse;  P.Ts = Ts_r;  P_nodist.Ts = Ts_r;
Nc_use = min(Nc_rob, Np_rob);
N_sim_r = N_sim_coarse;

% Rebuild CasADi NLP for Np=20, Nc=5
fprintf('    Building NLP for Np=%d...\n', Np_rob);  tic_b = tic;
p_x0_r = MX.sym('p_x0_r', nx);
Xv_r = {};  Uv_r = {};  Pr_r = {};
for i = 1:Np_rob, Xv_r{i} = MX.sym(['Xr_' num2str(i)], nx);  Pr_r{i} = MX.sym(['rr_' num2str(i)], nx); end
for j = 1:Nc_use, Uv_r{j} = MX.sym(['Ur_' num2str(j)], nu); end
wl_r = [Xv_r, Uv_r];  wv_r = vertcat(wl_r{:});
lbw_r = [repmat(-inf(nx,1), Np_rob, 1); repmat(U_MIN, Nc_use, 1)];
ubw_r = [repmat( inf(nx,1), Np_rob, 1); repmat(U_MAX, Nc_use, 1)];
pl_r = [{p_x0_r}, Pr_r];  pv_r = vertcat(pl_r{:});
J_r = 0;
for i = 1:Np_rob
    ei = Xv_r{i} - Pr_r{i};
    if i < Np_rob, J_r = J_r + ei'*Q*ei;  else, J_r = J_r + ei'*(Q + Q_terminal)*ei; end
end
for j = 1:Nc_use, du_r = Uv_r{j} - u_hover;  J_r = J_r + du_r'*R*du_r; end
gl_r = {};
for i = 0:Np_rob-1
    if i == 0, xi_r = p_x0_r;  else, xi_r = Xv_r{i}; end
    uidx = min(i+1, Nc_use);  ui_r = Uv_r{uidx};
    xp_r = F_rk4(xi_r, ui_r);
    gl_r{end+1} = Xv_r{i+1} - xp_r;
end
gv_r = vertcat(gl_r{:});  ng_r = Np_rob*nx;
lbg_r = zeros(ng_r, 1);  ubg_r = zeros(ng_r, 1);
nlp_r = struct('x', wv_r, 'f', J_r, 'g', gv_r, 'p', pv_r);
iopts_r = struct;
iopts_r.ipopt.max_iter = 200;  iopts_r.ipopt.print_level = 0;
iopts_r.print_time = 0;  iopts_r.ipopt.tol = 1e-4;
iopts_r.ipopt.acceptable_tol = 1e-3;  iopts_r.ipopt.acceptable_iter = 5;
iopts_r.ipopt.warm_start_init_point = 'yes';
iopts_r.ipopt.mu_strategy = 'adaptive';  iopts_r.ipopt.linear_solver = 'mumps';
solver_r = nlpsol('solver_r', 'ipopt', nlp_r, iopts_r);
fprintf('    NLP built in %.1f s\n', toc(tic_b));

x_st = x0_init;
X_log_d = zeros(nx, N_sim_r+1);  U_log_d = zeros(nu, N_sim_r);
X_log_d(:,1) = x_st;
nw_r = Np_rob*nx + Nc_use*nu;
zw = zeros(nw_r, 1);
xp_init = x_st;
for i = 1:Np_rob, xp_init = full(F_rk4(xp_init, u_hover));  zw((i-1)*nx+1:i*nx) = xp_init; end
for j = 1:Nc_use, zw(Np_rob*nx+(j-1)*nu+1:Np_rob*nx+j*nu) = u_hover; end
lgw = zeros(ng_r, 1);  lxw = zeros(nw_r, 1);

for k = 1:N_sim_r
    t_now = (k-1)*Ts_r;
    rv = zeros(nx*Np_rob, 1);
    for j = 1:Np_rob, rv((j-1)*nx+1:j*nx) = get_reference(t_now + j*Ts_r, Traj); end
    pval = [x_st; rv];
    sol_r = solver_r('x0', zw, 'lbx', lbw_r, 'ubx', ubw_r, ...
                      'lbg', lbg_r, 'ubg', ubg_r, 'p', pval, ...
                      'lam_g0', lgw, 'lam_x0', lxw);
    zo = full(sol_r.x);
    u_ap = zo(Np_rob*nx+1:Np_rob*nx+nu);
    U_log_d(:,k) = u_ap;
    x_st = simulate_plant(x_st, u_ap, P, Ts_r);
    X_log_d(:,k+1) = x_st;
    % Warm start shift
    zn = zeros(nw_r, 1);
    for i = 1:Np_rob-1, zn((i-1)*nx+1:i*nx) = zo(i*nx+1:(i+1)*nx); end
    xl = zo((Np_rob-1)*nx+1:Np_rob*nx);
    ul = zo(Np_rob*nx+(Nc_use-1)*nu+1:Np_rob*nx+Nc_use*nu);
    zn((Np_rob-1)*nx+1:Np_rob*nx) = full(F_rk4(xl, ul));
    for j = 1:Nc_use-1, zn(Np_rob*nx+(j-1)*nu+1:Np_rob*nx+j*nu) = zo(Np_rob*nx+j*nu+1:Np_rob*nx+(j+1)*nu); end
    zn(Np_rob*nx+(Nc_use-1)*nu+1:end) = zo(Np_rob*nx+(Nc_use-1)*nu+1:Np_rob*nx+Nc_use*nu);
    zw = zn;
    lgo = full(sol_r.lam_g);  lgn = zeros(ng_r, 1);
    for i = 1:Np_rob-1, lgn((i-1)*nx+1:i*nx) = lgo(i*nx+1:(i+1)*nx); end
    lgw = lgn;  lxw = full(sol_r.lam_x);
    if mod(k, 100) == 0, fprintf('    k=%d/%d\n', k, N_sim_r); end
end
Sd = compute_metrics(X_log_d, U_log_d, X_ref_coarse, R, Ts_r, N_sim_r);
Sd.X_log = X_log_d;  Sd.U_log = U_log_d;  Sd.t_vec = t_vec_coarse;  Sd.X_ref = X_ref_coarse;
DistResults{3} = Sd;
fprintf('    IAE=%.2f  MaxDev=%.4f\n', Sd.IAE, Sd.max_dev);

%% --- Disturbed NMPC-SQP ---
fprintf('\n  [4/5] NMPC-SQP with disturbance...\n');
Ts_r = Ts_coarse;  P.Ts = Ts_r;  P_nodist.Ts = Ts_r;
Nc_use = min(Nc_rob, Np_rob);
N_sim_r = N_sim_coarse;

n_x_vars_r = Np_rob*nx;  n_u_vars_r = Nc_use*nu;
nw_r = n_x_vars_r + n_u_vars_r;  ng_r = Np_rob*nx;
idxX = @(i) ((i-1)*nx+1:i*nx);
idxU = @(j) (n_x_vars_r + (j-1)*nu+1:n_x_vars_r + j*nu);
wlb_r = [-inf(n_x_vars_r, 1); repmat(U_MIN, Nc_use, 1)];
wub_r = [ inf(n_x_vars_r, 1); repmat(U_MAX, Nc_use, 1)];
B_gn_r = zeros(nw_r);
for i = 1:Np_rob
    if i < Np_rob, B_gn_r(idxX(i), idxX(i)) = 2*Q;
    else, B_gn_r(idxX(i), idxX(i)) = 2*(Q + Q_terminal); end
end
for j = 1:Nc_use, B_gn_r(idxU(j), idxU(j)) = 2*R; end

x_st = x0_init;
X_log_d = zeros(nx, N_sim_r+1);  U_log_d = zeros(nu, N_sim_r);
X_log_d(:,1) = x_st;
ww = zeros(nw_r, 1);
xp_init = x_st;
for i = 1:Np_rob, xp_init = rk4_step(xp_init, u_hover, f_func, Ts_r);  ww(idxX(i)) = xp_init; end
for j = 1:Nc_use, ww(idxU(j)) = u_hover; end
lw = zeros(ng_r, 1);  Bw = B_gn_r;
max_sqp_iter_r = 5;

for k = 1:N_sim_r
    t_now = (k-1)*Ts_r;
    x0k = x_st;
    xrh = zeros(nx, Np_rob);
    for j = 1:Np_rob, xrh(:,j) = get_reference(t_now + j*Ts_r, Traj); end
    wc = ww;  lc = lw;  Bc = Bw;

    for si = 1:max_sqp_iter_r
        Fv = 0;  gF = zeros(nw_r, 1);
        for i = 1:Np_rob
            xi = wc(idxX(i));  ei = xi - xrh(:,i);
            if i < Np_rob, Fv = Fv + ei'*Q*ei;  gF(idxX(i)) = 2*Q*ei;
            else, Fv = Fv + ei'*(Q+Q_terminal)*ei;  gF(idxX(i)) = 2*(Q+Q_terminal)*ei; end
        end
        for j = 1:Nc_use
            uj = wc(idxU(j));  duj = uj - u_hover;
            Fv = Fv + duj'*R*duj;  gF(idxU(j)) = 2*R*duj;
        end
        Gv = zeros(ng_r, 1);  Aeq = zeros(ng_r, nw_r);
        for i = 0:Np_rob-1
            if i == 0, xi = x0k;  else, xi = wc(idxX(i)); end
            uidx = min(i+1, Nc_use);  ui = wc(idxU(uidx));
            xnp = rk4_step(xi, ui, f_func, Ts_r);
            ri = (i*nx+1:(i+1)*nx);
            Gv(ri) = wc(idxX(i+1)) - xnp;
            Aeq(ri, idxX(i+1)) = eye(nx);
            [Ai_l, Bi_l] = linearize_bicopter_fast(P, xi, ui, A_func, B_func, f_func);
            if i > 0, Aeq(ri, idxX(i)) = -Ai_l; end
            Aeq(ri, idxU(uidx)) = Aeq(ri, idxU(uidx)) - Bi_l;
        end
        kg = norm(gF + Aeq'*lc, inf);  kf = norm(Gv, inf);
        if kg < 1e-4 && kf < 1e-4, break; end
        Bs = (Bc+Bc')/2 + 1e-6*eye(nw_r);
        dlb = wlb_r - wc;  dub = wub_r - wc;
        [dopt, ~, qf, ~, qlam] = quadprog(Bs, gF, [], [], Aeq, -Gv, dlb, dub, [], qp_opts);
        if qf <= 0 || isempty(dopt), break; end
        lqp = qlam.eqlin;
        mc = Fv + merit_penalty*norm(Gv, 1);
        dd = gF'*dopt - merit_penalty*norm(Gv, 1);
        al = 1.0;
        for ls = 1:10
            wt = wc + al*dopt;
            Ft = 0;
            for i = 1:Np_rob
                xi = wt(idxX(i));  ei = xi - xrh(:,i);
                if i < Np_rob, Ft = Ft + ei'*Q*ei;  else, Ft = Ft + ei'*(Q+Q_terminal)*ei; end
            end
            for j = 1:Nc_use, uj = wt(idxU(j));  duj = uj - u_hover;  Ft = Ft + duj'*R*duj; end
            Gt = zeros(ng_r, 1);
            for i = 0:Np_rob-1
                if i == 0, xi = x0k;  else, xi = wt(idxX(i)); end
                uidx = min(i+1, Nc_use);  ui = wt(idxU(uidx));
                xnp = rk4_step(xi, ui, f_func, Ts_r);
                ri = (i*nx+1:(i+1)*nx);
                Gt(ri) = wt(idxX(i+1)) - xnp;
            end
            mt = Ft + merit_penalty*norm(Gt, 1);
            if mt <= mc + line_search_gamma*al*dd, break; end
            al = al * line_search_beta;
        end
        ss = al*dopt;  wn = wc + ss;
        % BFGS update
        gFn = zeros(nw_r, 1);
        for i = 1:Np_rob
            xi = wn(idxX(i));  ei = xi - xrh(:,i);
            if i < Np_rob, gFn(idxX(i)) = 2*Q*ei;  else, gFn(idxX(i)) = 2*(Q+Q_terminal)*ei; end
        end
        for j = 1:Nc_use, uj = wn(idxU(j));  duj = uj - u_hover;  gFn(idxU(j)) = 2*R*duj; end
        Aeqn = zeros(ng_r, nw_r);
        for i = 0:Np_rob-1
            if i == 0, xi = x0k;  else, xi = wn(idxX(i)); end
            uidx = min(i+1, Nc_use);  ui = wn(idxU(uidx));
            ri = (i*nx+1:(i+1)*nx);
            Aeqn(ri, idxX(i+1)) = eye(nx);
            [Ai_l, Bi_l] = linearize_bicopter_fast(P, xi, ui, A_func, B_func, f_func);
            if i > 0, Aeqn(ri, idxX(i)) = -Ai_l; end
            Aeqn(ri, idxU(uidx)) = Aeqn(ri, idxU(uidx)) - Bi_l;
        end
        ln = lqp;
        gLn = gFn + Aeqn'*ln;  gLc = gF + Aeq'*ln;
        yb = gLn - gLc;  sb = ss;
        sBs = sb'*Bc*sb;  sy = sb'*yb;
        if sy >= 0.2*sBs, td = 1.0;  else, td = (0.8*sBs)/(sBs - sy); end
        rb = td*yb + (1-td)*(Bc*sb);  sr = sb'*rb;
        if abs(sBs) > 1e-12 && abs(sr) > 1e-12
            Bn = Bc - (Bc*(sb*sb')*Bc)/sBs + (rb*rb')/sr;
        else, Bn = Bc; end
        wc = wn;  lc = ln;  Bc = Bn;
    end

    u_ap = wc(idxU(1));  u_ap = min(max(u_ap, U_MIN), U_MAX);
    U_log_d(:,k) = u_ap;
    x_st = simulate_plant(x_st, u_ap, P, Ts_r);
    X_log_d(:,k+1) = x_st;
    % Warm start shift
    wnw = zeros(nw_r, 1);
    for i = 1:Np_rob-1, wnw(idxX(i)) = wc(idxX(i+1)); end
    xl = wc(idxX(Np_rob));  ul = wc(idxU(Nc_use));
    wnw(idxX(Np_rob)) = rk4_step(xl, ul, f_func, Ts_r);
    for j = 1:Nc_use-1, wnw(idxU(j)) = wc(idxU(j+1)); end
    wnw(idxU(Nc_use)) = wc(idxU(Nc_use));
    ww = wnw;
    lnw = zeros(ng_r, 1);
    for i = 1:Np_rob-1, lnw((i-1)*nx+1:i*nx) = lc(i*nx+1:(i+1)*nx); end
    lw = lnw;  Bw = Bc;
    if mod(k, 100) == 0, fprintf('    k=%d/%d\n', k, N_sim_r); end
end
Sd = compute_metrics(X_log_d, U_log_d, X_ref_coarse, R, Ts_r, N_sim_r);
Sd.X_log = X_log_d;  Sd.U_log = U_log_d;  Sd.t_vec = t_vec_coarse;  Sd.X_ref = X_ref_coarse;
DistResults{4} = Sd;
fprintf('    IAE=%.2f  MaxDev=%.4f\n', Sd.IAE, Sd.max_dev);

%% --- Disturbed LQR ---
fprintf('\n  [5/5] LQR with disturbance...\n');
Ts_r = Ts_fine;  P.Ts = Ts_r;
N_sim_r = N_sim_fine;
x_st = x0_init;
X_log_d = zeros(nx, N_sim_r+1);  U_log_d = zeros(nu, N_sim_r);
X_log_d(:,1) = x_st;
for k = 1:N_sim_r
    t_now = (k-1)*Ts_r;
    xrk = get_reference(t_now, Traj);
    dx = x_st - xrk;  du_lqr = -K_lqr*dx;
    u_ap = saturate(u_hover + du_lqr);
    U_log_d(:,k) = u_ap;
    x_st = simulate_plant(x_st, u_ap, P, Ts_r);
    X_log_d(:,k+1) = x_st;
end
Sd = compute_metrics(X_log_d, U_log_d, X_ref_fine, R, Ts_r, N_sim_r);
Sd.X_log = X_log_d;  Sd.U_log = U_log_d;  Sd.t_vec = t_vec_fine;  Sd.X_ref = X_ref_fine;
DistResults{5} = Sd;
fprintf('    IAE=%.2f  MaxDev=%.4f\n', Sd.IAE, Sd.max_dev);

%% --- Robustness Figure ---
fprintf('\n  Generating robustness figure...\n');
fig_rob = figure('Position', [50 50 1200 700], 'Visible', 'off');
for ii = 1:3
    subplot(2,3,ii);  hold on;  grid on;
    plot(t_vec_fine, X_ref_fine(ii,:), 'k--', 'LineWidth', 2, 'DisplayName', 'Ref');
    for mm = 1:n_methods
        Sd = DistResults{mm};
        plot(Sd.t_vec, Sd.X_log(ii,:), 'Color', colors_method(mm,:), 'LineWidth', 1.2, ...
            'DisplayName', method_names{mm});
    end
    ylabel(pos_labels{ii}, 'Interpreter', 'latex', 'FontSize', 12);
    xlabel('Time (s)', 'FontSize', 10);
    if ii == 1, legend('Location', 'northwest', 'FontSize', 7); end
    title(pos_labels{ii}, 'Interpreter', 'latex', 'FontSize', 13);
end
subplot(2,3,4:6);  hold on;  grid on;
for mm = 1:n_methods
    Sd = DistResults{mm};
    pe = sqrt(sum((Sd.X_log(1:3,:) - Sd.X_ref(1:3,:)).^2, 1));
    plot(Sd.t_vec, pe, 'Color', colors_method(mm,:), 'LineWidth', 1.5, ...
        'DisplayName', method_names{mm});
end
ylabel('$\|e_{pos}\|$ (m)', 'Interpreter', 'latex', 'FontSize', 12);
xlabel('Time (s)', 'FontSize', 10);
legend('Location', 'northeast', 'FontSize', 9);
title('Position Error Norm under Wind Disturbance ($N_p=20$)', 'Interpreter', 'latex', 'FontSize', 13);
sgtitle('Robustness: Wind Disturbance ($N_p=20$)', 'Interpreter', 'latex', 'FontSize', 15);
print(fig_rob, fullfile(img_dir, 'robustness_disturbance_Np20'), '-depsc2');
fprintf('  Saved: robustness_disturbance_Np20.eps\n');

%% --- Robustness Comparison Table ---
fprintf('\n  ==================== ROBUSTNESS COMPARISON TABLE ====================\n');
fprintf('  %-10s  IAE(nom)  IAE(dist)  DIAE(%%)  MaxDev(nom) MaxDev(dist) DMaxDev(%%)\n', 'Method');
fprintf('  %-10s  --------  ---------  -------  ----------- ------------ ----------\n', '------');
rob_table = zeros(n_methods, 6);
for mm = 1:n_methods
    S_nom = AllResults{mm, rob_idx};
    S_dis = DistResults{mm};
    dIAE = (S_dis.IAE - S_nom.IAE) / S_nom.IAE * 100;
    dMD  = (S_dis.max_dev - S_nom.max_dev) / S_nom.max_dev * 100;
    rob_table(mm,:) = [S_nom.IAE, S_dis.IAE, dIAE, S_nom.max_dev, S_dis.max_dev, dMD];
    fprintf('  %-10s  %8.2f  %9.2f  %+7.1f  %11.4f %12.4f %+10.1f\n', ...
        method_names{mm}, S_nom.IAE, S_dis.IAE, dIAE, S_nom.max_dev, S_dis.max_dev, dMD);
end

%% --- Write LaTeX table to file ---
fid = fopen(fullfile(img_dir, 'robustness_table.tex'), 'w');
fprintf(fid, '\\begin{table}[t]\n');
fprintf(fid, '\\centering\n');
fprintf(fid, '\\caption{Robustness at $N_p=20$: nominal vs.\\ wind disturbance ($\\mathbf{f}_{\\mathrm{dist}} = [0.3,\\,0.2,\\,-0.15]^T$\\,N).}\n');
fprintf(fid, '\\label{tab:robustness}\n');
fprintf(fid, '\\scriptsize\n');
fprintf(fid, '\\resizebox{\\columnwidth}{!}{%%\n');
fprintf(fid, '\\begin{tabular}{@{}l r r r r r r@{}}\n');
fprintf(fid, '\\toprule\n');
fprintf(fid, 'Method & IAE$_{\\mathrm{nom}}$ & IAE$_{\\mathrm{dist}}$ & $\\Delta$IAE & MaxDev$_{\\mathrm{nom}}$ & MaxDev$_{\\mathrm{dist}}$ & $\\Delta$MaxDev \\\\\n');
fprintf(fid, '       & (m$\\cdot$s) & (m$\\cdot$s) & (\\%%) & (m) & (m) & (\\%%) \\\\\n');
fprintf(fid, '\\midrule\n');
for mm = 1:n_methods
    fprintf(fid, '%s & %.2f & %.2f & $%+.1f$\\%% & %.4f & %.4f & $%+.1f$\\%% \\\\\n', ...
        method_names{mm}, rob_table(mm,1), rob_table(mm,2), rob_table(mm,3), ...
        rob_table(mm,4), rob_table(mm,5), rob_table(mm,6));
end
fprintf(fid, '\\bottomrule\n');
fprintf(fid, '\\end{tabular}%%\n');
fprintf(fid, '}\n');
fprintf(fid, '\\end{table}\n');
fclose(fid);
fprintf('  LaTeX table saved to Images/robustness_table.tex\n');

% Save updated workspace
save(fullfile(code_dir, 'run_all_results.mat'), 'AllResults', 'DistResults', 'SensResults', ...
    'method_names', 'Np_list', 'n_runs', 'n_methods', 'rob_table', ...
    't_vec_fine', 'X_ref_fine', 'Ts_fine', 'N_sim_fine', ...
    't_vec_coarse', 'X_ref_coarse', 'Ts_coarse', 'N_sim_coarse', ...
    'Nc_SLMPC', 'Nc_NLPT', 'Nc_IP', 'Nc_SQP', ...
    'U_MIN', 'U_MAX', 'Q', 'R', 'Omega_h', '-v7.3');
fprintf('  Updated results saved.\n');

fprintf('\n===== ALL DONE (including robustness) =====\n');

%% ========================================================================
%                       LOCAL FUNCTIONS
% =========================================================================

function x_ref = get_reference(t, Traj)
    x_ref = zeros(12,1);
    x_ref(1) = Traj.a_pn*t^2 + Traj.b_pn*t + Traj.c_pn;
    x_ref(2) = Traj.a_pe*t^2 + Traj.b_pe*t + Traj.c_pe;
    x_ref(3) = Traj.a_pd*t^2 + Traj.b_pd*t + Traj.c_pd;
end

function x_next = rk4_step(x, u, f_func, Ts)
% Pure MATLAB RK4 integrator step (used by NMPC-SQP instead of CasADi)
    k1 = f_func(x, u);
    k2 = f_func(x + Ts/2*k1, u);
    k3 = f_func(x + Ts/2*k2, u);
    k4 = f_func(x + Ts*k3, u);
    x_next = x + (Ts/6)*(k1 + 2*k2 + 2*k3 + k4);
end

function x_next = simulate_plant(x, u, P, Ts)
    u_fun = @(t) u;
    opts = odeset('RelTol',1e-6,'AbsTol',1e-8);
    [~,X] = ode45(@(t,x) bicopterEOM(t,x,P,u_fun), [0 Ts], x, opts);
    x_next = X(end,:)';
end

function S = compute_metrics(X_log, U_log, X_ref_full, R, Ts, N_sim)
    pos_err_vec = X_log(1:3,:) - X_ref_full(1:3,:);
    pos_err_norm = sqrt(sum(pos_err_vec.^2, 1));
    S.IAE = sum(pos_err_norm) * Ts;
    S.max_dev = max(pos_err_norm);
    S.ctrl_eff = 0;
    for kk = 1:N_sim
        S.ctrl_eff = S.ctrl_eff + U_log(:,kk)' * R * U_log(:,kk) * Ts;
    end
    S.pos_err_norm = pos_err_norm;
end
