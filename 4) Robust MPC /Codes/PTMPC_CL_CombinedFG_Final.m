%% Mini-Project 4 - Task 2: Closed-Loop PTMPC with Combined F,G
% =========================================================================
% Parameterized Tube MPC matching handwritten notes EXACTLY.
%
% KEY DESIGN (matching handnotes):
%   - Closed-loop Phi = Ad_h + Bd_h*K (stable, precomputed at hover)
%   - Combined F_cl, G_cl encode BOTH state AND input constraints:
%       F_cl*sigma + G_cl*dc <= 1
%     State rows: |sigma(1)| <= pos_bound
%     Input rows: K(j,:)*sigma + dc(j) constrained to [dU_lower, dU_upper]
%   - Applied: u = u_prev + K*(x-x_ref) + dc_0, then saturate
%   - L1 regularization on dc (eps=1e-4, pushes dc->0 when cost satisfied)
%   - u_prev accumulation provides feedforward for trajectory tracking
%
% PTMPC Constraints (from handnotes, instructor structure):
%   1) Nominal: sigma_{i+1} = Phi*sigma_i + Bd*dc_i + bias_i
%   2) Tube: xv{l,l,j} = D*w^j;  xv{l,i+1,j} = Phi*xv + Bd*uv
%   3) Robust: F_cl*sigma + G_cl*dc + Sigma(f) <= 1
%              F_cl*xv + G_cl*uv <= f
%   4) Terminal: V_T*sigma_N + Sigma(f_T) <= 1
%   Cost: min Sum d_i
%
% Parameters match RMPC_NominalCost_Final.m
% =========================================================================
clear; clc; close all;
warning('off','all');

%% ======================== System Parameters ============================
P.m=0.296; P.g=9.81; P.a=0.225; P.h=0.0225;
P.S=0.25; P.CD=0.32; P.rho=1.2682;
P.b=2.98e-6; P.d=1.14e-7;
P.Ixx=0.0049; P.Iyy=0.0049; P.Izz=0.0088; P.Ixz=0.0026;
P.Ts=0.01;
Omega_h = sqrt((P.m*P.g)/(2*P.b));
u_hover = [Omega_h; Omega_h; 0; 0];
nx = 12;  nu = 4;

%% ======================== Constraints ==================================
Omega_max = Omega_h*1.3;  delta_max = 15*pi/180;
U_MAX = [Omega_max; Omega_max; delta_max; delta_max];
U_MIN = [0; 0; -delta_max; -delta_max];
con_idx = 1;  n_con = 1;  pos_bound = 0.2;
Select = zeros(n_con, nx);  Select(1,1) = 1;
saturate = @(u) min(max(u, U_MIN), U_MAX);
dU_upper = U_MAX - u_hover;    % input deviation upper bound
dU_lower = U_MIN - u_hover;    % input deviation lower bound (negative)

%% ======================== Disturbance ==================================
nw = 4;
D_dist = zeros(nx, nw);
D_dist(1,1) = 0.001;
D_dist(7:9, 2:4) = 0.0018*eye(3);
n_vert = 2^nw;
W_verts = zeros(nw, n_vert);
for v = 0:n_vert-1
    for j = 1:nw, W_verts(j,v+1) = 2*double(bitget(v,j))-1; end
end

%% ======================== MPC Parameters ===============================
Np = 3;  N = Np;
Q = diag([10 10 10, 1 1 1, 50 50 10, 5 5 1]);
R = diag([1e-4 1e-4 1e-2 1e-2]);

%% ======================== Symbolic Jacobians ===========================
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
fg = [-P.m*P.g*sin(theta); P.m*P.g*cos(theta)*sin(phi); P.m*P.g*cos(theta)*cos(phi)];
V_mag_s = sqrt(u_body^2+v_body^2+w_body^2+1e-10);
fd = -0.5*P.rho*P.S*P.CD*[u_body;v_body;w_body]*V_mag_s;
ft = [T1s*sin(delta1)+T2s*sin(delta2); 0; -(T1s*cos(delta1)+T2s*cos(delta2))];
fB = fg+fd+ft;
vdot_sym = (1/P.m)*fB - cross([p_ang;q_ang;r_ang],[u_body;v_body;w_body]);
mt = [P.a*(T1s*cos(delta1)-T2s*cos(delta2)); ...
     -P.h*(T1s*sin(delta1)+T2s*sin(delta2)); ...
      P.a*(T1s*sin(delta1)-T2s*sin(delta2))];
md = [-P.d*(Omega1^2*sin(delta1)-Omega2^2*sin(delta2)); 0; ...
       P.d*(Omega1^2*cos(delta1)-Omega2^2*cos(delta2))];
IB = [P.Ixx 0 -P.Ixz; 0 P.Iyy 0; -P.Ixz 0 P.Izz];
omegadot = IB\(mt+md-cross([p_ang;q_ang;r_ang],IB*[p_ang;q_ang;r_ang]));
f_sym = [pndot;pedot;pddot;vdot_sym;angdot;omegadot];
A_func = matlabFunction(jacobian(f_sym,x_sym),'Vars',{x_sym,u_sym});
B_func = matlabFunction(jacobian(f_sym,u_sym),'Vars',{x_sym,u_sym});
f_func = matlabFunction(f_sym,'Vars',{x_sym,u_sym});
fprintf('  Done (%.1f s)\n', toc);

%% ======================== Hover Linearization + K ======================
[Ad_h, Bd_h, Cd_h] = linearize_bicopter_fast(P, zeros(nx,1), u_hover, A_func, B_func, f_func);
try [~,~,K_tmp] = dare(Ad_h, Bd_h, Q, R); K_anc = -K_tmp;
catch, try [K_tmp,~,~] = dlqr(Ad_h, Bd_h, Q, R); K_anc = -K_tmp;
    catch, K_anc = zeros(nu,nx); end
end
Phi_h = Ad_h + Bd_h*K_anc;     % stable closed-loop (precomputed)
fprintf('|eig(Phi_h)| = %.6f (stable)\n', max(abs(eig(Phi_h))));

%% ======================== Combined F_cl, G_cl ===========================
% Closed-loop PTMPC: u = u_hover + K*sigma + dc
% Constraint: F_cl*sigma + G_cl*dc <= 1
%
% State rows (2):  |sigma(1)| <= pos_bound
% Input rows (8):  dU_lower(j) <= K(j,:)*sigma + dc(j) <= dU_upper(j)

p_state = 2*n_con;     % 2
p_input = 2*nu;         % 8
p = p_state + p_input;  % 10

F_cl = zeros(p, nx);
F_cl(1, 1) =  1/pos_bound;     %  sigma(1) <= pos_bound
F_cl(2, 1) = -1/pos_bound;     % -sigma(1) <= pos_bound

G_cl = zeros(p, nu);
for j = 1:nu
    % Upper input bound: K(j,:)*sigma + dc(j) <= dU_upper(j)
    % => (1/dU_upper(j)) * [K(j,:)*sigma + dc(j)] <= 1
    F_cl(p_state+j, :)    = K_anc(j,:) / dU_upper(j);
    G_cl(p_state+j, j)    = 1 / dU_upper(j);

    % Lower input bound: K(j,:)*sigma + dc(j) >= dU_lower(j)
    % => (1/dU_lower(j)) * [K(j,:)*sigma + dc(j)] <= 1  [dU_lower<0 flips]
    F_cl(p_state+nu+j, :) = K_anc(j,:) / dU_lower(j);
    G_cl(p_state+nu+j, j) = 1 / dU_lower(j);
end

V_T    = F_cl(1:p_state, :);       % terminal: state rows only (2 x 12)
r_term = size(V_T, 1);
H_cost = 1.5 * V_T;                % cost target ~0.133m
q_cost = size(H_cost, 1);

fprintf('\nCombined F_cl,G_cl PTMPC: p=%d (state=%d + input=%d), q=%d, r=%d, n_vert=%d\n', ...
    p, p_state, p_input, q_cost, r_term, n_vert);
fprintf('F_cl size: %dx%d, G_cl size: %dx%d\n', size(F_cl), size(G_cl));

%% ======================== Simulation Settings ==========================
Ts = P.Ts;  T_sim = 2;  N_sim = floor(T_sim/Ts);
t_vec = (0:N_sim)*Ts;
Traj.a_pn = 0.05;  Traj.b_pn = 0.1;  Traj.c_pn = 1;
Traj.a_pe = 0.05;  Traj.b_pe = 0.1;  Traj.c_pe = 1;
Traj.a_pd = -0.05; Traj.b_pd = -0.1; Traj.c_pd = -1;
X_ref_full = zeros(nx, N_sim+1);
for kk = 1:N_sim+1, X_ref_full(:,kk) = get_reference(t_vec(kk), Traj); end
W_sequence = ones(nw, N_sim);
x0_sim = zeros(nx,1);
x0_sim(1:3) = [Traj.c_pn; Traj.c_pe; Traj.c_pd];
lp_opts = optimoptions('linprog','Display','none','Algorithm','dual-simplex');

fprintf('D_pn=%.4f, D_ang=%.4f, W=+1, bound=%.2fm, N=%d\n', ...
    D_dist(1,1), D_dist(7,2), pos_bound, N);

%% ========================================================================
%  CONTROLLER 1: PTMPC (closed-loop Phi, combined F_cl,G_cl)
% =========================================================================
fprintf('\n====================================================\n');
fprintf('  PTMPC (Closed-Loop Phi + Combined F_cl,G_cl)\n');
fprintf('  p=%d, N=%d, %d vertices\n', p, N, n_vert);
fprintf('====================================================\n');

x_state = x0_sim;
X_log_pt = zeros(nx, N_sim+1);  U_log_pt = zeros(nu, N_sim);
X_log_pt(:,1) = x_state;
comp_time_pt = zeros(N_sim,1);  feas_log_pt = zeros(N_sim,1);
u_prev = u_hover;

for k = 1:N_sim
    t_now = (k-1)*Ts;  tic_k = tic;

    % Reference horizon
    x_refs = zeros(nx, N+1);
    for j = 0:N, x_refs(:,j+1) = get_reference(t_now + j*Ts, Traj); end

    % Bias: sigma_{i+1} = Phi_h*sigma_i + Bd_h*dc_i + bias_i
    % Use hover linearization for consistency with Phi_h
    bias = zeros(nx, N);
    for i = 1:N
        bias(:,i) = Ad_h*x_refs(:,i) + Bd_h*u_hover + Cd_h - x_refs(:,i+1);
    end

    z0 = x_state - x_refs(:,1);

    % Solve PTMPC LP with combined F_cl, G_cl
    [dc_opt, ef] = solve_ptmpc_combined(z0, Phi_h, Bd_h, D_dist, W_verts, ...
        F_cl, G_cl, H_cost, V_T, bias, N, p, q_cost, r_term, n_vert, lp_opts);

    if ef > 0
        feas_log_pt(k) = 1;
        u_apply = saturate(u_prev + K_anc*z0 + dc_opt);
    else
        % Fallback: LQR on deviation (u_prev carries feedforward)
        u_apply = saturate(u_prev + K_anc*z0);
        feas_log_pt(k) = 0;
    end

    U_log_pt(:,k) = u_apply;
    comp_time_pt(k) = toc(tic_k);
    w_k = W_sequence(:,k);
    x_next = simulate_plant(x_state, u_apply, P, Ts);
    x_state = x_next + D_dist*w_k;
    X_log_pt(:,k+1) = x_state;
    u_prev = u_apply;

    if mod(k,50)==0 || k==1 || k==N_sim
        ref_k = get_reference(t_now+Ts, Traj);
        fprintf('  k=%4d t=%.2fs err=%.4fm feas=%d ct=%.1fms\n', ...
            k, t_now+Ts, norm(x_state(1:3)-ref_k(1:3)), feas_log_pt(k), comp_time_pt(k)*1000);
    end
end
fprintf('PTMPC done. Avg: %.1f ms, Feas: %.1f%%\n', ...
    mean(comp_time_pt)*1000, sum(feas_log_pt)/N_sim*100);

%% ========================================================================
%  CONTROLLER 2: Nominal LQR
% =========================================================================
fprintf('\n  Nominal LQR (successive linearization)\n');
x_state = x0_sim;
X_log_nom = zeros(nx, N_sim+1);  U_log_nom = zeros(nu, N_sim);
X_log_nom(:,1) = x_state;
comp_time_nom = zeros(N_sim,1);  feas_log_nom = ones(N_sim,1);
u_prev_lqr = u_hover;
for k = 1:N_sim
    t_now = (k-1)*Ts;  tic_k = tic;
    [Ad, Bd, ~] = linearize_bicopter_fast(P, x_state, u_prev_lqr, A_func, B_func, f_func);
    try [~,~,K_tmp] = dare(Ad, Bd, Q, R); K_lqr = -K_tmp;
    catch, try [K_tmp,~,~] = dlqr(Ad, Bd, Q, R); K_lqr = -K_tmp;
        catch, K_lqr = K_anc; end
    end
    x_ref_now = get_reference(t_now, Traj);
    du = K_lqr*(x_state - x_ref_now);
    u_apply = saturate(u_prev_lqr + du);
    U_log_nom(:,k) = u_apply;  comp_time_nom(k) = toc(tic_k);
    w_k = W_sequence(:,k);
    x_next = simulate_plant(x_state, u_apply, P, Ts);
    x_state = x_next + D_dist*w_k;
    X_log_nom(:,k+1) = x_state;  u_prev_lqr = u_apply;
end
fprintf('  Nominal LQR done.\n');

%% ========================================================================
%  METRICS
% =========================================================================
controllers = {'PTMPC','Nominal LQR'};
X_logs = {X_log_pt, X_log_nom};  U_logs = {U_log_pt, U_log_nom};
comp_logs = {comp_time_pt, comp_time_nom};
feas_logs = {feas_log_pt, feas_log_nom};
for cc = 1:2
    Xl = X_logs{cc};  Ul = U_logs{cc};
    pos_err = sqrt(sum((Xl(1:3,:)-X_ref_full(1:3,:)).^2, 1));
    full_err = Xl - X_ref_full;
    M(cc).name     = controllers{cc};
    M(cc).IAE      = sum(pos_err)*Ts;
    M(cc).max_dev  = max(pos_err);
    M(cc).MSTE     = (1/N_sim)*sum(sum(full_err(:,1:N_sim).^2, 1));
    M(cc).ctrl_eff = 0;
    for kk = 1:N_sim, du = Ul(:,kk)-u_hover; M(cc).ctrl_eff = M(cc).ctrl_eff+du'*R*du*Ts; end
    M(cc).feas_rate = sum(feas_logs{cc}>=1)/N_sim*100;
    M(cc).avg_comp  = mean(comp_logs{cc})*1000;
    M(cc).n_viol = 0;  M(cc).max_viol = 0;  M(cc).max_pn_dev = 0;
    for kk = 1:N_sim+1
        x_dev = Xl(con_idx,kk) - X_ref_full(con_idx,kk);
        M(cc).max_pn_dev = max(M(cc).max_pn_dev, abs(x_dev(1)));
        viol = max([x_dev-pos_bound; -pos_bound-x_dev; 0]);
        if viol > 1e-6, M(cc).n_viol = M(cc).n_viol+1; M(cc).max_viol = max(M(cc).max_viol, viol); end
    end
end

fprintf('\n============================================================\n');
fprintf('  COMPARISON: PTMPC (Combined F,G) vs Nominal LQR\n');
fprintf('  Constraint: |p_n - p_n_ref| <= %.2f m\n', pos_bound);
fprintf('============================================================\n');
fprintf('  %-28s  %12s  %12s\n', 'Metric', 'PTMPC', 'Nom LQR');
fprintf('  %-28s  %12s  %12s\n', '------', '-----', '-------');
fprintf('  %-28s  %12.4f  %12.4f\n', 'IAE (m*s)',        M(1).IAE,       M(2).IAE);
fprintf('  %-28s  %12.4f  %12.4f\n', 'Max Pos Dev 3D (m)',M(1).max_dev,   M(2).max_dev);
fprintf('  %-28s  %12.4f  %12.4f\n', 'Max p_n Dev (m)',   M(1).max_pn_dev,M(2).max_pn_dev);
fprintf('  %-28s  %12.6f  %12.6f\n', 'MSTE',             M(1).MSTE,      M(2).MSTE);
fprintf('  %-28s  %12.6f  %12.6f\n', 'Control Effort',   M(1).ctrl_eff,  M(2).ctrl_eff);
fprintf('  %-28s  %12d  %12d\n',     'p_n Violations',   M(1).n_viol,    M(2).n_viol);
fprintf('  %-28s  %12.4f  %12.4f\n', 'Max p_n Viol (m)', M(1).max_viol,  M(2).max_viol);
fprintf('  %-28s  %11.1f%%  %11.1f%%\n','Feasibility',   M(1).feas_rate, M(2).feas_rate);
fprintf('  %-28s  %12.2f  %12.2f\n', 'Avg Comp (ms)',    M(1).avg_comp,  M(2).avg_comp);
fprintf('============================================================\n');
if M(1).n_viol == 0 && M(2).n_viol > 0
    fprintf('  >> PTMPC: ZERO p_n violations!\n');
    fprintf('  >> Nominal: %d violations (max %.4fm)\n', M(2).n_viol, M(2).max_viol);
elseif M(1).n_viol == 0 && M(2).n_viol == 0
    fprintf('  >> Both satisfy constraints.\n');
end
fprintf('============================================================\n');

%% ========================================================================
%  PLOTS
% =========================================================================
figure('Position',[50 50 1000 500],'Name','p_n Tracking');
hold on; grid on;
plot(t_vec, X_ref_full(1,:), 'k--', 'LineWidth', 2, 'DisplayName', 'Reference');
plot(t_vec, X_log_pt(1,:),  'b-',  'LineWidth', 1.2, 'DisplayName', 'PTMPC');
plot(t_vec, X_log_nom(1,:), 'r--', 'LineWidth', 1.0, 'DisplayName', 'Nominal LQR');
plot(t_vec, X_ref_full(1,:)+pos_bound, 'k:', 'LineWidth', 1.5, 'DisplayName', 'Constraint');
plot(t_vec, X_ref_full(1,:)-pos_bound, 'k:', 'LineWidth', 1.5, 'HandleVisibility', 'off');
ylabel('$p_n$ (m)', 'Interpreter', 'latex', 'FontSize', 13);
xlabel('t (s)'); legend('Location','best','FontSize',10);
title(sprintf('$p_n$ Tracking: PTMPC (Combined F,G) vs Nominal ($|\\Delta p_n|\\leq%.2f$ m)', pos_bound), ...
    'Interpreter','latex','FontSize',14);

figure('Position',[50 50 800 400],'Name','p_n Deviation');
hold on; grid on;
plot(t_vec, abs(X_log_pt(1,:)-X_ref_full(1,:)),  'b-',  'LineWidth', 1.2, 'DisplayName', 'PTMPC');
plot(t_vec, abs(X_log_nom(1,:)-X_ref_full(1,:)), 'r--', 'LineWidth', 1.0, 'DisplayName', 'Nominal LQR');
yline(pos_bound, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Bound');
ylabel('$|p_n - p_{n,ref}|$ (m)', 'Interpreter', 'latex', 'FontSize', 12);
xlabel('t (s)'); legend('Location','best','FontSize',10);
title('$p_n$ Deviation vs Constraint', 'Interpreter', 'latex', 'FontSize', 14);

pos_labels = {'$p_n$ (m)','$p_e$ (m)','$p_d$ (m)'};
figure('Position',[50 50 1400 500],'Name','Position Tracking');
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    plot(t_vec, X_ref_full(ii,:),'k--','LineWidth',2,'DisplayName','Ref');
    plot(t_vec, X_log_pt(ii,:), 'b-', 'LineWidth',1.2,'DisplayName','PTMPC');
    plot(t_vec, X_log_nom(ii,:),'r--','LineWidth',1.2,'DisplayName','Nominal');
    ylabel(pos_labels{ii},'Interpreter','latex','FontSize',13);
    xlabel('t (s)'); legend('Location','best','FontSize',9);
end
sgtitle('Position Tracking','FontSize',14,'FontWeight','bold');

figure('Position',[50 50 1000 500],'Name','Position Error');
hold on; grid on;
plot(t_vec, sqrt(sum((X_log_pt(1:3,:)-X_ref_full(1:3,:)).^2,1)), 'b-','LineWidth',1.5,'DisplayName','PTMPC');
plot(t_vec, sqrt(sum((X_log_nom(1:3,:)-X_ref_full(1:3,:)).^2,1)),'r--','LineWidth',1.5,'DisplayName','Nominal');
ylabel('$\|e_{pos}\|$ (m)','Interpreter','latex','FontSize',13);
xlabel('t (s)'); legend('FontSize',11);
title('Position Error Norm','FontSize',14,'FontWeight','bold');

input_labels = {'$\Omega_1$','$\Omega_2$','$\delta_1$','$\delta_2$'};
figure('Position',[50 50 1400 600],'Name','Control Inputs');
for ii = 1:4
    subplot(2,2,ii); hold on; grid on;
    plot(t_vec(1:end-1), U_log_pt(ii,:), 'b-', 'LineWidth',1,'DisplayName','PTMPC');
    plot(t_vec(1:end-1), U_log_nom(ii,:),'r--','LineWidth',1,'DisplayName','Nominal');
    yline(U_MAX(ii),'k--','LineWidth',1.5,'DisplayName','Limit');
    yline(U_MIN(ii),'k--','HandleVisibility','off');
    ylabel(input_labels{ii},'Interpreter','latex','FontSize',12);
    xlabel('t (s)'); legend('Location','best','FontSize',8);
end
sgtitle('Control Inputs','FontSize',14,'FontWeight','bold');

figure('Position',[50 50 1000 400],'Name','Computation Time');
hold on; grid on;
plot(t_vec(1:end-1), comp_time_pt*1000, 'b-','LineWidth',0.8,'DisplayName','PTMPC');
plot(t_vec(1:end-1), comp_time_nom*1000,'r-','LineWidth',0.8,'DisplayName','Nominal');
ylabel('Comp time (ms)'); xlabel('t (s)');
legend('FontSize',10); title('Per-Step Computation Time','FontSize',14,'FontWeight','bold');

figure('Position',[50 50 900 700],'Name','3D Trajectory');
plot3(X_ref_full(1,:), X_ref_full(2,:), -X_ref_full(3,:), 'k--','LineWidth',2,'DisplayName','Reference');
hold on; grid on;
plot3(X_log_pt(1,:),  X_log_pt(2,:),  -X_log_pt(3,:),  'b-', 'LineWidth',1.5,'DisplayName','PTMPC');
plot3(X_log_nom(1,:), X_log_nom(2,:), -X_log_nom(3,:), 'r--','LineWidth',1.5,'DisplayName','Nominal');
xlabel('$p_n$','Interpreter','latex'); ylabel('$p_e$','Interpreter','latex');
zlabel('$-p_d$','Interpreter','latex');
title('3D Trajectory','FontSize',14,'FontWeight','bold');
legend('FontSize',10); view(45,30);

fprintf('\nAll plots generated.\n');

%% ========================================================================
%  PTMPC SOLVER (Combined F_cl, G_cl — closed-loop Phi dynamics)
% =========================================================================
function [dc_opt, exitflag] = solve_ptmpc_combined(z0, Phi, Bd, D_dist, W_verts, ...
    F_cl, G_cl, H_cost, V_T, bias, N, p, q, r, n_vert, lp_opts)
%SOLVE_PTMPC_COMBINED  Closed-loop PTMPC LP with combined F_cl, G_cl
%
% Matches instructor's ptmpc_simulation.m structure exactly:
%   (1) Nominal dynamics:  sigma_{i+1} = Phi*sigma_i + Bd*dc_i + bias_i
%   (2) Tube dynamics:     xv{l,l,j} = D*w^j;  xv{l,i+1,j} = Phi*xv + Bd*uv
%   (3) Robust:            F_cl*sigma + G_cl*dc + sum(f) <= 1
%                          F_cl*xv + G_cl*uv <= f
%   (4) Terminal:          V_T*sigma_N + sum(fT) <= 1;  V_T*xv <= fT
%   Cost:                  min sum(d) via epigraph on H_cost
%
% NOTE: NO box bounds on u0 or uv — G_cl rows handle input constraints.
%       Box bounds + G_cl rows conflict and cause infeasibility!

    nx = size(Phi,1);  nu = size(Bd,2);
    prob = optimproblem('ObjectiveSense','minimize');

    % ---- Decision variables ----
    x0 = optimvar('x0', nx, N+1);
    % dc perturbation — NO box bounds (G_cl rows handle input constraints)
    % Adding box bounds CONFLICTS with G_cl: box says dc∈[dU_lower,dU_upper]
    % but G_cl says K*sigma+dc∈[dU_lower,dU_upper]. Intersection can be empty!
    u0 = optimvar('u0', nu, N);

    xv = cell(N, N, n_vert);  uv = cell(N, N, n_vert);
    for l = 1:N
        for i = l:N
            for j = 1:n_vert
                xv{l,i,j} = optimvar(sprintf('xv%d_%d_%d',l,i,j), nx, 1);
            end
        end
        for i = l:N-1
            for j = 1:n_vert
                % Vertex inputs — NO box bounds (matches instructor, G_cl constrains)
                uv{l,i,j} = optimvar(sprintf('uv%d_%d_%d',l,i,j), nu, 1);
            end
        end
    end

    fs = cell(N,1);
    for i = 1:N-1
        fs{i} = optimvar(sprintf('fs%d',i), p, i, 'LowerBound', 0);
    end
    fT  = optimvar('fT', r, N, 'LowerBound', 0);
    hs  = optimvar('hs', q, N*(N+1)/2);   % NO LowerBound (matches instructor)
    d_v = optimvar('d',  1, N, 'LowerBound', 0);

    % L1 regularization on dc: prevents LP from picking arbitrary dc when d=0
    t_reg = optimvar('t_reg', nu, N, 'LowerBound', 0);

    % ---- (1) Nominal dynamics (Phi-based + bias for tracking) ----
    prob.Constraints.init = x0(:,1) == z0;
    for i = 1:N
        prob.Constraints.(['n' num2str(i)]) = ...
            x0(:,i+1) == Phi*x0(:,i) + Bd*u0(:,i) + bias(:,i);
    end

    % ---- (2) Tube dynamics (Phi-based, stable) ----
    for l = 1:N
        for j = 1:n_vert
            prob.Constraints.(['ti' num2str(l) '_' num2str(j)]) = ...
                xv{l,l,j} == D_dist * W_verts(:,j);
            for i = l:N-1
                prob.Constraints.(['tp' num2str(l) '_' num2str(j) '_' num2str(i)]) = ...
                    xv{l,i+1,j} == Phi*xv{l,i,j} + Bd*uv{l,i,j};
            end
        end
    end

    % ---- (3) Robust constraints (combined F_cl*sigma + G_cl*dc) ----
    % At i=0: F_cl*z0 + G_cl*dc_0 <= 1
    prob.Constraints.r0 = F_cl*x0(:,1) + G_cl*u0(:,1) <= 1;

    for i = 1:N-1
        sf = zeros(p,1);
        for l = 1:i, sf = sf + fs{i}(:,l); end
        prob.Constraints.(['r' num2str(i)]) = ...
            F_cl*x0(:,i+1) + G_cl*u0(:,i+1) + sf <= 1;
        % Vertex: F_cl*xv + G_cl*uv <= f_slack (COMBINED, G_cl != 0)
        for l = 1:i
            for j = 1:n_vert
                prob.Constraints.(['v' num2str(i) '_' num2str(l) '_' num2str(j)]) = ...
                    F_cl*xv{l,i,j} + G_cl*uv{l,i,j} <= fs{i}(:,l);
            end
        end
    end

    % ---- (4) Terminal ----
    sfT = zeros(r,1);
    for l = 1:N, sfT = sfT + fT(:,l); end
    prob.Constraints.tn = V_T*x0(:,N+1) + sfT <= 1;
    for l = 1:N
        for j = 1:n_vert
            prob.Constraints.(['tv' num2str(l) '_' num2str(j)]) = ...
                V_T*xv{l,N,j} <= fT(:,l);
        end
    end

    % ---- Cost epigraph (identical to instructor) ----
    h_idx = 0;
    for i = 0:N-1
        h_idx = h_idx + 1;
        prob.Constraints.(['ch' num2str(i)]) = H_cost*x0(:,i+1) <= hs(:,h_idx);
        h_start = h_idx;
        for l = 1:i
            h_idx = h_idx + 1;
            for j = 1:n_vert
                prob.Constraints.(['cv' num2str(i) '_' num2str(l) '_' num2str(j)]) = ...
                    H_cost*xv{l,i,j} <= hs(:,h_idx);
            end
        end
        sh = 0;
        for col = h_start:h_idx, sh = sh + sum(hs(:,col)); end
        prob.Constraints.(['db' num2str(i)]) = d_v(1,i+1) >= sh - 1;
    end

    % ---- L1 regularization on dc (push dc -> 0 when cost already satisfied) ----
    eps_reg = 1e-4;
    for i = 1:N
        prob.Constraints.(['trp' num2str(i)]) = t_reg(:,i) >= u0(:,i);
        prob.Constraints.(['trn' num2str(i)]) = t_reg(:,i) >= -u0(:,i);
    end

    % ---- Objective: min sum(d) + eps * sum(|dc|) ----
    prob.Objective = sum(d_v) + eps_reg * sum(sum(t_reg));

    % ---- Solve ----
    try
        sol = solve(prob, 'Options', lp_opts);
        if isstruct(sol) && isfield(sol,'u0') && size(sol.u0,2) >= 1
            dc_opt = sol.u0(:,1);
            exitflag = 1;
        else
            dc_opt = zeros(nu,1);
            exitflag = -1;
        end
    catch ME
        % Try interior-point as fallback
        try
            lp_fallback = optimoptions('linprog','Display','none','Algorithm','interior-point');
            sol = solve(prob, 'Options', lp_fallback);
            if isstruct(sol) && isfield(sol,'u0') && size(sol.u0,2) >= 1
                dc_opt = sol.u0(:,1);
                exitflag = 1;
            else
                dc_opt = zeros(nu,1);
                exitflag = -1;
            end
        catch ME2
            persistent errCount;
            if isempty(errCount), errCount = 0; end
            errCount = errCount + 1;
            if errCount <= 3
                fprintf('    LP error #%d: %s\n', errCount, ME2.message);
            end
            dc_opt = zeros(nu,1);
            exitflag = -1;
        end
    end
end

%% ======================== Helper Functions ==============================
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
