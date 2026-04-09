%% Mini-Project 3 - Part 2.3: Nonlinear MPC using Interior-Point Method
% =========================================================================
% CasADi + IPOPT implementation — Multiple-shooting (direct transcription)
%
%   Decision variables: z = [x_1; ...; x_Np; u_0; ...; u_{Nc-1}]
%
%   min_{x,u}  sum_{i=1}^{Np} ell(x_i, u_i) + terminal(x_Np)
%
%   s.t.  x_{i+1} = F_RK4(x_i, u_i),  i = 0,...,Np-1   (equality)
%         u_min <= u_i <= u_max                           (input bounds)
%         u_i = u_{Nc-1},  i=Nc,...,Np-1                  (input hold)
%
% Stage cost: ell(x,u) = (x-xref)'Q(x-xref) + (u-uss)'R(u-uss)
% Terminal:   ell_f(x) = (x-xref)'Qf(x-xref)
%
% Plant simulation: ode45 with bicopterEOM (high-fidelity).
% Prediction model: CasADi RK4 integrator with IPOPT NLP solver.
%
% Runs for multiple prediction horizons: Np = [2, 10, 20, 30, 50]
% Nc = 5 fixed.
%
% Uses external: bicopterEOM.m
% =========================================================================

clear; clc; close all;
warning('off', 'all');

%% ======================== Add CasADi to path =============================
casadi_path = fullfile(fileparts(mfilename('fullpath')), '..', 'casadi');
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
P.Ts  = 0.1;

%% ======================= Hover / Dimensions ============================
Omega_h = sqrt((P.m * P.g) / (2 * P.b));
u_hover = [Omega_h; Omega_h; 0; 0];
nx = 12;  nu = 4;

%% ======================== Constraints ==================================
Omega_min = 0;           Omega_max = Omega_h * 1.3;
delta_max = 15*pi/180;   delta_min = -delta_max;
U_MAX = [Omega_max; Omega_max;  delta_max;  delta_max];
U_MIN = [Omega_min; Omega_min;  delta_min;  delta_min];

%% ====================== Simulation Settings ============================
Ts = P.Ts;  T_sim = 40;  N_sim = floor(T_sim/Ts);
t_vec = (0:N_sim)*Ts;

%% =================== Trajectory ========================================
Traj.a_pn = 0.05;  Traj.b_pn = 0.1;  Traj.c_pn = 1;
Traj.a_pe = 0.05;  Traj.b_pe = 0.1;  Traj.c_pe = 1;
Traj.a_pd = -0.05; Traj.b_pd = -0.1; Traj.c_pd = -1;

%% ======================== MPC Parameters ===============================
Np_list = [2, 10, 20, 30, 50];
Nc = 5;

Q = diag([10 10 10,  1 1 1,  50 50 10,  5 5 1]);
R = diag([1e-4 1e-4 1e-2 1e-2]);
Q_terminal = Q;

%% ========================================================================
%              BUILD CASADI DYNAMICS MODEL
% =========================================================================
fprintf('Building CasADi dynamics model...\n'); tic;

% Symbolic states and inputs
x_cas = MX.sym('x', nx);
u_cas = MX.sym('u', nu);

% Unpack states
pn_c    = x_cas(1);  pe_c    = x_cas(2);  pd_c    = x_cas(3);
u_b     = x_cas(4);  v_b     = x_cas(5);  w_b     = x_cas(6);
phi_c   = x_cas(7);  theta_c = x_cas(8);  psi_c   = x_cas(9);
p_c     = x_cas(10); q_c     = x_cas(11); r_c     = x_cas(12);

% Unpack inputs
Om1 = u_cas(1);  Om2 = u_cas(2);  d1 = u_cas(3);  d2 = u_cas(4);

% Thrust
T1_c = P.b * Om1^2;
T2_c = P.b * Om2^2;

% Position kinematics
pndot_c = cos(theta_c)*cos(psi_c)*u_b ...
        + (sin(phi_c)*sin(theta_c)*cos(psi_c) - cos(phi_c)*sin(psi_c))*v_b ...
        + (cos(phi_c)*sin(theta_c)*cos(psi_c) + sin(phi_c)*sin(psi_c))*w_b;
pedot_c = cos(theta_c)*sin(psi_c)*u_b ...
        + (sin(phi_c)*sin(theta_c)*sin(psi_c) + cos(phi_c)*cos(psi_c))*v_b ...
        + (cos(phi_c)*sin(theta_c)*sin(psi_c) - sin(phi_c)*cos(psi_c))*w_b;
pddot_c = -sin(theta_c)*u_b + sin(phi_c)*cos(theta_c)*v_b + cos(phi_c)*cos(theta_c)*w_b;

% Euler kinematics
E_mat = [1, sin(phi_c)*tan(theta_c), cos(phi_c)*tan(theta_c);
         0, cos(phi_c),             -sin(phi_c);
         0, sin(phi_c)/cos(theta_c), cos(phi_c)/cos(theta_c)];
ang_c = E_mat * [p_c; q_c; r_c];

% Forces (body frame)
fg_c = [-P.m*P.g*sin(theta_c); P.m*P.g*cos(theta_c)*sin(phi_c); P.m*P.g*cos(theta_c)*cos(phi_c)];
V_mag = sqrt(u_b^2 + v_b^2 + w_b^2 + 1e-10);
fd_c = -0.5*P.rho*P.S*P.CD*[u_b; v_b; w_b]*V_mag;
ft_c = [T1_c*sin(d1) + T2_c*sin(d2); 0; -(T1_c*cos(d1) + T2_c*cos(d2))];
fB_c = fg_c + fd_c + ft_c;
vdot_c = (1/P.m)*fB_c - cross([p_c; q_c; r_c], [u_b; v_b; w_b]);

% Moments
mt_c = [P.a*(T1_c*cos(d1) - T2_c*cos(d2));
       -P.h*(T1_c*sin(d1) + T2_c*sin(d2));
        P.a*(T1_c*sin(d1) - T2_c*sin(d2))];
md_c = [-P.d*(Om1^2*sin(d1) - Om2^2*sin(d2));
         0;
         P.d*(Om1^2*cos(d1) - Om2^2*cos(d2))];
IB_c = [P.Ixx, 0, -P.Ixz; 0, P.Iyy, 0; -P.Ixz, 0, P.Izz];
omegadot_c = IB_c \ (mt_c + md_c - cross([p_c; q_c; r_c], IB_c*[p_c; q_c; r_c]));

% Full dynamics xdot = f(x,u)
f_expr = [pndot_c; pedot_c; pddot_c; vdot_c; ang_c; omegadot_c];
f_casadi = Function('f', {x_cas, u_cas}, {f_expr});

% RK4 integrator step
k1 = f_casadi(x_cas, u_cas);
k2 = f_casadi(x_cas + Ts/2*k1, u_cas);
k3 = f_casadi(x_cas + Ts/2*k2, u_cas);
k4 = f_casadi(x_cas + Ts*k3, u_cas);
x_next_rk4 = x_cas + (Ts/6)*(k1 + 2*k2 + 2*k3 + k4);
F_rk4 = Function('F_rk4', {x_cas, u_cas}, {x_next_rk4});

fprintf('  Done (%.1f s)\n', toc);

%% ========================================================================
%                    REFERENCE (computed once)
% =========================================================================
X_ref_full = zeros(nx, N_sim+1);
for kk = 1:N_sim+1, X_ref_full(:,kk) = get_reference(t_vec(kk), Traj); end

%% ========================================================================
%                    STORAGE FOR ALL HORIZONS
% =========================================================================
n_runs = length(Np_list);
Results = struct();

%% ========================================================================
%                    LOOP OVER PREDICTION HORIZONS
% =========================================================================
for run_idx = 1:n_runs
    Np = Np_list(run_idx);
    Nc_use = min(Nc, Np);

    fprintf('\n====================================================\n');
    fprintf('  NMPC-IP (CasADi+IPOPT): Np = %d, Nc = %d\n', Np, Nc_use);
    fprintf('====================================================\n');
    fprintf('  Building NLP...\n'); tic_build = tic;

    % =================================================================
    % BUILD NLP (parametric in x0 and X_ref)
    % Standard CasADi pattern: individual decision variables per step
    % =================================================================
    % Parameters: current state x0 + reference for each prediction step
    p_x0  = MX.sym('p_x0', nx);

    % Create individual decision variable symbols (standard CasADi pattern)
    X_vars = {};  % cell array of MX symbols for states x_1..x_Np
    U_vars = {};  % cell array of MX symbols for inputs u_0..u_{Nc-1}
    P_ref  = {};  % cell array of MX symbols for reference parameters

    for i = 1:Np
        X_vars{i} = MX.sym(['X_' num2str(i)], nx);
        P_ref{i}  = MX.sym(['ref_' num2str(i)], nx);
    end
    for j = 1:Nc_use
        U_vars{j} = MX.sym(['U_' num2str(j)], nu);
    end

    % Pack decision variables: [X_1; X_2; ...; X_Np; U_1; ...; U_Nc]
    w_list = [X_vars, U_vars];
    w_vec = vertcat(w_list{:});

    % Bounds
    lbw = [repmat(-inf(nx,1), Np, 1); repmat(U_MIN, Nc_use, 1)];
    ubw = [repmat( inf(nx,1), Np, 1); repmat(U_MAX, Nc_use, 1)];

    % Parameter vector: [x0; ref_1; ref_2; ...; ref_Np]
    p_list = [{p_x0}, P_ref];
    p_vec = vertcat(p_list{:});

    % ---- Objective ----
    J_nlp = 0;
    for i = 1:Np
        e_i = X_vars{i} - P_ref{i};
        if i < Np
            J_nlp = J_nlp + e_i' * Q * e_i;
        else
            J_nlp = J_nlp + e_i' * (Q + Q_terminal) * e_i;
        end
    end
    for j = 1:Nc_use
        du = U_vars{j} - u_hover;
        J_nlp = J_nlp + du' * R * du;
    end

    % ---- Equality constraints: dynamics gaps ----
    g_list = {};
    for i = 0:Np-1
        % State at step i
        if i == 0
            xi = p_x0;
        else
            xi = X_vars{i};
        end

        % Input at step i (with hold after Nc)
        u_idx = min(i+1, Nc_use);
        ui = U_vars{u_idx};

        % RK4 prediction
        x_pred = F_rk4(xi, ui);

        % Gap: X_{i+1} - F(X_i, U_i) = 0
        g_list{end+1} = X_vars{i+1} - x_pred;
    end

    g_vec = vertcat(g_list{:});
    n_g = Np * nx;
    lbg = zeros(n_g, 1);
    ubg = zeros(n_g, 1);

    % Create NLP struct
    nlp = struct('x', w_vec, 'f', J_nlp, 'g', g_vec, 'p', p_vec);

    % IPOPT options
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
    fprintf('  NLP built in %.1f s\n', toc(tic_build));

    % =================================================================
    % SIMULATION LOOP
    % =================================================================
    x0_init = zeros(nx,1);
    x0_init(1:3) = [Traj.c_pn; Traj.c_pe; Traj.c_pd];
    x_state = x0_init;

    X_log = zeros(nx, N_sim+1);  U_log = zeros(nu, N_sim);
    X_log(:,1) = x_state;        comp_time = zeros(N_sim,1);

    % Size of decision variable vector
    n_w = Np*nx + Nc_use*nu;

    % Warm start: propagate from x0 with hover
    z_warm = zeros(n_w, 1);
    x_prop = x_state;
    for i = 1:Np
        x_prop = full(F_rk4(x_prop, u_hover));
        z_warm((i-1)*nx+1 : i*nx) = x_prop;
    end
    for j = 1:Nc_use
        z_warm(Np*nx + (j-1)*nu+1 : Np*nx + j*nu) = u_hover;
    end

    lam_g_warm = zeros(n_g, 1);
    lam_x_warm = zeros(n_w, 1);

    for k = 1:N_sim
        t_now = (k-1)*Ts;
        tic_k = tic;

        % Reference over horizon
        ref_vec = zeros(nx*Np, 1);
        for j = 1:Np
            ref_vec((j-1)*nx+1 : j*nx) = get_reference(t_now + j*Ts, Traj);
        end

        % Parameter vector: [x0; ref_1; ...; ref_Np]
        p_val = [x_state; ref_vec];

        % Solve NLP
        sol = solver('x0', z_warm, 'lbx', lbw, 'ubx', ubw, ...
                      'lbg', lbg, 'ubg', ubg, 'p', p_val, ...
                      'lam_g0', lam_g_warm, 'lam_x0', lam_x_warm);

        z_opt = full(sol.x);
        solver_stats = solver.stats();
        success = solver_stats.success;

        if ~success
            fprintf('  [!] IPOPT fail k=%d t=%.1f status=%s\n', k, t_now, solver_stats.return_status);
        end

        % Extract first input: U_1 starts at index Np*nx + 1
        u_apply = z_opt(Np*nx + 1 : Np*nx + nu);
        U_log(:,k) = u_apply;
        comp_time(k) = toc(tic_k);

        % Propagate plant with ode45 (high-fidelity)
        x_state = simulate_plant(x_state, u_apply, P, Ts);
        X_log(:,k+1) = x_state;

        % Warm start: shift solution
        z_new = zeros(n_w, 1);
        % Shift states: X_2 -> X_1, ..., X_Np -> X_{Np-1}, propagate last
        for i = 1:Np-1
            z_new((i-1)*nx+1 : i*nx) = z_opt(i*nx+1 : (i+1)*nx);
        end
        x_last = z_opt((Np-1)*nx+1 : Np*nx);
        u_last = z_opt(Np*nx + (Nc_use-1)*nu+1 : Np*nx + Nc_use*nu);
        z_new((Np-1)*nx+1 : Np*nx) = full(F_rk4(x_last, u_last));
        % Shift inputs: U_2 -> U_1, ..., repeat last
        for j = 1:Nc_use-1
            z_new(Np*nx + (j-1)*nu+1 : Np*nx + j*nu) = z_opt(Np*nx + j*nu+1 : Np*nx + (j+1)*nu);
        end
        z_new(Np*nx + (Nc_use-1)*nu+1 : end) = z_opt(Np*nx + (Nc_use-1)*nu+1 : Np*nx + Nc_use*nu);
        z_warm = z_new;

        % Shift multipliers
        lam_g_opt = full(sol.lam_g);
        lam_g_new = zeros(n_g, 1);
        for i = 1:Np-1
            lam_g_new((i-1)*nx+1 : i*nx) = lam_g_opt(i*nx+1 : (i+1)*nx);
        end
        lam_g_warm = lam_g_new;
        lam_x_warm = full(sol.lam_x);

        if mod(k,200)==0 || k==1
            ref_k = get_reference(t_now+Ts, Traj);
            fprintf('  k=%4d/%d t=%5.1fs pos_err=%.4fm comp=%.3fs ok=%d\n', ...
                k, N_sim, t_now+Ts, norm(x_state(1:3)-ref_k(1:3)), comp_time(k), success);
        end
    end

    % Metrics
    pos_err_vec = X_log(1:3,:) - X_ref_full(1:3,:);
    pos_err_norm = sqrt(sum(pos_err_vec.^2,1));
    IAE = sum(pos_err_norm)*Ts;
    max_dev = max(pos_err_norm);
    ctrl_eff = 0;
    for kk=1:N_sim, ctrl_eff = ctrl_eff + U_log(:,kk)'*R*U_log(:,kk)*Ts; end

    fprintf('  IAE=%.4f  MaxDev=%.4f  CtrlEff=%.6f  AvgComp=%.4fs\n', ...
        IAE, max_dev, ctrl_eff, mean(comp_time));

    % Store
    Results(run_idx).Np = Np;
    Results(run_idx).Nc = Nc_use;
    Results(run_idx).X_log = X_log;
    Results(run_idx).U_log = U_log;
    Results(run_idx).comp_time = comp_time;
    Results(run_idx).pos_err_norm = pos_err_norm;
    Results(run_idx).IAE = IAE;
    Results(run_idx).max_dev = max_dev;
    Results(run_idx).ctrl_eff = ctrl_eff;
end

%% ========================================================================
%                    SUMMARY TABLE
% =========================================================================
fprintf('\n\n============================================================\n');
fprintf('  NMPC-IP (CasADi+IPOPT) SUMMARY: Effect of Prediction Horizon\n');
fprintf('============================================================\n');
fprintf('  Np   Nc    IAE (m*s)   MaxDev (m)   CtrlEff      AvgComp (ms)\n');
fprintf('  ---  ---   ---------   ----------   ----------   -----------\n');
for r = 1:n_runs
    fprintf('  %3d  %3d   %9.4f   %10.4f   %10.6f   %11.2f\n', ...
        Results(r).Np, Results(r).Nc, Results(r).IAE, Results(r).max_dev, ...
        Results(r).ctrl_eff, mean(Results(r).comp_time)*1000);
end
fprintf('============================================================\n');

%% ======================== COMPARISON PLOTS =============================
colors = lines(n_runs);
leg_str = arrayfun(@(r) sprintf('Np=%d', Results(r).Np), 1:n_runs, 'UniformOutput', false);

%% Figure 1: Position states comparison
pos_labels = {'$p_n$ (m)','$p_e$ (m)','$p_d$ (m)'};
figure('Position',[50 50 1400 500],'Name','NMPC-IP Position Comparison');
for ii = 1:3
    subplot(1,3,ii); hold on; grid on;
    plot(t_vec, X_ref_full(ii,:),'k--','LineWidth',2,'DisplayName','Ref');
    for r = 1:n_runs
        plot(t_vec, Results(r).X_log(ii,:), 'Color', colors(r,:), 'LineWidth', 1.2, ...
            'DisplayName', leg_str{r});
    end
    ylabel(pos_labels{ii},'Interpreter','latex','FontSize',13);
    xlabel('t (s)'); legend('Location','best','FontSize',8);
end
sgtitle('NMPC-IP: Position Tracking vs Prediction Horizon','FontSize',16,'FontWeight','bold');

%% Figure 2: Position error norm comparison
figure('Position',[50 50 1000 500],'Name','NMPC-IP Error Comparison');
hold on; grid on;
for r = 1:n_runs
    plot(t_vec, Results(r).pos_err_norm, 'Color', colors(r,:), 'LineWidth', 1.5, ...
        'DisplayName', leg_str{r});
end
ylabel('$\|e_{pos}\|$ (m)','Interpreter','latex','FontSize',13);
xlabel('t (s)','FontSize',12);
legend('Location','best','FontSize',10);
title('NMPC-IP: Position Error Norm vs Prediction Horizon','FontSize',15,'FontWeight','bold');

%% Figure 3: Bar chart of metrics
figure('Position',[50 50 1100 400],'Name','NMPC-IP Metrics');
Np_vals = [Results.Np];
IAE_vals = [Results.IAE];
MaxDev_vals = [Results.max_dev];
AvgComp_vals = arrayfun(@(r) mean(Results(r).comp_time)*1000, 1:n_runs);

subplot(1,3,1); bar(categorical(Np_vals), IAE_vals, 'FaceColor', [0.6 0.3 0.7]);
ylabel('IAE (m$\cdot$s)','Interpreter','latex','FontSize',12); xlabel('Np');
title('IAE','FontSize',13); grid on;

subplot(1,3,2); bar(categorical(Np_vals), MaxDev_vals, 'FaceColor', [0.8 0.4 0.5]);
ylabel('Max Dev (m)','FontSize',12); xlabel('Np');
title('Max Deviation','FontSize',13); grid on;

subplot(1,3,3); bar(categorical(Np_vals), AvgComp_vals, 'FaceColor', [0.4 0.6 0.8]);
ylabel('Avg Comp (ms)','FontSize',12); xlabel('Np');
title('Avg Computation Time','FontSize',13); grid on;

sgtitle('NMPC-IP: Performance Metrics vs Prediction Horizon','FontSize',15,'FontWeight','bold');

%% Figure 4: 3D trajectory comparison
figure('Position',[50 50 900 700],'Name','NMPC-IP 3D Comparison');
plot3(X_ref_full(1,:),X_ref_full(2,:),-X_ref_full(3,:),'k--','LineWidth',2,'DisplayName','Ref');
hold on; grid on;
for r = 1:n_runs
    plot3(Results(r).X_log(1,:), Results(r).X_log(2,:), -Results(r).X_log(3,:), ...
        'Color', colors(r,:), 'LineWidth', 1.2, 'DisplayName', leg_str{r});
end
xlabel('$p_n$','Interpreter','latex'); ylabel('$p_e$','Interpreter','latex');
zlabel('$-p_d$','Interpreter','latex');
title('NMPC-IP: 3D Trajectory vs Prediction Horizon','FontSize',15,'FontWeight','bold');
legend('Location','best','FontSize',10); view(45,30);

fprintf('\nAll plots generated.\n');

%% ========================================================================
%                       LOCAL FUNCTIONS
% =========================================================================

function x_ref = get_reference(t, Traj)
    x_ref = zeros(12,1);
    x_ref(1) = Traj.a_pn*t^2 + Traj.b_pn*t + Traj.c_pn;
    x_ref(2) = Traj.a_pe*t^2 + Traj.b_pe*t + Traj.c_pe;
    x_ref(3) = Traj.a_pd*t^2 + Traj.b_pd*t + Traj.c_pd;
end

function x_next = simulate_plant(x, u, P, Ts)
    u_fun = @(t) u;
    opts = odeset('RelTol',1e-6,'AbsTol',1e-8);
    [~,X] = ode45(@(t,x) bicopterEOM(t,x,P,u_fun), [0 Ts], x, opts);
    x_next = X(end,:)';
end
