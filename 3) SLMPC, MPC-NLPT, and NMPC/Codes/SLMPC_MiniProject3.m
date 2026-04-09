%% Mini-Project 3 - Part 2.1: Sequential Linearization MPC with QP
% =========================================================================
% Runs for multiple prediction horizons: Np = [2, 10, 20, 30, 50]
% Nc = 10 fixed.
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
DU_MAX = [ 200;  200;  5*pi/180;  5*pi/180];
DU_MIN = [-200; -200; -5*pi/180; -5*pi/180];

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
%                    REFERENCE (computed once)
% =========================================================================
X_ref_full = zeros(nx, N_sim+1);
for kk = 1:N_sim+1, X_ref_full(:,kk) = get_reference(t_vec(kk), Traj); end

%% ========================================================================
%                    STORAGE FOR ALL HORIZONS
% =========================================================================
n_runs = length(Np_list);
Results = struct();
qp_opts = optimoptions('quadprog','Display','off','Algorithm','interior-point-convex','MaxIterations',500);

%% ========================================================================
%                    LOOP OVER PREDICTION HORIZONS
% =========================================================================
for run_idx = 1:n_runs
    Np = Np_list(run_idx);
    Nc_use = min(Nc, Np);  % Nc cannot exceed Np

    fprintf('\n====================================================\n');
    fprintf('  SLMPC: Np = %d, Nc = %d\n', Np, Nc_use);
    fprintf('====================================================\n');

    x0 = zeros(nx,1); x0(1:3) = [Traj.c_pn; Traj.c_pe; Traj.c_pd];
    x_state = x0;

    X_log = zeros(nx, N_sim+1);  U_log = zeros(nu, N_sim);
    X_log(:,1) = x_state;        comp_time = zeros(N_sim,1);
    u_prev = u_hover;

    Q_bar = kron(eye(Np), Q);    R_bar = kron(eye(Nc_use), R);

    for k = 1:N_sim
        t_now = (k-1)*Ts;
        tic_k = tic;

        % === 1. Linearize at (x_k, u_{k-1}) ===
        [Ad, Bd, Cd] = linearize_bicopter_fast(P, x_state, u_prev, A_func, B_func, f_func);

        % === 2. Reference over horizon ===
        X_ref = zeros(nx*Np, 1);
        for j = 1:Np
            X_ref((j-1)*nx+1:j*nx) = get_reference(t_now + j*Ts, Traj);
        end

        % === 3. Prediction matrices: X = Sx*x(k) + Su*dU + Sc ===
        Ad_pow = cell(Np+1,1);  Ad_pow{1} = eye(nx);
        for j = 1:Np, Ad_pow{j+1} = Ad*Ad_pow{j}; end

        Sx = zeros(nx*Np, nx);
        for j = 1:Np, Sx((j-1)*nx+1:j*nx,:) = Ad_pow{j+1}; end

        Sc = zeros(nx*Np, 1);  sc = zeros(nx,1);
        for j = 1:Np
            sc = Ad*sc + Cd;
            Sc((j-1)*nx+1:j*nx) = sc;
        end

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

        % === 4. QP ===
        d_free = Sx*x_state + Sc - X_ref;
        H_qp = Su'*Q_bar*Su + R_bar;
        H_qp = (H_qp+H_qp')/2 + 1e-8*eye(Nc_use*nu);
        g_qp = Su'*Q_bar*d_free;

        lb = max(repmat(U_MIN-u_prev, Nc_use, 1), repmat(DU_MIN, Nc_use, 1));
        ub = min(repmat(U_MAX-u_prev, Nc_use, 1), repmat(DU_MAX, Nc_use, 1));

        [dU_opt, ~, exitflag] = quadprog(H_qp, g_qp, [], [], [], [], lb, ub, [], qp_opts);

        if exitflag <= 0
            fprintf('  [!] QP fail k=%d t=%.1f flag=%d\n', k, t_now, exitflag);
            dU_opt = zeros(Nc_use*nu, 1);
        end

        % === 5. Apply ===
        u_apply = saturate(u_prev + dU_opt(1:nu));
        U_log(:,k) = u_apply;
        comp_time(k) = toc(tic_k);

        % === 6. Propagate nonlinear plant ===
        x_state = simulate_plant(x_state, u_apply, P, Ts);
        X_log(:,k+1) = x_state;
        u_prev = u_apply;

        if mod(k,200)==0 || k==1
            ref_k = get_reference(t_now+Ts, Traj);
            fprintf('  k=%4d/%d t=%5.1fs pos_err=%.4fm comp=%.3fs\n', ...
                k, N_sim, t_now+Ts, norm(x_state(1:3)-ref_k(1:3)), comp_time(k));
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
fprintf('  SLMPC SUMMARY: Effect of Prediction Horizon\n');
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

%% Figure 1: Position states (pn, pe, pd) comparison
pos_labels = {'$p_n$ (m)','$p_e$ (m)','$p_d$ (m)'};
figure('Position',[50 50 1400 500],'Name','SLMPC Position Comparison');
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
sgtitle('SLMPC: Position Tracking vs Prediction Horizon','FontSize',16,'FontWeight','bold');

%% Figure 2: Position error norm comparison
figure('Position',[50 50 1000 500],'Name','SLMPC Error Comparison');
hold on; grid on;
for r = 1:n_runs
    plot(t_vec, Results(r).pos_err_norm, 'Color', colors(r,:), 'LineWidth', 1.5, ...
        'DisplayName', leg_str{r});
end
ylabel('$\|e_{pos}\|$ (m)','Interpreter','latex','FontSize',13);
xlabel('t (s)','FontSize',12);
legend('Location','best','FontSize',10);
title('SLMPC: Position Error Norm vs Prediction Horizon','FontSize',15,'FontWeight','bold');

%% Figure 3: Bar chart of metrics
figure('Position',[50 50 1100 400],'Name','SLMPC Metrics');
Np_vals = [Results.Np];
IAE_vals = [Results.IAE];
MaxDev_vals = [Results.max_dev];
AvgComp_vals = arrayfun(@(r) mean(Results(r).comp_time)*1000, 1:n_runs);

subplot(1,3,1); bar(categorical(Np_vals), IAE_vals, 'FaceColor', [0.3 0.5 0.9]);
ylabel('IAE (m$\cdot$s)','Interpreter','latex','FontSize',12); xlabel('Np');
title('IAE','FontSize',13); grid on;

subplot(1,3,2); bar(categorical(Np_vals), MaxDev_vals, 'FaceColor', [0.9 0.4 0.3]);
ylabel('Max Dev (m)','FontSize',12); xlabel('Np');
title('Max Deviation','FontSize',13); grid on;

subplot(1,3,3); bar(categorical(Np_vals), AvgComp_vals, 'FaceColor', [0.3 0.8 0.4]);
ylabel('Avg Comp (ms)','FontSize',12); xlabel('Np');
title('Avg Computation Time','FontSize',13); grid on;

sgtitle('SLMPC: Performance Metrics vs Prediction Horizon','FontSize',15,'FontWeight','bold');

%% Figure 4: 3D trajectory comparison
figure('Position',[50 50 900 700],'Name','SLMPC 3D Comparison');
plot3(X_ref_full(1,:),X_ref_full(2,:),-X_ref_full(3,:),'k--','LineWidth',2,'DisplayName','Ref');
hold on; grid on;
for r = 1:n_runs
    plot3(Results(r).X_log(1,:), Results(r).X_log(2,:), -Results(r).X_log(3,:), ...
        'Color', colors(r,:), 'LineWidth', 1.2, 'DisplayName', leg_str{r});
end
xlabel('$p_n$','Interpreter','latex'); ylabel('$p_e$','Interpreter','latex');
zlabel('$-p_d$','Interpreter','latex');
title('SLMPC: 3D Trajectory vs Prediction Horizon','FontSize',15,'FontWeight','bold');
legend('Location','best','FontSize',10); view(45,30);

fprintf('\nAll plots generated.\n');

%% ======================== LOCAL FUNCTIONS ===============================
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
