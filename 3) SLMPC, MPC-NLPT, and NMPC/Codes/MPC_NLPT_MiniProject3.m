%% Mini-Project 3 - Part 2.2: MPC-NLPT
% =========================================================================
% Nonlinear Prediction & Linearisation along Trajectory
% Runs for multiple prediction horizons: Np = [2, 10, 20, 30, 50]
% Nc = 10 fixed.
%
% Uses external: bicopterEOM.m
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
    fprintf('  MPC-NLPT: Np = %d, Nc = %d\n', Np, Nc_use);
    fprintf('====================================================\n');

    x0 = zeros(nx,1); x0(1:3) = [Traj.c_pn; Traj.c_pe; Traj.c_pd];
    x_state = x0;

    X_log = zeros(nx, N_sim+1);  U_log = zeros(nu, N_sim);
    X_log(:,1) = x_state;        comp_time = zeros(N_sim,1);
    u_prev = u_hover;

    Q_bar = kron(eye(Np), Q);    R_bar = kron(eye(Nc_use), R);

    % Lower-triangular summation matrix J for input bound constraints
    J_cum = kron(tril(ones(Nc_use)), eye(nu));

    for k = 1:N_sim
        t_now = (k-1)*Ts;
        tic_k = tic;

        % =============================================================
        % STEP 2: FREE (BASE) RESPONSE — propagate NL model with Δu=0
        % =============================================================
        x_free = zeros(nx, Np+1);
        x_free(:,1) = x_state;

        for i = 1:Np
            x_free(:,i+1) = simulate_plant(x_free(:,i), u_prev, P, Ts);

            % Clamp to prevent singularities
            x_free(7,i+1)  = max(min(x_free(7,i+1),   pi/3), -pi/3);
            x_free(8,i+1)  = max(min(x_free(8,i+1),   pi/3), -pi/3);
            x_free(9,i+1)  = max(min(x_free(9,i+1),   pi),   -pi);
            x_free(10,i+1) = max(min(x_free(10,i+1),  10),    -10);
            x_free(11,i+1) = max(min(x_free(11,i+1),  10),    -10);
            x_free(12,i+1) = max(min(x_free(12,i+1),  10),    -10);
            x_free(4,i+1)  = max(min(x_free(4,i+1),   20),    -20);
            x_free(5,i+1)  = max(min(x_free(5,i+1),   20),    -20);
            x_free(6,i+1)  = max(min(x_free(6,i+1),   20),    -20);
        end

        % Stack free response (steps 1..Np)
        X_free = zeros(nx*Np, 1);
        for j = 1:Np
            X_free((j-1)*nx+1:j*nx) = x_free(:,j+1);
        end

        % Reference over horizon
        X_ref = zeros(nx*Np, 1);
        for j = 1:Np
            X_ref((j-1)*nx+1:j*nx) = get_reference(t_now + j*Ts, Traj);
        end

        % =============================================================
        % STEP 3: BUILD DYNAMIC MATRIX G
        %   G(i,j) = ∂x(k+i) / ∂Δu(k+j-1)  along (x_free, u_prev)
        %   Linearize at each point along free trajectory (time-varying)
        % =============================================================

        % Pre-compute discrete (Ad_i, Bd_i) at each free trajectory point
        Ad_all = zeros(nx, nx, Np);
        Bd_all = zeros(nx, nu, Np);

        for i = 1:Np
            Ac_i = A_func(x_free(:,i), u_prev);
            Bc_i = B_func(x_free(:,i), u_prev);
            Ac_i(~isfinite(Ac_i)) = 0;
            Bc_i(~isfinite(Bc_i)) = 0;

            % ZOH discretization via expm
            M_exp = expm([Ac_i*Ts, Bc_i*Ts; zeros(nu, nx+nu)]);
            Ad_i = M_exp(1:nx, 1:nx);
            Bd_i = M_exp(1:nx, nx+1:end);

            if any(~isfinite(Ad_i(:))) || any(~isfinite(Bd_i(:)))
                Ad_i = eye(nx) + Ac_i*Ts;
                Bd_i = Bc_i*Ts;
                Ad_i(~isfinite(Ad_i)) = 0;
                Bd_i(~isfinite(Bd_i)) = 0;
            end

            Ad_all(:,:,i) = Ad_i;
            Bd_all(:,:,i) = Bd_i;
        end

        % Build G: lower block-triangular with time-varying Markov params
        % G(i,l): sensitivity of x(k+i) to Δu_l
        %   i < l:  0 (causality)
        %   i = l:  Bd_l
        %   i > l:  Ad_i * G(i-1,l) + Bd_i  (Δu_l held for future steps)
        G = zeros(nx*Np, nu*Nc_use);
        for l = 1:Nc_use
            M_prev = zeros(nx, nu);
            for j = 1:Np
                if j < l
                    continue;
                elseif j == l
                    M_prev = Bd_all(:,:,j);
                else
                    M_prev = Ad_all(:,:,j) * M_prev + Bd_all(:,:,j);
                end
                G((j-1)*nx+1:j*nx, (l-1)*nu+1:l*nu) = M_prev;
            end
        end

        % =============================================================
        % STEP 4: QP
        %   x_pred = x_free + G · ΔU
        %   min  ||X_ref - X_free - G·ΔU||²_Q + ||ΔU||²_R
        % =============================================================
        e_free = X_ref - X_free;

        H_qp = G'*Q_bar*G + R_bar;
        H_qp = (H_qp+H_qp')/2 + 1e-8*eye(Nc_use*nu);
        g_qp = -G'*Q_bar*e_free;

        % Rate bounds
        lb = repmat(DU_MIN, Nc_use, 1);
        ub = repmat(DU_MAX, Nc_use, 1);

        % Input bounds via cumulative sum
        u_prev_rep = repmat(u_prev, Nc_use, 1);
        A_ineq = [J_cum; -J_cum];
        b_ineq = [repmat(U_MAX, Nc_use, 1) - u_prev_rep;
                 -(repmat(U_MIN, Nc_use, 1) - u_prev_rep)];

        % =============================================================
        % STEP 5: Solve QP
        % =============================================================
        [DU_opt, ~, exitflag] = quadprog(H_qp, g_qp, A_ineq, b_ineq, [], [], lb, ub, [], qp_opts);

        if exitflag <= 0
            fprintf('  [!] QP fail k=%d t=%.1f flag=%d\n', k, t_now, exitflag);
            DU_opt = zeros(Nc_use*nu, 1);
        end

        % =============================================================
        % STEP 6: Apply first Δu
        % =============================================================
        u_apply = saturate(u_prev + DU_opt(1:nu));
        U_log(:,k) = u_apply;
        comp_time(k) = toc(tic_k);

        % Propagate nonlinear plant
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
fprintf('  MPC-NLPT SUMMARY: Effect of Prediction Horizon\n');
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
figure('Position',[50 50 1400 500],'Name','MPC-NLPT Position Comparison');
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
sgtitle('MPC-NLPT: Position Tracking vs Prediction Horizon','FontSize',16,'FontWeight','bold');

%% Figure 2: Position error norm comparison
figure('Position',[50 50 1000 500],'Name','MPC-NLPT Error Comparison');
hold on; grid on;
for r = 1:n_runs
    plot(t_vec, Results(r).pos_err_norm, 'Color', colors(r,:), 'LineWidth', 1.5, ...
        'DisplayName', leg_str{r});
end
ylabel('$\|e_{pos}\|$ (m)','Interpreter','latex','FontSize',13);
xlabel('t (s)','FontSize',12);
legend('Location','best','FontSize',10);
title('MPC-NLPT: Position Error Norm vs Prediction Horizon','FontSize',15,'FontWeight','bold');

%% Figure 3: Bar chart of metrics
figure('Position',[50 50 1100 400],'Name','MPC-NLPT Metrics');
Np_vals = [Results.Np];
IAE_vals = [Results.IAE];
MaxDev_vals = [Results.max_dev];
AvgComp_vals = arrayfun(@(r) mean(Results(r).comp_time)*1000, 1:n_runs);

subplot(1,3,1); bar(categorical(Np_vals), IAE_vals, 'FaceColor', [0.9 0.4 0.3]);
ylabel('IAE (m$\cdot$s)','Interpreter','latex','FontSize',12); xlabel('Np');
title('IAE','FontSize',13); grid on;

subplot(1,3,2); bar(categorical(Np_vals), MaxDev_vals, 'FaceColor', [0.9 0.6 0.2]);
ylabel('Max Dev (m)','FontSize',12); xlabel('Np');
title('Max Deviation','FontSize',13); grid on;

subplot(1,3,3); bar(categorical(Np_vals), AvgComp_vals, 'FaceColor', [0.3 0.7 0.5]);
ylabel('Avg Comp (ms)','FontSize',12); xlabel('Np');
title('Avg Computation Time','FontSize',13); grid on;

sgtitle('MPC-NLPT: Performance Metrics vs Prediction Horizon','FontSize',15,'FontWeight','bold');

%% Figure 4: 3D trajectory comparison
figure('Position',[50 50 900 700],'Name','MPC-NLPT 3D Comparison');
plot3(X_ref_full(1,:),X_ref_full(2,:),-X_ref_full(3,:),'k--','LineWidth',2,'DisplayName','Ref');
hold on; grid on;
for r = 1:n_runs
    plot3(Results(r).X_log(1,:), Results(r).X_log(2,:), -Results(r).X_log(3,:), ...
        'Color', colors(r,:), 'LineWidth', 1.2, 'DisplayName', leg_str{r});
end
xlabel('$p_n$','Interpreter','latex'); ylabel('$p_e$','Interpreter','latex');
zlabel('$-p_d$','Interpreter','latex');
title('MPC-NLPT: 3D Trajectory vs Prediction Horizon','FontSize',15,'FontWeight','bold');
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
