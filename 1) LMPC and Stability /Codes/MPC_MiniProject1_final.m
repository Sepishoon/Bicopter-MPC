%% ========================================================================
%   MAIN FILE: MPC Mini-Project - Bicopter Control
%   Author: Sepehr Mahfar
%   Advisor: Dr. Emami
%   Sharif University of Technology - Aerospace Engineering
%
%   This main file executes ALL parts of the project:
%   1. Model Validation (Nonlinear vs Linear Continuous vs Discrete)
%   2. Unconstrained LMPC vs LQR on Linear Model
%   3. Constrained LMPC vs LQR on Linear Model
%   4. Unconstrained LMPC vs LQR on Nonlinear Model
%   5. Constrained LMPC vs LQR on Nonlinear Model
%   6. Effect of Terminal Ingredients (No Terminal Cost)
%   7. Effect of Terminal Ingredients (Terminal Constraint Only)
%   8. Effect of Terminal Ingredients (Both Terminal Cost & Constraint)
%   9. Robustness Analysis (Mass Uncertainty)
% ========================================================================

clear; clc; close all;
fprintf('==========================================================\n');
fprintf('  MPC MINI-PROJECT: BICOPTER CONTROL\n');
fprintf('  Running all simulations...\n');
fprintf('==========================================================\n\n');

%% ========================================================================
%   SECTION 0: SYSTEM PARAMETERS AND COMMON SETUP
% ========================================================================
fprintf('SECTION 0: Setting up system parameters...\n');

% Physical parameters
P.m   = 0.296;      % mass [kg]
P.g   = 9.81;       % gravity [m/s^2]
P.a   = 0.225;      % horizontal distance to rotors [m]
P.h   = 0.0225;     % vertical distance to rotors [m]
P.S   = 0.25;       % reference area [m^2]
P.CD  = 0.32;       % drag coefficient
P.rho = 1.2682;     % air density [kg/m^3]
P.b   = 2.98e-6;    % thrust coefficient
P.d   = 1.14e-7;    % drag moment coefficient
P.Ixx = 0.0049;     % moment of inertia [kg.m^2]
P.Iyy = 0.0049;
P.Izz = 0.0088;
P.Ixz = 0.0026;

% Sampling time
Ts = 0.01;          % [s]

% Hover input
Omega_h = sqrt((P.m * P.g) / (2 * P.b));
u0 = [Omega_h; Omega_h; 0; 0];   % [Omega1, Omega2, delta1, delta2]

% Linearization
[A_cont, B_cont] = bicopter_linearize_continuous(P);
sys_c = ss(A_cont, B_cont, eye(12), zeros(12,4));
sys_d = c2d(sys_c, Ts, 'zoh');
A = sys_d.A;
B = sys_d.B;
[n, m] = size(B);   % n=12 states, m=4 inputs

% Check controllability
ctrl_rank = rank(ctrb(A, B));
fprintf('  Controllability matrix rank: %d (should be %d)\n', ctrl_rank, n);

% Cost matrices (same for all scenarios)
Q = diag([5, 5, 10, 1, 1, 2, 50, 50, 10, 5, 5, 2]);
R = diag([1e-3, 1e-3, 5e-2, 5e-2]);

% LQR design
[K_lqr, Pterm, ~] = dlqr(A, B, Q, R);

% Check closed-loop stability
Acl = A - B*K_lqr;
eigs_cl = eig(Acl);
rho_cl = max(abs(eigs_cl));
fprintf('  Closed-loop spectral radius: %.5f\n', rho_cl);
if rho_cl < 1
    fprintf('  => STABLE (all eigenvalues inside unit circle)\n\n');
else
    fprintf('  => UNSTABLE!\n\n');
end

% Common horizons for all scenarios
N_list_standard = [2, 5, 10, 15, 20, 25, 30];
N_list_extended = [2, 10, 20, 40, 100];

% Initial conditions
x0_standard = [0; 0; -0.2; 0; 0; 0; 0.05; 0.4; 0; 0; 0; 0];
x0_small = [0; 0; -0.001; 0; 0; 0; 0.01; 0.01; 0; 0; 0; 0];

% Simulation settings
T_sim = 400;        % number of steps
t_vec = (0:T_sim) * Ts;
t_u_vec = (0:T_sim-1) * Ts;

% State and input labels
state_labels = {'p_n', 'p_e', 'p_d', 'u', 'v', 'w', ...
                '\phi', '\theta', '\psi', 'p', 'q', 'r'};
du_labels = {'\Delta\Omega_1', '\Delta\Omega_2', ...
             '\Delta\delta_1', '\Delta\delta_2'};

% Colors for plotting
colors_std = lines(length(N_list_standard));
colors_ext = lines(length(N_list_extended));
styles = {'-', '--', ':', '-.', '-', '--', ':'};

%% ========================================================================
%   SECTION 1: MODEL VALIDATION
% ========================================================================
fprintf('SECTION 1: Model Validation (Nonlinear vs Linear)\n');

T_valid = 3;        % validation simulation time [s]
t_valid = 0:Ts:T_valid;

% Sinusoidal input for validation
u_abs_valid = [Omega_h + 2*sin(0.5*t_valid);
               Omega_h + 2*sin(0.5*t_valid);
               0.05*sin(0.5*t_valid);
               0.05*sin(0.5*t_valid)];
u_dev_valid = u_abs_valid - u0;
U_dev_valid = u_dev_valid.';

% Nonlinear simulation
x0_valid = zeros(12,1);
u_fun_valid = @(t) [interp1(t_valid, u_abs_valid(1,:), t, 'linear', 'extrap');
                    interp1(t_valid, u_abs_valid(2,:), t, 'linear', 'extrap');
                    interp1(t_valid, u_abs_valid(3,:), t, 'linear', 'extrap');
                    interp1(t_valid, u_abs_valid(4,:), t, 'linear', 'extrap')];
f_nl_valid = @(t,x) bicopterEOM_with_inputs(t, x, P, u_fun_valid);
[t_nl_valid, X_nl_valid] = ode45(f_nl_valid, [0, T_valid], x0_valid);

% Continuous linear simulation
X_cont_valid = lsim(sys_c, U_dev_valid, t_valid, x0_valid);

% Discrete linear simulation
X_disc_valid = zeros(12, length(t_valid));
X_disc_valid(:,1) = x0_valid;
for k = 1:length(t_valid)-1
    u_dev_k = u_abs_valid(:,k) - u0;
    X_disc_valid(:,k+1) = A*X_disc_valid(:,k) + B*u_dev_k;
end
X_disc_valid_plot = X_disc_valid.';

% Plot validation results
figure('Color', 'w', 'Name', 'Model Validation');
sgtitle('Section 1: Model Validation - Nonlinear vs Linear Models', 'FontWeight', 'bold');
for i = 1:12
    subplot(4,3,i);
    plot(t_nl_valid, X_nl_valid(:,i), 'b', 'LineWidth', 1.6); hold on;
    plot(t_valid, X_cont_valid(:,i), 'r--', 'LineWidth', 1.4);
    plot(t_valid, X_disc_valid_plot(:,i), 'g:', 'LineWidth', 1.6);
    grid on;
    ylabel(state_labels{i});
    if i == 1
        legend('Nonlinear', 'Cont. Linear', 'Disc. Linear', 'Location', 'best');
    end
    if i >= 10
        xlabel('Time (s)');
    end
end
fprintf('  Model validation complete.\n\n');

%% ========================================================================
%   SECTION 2: UNCONSTRAINED LMPC VS LQR ON LINEAR MODEL
% ========================================================================
fprintf('SECTION 2: Unconstrained LMPC vs LQR on Linear Model\n');

% No constraints
Hx_none = []; hx_none = [];
Hu_none = []; hu_none = [];
alpha_Vf_none = inf;

numN_std = length(N_list_standard);
results_sec2 = cell(numN_std, 1);
costs_sec2 = zeros(numN_std, 1);

for iN = 1:numN_std
    Np = N_list_standard(iN);
    fprintf('  MPC simulation with N = %d\n', Np);
    
    x_current = x0_standard;
    X_hist = zeros(n, T_sim+1);
    dU_hist = zeros(m, T_sim);
    X_hist(:,1) = x_current;
    J = 0;
    feasible_count = 0;
    
    for k = 1:T_sim
        [du_mpc, status] = solve_mpc_cvx(x_current, Np, A, B, Q, R, Pterm, ...
                                     Hx_none, hx_none, Hu_none, hu_none, alpha_Vf_none);
        acceptable_status = {'Solved', 'Inaccurate/Solved', 'Inaccurate/Optimal', 'Optimal'};
        if any(strcmp(status, acceptable_status))
            du = du_mpc;
            feasible_count = feasible_count + 1;
            % Only accumulate cost when MPC is feasible
            J = J + x_current.'*Q*x_current + du.'*R*du;
        else
            % Fallback to LQR - do NOT add to MPC cost
            warning('MPC fallback to LQR at k=%d for N=%d, status=%s', k, Np, status);
            du = -K_lqr * x_current;
        end
        dU_hist(:,k) = du;
        x_next = A*x_current + B*du;
        X_hist(:,k+1) = x_next;
        x_current = x_next;
    end
    % Terminal cost only if all steps were feasible
    if feasible_count == T_sim
        J = J + X_hist(:,end).'*Pterm*X_hist(:,end);
    end
    
    results_sec2{iN}.X = X_hist;
    results_sec2{iN}.dU = dU_hist;
    results_sec2{iN}.N = Np;
    results_sec2{iN}.feasible_count = feasible_count;
    results_sec2{iN}.feasible_ratio = feasible_count / T_sim;
    costs_sec2(iN) = J;
end

% LQR simulation on linear model
x_current = x0_standard;
X_lqr_sec2 = zeros(n, T_sim+1);
dU_lqr_sec2 = zeros(m, T_sim);
X_lqr_sec2(:,1) = x_current;
J_lqr_sec2 = 0;

for k = 1:T_sim
    du = -K_lqr * x_current;
    dU_lqr_sec2(:,k) = du;
    x_next = A*x_current + B*du;
    X_lqr_sec2(:,k+1) = x_next;
    J_lqr_sec2 = J_lqr_sec2 + x_current.'*Q*x_current + du.'*R*du;
    x_current = x_next;
end
J_lqr_sec2 = J_lqr_sec2 + X_lqr_sec2(:,end).'*Pterm*X_lqr_sec2(:,end);

% Plot Section 2 - Cost comparison
figure('Color', 'w', 'Name', 'Section 2 - Cost');
plot(N_list_standard, costs_sec2, 'o-', 'LineWidth', 2, 'MarkerSize', 7);
hold on; grid on;
yline(J_lqr_sec2, 'k--', 'LineWidth', 2);
xlabel('MPC Horizon N'); ylabel('Cost J');
title('Section 2: Cost Comparison - Unconstrained LMPC vs LQR (Linear Model)');
legend('MPC Cost', 'LQR Cost', 'Location', 'best');

% Plot Section 2 - States
figure('Color', 'w', 'Name', 'Section 2 - States');
sgtitle('Section 2: State Trajectories - Unconstrained LMPC vs LQR (Linear Model)', 'FontWeight', 'bold');
for i = 1:n
    subplot(4,3,i); hold on; grid on;
    for iN = 1:numN_std
        plot(t_vec, results_sec2{iN}.X(i,:), 'LineWidth', 1.2, ...
             'Color', colors_std(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_vec, X_lqr_sec2(i,:), 'k--', 'LineWidth', 1.6);
    ylabel(state_labels{i});
    if i == 1
        legend([compose("N=%d", N_list_standard), "LQR"], 'Location', 'bestoutside');
    end
    if i >= 10, xlabel('Time (s)'); end
end

% Plot Section 2 - Inputs
figure('Color', 'w', 'Name', 'Section 2 - Inputs');
sgtitle('Section 2: Control Inputs - Unconstrained LMPC vs LQR (Linear Model)', 'FontWeight', 'bold');
for j = 1:m
    subplot(2,2,j); hold on; grid on;
    for iN = 1:numN_std
        plot(t_u_vec, results_sec2{iN}.dU(j,:), 'LineWidth', 1.2, ...
             'Color', colors_std(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_u_vec, dU_lqr_sec2(j,:), 'k--', 'LineWidth', 1.6);
    ylabel(du_labels{j});
    if j == 1
        legend([compose("N=%d", N_list_standard), "LQR"], 'Location', 'bestoutside');
    end
    if j >= 3, xlabel('Time (s)'); end
end
fprintf('  Section 2 complete.\n\n');

%% ========================================================================
%   SECTION 3: CONSTRAINED LMPC VS LQR ON LINEAR MODEL
% ========================================================================
fprintf('SECTION 3: Constrained LMPC vs LQR on Linear Model\n');

% Input constraints
dOmega_min = -Omega_h;
dOmega_max = 200;
ddelta_min = -0.1;
ddelta_max = 0.1;

Hu = [1 0 0 0; -1 0 0 0; 0 1 0 0; 0 -1 0 0;
      0 0 1 0; 0 0 -1 0; 0 0 0 1; 0 0 0 -1];
hu = [dOmega_max; -dOmega_min; dOmega_max; -dOmega_min;
      ddelta_max; -ddelta_min; ddelta_max; -ddelta_min];

% State constraints
phi_max = 0.35;
pd_min = -15;
pd_max = 0;

Hx = [0 0 1 0 0 0 0 0 0 0 0 0;
      0 0 -1 0 0 0 0 0 0 0 0 0;
      0 0 0 0 0 0 1 0 0 0 0 0;
      0 0 0 0 0 0 -1 0 0 0 0 0];
hx = [pd_max; -pd_min; phi_max; phi_max];

results_sec3 = cell(numN_std, 1);
costs_sec3 = zeros(numN_std, 1);

for iN = 1:numN_std
    Np = N_list_standard(iN);
    fprintf('  Constrained MPC simulation with N = %d\n', Np);
    
    x_current = x0_standard;
    X_hist = zeros(n, T_sim+1);
    dU_hist = zeros(m, T_sim);
    X_hist(:,1) = x_current;
    J = 0;
    feasible_count = 0;
    
    for k = 1:T_sim
        [du_mpc, status] = solve_mpc_cvx(x_current, Np, A, B, Q, R, Pterm, ...
                                     Hx, hx, Hu, hu, alpha_Vf_none);
        acceptable_status = {'Solved', 'Inaccurate/Solved', 'Inaccurate/Optimal', 'Optimal'};
        if any(strcmp(status, acceptable_status))
            du = du_mpc;
            feasible_count = feasible_count + 1;
            J = J + x_current.'*Q*x_current + du.'*R*du;
        else
            % Fallback to LQR - do NOT add to MPC cost
            warning('MPC fallback to LQR at k=%d for N=%d, status=%s', k, Np, status);
            du = -K_lqr * x_current;
        end
        dU_hist(:,k) = du;
        x_next = A*x_current + B*du;
        X_hist(:,k+1) = x_next;
        x_current = x_next;
    end
    if feasible_count == T_sim
        J = J + X_hist(:,end).'*Pterm*X_hist(:,end);
    end
    
    results_sec3{iN}.X = X_hist;
    results_sec3{iN}.dU = dU_hist;
    results_sec3{iN}.N = Np;
    results_sec3{iN}.feasible_count = feasible_count;
    results_sec3{iN}.feasible_ratio = feasible_count / T_sim;
    costs_sec3(iN) = J;
end

% LQR simulation (same as Section 2)
X_lqr_sec3 = X_lqr_sec2;
dU_lqr_sec3 = dU_lqr_sec2;
J_lqr_sec3 = J_lqr_sec2;

% Plot Section 3 - Cost comparison
figure('Color', 'w', 'Name', 'Section 3 - Cost');
plot(N_list_standard, costs_sec3, 'o-', 'LineWidth', 2, 'MarkerSize', 7);
hold on; grid on;
yline(J_lqr_sec3, 'k--', 'LineWidth', 2);
xlabel('MPC Horizon N'); ylabel('Cost J');
title('Section 3: Cost Comparison - Constrained LMPC vs LQR (Linear Model)');
legend('MPC Cost', 'LQR Cost', 'Location', 'best');

% Plot Section 3 - States
figure('Color', 'w', 'Name', 'Section 3 - States');
sgtitle('Section 3: State Trajectories - Constrained LMPC vs LQR (Linear Model)', 'FontWeight', 'bold');
for i = 1:n
    subplot(4,3,i); hold on; grid on;
    for iN = 1:numN_std
        plot(t_vec, results_sec3{iN}.X(i,:), 'LineWidth', 1.2, ...
             'Color', colors_std(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_vec, X_lqr_sec3(i,:), 'k--', 'LineWidth', 1.6);
    ylabel(state_labels{i});
    if i == 1
        legend([compose("N=%d", N_list_standard), "LQR"], 'Location', 'bestoutside');
    end
    if i >= 10, xlabel('Time (s)'); end
end

% Plot Section 3 - Inputs
figure('Color', 'w', 'Name', 'Section 3 - Inputs');
sgtitle('Section 3: Control Inputs - Constrained LMPC vs LQR (Linear Model)', 'FontWeight', 'bold');
for j = 1:m
    subplot(2,2,j); hold on; grid on;
    for iN = 1:numN_std
        plot(t_u_vec, results_sec3{iN}.dU(j,:), 'LineWidth', 1.2, ...
             'Color', colors_std(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_u_vec, dU_lqr_sec3(j,:), 'k--', 'LineWidth', 1.6);
    ylabel(du_labels{j});
    if j == 1
        legend([compose("N=%d", N_list_standard), "LQR"], 'Location', 'bestoutside');
    end
    if j >= 3, xlabel('Time (s)'); end
end
fprintf('  Section 3 complete.\n\n');

%% ========================================================================
%   SECTION 4: UNCONSTRAINED LMPC VS LQR ON NONLINEAR MODEL
% ========================================================================
fprintf('SECTION 4: Unconstrained LMPC vs LQR on Nonlinear Model\n');

results_sec4 = cell(numN_std, 1);
costs_sec4 = zeros(numN_std, 1);

for iN = 1:numN_std
    Np = N_list_standard(iN);
    fprintf('  Nonlinear MPC simulation with N = %d\n', Np);
    
    x_nl = x0_standard;
    X_hist = zeros(n, T_sim+1);
    dU_hist = zeros(m, T_sim);
    X_hist(:,1) = x_nl;
    J = 0;
    feasible_count = 0;
    
    for k = 1:T_sim
        x_dev = x_nl;
        [du_mpc, status] = solve_mpc_cvx(x_dev, Np, A, B, Q, R, Pterm, ...
                                     Hx_none, hx_none, Hu_none, hu_none, alpha_Vf_none);
        acceptable_status = {'Solved', 'Inaccurate/Solved', 'Inaccurate/Optimal', 'Optimal'};
        if any(strcmp(status, acceptable_status))
            du = du_mpc;
            feasible_count = feasible_count + 1;
            J = J + x_dev.'*Q*x_dev + du.'*R*du;
        else
            warning('MPC fallback to LQR at k=%d for N=%d, status=%s', k, Np, status);
            du = -K_lqr * x_dev;
        end
        dU_hist(:,k) = du;
        u_abs = u0 + du;
        
        % Integrate nonlinear dynamics
        u_fun = @(t_local) u_abs;
        f_nl = @(t_local, x) bicopterEOM_with_inputs(t_local, x, P, u_fun);
        [~, x_local] = ode45(f_nl, [0, Ts], x_nl);
        x_nl = x_local(end,:).';
        
        X_hist(:,k+1) = x_nl;
    end
    if feasible_count == T_sim
        J = J + X_hist(:,end).'*Pterm*X_hist(:,end);
    end
    
    results_sec4{iN}.X = X_hist;
    results_sec4{iN}.dU = dU_hist;
    results_sec4{iN}.N = Np;
    results_sec4{iN}.feasible_count = feasible_count;
    results_sec4{iN}.feasible_ratio = feasible_count / T_sim;
    costs_sec4(iN) = J;
end

% LQR on nonlinear model
x_nl = x0_standard;
X_lqr_sec4 = zeros(n, T_sim+1);
dU_lqr_sec4 = zeros(m, T_sim);
X_lqr_sec4(:,1) = x_nl;
J_lqr_sec4 = 0;

for k = 1:T_sim
    du = -K_lqr * x_nl;
    dU_lqr_sec4(:,k) = du;
    u_abs = u0 + du;
    
    u_fun = @(t_local) u_abs;
    f_nl = @(t_local, x) bicopterEOM_with_inputs(t_local, x, P, u_fun);
    [~, x_local] = ode45(f_nl, [0, Ts], x_nl);
    x_nl = x_local(end,:).';
    
    X_lqr_sec4(:,k+1) = x_nl;
    J_lqr_sec4 = J_lqr_sec4 + x_nl.'*Q*x_nl + du.'*R*du;
end
J_lqr_sec4 = J_lqr_sec4 + X_lqr_sec4(:,end).'*Pterm*X_lqr_sec4(:,end);

% Plot Section 4 - Cost comparison
figure('Color', 'w', 'Name', 'Section 4 - Cost');
plot(N_list_standard, costs_sec4, 'o-', 'LineWidth', 2, 'MarkerSize', 7);
hold on; grid on;
yline(J_lqr_sec4, 'k--', 'LineWidth', 2);
xlabel('MPC Horizon N'); ylabel('Cost J');
title('Section 4: Cost Comparison - Unconstrained LMPC vs LQR (Nonlinear Model)');
legend('MPC Cost', 'LQR Cost', 'Location', 'best');

% Plot Section 4 - States
figure('Color', 'w', 'Name', 'Section 4 - States');
sgtitle('Section 4: State Trajectories - Unconstrained LMPC vs LQR (Nonlinear Model)', 'FontWeight', 'bold');
for i = 1:n
    subplot(4,3,i); hold on; grid on;
    for iN = 1:numN_std
        plot(t_vec, results_sec4{iN}.X(i,:), 'LineWidth', 1.2, ...
             'Color', colors_std(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_vec, X_lqr_sec4(i,:), 'k--', 'LineWidth', 1.6);
    ylabel(state_labels{i});
    if i == 1
        legend([compose("N=%d", N_list_standard), "LQR"], 'Location', 'bestoutside');
    end
    if i >= 10, xlabel('Time (s)'); end
end

% Plot Section 4 - Inputs
figure('Color', 'w', 'Name', 'Section 4 - Inputs');
sgtitle('Section 4: Control Inputs - Unconstrained LMPC vs LQR (Nonlinear Model)', 'FontWeight', 'bold');
for j = 1:m
    subplot(2,2,j); hold on; grid on;
    for iN = 1:numN_std
        plot(t_u_vec, results_sec4{iN}.dU(j,:), 'LineWidth', 1.2, ...
             'Color', colors_std(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_u_vec, dU_lqr_sec4(j,:), 'k--', 'LineWidth', 1.6);
    ylabel(du_labels{j});
    if j == 1
        legend([compose("N=%d", N_list_standard), "LQR"], 'Location', 'bestoutside');
    end
    if j >= 3, xlabel('Time (s)'); end
end
fprintf('  Section 4 complete.\n\n');

%% ========================================================================
%   SECTION 5: CONSTRAINED LMPC VS LQR ON NONLINEAR MODEL
% ========================================================================
fprintf('SECTION 5: Constrained LMPC vs LQR on Nonlinear Model\n');

numN_ext = length(N_list_extended);
results_sec5 = cell(numN_ext, 1);
costs_sec5 = zeros(numN_ext, 1);

for iN = 1:numN_ext
    Np = N_list_extended(iN);
    fprintf('  Constrained Nonlinear MPC simulation with N = %d\n', Np);
    
    x_nl = x0_standard;
    X_hist = zeros(n, T_sim+1);
    dU_hist = zeros(m, T_sim);
    X_hist(:,1) = x_nl;
    J = 0;
    feasible_count = 0;
    
    for k = 1:T_sim
        x_dev = x_nl;
        [du_mpc, status] = solve_mpc_cvx(x_dev, Np, A, B, Q, R, Pterm, ...
                                         Hx, hx, Hu, hu, alpha_Vf_none);
        acceptable_status = {'Solved', 'Inaccurate/Solved', 'Inaccurate/Optimal', 'Optimal'};
        if any(strcmp(status, acceptable_status))
            du = du_mpc;
            feasible_count = feasible_count + 1;
            J = J + x_dev.'*Q*x_dev + du.'*R*du;
        else
            du = -K_lqr * x_dev;
        end
        dU_hist(:,k) = du;
        u_abs = u0 + du;
        
        u_fun = @(t_local) u_abs;
        f_nl = @(t_local, x) bicopterEOM_with_inputs(t_local, x, P, u_fun);
        [~, x_local] = ode45(f_nl, [0, Ts], x_nl);
        x_nl = x_local(end,:).';
        
        X_hist(:,k+1) = x_nl;
    end
    if feasible_count == T_sim
        J = J + X_hist(:,end).'*Pterm*X_hist(:,end);
    end
    
    results_sec5{iN}.X = X_hist;
    results_sec5{iN}.dU = dU_hist;
    results_sec5{iN}.N = Np;
    results_sec5{iN}.feasible_count = feasible_count;
    results_sec5{iN}.feasible_ratio = feasible_count / T_sim;
    costs_sec5(iN) = J;
end

% LQR on nonlinear model (reuse from Section 4)
X_lqr_sec5 = X_lqr_sec4;
dU_lqr_sec5 = dU_lqr_sec4;
J_lqr_sec5 = J_lqr_sec4;

% Plot Section 5 - Cost comparison
figure('Color', 'w', 'Name', 'Section 5 - Cost');
plot(N_list_extended, costs_sec5, 'o-', 'LineWidth', 2, 'MarkerSize', 7);
hold on; grid on;
yline(J_lqr_sec5, 'k--', 'LineWidth', 2);
xlabel('Prediction Horizon N'); ylabel('Cost J');
title('Section 5: Cost Comparison - Constrained LMPC vs LQR (Nonlinear Model)');
legend('MPC Cost', 'LQR Cost', 'Location', 'best');

% Plot Section 5 - States
figure('Color', 'w', 'Name', 'Section 5 - States');
sgtitle('Section 5: State Trajectories - Constrained LMPC vs LQR (Nonlinear Model)', 'FontWeight', 'bold');
for i = 1:n
    subplot(4,3,i); hold on; grid on;
    for iN = 1:numN_ext
        plot(t_vec, results_sec5{iN}.X(i,:), 'LineWidth', 1.2, ...
             'Color', colors_ext(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_vec, X_lqr_sec5(i,:), 'k--', 'LineWidth', 1.6);
    ylabel(state_labels{i});
    if i == 1
        legend([compose("N=%d", N_list_extended), "LQR"], 'Location', 'bestoutside');
    end
    if i >= 10, xlabel('Time (s)'); end
end

% Plot Section 5 - Inputs
figure('Color', 'w', 'Name', 'Section 5 - Inputs');
sgtitle('Section 5: Control Inputs - Constrained LMPC vs LQR (Nonlinear Model)', 'FontWeight', 'bold');
for j = 1:m
    subplot(2,2,j); hold on; grid on;
    for iN = 1:numN_ext
        plot(t_u_vec, results_sec5{iN}.dU(j,:), 'LineWidth', 1.2, ...
             'Color', colors_ext(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_u_vec, dU_lqr_sec5(j,:), 'k--', 'LineWidth', 1.6);
    ylabel(du_labels{j});
    if j == 1
        legend([compose("N=%d", N_list_extended), "LQR"], 'Location', 'bestoutside');
    end
    if j >= 3, xlabel('Time (s)'); end
end
fprintf('  Section 5 complete.\n\n');

%% ========================================================================
%   SECTION 6: EFFECT OF TERMINAL INGREDIENTS - NO TERMINAL COST (P = Q)
% ========================================================================
fprintf('SECTION 6: Effect of Terminal Cost - Using Q as Terminal Cost\n');

Pterm_Q = Q;   % Use Q instead of Riccati solution

results_sec6 = cell(numN_ext, 1);
costs_sec6 = zeros(numN_ext, 1);

for iN = 1:numN_ext
    Np = N_list_extended(iN);
    fprintf('  MPC (P=Q) simulation with N = %d\n', Np);
    
    x_nl = x0_standard;
    X_hist = zeros(n, T_sim+1);
    dU_hist = zeros(m, T_sim);
    X_hist(:,1) = x_nl;
    J = 0;
    feasible_count = 0;
    
    for k = 1:T_sim
        x_dev = x_nl;
        [du_mpc, status] = solve_mpc_cvx(x_dev, Np, A, B, Q, R, Pterm_Q, ...
                                         Hx, hx, Hu, hu, alpha_Vf_none);
        acceptable_status = {'Solved', 'Inaccurate/Solved', 'Inaccurate/Optimal', 'Optimal'};
        if any(strcmp(status, acceptable_status))
            du = du_mpc;
            feasible_count = feasible_count + 1;
            J = J + x_dev.'*Q*x_dev + du.'*R*du;
        else
            du = -K_lqr * x_dev;
        end
        dU_hist(:,k) = du;
        u_abs = u0 + du;
        
        u_fun = @(t_local) u_abs;
        f_nl = @(t_local, x) bicopterEOM_with_inputs(t_local, x, P, u_fun);
        [~, x_local] = ode45(f_nl, [0, Ts], x_nl);
        x_nl = x_local(end,:).';
        
        X_hist(:,k+1) = x_nl;
    end
    if feasible_count == T_sim
        J = J + X_hist(:,end).'*Pterm_Q*X_hist(:,end);
    end
    
    results_sec6{iN}.X = X_hist;
    results_sec6{iN}.dU = dU_hist;
    results_sec6{iN}.N = Np;
    results_sec6{iN}.feasible_count = feasible_count;
    results_sec6{iN}.feasible_ratio = feasible_count / T_sim;
    costs_sec6(iN) = J;
end

% LQR for comparison (reuse)
J_lqr_sec6 = J_lqr_sec5;

% Plot Section 6 - Cost comparison
figure('Color', 'w', 'Name', 'Section 6 - Cost');
plot(N_list_extended, costs_sec6, 'o-', 'LineWidth', 2, 'MarkerSize', 7);
hold on; grid on;
yline(J_lqr_sec6, 'k--', 'LineWidth', 2);
xlabel('Prediction Horizon N'); ylabel('Cost J');
title('Section 6: Cost Comparison - MPC with Q as Terminal Cost (Nonlinear Model)');
legend('MPC Cost', 'LQR Cost', 'Location', 'best');

% Plot Section 6 - States
figure('Color', 'w', 'Name', 'Section 6 - States');
sgtitle('Section 6: State Trajectories - MPC with Q as Terminal Cost (Nonlinear Model)', 'FontWeight', 'bold');
for i = 1:n
    subplot(4,3,i); hold on; grid on;
    for iN = 1:numN_ext
        plot(t_vec, results_sec6{iN}.X(i,:), 'LineWidth', 1.2, ...
             'Color', colors_ext(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_vec, X_lqr_sec5(i,:), 'k--', 'LineWidth', 1.6);
    ylabel(state_labels{i});
    if i == 1
        legend([compose("N=%d", N_list_extended), "LQR"], 'Location', 'bestoutside');
    end
    if i >= 10, xlabel('Time (s)'); end
end

% Plot Section 6 - Inputs
figure('Color', 'w', 'Name', 'Section 6 - Inputs');
sgtitle('Section 6: Control Inputs - MPC with Q as Terminal Cost (Nonlinear Model)', 'FontWeight', 'bold');
for j = 1:m
    subplot(2,2,j); hold on; grid on;
    for iN = 1:numN_ext
        plot(t_u_vec, results_sec6{iN}.dU(j,:), 'LineWidth', 1.2, ...
             'Color', colors_ext(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_u_vec, dU_lqr_sec5(j,:), 'k--', 'LineWidth', 1.6);
    ylabel(du_labels{j});
    if j == 1
        legend([compose("N=%d", N_list_extended), "LQR"], 'Location', 'bestoutside');
    end
    if j >= 3, xlabel('Time (s)'); end
end
fprintf('  Section 6 complete.\n\n');

%% ========================================================================
%   SECTION 7: TERMINAL CONSTRAINT ONLY (NO TERMINAL COST IN OBJECTIVE)
%   Note: Uses smaller initial condition for feasibility
% ========================================================================
fprintf('SECTION 7: Terminal Constraint Only (Small IC for feasibility)\n');

N_list_sec7 = [2, 5, 10, 15, 20, 30, 40];
numN_sec7 = length(N_list_sec7);
colors_sec7 = lines(numN_sec7);

% Terminal constraint: 0.5 * x_N' * Pterm * x_N <= alpha_Vf
alpha_Vf_sec7 = 0.5 * (x0_small.' * Pterm * x0_small);

% No terminal cost in objective (use zeros)
Pterm_zero = zeros(n);

results_sec7 = cell(numN_sec7, 1);
costs_sec7 = zeros(numN_sec7, 1);

for iN = 1:numN_sec7
    Np = N_list_sec7(iN);
    fprintf('  MPC (Terminal Constraint Only) with N = %d\n', Np);
    
    x_nl = x0_small;
    X_hist = zeros(n, T_sim+1);
    dU_hist = zeros(m, T_sim);
    X_hist(:,1) = x_nl;
    J = 0;
    feasible_count = 0;
    
    for k = 1:T_sim
        x_dev = x_nl;
        [du_mpc, status] = solve_mpc_cvx_terminal(x_dev, Np, A, B, Q, R, Pterm_zero, ...
                                                   Hx, hx, Hu, hu, alpha_Vf_sec7, Pterm);
        acceptable_status = {'Solved', 'Inaccurate/Solved', 'Inaccurate/Optimal', 'Optimal'};
        if any(strcmp(status, acceptable_status))
            du = du_mpc;
            feasible_count = feasible_count + 1;
            J = J + x_dev.'*Q*x_dev + du.'*R*du;
        else
            du = -K_lqr * x_dev;
        end
        dU_hist(:,k) = du;
        u_abs = u0 + du;
        
        u_fun = @(t_local) u_abs;
        f_nl = @(t_local, x) bicopterEOM_with_inputs(t_local, x, P, u_fun);
        [~, x_local] = ode45(f_nl, [0, Ts], x_nl);
        x_nl = x_local(end,:).';
        
        X_hist(:,k+1) = x_nl;
    end
    if feasible_count == T_sim
        J = J + X_hist(:,end).'*Pterm*X_hist(:,end);
    end
    
    results_sec7{iN}.X = X_hist;
    results_sec7{iN}.dU = dU_hist;
    results_sec7{iN}.N = Np;
    results_sec7{iN}.feasible_count = feasible_count;
    results_sec7{iN}.feasible_ratio = feasible_count / T_sim;
    costs_sec7(iN) = J;
end

% LQR on nonlinear model with small IC
x_nl = x0_small;
X_lqr_sec7 = zeros(n, T_sim+1);
dU_lqr_sec7 = zeros(m, T_sim);
X_lqr_sec7(:,1) = x_nl;
J_lqr_sec7 = 0;

for k = 1:T_sim
    du = -K_lqr * x_nl;
    dU_lqr_sec7(:,k) = du;
    u_abs = u0 + du;
    
    u_fun = @(t_local) u_abs;
    f_nl = @(t_local, x) bicopterEOM_with_inputs(t_local, x, P, u_fun);
    [~, x_local] = ode45(f_nl, [0, Ts], x_nl);
    x_nl = x_local(end,:).';
    
    X_lqr_sec7(:,k+1) = x_nl;
    J_lqr_sec7 = J_lqr_sec7 + x_nl.'*Q*x_nl + du.'*R*du;
end
J_lqr_sec7 = J_lqr_sec7 + X_lqr_sec7(:,end).'*Pterm*X_lqr_sec7(:,end);

% Plot Section 7 - Cost comparison
figure('Color', 'w', 'Name', 'Section 7 - Cost');
plot(N_list_sec7, costs_sec7, 'o-', 'LineWidth', 2, 'MarkerSize', 7);
hold on; grid on;
yline(J_lqr_sec7, 'k--', 'LineWidth', 2);
xlabel('Prediction Horizon N'); ylabel('Cost J');
title('Section 7: Cost - Terminal Constraint Only (Small IC)');
legend('MPC Cost', 'LQR Cost', 'Location', 'best');

% Plot Section 7 - States
figure('Color', 'w', 'Name', 'Section 7 - States');
sgtitle('Section 7: States - Terminal Constraint Only (Small IC)', 'FontWeight', 'bold');
for i = 1:n
    subplot(4,3,i); hold on; grid on;
    for iN = 1:numN_sec7
        plot(t_vec, results_sec7{iN}.X(i,:), 'LineWidth', 1.2, ...
             'Color', colors_sec7(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_vec, X_lqr_sec7(i,:), 'k--', 'LineWidth', 1.6);
    ylabel(state_labels{i});
    if i == 1
        legend([compose("N=%d", N_list_sec7), "LQR"], 'Location', 'bestoutside');
    end
    if i >= 10, xlabel('Time (s)'); end
end
fprintf('  Section 7 complete.\n\n');

%% ========================================================================
%   SECTION 8: BOTH TERMINAL COST AND TERMINAL CONSTRAINT
%   Note: Uses smaller initial condition for feasibility
% ========================================================================
fprintf('SECTION 8: Both Terminal Cost and Terminal Constraint (Small IC)\n');

N_list_sec8 = [2, 5, 10, 15, 30, 40, 80];
numN_sec8 = length(N_list_sec8);
colors_sec8 = lines(numN_sec8);

alpha_Vf_sec8 = 0.5 * (x0_small.' * Pterm * x0_small);

results_sec8 = cell(numN_sec8, 1);
costs_sec8 = zeros(numN_sec8, 1);

for iN = 1:numN_sec8
    Np = N_list_sec8(iN);
    fprintf('  MPC (Both Terminal Cost & Constraint) with N = %d\n', Np);
    
    x_nl = x0_small;
    X_hist = zeros(n, T_sim+1);
    dU_hist = zeros(m, T_sim);
    X_hist(:,1) = x_nl;
    J = 0;
    feasible_count = 0;
    
    for k = 1:T_sim
        x_dev = x_nl;
        [du_mpc, status] = solve_mpc_cvx_terminal(x_dev, Np, A, B, Q, R, Pterm, ...
                                                   Hx, hx, Hu, hu, alpha_Vf_sec8, Pterm);
        acceptable_status = {'Solved', 'Inaccurate/Solved', 'Inaccurate/Optimal', 'Optimal'};
        if any(strcmp(status, acceptable_status))
            du = du_mpc;
            feasible_count = feasible_count + 1;
            J = J + x_dev.'*Q*x_dev + du.'*R*du;
        else
            du = -K_lqr * x_dev;
        end
        dU_hist(:,k) = du;
        u_abs = u0 + du;
        
        u_fun = @(t_local) u_abs;
        f_nl = @(t_local, x) bicopterEOM_with_inputs(t_local, x, P, u_fun);
        [~, x_local] = ode45(f_nl, [0, Ts], x_nl);
        x_nl = x_local(end,:).';
        
        X_hist(:,k+1) = x_nl;
    end
    if feasible_count == T_sim
        J = J + X_hist(:,end).'*Pterm*X_hist(:,end);
    end
    
    results_sec8{iN}.X = X_hist;
    results_sec8{iN}.dU = dU_hist;
    results_sec8{iN}.N = Np;
    results_sec8{iN}.feasible_count = feasible_count;
    results_sec8{iN}.feasible_ratio = feasible_count / T_sim;
    costs_sec8(iN) = J;
end

% Plot Section 8 - Cost comparison
figure('Color', 'w', 'Name', 'Section 8 - Cost');
plot(N_list_sec8, costs_sec8, 'o-', 'LineWidth', 2, 'MarkerSize', 7);
hold on; grid on;
yline(J_lqr_sec7, 'k--', 'LineWidth', 2);
xlabel('Prediction Horizon N'); ylabel('Cost J');
title('Section 8: Cost - Both Terminal Cost and Constraint (Small IC)');
legend('MPC Cost', 'LQR Cost', 'Location', 'best');

% Plot Section 8 - States
figure('Color', 'w', 'Name', 'Section 8 - States');
sgtitle('Section 8: States - Both Terminal Cost and Constraint (Small IC)', 'FontWeight', 'bold');
for i = 1:n
    subplot(4,3,i); hold on; grid on;
    for iN = 1:numN_sec8
        plot(t_vec, results_sec8{iN}.X(i,:), 'LineWidth', 1.2, ...
             'Color', colors_sec8(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_vec, X_lqr_sec7(i,:), 'k--', 'LineWidth', 1.6);
    ylabel(state_labels{i});
    if i == 1
        legend([compose("N=%d", N_list_sec8), "LQR"], 'Location', 'bestoutside');
    end
    if i >= 10, xlabel('Time (s)'); end
end
fprintf('  Section 8 complete.\n\n');

%% ========================================================================
%   SECTION 9: ROBUSTNESS ANALYSIS - MASS UNCERTAINTY
% ========================================================================
fprintf('SECTION 9: Robustness Analysis - 10%% Mass Uncertainty\n');

% Create wrong model for MPC/LQR (10% mass error)
P_mpc = P;
P_mpc.m = 0.9 * P.m;    % -10% mass error

% Recompute linearization with wrong model
[A_cont_wrong, B_cont_wrong] = bicopter_linearize_continuous(P_mpc);
sys_c_wrong = ss(A_cont_wrong, B_cont_wrong, eye(12), zeros(12,4));
sys_d_wrong = c2d(sys_c_wrong, Ts, 'zoh');
A_wrong = sys_d_wrong.A;
B_wrong = sys_d_wrong.B;

% LQR with wrong model
[K_lqr_wrong, Pterm_wrong, ~] = dlqr(A_wrong, B_wrong, Q, R);

N_list_sec9 = [2, 5, 10, 15, 30, 40];
numN_sec9 = length(N_list_sec9);
colors_sec9 = lines(numN_sec9);

alpha_Vf_sec9 = 0.5 * (x0_small.' * Pterm_wrong * x0_small);

results_sec9 = cell(numN_sec9, 1);
costs_sec9 = zeros(numN_sec9, 1);

for iN = 1:numN_sec9
    Np = N_list_sec9(iN);
    fprintf('  MPC with model uncertainty, N = %d\n', Np);
    
    x_nl = x0_small;
    X_hist = zeros(n, T_sim+1);
    dU_hist = zeros(m, T_sim);
    X_hist(:,1) = x_nl;
    J = 0;
    feasible_count = 0;
    
    for k = 1:T_sim
        x_dev = x_nl;
        % Use WRONG model for MPC
        [du_mpc, status] = solve_mpc_cvx_terminal(x_dev, Np, A_wrong, B_wrong, Q, R, Pterm_wrong, ...
                                                   Hx, hx, Hu, hu, alpha_Vf_sec9, Pterm_wrong);
        acceptable_status = {'Solved', 'Inaccurate/Solved', 'Inaccurate/Optimal', 'Optimal'};
        if any(strcmp(status, acceptable_status))
            du = du_mpc;
            feasible_count = feasible_count + 1;
            J = J + x_dev.'*Q*x_dev + du.'*R*du;
        else
            du = -K_lqr_wrong * x_dev;
        end
        dU_hist(:,k) = du;
        u_abs = u0 + du;
        
        % Simulate TRUE plant
        u_fun = @(t_local) u_abs;
        f_nl = @(t_local, x) bicopterEOM_with_inputs(t_local, x, P, u_fun);  % True P!
        [~, x_local] = ode45(f_nl, [0, Ts], x_nl);
        x_nl = x_local(end,:).';
        
        X_hist(:,k+1) = x_nl;
    end
    if feasible_count == T_sim
        J = J + X_hist(:,end).'*Pterm_wrong*X_hist(:,end);
    end
    
    results_sec9{iN}.X = X_hist;
    results_sec9{iN}.dU = dU_hist;
    results_sec9{iN}.N = Np;
    results_sec9{iN}.feasible_count = feasible_count;
    results_sec9{iN}.feasible_ratio = feasible_count / T_sim;
    costs_sec9(iN) = J;
end

% LQR with wrong model on true plant
x_nl = x0_small;
X_lqr_sec9 = zeros(n, T_sim+1);
dU_lqr_sec9 = zeros(m, T_sim);
X_lqr_sec9(:,1) = x_nl;
J_lqr_sec9 = 0;

for k = 1:T_sim
    du = -K_lqr_wrong * x_nl;   % Wrong gain!
    dU_lqr_sec9(:,k) = du;
    u_abs = u0 + du;
    
    u_fun = @(t_local) u_abs;
    f_nl = @(t_local, x) bicopterEOM_with_inputs(t_local, x, P, u_fun);  % True P!
    [~, x_local] = ode45(f_nl, [0, Ts], x_nl);
    x_nl = x_local(end,:).';
    
    X_lqr_sec9(:,k+1) = x_nl;
    J_lqr_sec9 = J_lqr_sec9 + x_nl.'*Q*x_nl + du.'*R*du;
end
J_lqr_sec9 = J_lqr_sec9 + X_lqr_sec9(:,end).'*Pterm_wrong*X_lqr_sec9(:,end);

% Plot Section 9 - Cost comparison
figure('Color', 'w', 'Name', 'Section 9 - Cost');
plot(N_list_sec9, costs_sec9, 'o-', 'LineWidth', 2, 'MarkerSize', 7);
hold on; grid on;
yline(J_lqr_sec9, 'k--', 'LineWidth', 2);
xlabel('Prediction Horizon N'); ylabel('Cost J');
title('Section 9: Cost - Robustness Analysis (-10% Mass Uncertainty)');
legend('MPC Cost', 'LQR Cost', 'Location', 'best');

% Plot Section 9 - States
figure('Color', 'w', 'Name', 'Section 9 - States');
sgtitle('Section 9: States - Robustness Analysis (-10% Mass Uncertainty)', 'FontWeight', 'bold');
for i = 1:n
    subplot(4,3,i); hold on; grid on;
    for iN = 1:numN_sec9
        plot(t_vec, results_sec9{iN}.X(i,:), 'LineWidth', 1.2, ...
             'Color', colors_sec9(iN,:), 'LineStyle', styles{iN});
    end
    plot(t_vec, X_lqr_sec9(i,:), 'k--', 'LineWidth', 1.6);
    ylabel(state_labels{i});
    if i == 1
        legend([compose("N=%d", N_list_sec9), "LQR"], 'Location', 'bestoutside');
    end
    if i >= 10, xlabel('Time (s)'); end
end
fprintf('  Section 9 complete.\n\n');

%% ========================================================================
%   FINAL SUMMARY
% ========================================================================
fprintf('==========================================================\n');
fprintf('  ALL SIMULATIONS COMPLETE!\n');
fprintf('==========================================================\n');
fprintf('\n--- SUMMARY OF COSTS AND FEASIBILITY ---\n');
fprintf('(Cost only includes feasible MPC steps; terminal cost added only if 100%% feasible)\n\n');

fprintf('Section 2 (Unconstrained Linear):\n');
for iN = 1:numN_std
    fprintf('  MPC N=%2d: J = %.4e  (Feasible: %d/%d = %.1f%%)\n', ...
        N_list_standard(iN), costs_sec2(iN), ...
        results_sec2{iN}.feasible_count, T_sim, results_sec2{iN}.feasible_ratio*100);
end
fprintf('  LQR:      J = %.4e\n\n', J_lqr_sec2);

fprintf('Section 3 (Constrained Linear):\n');
for iN = 1:numN_std
    fprintf('  MPC N=%2d: J = %.4e  (Feasible: %d/%d = %.1f%%)\n', ...
        N_list_standard(iN), costs_sec3(iN), ...
        results_sec3{iN}.feasible_count, T_sim, results_sec3{iN}.feasible_ratio*100);
end
fprintf('  LQR:      J = %.4e\n\n', J_lqr_sec3);

fprintf('Section 4 (Unconstrained Nonlinear):\n');
for iN = 1:numN_std
    fprintf('  MPC N=%2d: J = %.4e  (Feasible: %d/%d = %.1f%%)\n', ...
        N_list_standard(iN), costs_sec4(iN), ...
        results_sec4{iN}.feasible_count, T_sim, results_sec4{iN}.feasible_ratio*100);
end
fprintf('  LQR:      J = %.4e\n\n', J_lqr_sec4);

fprintf('Section 5 (Constrained Nonlinear):\n');
for iN = 1:numN_ext
    fprintf('  MPC N=%3d: J = %.4e  (Feasible: %d/%d = %.1f%%)\n', ...
        N_list_extended(iN), costs_sec5(iN), ...
        results_sec5{iN}.feasible_count, T_sim, results_sec5{iN}.feasible_ratio*100);
end
fprintf('  LQR:       J = %.4e\n\n', J_lqr_sec5);

fprintf('Section 6 (P=Q Terminal Cost):\n');
for iN = 1:numN_ext
    fprintf('  MPC N=%3d: J = %.4e  (Feasible: %d/%d = %.1f%%)\n', ...
        N_list_extended(iN), costs_sec6(iN), ...
        results_sec6{iN}.feasible_count, T_sim, results_sec6{iN}.feasible_ratio*100);
end
fprintf('  LQR:       J = %.4e\n\n', J_lqr_sec6);

fprintf('Section 7 (Terminal Constraint Only - Small IC):\n');
for iN = 1:numN_sec7
    fprintf('  MPC N=%2d: J = %.4e  (Feasible: %d/%d = %.1f%%)\n', ...
        N_list_sec7(iN), costs_sec7(iN), ...
        results_sec7{iN}.feasible_count, T_sim, results_sec7{iN}.feasible_ratio*100);
end
fprintf('  LQR:      J = %.4e\n\n', J_lqr_sec7);

fprintf('Section 8 (Both Terminal Cost & Constraint - Small IC):\n');
for iN = 1:numN_sec8
    fprintf('  MPC N=%2d: J = %.4e  (Feasible: %d/%d = %.1f%%)\n', ...
        N_list_sec8(iN), costs_sec8(iN), ...
        results_sec8{iN}.feasible_count, T_sim, results_sec8{iN}.feasible_ratio*100);
end
fprintf('  LQR:      J = %.4e\n\n', J_lqr_sec7);

fprintf('Section 9 (Robustness - 10%% Mass Uncertainty):\n');
for iN = 1:numN_sec9
    fprintf('  MPC N=%2d: J = %.4e  (Feasible: %d/%d = %.1f%%)\n', ...
        N_list_sec9(iN), costs_sec9(iN), ...
        results_sec9{iN}.feasible_count, T_sim, results_sec9{iN}.feasible_ratio*100);
end
fprintf('  LQR:      J = %.4e\n\n', J_lqr_sec9);

fprintf('==========================================================\n');
fprintf('  Total figures generated: 28\n');
fprintf('==========================================================\n');

%% ========================================================================
%   LOCAL FUNCTION: solve_mpc_cvx_terminal
%   MPC solver with separate terminal constraint matrix
% ========================================================================
function [u_apply, status] = solve_mpc_cvx_terminal(x0, N, A, B, Q, R, Pterm_cost, ...
                                                     Hx, hx, Hu, hu, alpha_Vf, Pterm_constraint)
    [n, m] = size(B);
    
    has_state_constraints = ~isempty(Hx);
    has_input_constraints = ~isempty(Hu);
    has_terminal_constraint = (alpha_Vf < inf);
    
    cvx_begin quiet
        variable x(n, N+1)
        variable u(m, N)
        
        % Objective
        objective = 0;
        for k = 1:N
            objective = objective + 0.5*quad_form(x(:,k), Q) + 0.5*quad_form(u(:,k), R);
        end
        objective = objective + 0.5*quad_form(x(:,N+1), Pterm_cost);
        
        minimize(objective)
        
        subject to
            x(:,1) == x0;
            
            for k = 1:N
                x(:,k+1) == A*x(:,k) + B*u(:,k);
                
                if has_state_constraints
                    Hx * x(:,k) <= hx;
                end
                
                if has_input_constraints
                    Hu * u(:,k) <= hu;
                end
            end
            
            if has_state_constraints
                Hx * x(:,N+1) <= hx;
            end
            
            if has_terminal_constraint
                0.5 * quad_form(x(:,N+1), Pterm_constraint) <= alpha_Vf;
            end
    cvx_end
    
    if strcmp(cvx_status, 'Solved') || contains(cvx_status, 'Optimal')
        u_apply = u(:,1);
    else
        u_apply = zeros(m,1);
    end
    status = cvx_status;
end
