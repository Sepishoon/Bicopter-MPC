%% MPC Mini Project 2: Predictive Control Design and Robustness Analysis
% =========================================================================
% Implements LMPC, GPC, DMC, and LQR for tilt-rotor bicopter trajectory tracking
% Tests robustness under noise, model uncertainty, disturbance, and actuator fault
%
% Prediction Horizons Tested: Np = [5, 10, 20, 40, 80]
% Results shown are for the best horizon for each controller
%
% Controller Structures:
%   - LMPC: Fixed linearization at hover + feedforward (u = u_ff + du)
%   - LQR:  Fixed linearization at hover + feedforward (u = u_ff + du)
%   - GPC:  ARX model formulation, no feedforward
%   - DMC:  Cascade structure with fixed step response, no feedforward
%           (Uses different Q and R weights than LMPC/GPC/LQR)
%
% Uses external bicopterEOM and linearize_bicopter functions
% Author: Sepehr Mahfar
% =========================================================================

clear; clc; close all;
warning('off', 'all');

%% ======================== System Parameters ============================
P.m   = 0.296;          % Mass [kg]
P.g   = 9.81;           % Gravitational acceleration [m/s^2]
P.a   = 0.225;          % Rotor arm length [m]
P.h   = 0.0225;         % Rotor vertical offset [m]
P.S   = 0.25;           % Aerodynamic reference area [m^2]
P.CD  = 0.32;           % Drag coefficient [-]
P.rho = 1.2682;         % Air density [kg/m^3]
P.b   = 2.98e-6;        % Thrust coefficient [N/(rad/s)^2]
P.d   = 1.14e-7;        % Torque coefficient [Nm/(rad/s)^2]
P.Ixx = 0.0049;         % Moment of inertia about x-axis [kg*m^2]
P.Iyy = 0.0049;         % Moment of inertia about y-axis [kg*m^2]
P.Izz = 0.0088;         % Moment of inertia about z-axis [kg*m^2]
P.Ixz = 0.0026;         % Product of inertia [kg*m^2]
P.Ts  = 0.1;            % Sampling period [s]

%% ======================= Hover Equilibrium =============================
Omega_h = sqrt((P.m * P.g) / (2 * P.b));
u_hover = [Omega_h; Omega_h; 0; 0];
P.Omega_hover = Omega_h;

%% ======================== Input Constraints ============================
Omega_min = 0;
Omega_max = Omega_h * 1.3;
delta_max = 15 * pi/180;
delta_min = -delta_max;

U_MAX = [Omega_max; Omega_max; delta_max; delta_max];
U_MIN = [Omega_min; Omega_min; delta_min; delta_min];

%% ====================== Simulation Settings ============================
Ts = P.Ts;
T_sim = 40;
N_sim = floor(T_sim / Ts);
t_vec = (0:N_sim) * Ts;

%% =================== Reference Trajectory Setup ========================
% Polynomial trajectory: p(t) = a*t^2 + b*t + c
Traj.a_pn = 0.05;  Traj.b_pn = 0.1;  Traj.c_pn = 1;
Traj.a_pe = 0.05;  Traj.b_pe = 0.1;  Traj.c_pe = 1;
Traj.a_pd = -0.05; Traj.b_pd = -0.1; Traj.c_pd = -1;

%% ======================== Controller Parameters ========================
Np_list = [5, 10, 20, 40, 80];  % Prediction horizons
Nu = 50;                         % Control horizon
n = 12; m = 4;

%% ========================== Cost Weights ===============================
Q = diag([10 10 50, 1 1 5, 20 20 10, 1 1 1]);
R = diag([1e-4 1e-4 1e-2 1e-2]);

%% ======================== Scenario Configurations ======================
scenarios = struct();
scenarios(1).name = 'Nominal';
scenarios(1).mass_factor = 1.0;
scenarios(1).noise_std = 0;
scenarios(1).disturbance_time = inf;
scenarios(1).actuator_fault = false;

scenarios(2).name = 'Measurement Noise';
scenarios(2).mass_factor = 1.0;
scenarios(2).noise_std = [0.02; 0.02; 0.02; 0.01; 0.01; 0.01; 0.005; 0.005; 0.005; 0.01; 0.01; 0.01];
scenarios(2).disturbance_time = inf;
scenarios(2).actuator_fault = false;

scenarios(3).name = 'Model Uncertainty';
scenarios(3).mass_factor = 0.8;  % 20% mass reduction
scenarios(3).noise_std = 0;
scenarios(3).disturbance_time = inf;
scenarios(3).actuator_fault = false;

scenarios(4).name = 'External Disturbance';
scenarios(4).mass_factor = 1.0;
scenarios(4).noise_std = 0;
scenarios(4).disturbance_time = 10;  % Disturbance at t=10s
scenarios(4).actuator_fault = false;

scenarios(5).name = 'Actuator Fault';
scenarios(5).mass_factor = 1.0;
scenarios(5).noise_std = 0;
scenarios(5).disturbance_time = inf;
scenarios(5).actuator_fault = true;  % Rotor 1 at 90% efficiency

num_scenarios = length(scenarios);

%% ======================== Saturation Function ==========================
saturate = @(u) [
    min(max(u(1), Omega_min), Omega_max);
    min(max(u(2), Omega_min), Omega_max);
    min(max(u(3), delta_min), delta_max);
    min(max(u(4), delta_min), delta_max)];

%% ========================================================================
%                    FIXED LINEARIZATION AT INITIAL REFERENCE
% =========================================================================
[x0, u0_ff] = get_feasible_reference(0, Traj, P);
[Ad_fixed, Bd_fixed] = linearize_bicopter(P, x0, u0_ff);

% LQR gain for LMPC/LQR (with feedforward)
[K_lqr, ~, ~] = dlqr(Ad_fixed, Bd_fixed, Q, R);

%% ========================================================================
%                    DMC STEP RESPONSE COMPUTATION
% =========================================================================
fprintf('Computing DMC step response...\n');
N_step = 60;
ny_obs = 3;   % pn, pe, pd (position outputs for DMC)
nu_dmc = 4;   % phi, theta, psi, pd (DMC outputs)
dmc_to_state = [7, 8, 9, 3];  % DMC output to state index mapping

% LQR for DMC inner loop (tracks attitude references)
Q_lqr_inner = diag([0.1, 0.1, 200, 5, 5, 5, 300, 300, 100, 10, 10, 10]);
R_lqr_inner = diag([1e-5, 1e-5, 0.1, 0.1]);
[K_lqr_inner, ~, ~] = dlqr(Ad_fixed, Bd_fixed, Q_lqr_inner, R_lqr_inner);

x_eq = zeros(n, 1);
step_size = 0.1;
S_dmc = zeros(N_step, ny_obs, nu_dmc);
for j = 1:nu_dmc
    x_sim = x_eq;
    x_ref_sim = x_eq;
    state_idx = dmc_to_state(j);
    x_ref_sim(state_idx) = x_ref_sim(state_idx) + step_size;

    for k = 1:N_step
        u_ctrl = u_hover - K_lqr_inner * (x_sim - x_ref_sim);
        u_ctrl = saturate(u_ctrl);
        x_sim = simulate_ode45(x_sim, u_ctrl, P, Ts, zeros(n,1));
        S_dmc(k, :, j) = (x_sim(1:3)' - x_eq(1:3)') / step_size;
    end
end
fprintf('DMC step response computed.\n');

%% ========================================================================
%                    STORAGE AND INITIALIZATION
% =========================================================================
all_results = struct();
controller_names = {'LMPC', 'GPC', 'DMC', 'LQR'};
num_controllers = 4;

fprintf('=================================================================\n');
fprintf('   MPC MINI PROJECT 2: PREDICTIVE CONTROL ROBUSTNESS ANALYSIS\n');
fprintf('=================================================================\n');
fprintf('Controllers: LMPC, GPC, DMC, LQR\n');
fprintf('Horizons: [%s]\n', num2str(Np_list));
fprintf('Scenarios: Nominal, Noise, Uncertainty, Disturbance, Fault\n');
fprintf('=================================================================\n');

%% ========================================================================
%                    MAIN SIMULATION LOOP
% =========================================================================
for sc = 1:num_scenarios
    scenario = scenarios(sc);
    fprintf('\n==================== SCENARIO: %s ====================\n', scenario.name);

    % Plant parameters (with uncertainty)
    P_plant = P;
    P_plant.m = P.m * scenario.mass_factor;

    results_sc = struct();

    %% Run each controller with each horizon
    for ctrl = 1:num_controllers
        ctrl_name = controller_names{ctrl};
        fprintf('\n--- Controller: %s ---\n', ctrl_name);

        best_cost = inf;
        best_result = [];
        best_Np = 0;

        for iN = 1:length(Np_list)
            Np = Np_list(iN);

            % LQR doesn't use horizon
            if strcmp(ctrl_name, 'LQR') && iN > 1
                continue;
            end

            Nu_eff = min(Nu, Np);

            % Initial state
            x_state = x0;

            % Storage
            X = zeros(n, N_sim+1);
            U = zeros(m, N_sim);
            X(:,1) = x_state;

            % Controller-specific initialization
            if strcmp(ctrl_name, 'DMC')
                dmc_out = [0; 0; 0; x_eq(3)];
                past_delta_u = {};
                att_max = 30 * pi / 180;

                % DMC weights and matrices
                Qy_dmc = diag([50, 50, 100]);
                Ru_dmc = diag([500, 500, 200, 50]);
                Lambda_dmc = diag([5000, 5000, 2000, 500]);
                Nc_dmc = min(15, Np);

                % Build DMC G matrix (fixed step response)
                N_ext = max(N_step, Np + Nc_dmc);
                S_ext = zeros(N_ext, ny_obs, nu_dmc);
                S_ext(1:N_step, :, :) = S_dmc;
                for kk = N_step+1:N_ext
                    S_ext(kk, :, :) = S_dmc(end, :, :);
                end

                G_dmc = zeros(Np * ny_obs, Nc_dmc * nu_dmc);
                for i = 1:Np
                    for j = 1:Nc_dmc
                        if j <= i
                            step_idx = i - j + 1;
                            G_dmc((i-1)*ny_obs+1:i*ny_obs, (j-1)*nu_dmc+1:j*nu_dmc) = squeeze(S_ext(step_idx, :, :));
                        end
                    end
                end

                Qbar_dmc = kron(eye(Np), Qy_dmc);
                Rbar_dmc = kron(eye(Nc_dmc), Ru_dmc);

                if Nc_dmc > 1
                    D_dmc = zeros((Nc_dmc - 1) * nu_dmc, Nc_dmc * nu_dmc);
                    for ii = 1:Nc_dmc-1
                        D_dmc((ii-1)*nu_dmc+1:ii*nu_dmc, (ii-1)*nu_dmc+1:ii*nu_dmc) = -eye(nu_dmc);
                        D_dmc((ii-1)*nu_dmc+1:ii*nu_dmc, ii*nu_dmc+1:(ii+1)*nu_dmc) = eye(nu_dmc);
                    end
                    Lbar_dmc = kron(eye(Nc_dmc - 1), Lambda_dmc);
                    move_sup = D_dmc' * Lbar_dmc * D_dmc;
                else
                    move_sup = zeros(Nc_dmc * nu_dmc);
                end

                H_dmc = G_dmc' * Qbar_dmc * G_dmc + Rbar_dmc + move_sup;
                H_dmc = 0.5 * (H_dmc + H_dmc') + 1e-6 * eye(size(H_dmc, 1));
            end

            % Simulation loop
            for k = 1:N_sim
                t_now = (k-1) * Ts;

                % Get feasible reference
                [x_ref_now, u_ref_now] = get_feasible_reference(t_now, Traj, P);

                % Measurement with noise
                x_meas = x_state;
                if scenario.noise_std ~= 0
                    x_meas = x_state + scenario.noise_std .* randn(n, 1);
                end

                % Compute control based on controller type
                switch ctrl_name
                    case 'LMPC'
                        % LMPC: Fixed linearization + feedforward
                        u_ctrl = lmpc_controller(x_meas, x_ref_now, u_ref_now, t_now, Traj, P, ...
                                                 Np, Nu_eff, Ad_fixed, Bd_fixed, Q, R, U_MIN, U_MAX, K_lqr);

                    case 'GPC'
                        % GPC: Fixed linearization, no feedforward
                        u_ctrl = gpc_controller(x_meas, t_now, Traj, P, Np, Nu_eff, ...
                                                Ad_fixed, Bd_fixed, Q, R, U_MIN, U_MAX, u_hover, K_lqr);

                    case 'DMC'
                        % DMC: Cascade controller (no feedforward)
                        y_now = x_meas(1:3);

                        % Build position reference over horizon
                        Y_ref_dmc = zeros(Np * ny_obs, 1);
                        for i = 1:Np
                            t_future = t_now + i * Ts;
                            [ref_future, ~] = get_feasible_reference(t_future, Traj, P);
                            Y_ref_dmc((i-1)*ny_obs+1:i*ny_obs) = ref_future(1:3);
                        end

                        % Free response
                        Y_free = zeros(Np * ny_obs, 1);
                        for i = 1:Np
                            y_pred = y_now;
                            for mm = 1:length(past_delta_u)
                                du_past = past_delta_u{mm};
                                steps_ago = mm;
                                idx_now_s = min(steps_ago, N_step);
                                idx_future_s = min(steps_ago + i, N_step);
                                if idx_future_s > idx_now_s
                                    delta_S = squeeze(S_ext(idx_future_s, :, :) - S_ext(idx_now_s, :, :));
                                    y_pred = y_pred + delta_S * du_past;
                                end
                            end
                            Y_free((i-1)*ny_obs+1:i*ny_obs) = y_pred;
                        end

                        % Solve DMC
                        e_dmc = Y_ref_dmc - Y_free;
                        f_dmc = -G_dmc' * Qbar_dmc * e_dmc;
                        dU_dmc = H_dmc \ (-f_dmc);

                        d_u = dU_dmc(1:nu_dmc);
                        new_dmc_out = dmc_out + d_u;

                        % Apply attitude bounds
                        new_dmc_out(1) = max(min(new_dmc_out(1), att_max), -att_max);
                        new_dmc_out(2) = max(min(new_dmc_out(2), att_max), -att_max);
                        new_dmc_out(3) = max(min(new_dmc_out(3), att_max), -att_max);

                        d_u_actual = new_dmc_out - dmc_out;
                        dmc_out = new_dmc_out;

                        past_delta_u = [{d_u_actual}, past_delta_u];
                        if length(past_delta_u) > N_step
                            past_delta_u = past_delta_u(1:N_step);
                        end

                        % Inner LQR with DMC attitude references
                        x_ref_lqr = zeros(12, 1);
                        x_ref_lqr(3) = dmc_out(4);   % pd from DMC
                        x_ref_lqr(7) = dmc_out(1);   % phi from DMC
                        x_ref_lqr(8) = dmc_out(2);   % theta from DMC
                        x_ref_lqr(9) = dmc_out(3);   % psi from DMC

                        u_ctrl = u_hover - K_lqr_inner * (x_meas - x_ref_lqr);

                    case 'LQR'
                        % LQR: Fixed linearization + feedforward
                        dx = x_meas - x_ref_now;
                        du = -K_lqr * dx;
                        u_ctrl = u_ref_now + du;
                end

                % Apply saturation
                u_sat = saturate(u_ctrl);

                % Apply actuator fault (rotor 1 at 90%)
                if scenario.actuator_fault
                    u_sat(1) = u_sat(1) * 0.9;
                end

                % Apply disturbance
                disturbance = zeros(n, 1);
                if t_now >= scenario.disturbance_time && t_now < scenario.disturbance_time + 2
                    disturbance(4:6) = [0.5; 0.5; -0.3];
                end

                U(:,k) = u_sat;

                % Propagate plant dynamics using ode45
                x_state = simulate_ode45(x_state, u_sat, P_plant, Ts, disturbance);
                X(:,k+1) = x_state;
            end

            % Compute cost
            J = compute_cost(X, U, t_vec, Traj, P, Q, R);

            if J < best_cost
                best_cost = J;
                best_result.X = X;
                best_result.U = U;
                best_Np = Np;
            end

            fprintf('  Np=%3d: J=%.2f\n', Np, J);
        end

        % Store best result
        results_sc(ctrl).name = ctrl_name;
        results_sc(ctrl).X = best_result.X;
        results_sc(ctrl).U = best_result.U;
        results_sc(ctrl).cost = best_cost;
        results_sc(ctrl).best_Np = best_Np;
    end

    all_results(sc).scenario = scenario.name;
    all_results(sc).results = results_sc;

    %% Compute metrics
    fprintf('\n--- Performance Metrics ---\n');
    Ref = zeros(n, N_sim+1);
    for k = 1:N_sim+1
        [Ref(:,k), ~] = get_feasible_reference(t_vec(k), Traj, P);
    end

    for ctrl = 1:num_controllers
        X = results_sc(ctrl).X;
        metrics = compute_metrics(X, Ref, t_vec);
        results_sc(ctrl).metrics = metrics;
        fprintf('  %s: ISE=%.2f, IAE=%.2f, MaxErr=%.3f, OS=%.1f%%\n', ...
            results_sc(ctrl).name, metrics.ISE, metrics.IAE, metrics.max_err, metrics.overshoot*100);
    end

    all_results(sc).results = results_sc;
end

%% ========================================================================
%                    GENERATE AND SAVE PLOTS
% =========================================================================
fprintf('\n==================== GENERATING PLOTS ====================\n');
image_path = '/Users/sepehrmahfar/Documents/SUT/Semester 9/MPC/Mini Projects/2/Final/Report/Images/';

% Compute reference for plotting
Ref = zeros(n, N_sim+1);
U_ref = zeros(m, N_sim);
for k = 1:N_sim+1
    [Ref(:,k), ~] = get_feasible_reference(t_vec(k), Traj, P);
end
for k = 1:N_sim
    [~, U_ref(:,k)] = get_feasible_reference(t_vec(k), Traj, P);
end

colors = [0 0.4470 0.7410; 0.8500 0.3250 0.0980; 0.4660 0.6740 0.1880; 0.4940 0.1840 0.5560];
conv_factor = [1 1 1, 1 1 1, 180/pi 180/pi 180/pi, 180/pi 180/pi 180/pi];
state_labels = {'$p_n$ (m)', '$p_e$ (m)', '$p_d$ (m)', '$u$ (m/s)', '$v$ (m/s)', '$w$ (m/s)', ...
                '$\phi$ (deg)', '$\theta$ (deg)', '$\psi$ (deg)', '$p$ (deg/s)', '$q$ (deg/s)', '$r$ (deg/s)'};

for sc = 1:num_scenarios
    scenario_name = all_results(sc).scenario;
    scenario_name_clean = strrep(scenario_name, ' ', '_');
    results_sc = all_results(sc).results;

    %% State Trajectories Plot
    figure('Position', [50 50 1400 900], 'Visible', 'on');
    for i = 1:12
        subplot(4, 3, i); hold on; grid on;
        plot(t_vec, Ref(i,:)*conv_factor(i), 'k--', 'LineWidth', 2);
        for ctrl = 1:num_controllers
            plot(t_vec, results_sc(ctrl).X(i,:)*conv_factor(i), 'Color', colors(ctrl,:), 'LineWidth', 1.5);
        end
        ylabel(state_labels{i}, 'Interpreter', 'latex', 'FontSize', 12);
        xlabel('Time (s)', 'FontSize', 11);
        set(gca, 'FontSize', 10);
        if i == 1
            legend(['Ref', controller_names], 'Location', 'best', 'FontSize', 9);
        end
    end
    sgtitle(sprintf('%s: State Trajectories', scenario_name), 'FontSize', 16, 'FontWeight', 'bold');

    %% Control Inputs Plot
    figure('Position', [50 50 1200 700], 'Visible', 'on');
    input_labels = {'$\Omega_1$ (rad/s)', '$\Omega_2$ (rad/s)', '$\delta_1$ (deg)', '$\delta_2$ (deg)'};
    input_conv = [1 1 180/pi 180/pi];
    input_limits = [Omega_min Omega_max; Omega_min Omega_max; delta_min*180/pi delta_max*180/pi; delta_min*180/pi delta_max*180/pi];

    for i = 1:4
        subplot(2, 2, i); hold on; grid on;
        for ctrl = 1:num_controllers
            plot(t_vec(1:end-1), results_sc(ctrl).U(i,:)*input_conv(i), 'Color', colors(ctrl,:), 'LineWidth', 1.5);
        end
        yline(input_limits(i,1), 'r--', 'LineWidth', 1.5);
        yline(input_limits(i,2), 'r--', 'LineWidth', 1.5);
        ylabel(input_labels{i}, 'Interpreter', 'latex', 'FontSize', 13);
        xlabel('Time (s)', 'FontSize', 12);
        set(gca, 'FontSize', 11);
        if i == 1
            legend([controller_names, 'Limits'], 'Location', 'best', 'FontSize', 10);
        end
    end
    sgtitle(sprintf('%s: Control Inputs', scenario_name), 'FontSize', 16, 'FontWeight', 'bold');

    %% Position Error Plot
    figure('Position', [50 50 900 450], 'Visible', 'on');
    hold on; grid on;
    for ctrl = 1:num_controllers
        pos_err = sqrt(sum((results_sc(ctrl).X(1:3,:) - Ref(1:3,:)).^2, 1));
        plot(t_vec, pos_err, 'Color', colors(ctrl,:), 'LineWidth', 2);
    end
    xlabel('Time (s)', 'FontSize', 14);
    ylabel('Position Error (m)', 'FontSize', 14);
    title(sprintf('%s: Position Tracking Error', scenario_name), 'FontSize', 16, 'FontWeight', 'bold');
    legend(controller_names, 'Location', 'best', 'FontSize', 12);
    set(gca, 'FontSize', 12);

    fprintf('  Generated plots for scenario: %s\n', scenario_name);
end

%% ========================================================================
%                    COMPREHENSIVE COMPARISON TABLE
% =========================================================================
fprintf('\n==================== COMPREHENSIVE COMPARISON TABLE ====================\n');

% Print LaTeX table header
fprintf('\n%% LaTeX Table - Copy this to your report:\n');
fprintf('\\begin{table}[h]\n');
fprintf('\\centering\n');
fprintf('\\caption{Comprehensive Performance Comparison}\n');
fprintf('\\label{tab:comprehensive}\n');
fprintf('\\begin{tabular}{@{}llcccc@{}}\n');
fprintf('\\toprule\n');
fprintf('Scenario & Metric & LMPC & GPC & DMC & LQR \\\\ \\midrule\n');

for sc = 1:num_scenarios
    scenario_short = scenarios(sc).name;
    if length(scenario_short) > 12
        scenario_short = scenario_short(1:12);
    end
    results_sc = all_results(sc).results;

    % Cost
    fprintf('\\multirow{4}{*}{%s}\n', scenario_short);
    fprintf('& Cost & %.1f & %.1f & %.1e & %.1f \\\\\n', ...
        results_sc(1).cost, results_sc(2).cost, results_sc(3).cost, results_sc(4).cost);

    % ISE
    fprintf('& ISE & %.2f & %.2f & %.1f & %.2f \\\\\n', ...
        results_sc(1).metrics.ISE, results_sc(2).metrics.ISE, ...
        results_sc(3).metrics.ISE, results_sc(4).metrics.ISE);

    % IAE
    fprintf('& IAE & %.2f & %.2f & %.1f & %.2f \\\\\n', ...
        results_sc(1).metrics.IAE, results_sc(2).metrics.IAE, ...
        results_sc(3).metrics.IAE, results_sc(4).metrics.IAE);

    % Max Error
    fprintf('& Max Err & %.3f & %.3f & %.2f & %.3f \\\\\n', ...
        results_sc(1).metrics.max_err, results_sc(2).metrics.max_err, ...
        results_sc(3).metrics.max_err, results_sc(4).metrics.max_err);

    if sc < num_scenarios
        fprintf('\\midrule\n');
    end
end

fprintf('\\bottomrule\n');
fprintf('\\end{tabular}\n');
fprintf('\\end{table}\n\n');

%% Performance Summary Console Output
fprintf('\n==================== PERFORMANCE SUMMARY ====================\n');
fprintf('%-20s', 'Scenario');
for ctrl = 1:num_controllers
    fprintf('%-15s', controller_names{ctrl});
end
fprintf('\n');
fprintf('%s\n', repmat('-', 1, 80));

for sc = 1:num_scenarios
    fprintf('%-20s', all_results(sc).scenario);
    for ctrl = 1:num_controllers
        fprintf('J=%-12.1f', all_results(sc).results(ctrl).cost);
    end
    fprintf('\n');
end
fprintf('%s\n', repmat('=', 1, 80));

%% Cost Comparison Bar Plot (excluding DMC for better visualization)
figure('Position', [50 50 1000 500], 'Visible', 'on');
costs_matrix = zeros(num_scenarios, num_controllers);
for sc = 1:num_scenarios
    for ctrl = 1:num_controllers
        costs_matrix(sc, ctrl) = all_results(sc).results(ctrl).cost;
    end
end

% Plot without DMC for better scale
costs_no_dmc = costs_matrix(:, [1,2,4]);
bar(costs_no_dmc);
set(gca, 'XTickLabel', {scenarios.name}, 'FontSize', 11);
ylabel('Closed-Loop Cost', 'FontSize', 14);
legend({'LMPC', 'GPC', 'LQR'}, 'Location', 'best', 'FontSize', 12);
title('Cost Comparison Across Scenarios (DMC excluded)', 'FontSize', 16, 'FontWeight', 'bold');
set(gca, 'FontSize', 12);
grid on;

%% Cost Comparison with all controllers (log scale for DMC)
figure('Position', [50 50 1000 500], 'Visible', 'on');
bar(log10(costs_matrix + 1));
set(gca, 'XTickLabel', {scenarios.name}, 'FontSize', 11);
ylabel('log_{10}(Cost)', 'FontSize', 14);
legend(controller_names, 'Location', 'best', 'FontSize', 12);
title('Cost Comparison (Log Scale)', 'FontSize', 16, 'FontWeight', 'bold');
set(gca, 'FontSize', 12);
grid on;

%% Metrics Comparison Plot
figure('Position', [50 50 1200 600], 'Visible', 'on');
metrics_names = {'ISE', 'IAE', 'Max Error', 'Overshoot (%)'};
for metric_idx = 1:4
    subplot(2, 2, metric_idx);
    data = zeros(num_scenarios, num_controllers);
    for sc = 1:num_scenarios
        for ctrl = 1:num_controllers
            switch metric_idx
                case 1, data(sc, ctrl) = all_results(sc).results(ctrl).metrics.ISE;
                case 2, data(sc, ctrl) = all_results(sc).results(ctrl).metrics.IAE;
                case 3, data(sc, ctrl) = all_results(sc).results(ctrl).metrics.max_err;
                case 4, data(sc, ctrl) = all_results(sc).results(ctrl).metrics.overshoot * 100;
            end
        end
    end
    % Exclude DMC for better visualization
    data_no_dmc = data(:, [1,2,4]);
    bar(data_no_dmc);
    set(gca, 'XTickLabel', {scenarios.name}, 'FontSize', 10);
    ylabel(metrics_names{metric_idx}, 'FontSize', 12);
    if metric_idx == 1
        legend({'LMPC', 'GPC', 'LQR'}, 'Location', 'best', 'FontSize', 10);
    end
    title(metrics_names{metric_idx}, 'FontSize', 13, 'FontWeight', 'bold');
    set(gca, 'FontSize', 10);
    grid on;
end
sgtitle('Performance Metrics Comparison (DMC excluded)', 'FontSize', 16, 'FontWeight', 'bold');

%% Combined States Plot for All Scenarios (Position only)
figure('Position', [50 50 1400 800], 'Visible', 'on');
for sc = 1:num_scenarios
    results_sc = all_results(sc).results;

    % pn
    subplot(num_scenarios, 3, (sc-1)*3 + 1); hold on; grid on;
    plot(t_vec, Ref(1,:), 'k--', 'LineWidth', 1.5);
    for ctrl = 1:num_controllers
        plot(t_vec, results_sc(ctrl).X(1,:), 'Color', colors(ctrl,:), 'LineWidth', 1);
    end
    ylabel('$p_n$ (m)', 'Interpreter', 'latex', 'FontSize', 11);
    set(gca, 'FontSize', 9);
    if sc == 1
        title('North Position', 'FontSize', 12, 'FontWeight', 'bold');
        legend(['Ref', controller_names], 'Location', 'best', 'FontSize', 8);
    end
    if sc == num_scenarios
        xlabel('Time (s)', 'FontSize', 11);
    end
    text(-0.15, 0.5, scenarios(sc).name, 'Units', 'normalized', 'Rotation', 90, ...
        'HorizontalAlignment', 'center', 'FontSize', 10);

    % pe
    subplot(num_scenarios, 3, (sc-1)*3 + 2); hold on; grid on;
    plot(t_vec, Ref(2,:), 'k--', 'LineWidth', 1.5);
    for ctrl = 1:num_controllers
        plot(t_vec, results_sc(ctrl).X(2,:), 'Color', colors(ctrl,:), 'LineWidth', 1);
    end
    ylabel('$p_e$ (m)', 'Interpreter', 'latex', 'FontSize', 11);
    set(gca, 'FontSize', 9);
    if sc == 1
        title('East Position', 'FontSize', 12, 'FontWeight', 'bold');
    end
    if sc == num_scenarios
        xlabel('Time (s)', 'FontSize', 11);
    end

    % pd
    subplot(num_scenarios, 3, (sc-1)*3 + 3); hold on; grid on;
    plot(t_vec, Ref(3,:), 'k--', 'LineWidth', 1.5);
    for ctrl = 1:num_controllers
        plot(t_vec, results_sc(ctrl).X(3,:), 'Color', colors(ctrl,:), 'LineWidth', 1);
    end
    ylabel('$p_d$ (m)', 'Interpreter', 'latex', 'FontSize', 11);
    set(gca, 'FontSize', 9);
    if sc == 1
        title('Altitude', 'FontSize', 12, 'FontWeight', 'bold');
    end
    if sc == num_scenarios
        xlabel('Time (s)', 'FontSize', 11);
    end
end
sgtitle('Position Tracking Across All Scenarios', 'FontSize', 16, 'FontWeight', 'bold');

%% Combined Inputs Plot for All Scenarios
figure('Position', [50 50 1400 800], 'Visible', 'on');
input_labels_short = {'\Omega_1', '\Omega_2', '\delta_1', '\delta_2'};
input_conv = [1 1 180/pi 180/pi];

for sc = 1:num_scenarios
    results_sc = all_results(sc).results;

    for inp = 1:4
        subplot(num_scenarios, 4, (sc-1)*4 + inp); hold on; grid on;
        for ctrl = 1:num_controllers
            plot(t_vec(1:end-1), results_sc(ctrl).U(inp,:)*input_conv(inp), ...
                'Color', colors(ctrl,:), 'LineWidth', 1);
        end
        if inp <= 2
            yline(Omega_min, 'r--', 'LineWidth', 0.5);
            yline(Omega_max, 'r--', 'LineWidth', 0.5);
        else
            yline(delta_min*180/pi, 'r--', 'LineWidth', 0.5);
            yline(delta_max*180/pi, 'r--', 'LineWidth', 0.5);
        end
        set(gca, 'FontSize', 9);
        if sc == 1
            title(input_labels_short{inp}, 'FontSize', 11, 'FontWeight', 'bold');
            if inp == 1
                legend(controller_names, 'Location', 'best', 'FontSize', 7);
            end
        end
        if sc == num_scenarios
            xlabel('Time (s)', 'FontSize', 10);
        end
        if inp == 1
            text(-0.2, 0.5, scenarios(sc).name, 'Units', 'normalized', 'Rotation', 90, ...
                'HorizontalAlignment', 'center', 'FontSize', 10);
        end
    end
end
sgtitle('Control Inputs Across All Scenarios', 'FontSize', 16, 'FontWeight', 'bold');

fprintf('\n==================== SIMULATION COMPLETE ====================\n');
fprintf('All plots are now displayed.\n');

%% ========================================================================
%                           LOCAL FUNCTIONS
%% ========================================================================

function x_next = simulate_ode45(x, u, P, Ts, disturbance)
    % Simulate one time step using ode45 with external bicopterEOM
    u_fun = @(t) u;
    options = odeset('RelTol', 1e-6, 'AbsTol', 1e-8);
    [~, X_out] = ode45(@(t, x) bicopterEOM(t, x, P, u_fun) + [zeros(3,1); disturbance(4:6); zeros(6,1)], ...
                       [0, Ts], x, options);
    x_next = X_out(end, :)';
end

function u = lmpc_controller(x_meas, x_ref, u_ref, t_now, Traj, P, Np, Nu_eff, Ad, Bd, Q, R, U_MIN, U_MAX, K_lqr)
    % LMPC: Linear MPC with fixed linearization + feedforward
    % Control law: u = u_ref + du (feedforward + feedback)
    n = 12; m = 4; Ts = P.Ts;

    % Current state deviation from reference
    dx0 = x_meas - x_ref;

    % Build prediction matrices using fixed Ad, Bd
    Sx = zeros(n * Np, n);
    Su = zeros(n * Np, m * Nu_eff);

    A_powers = cell(Np+1, 1);
    A_powers{1} = eye(n);
    for j = 1:Np
        A_powers{j+1} = Ad * A_powers{j};
        Sx((j-1)*n+1:j*n, :) = A_powers{j+1};
    end

    for j = 1:Np
        for i = 1:min(j, Nu_eff)
            if j == i
                markov = Bd;
            else
                markov = A_powers{j-i+1} * Bd;
            end
            Su((j-1)*n+1:j*n, (i-1)*m+1:i*m) = markov;
        end
    end

    % Build reference trajectory over horizon
    U_ref_horizon = zeros(m * Nu_eff, 1);
    for j = 1:Nu_eff
        t_j = t_now + (j-1) * Ts;
        [~, u_ref_j] = get_feasible_reference(t_j, Traj, P);
        U_ref_horizon((j-1)*m+1:j*m) = u_ref_j;
    end

    % QP formulation
    Q_bar = kron(eye(Np), Q);
    R_bar = kron(eye(Nu_eff), R);

    H = Su' * Q_bar * Su + R_bar;
    H = (H + H') / 2 + 1e-6 * eye(size(H, 1));

    X_free = Sx * dx0;
    f = Su' * Q_bar * X_free;

    % Input constraints: U_MIN <= u_ref + du <= U_MAX
    lb = zeros(m * Nu_eff, 1);
    ub = zeros(m * Nu_eff, 1);
    for j = 1:Nu_eff
        idx = (j-1)*m+1:j*m;
        u_ref_j = U_ref_horizon(idx);
        lb(idx) = U_MIN - u_ref_j;
        ub(idx) = U_MAX - u_ref_j;
    end

    % Solve QP
    options = optimoptions('quadprog', 'Display', 'off', 'Algorithm', 'interior-point-convex');
    [dU_opt, ~, exitflag] = quadprog(H, f, [], [], [], [], lb, ub, [], options);

    if exitflag > 0
        du = dU_opt(1:m);
    else
        % Fallback to LQR
        du = -K_lqr * dx0;
    end

    % Apply: u = u_ref + du (feedforward + feedback)
    u = u_ref + du;
end

function u = gpc_controller(x_meas, t_now, Traj, P, Np, Nu, Ad, Bd, Q, R, U_MIN, U_MAX, u_eq, K_lqr)
    % GPC: Generalized Predictive Control using ARX model (no feedforward)
    % Uses state-space representation derived from discrete ARX model
    n = 12; m = 4; Ts = P.Ts;

    Wy = diag(diag(Q));
    lambda_val = 1e-4;

    % Build G matrix
    G = zeros(n * Np, m * Nu);
    for i = 1:Np
        for j = 1:Nu
            if i >= j
                markov = Ad^(i-j) * Bd;
                G((i-1)*n+1:i*n, (j-1)*m+1:j*m) = markov;
            end
        end
    end

    % QP matrices
    Q_bar = kron(eye(Np), Wy);
    R_bar = lambda_val * eye(m * Nu);

    H_qp = 2 * (G' * Q_bar * G + R_bar);
    H_qp = (H_qp + H_qp') / 2 + 1e-6 * eye(size(H_qp, 1));

    % Build reference
    Y_ref = zeros(n * Np, 1);
    for i = 1:Np
        t_future = t_now + i * Ts;
        [x_ref_future, ~] = get_feasible_reference(t_future, Traj, P);
        Y_ref((i-1)*n+1:i*n) = x_ref_future;
    end

    % Free response
    Y_free = zeros(n * Np, 1);
    x_free = x_meas;
    for i = 1:Np
        x_free = Ad * x_free;
        Y_free((i-1)*n+1:i*n) = x_free;
    end

    E = Y_ref - Y_free;
    f_qp = -2 * G' * Q_bar * E;

    % Check for NaN/Inf
    if any(~isfinite(H_qp(:))) || any(~isfinite(f_qp))
        [x_ref_now, ~] = get_feasible_reference(t_now, Traj, P);
        dx = x_meas - x_ref_now;
        u = u_eq - K_lqr * dx;
        return;
    end

    % Constraints
    U_MAX_dev = U_MAX - u_eq;
    U_MIN_dev = U_MIN - u_eq;
    M_constraint = kron(tril(ones(Nu)), eye(m));
    A_ineq = [M_constraint; -M_constraint];
    b_ineq = [repmat(U_MAX_dev, Nu, 1); -repmat(U_MIN_dev, Nu, 1)];

    options = optimoptions('quadprog', 'Display', 'off', 'Algorithm', 'interior-point-convex');
    [delta_U_opt, ~, exitflag] = quadprog(H_qp, f_qp, A_ineq, b_ineq, [], [], [], [], [], options);

    if exitflag > 0
        delta_u = delta_U_opt(1:m);
    else
        [x_ref_now, ~] = get_feasible_reference(t_now, Traj, P);
        dx = x_meas - x_ref_now;
        delta_u = -K_lqr * dx;
    end

    u = u_eq + delta_u;
end

function [x_ref, u_ref] = get_feasible_reference(t, Traj, P)
    % Compute dynamically feasible reference trajectory using differential flatness

    % Position from polynomial
    pn = Traj.a_pn * t^2 + Traj.b_pn * t + Traj.c_pn;
    pe = Traj.a_pe * t^2 + Traj.b_pe * t + Traj.c_pe;
    pd = Traj.a_pd * t^2 + Traj.b_pd * t + Traj.c_pd;

    % Velocity (derivative)
    v_n = 2 * Traj.a_pn * t + Traj.b_pn;
    v_e = 2 * Traj.a_pe * t + Traj.b_pe;
    v_d = 2 * Traj.a_pd * t + Traj.b_pd;

    % Acceleration (constant for quadratic)
    a_pn = 2 * Traj.a_pn;
    a_pe = 2 * Traj.a_pe;
    a_pd = 2 * Traj.a_pd;

    % Compute attitude via differential flatness
    a_vert = P.g - a_pd;
    a_east_vert = sqrt(a_pe^2 + a_vert^2);
    a_total = sqrt(a_pn^2 + a_pe^2 + a_vert^2);

    theta_ref = atan2(-a_pn, a_east_vert);
    phi_ref = atan2(a_pe, a_vert);
    psi_ref = 0;

    % Transform velocity to body frame
    cphi = cos(phi_ref); sphi = sin(phi_ref);
    cth = cos(theta_ref); sth = sin(theta_ref);
    cpsi = cos(psi_ref); spsi = sin(psi_ref);

    R_ib = [cth*cpsi,                    cth*spsi,                   -sth;
            sphi*sth*cpsi - cphi*spsi,   sphi*sth*spsi + cphi*cpsi,  sphi*cth;
            cphi*sth*cpsi + sphi*spsi,   cphi*sth*spsi - sphi*cpsi,  cphi*cth];

    v_body = R_ib * [v_n; v_e; v_d];

    % Compute thrust and rotor speed
    T_total = P.m * a_total;
    T_each = T_total / 2;

    Omega_hover = sqrt((P.m * P.g) / (2 * P.b));
    Omega_max = Omega_hover * 1.3;
    Omega_ref = sqrt(max(T_each, 0) / P.b);
    Omega_ref = min(max(Omega_ref, 0), Omega_max);

    delta_ref = 0;  % Zero tilt for moment equilibrium

    u_ref = [Omega_ref; Omega_ref; delta_ref; delta_ref];
    x_ref = [pn; pe; pd; v_body; phi_ref; theta_ref; psi_ref; 0; 0; 0];
end

function J = compute_cost(X, U, t_vec, Traj, P, Q, R)
    J = 0;
    for k = 1:size(X,2)
        [x_ref, ~] = get_feasible_reference(t_vec(k), Traj, P);
        dx = X(:,k) - x_ref;
        J = J + dx' * Q * dx;
    end
    for k = 1:size(U,2)
        [~, u_ref] = get_feasible_reference(t_vec(k), Traj, P);
        du = U(:,k) - u_ref;
        J = J + du' * R * du;
    end
end

function metrics = compute_metrics(X, Ref, t_vec)
    pos_err = X(1:3,:) - Ref(1:3,:);
    err_norm = sqrt(sum(pos_err.^2, 1));

    dt = t_vec(2) - t_vec(1);
    metrics.ISE = sum(err_norm.^2) * dt;
    metrics.IAE = sum(err_norm) * dt;
    metrics.max_err = max(err_norm);

    pd_ref = Ref(3,:);
    pd_actual = X(3,:);
    pd_error = pd_actual - pd_ref;
    metrics.overshoot = max(abs(pd_error)) / max(abs(pd_ref(end) - pd_ref(1)) + 1e-6);
end
