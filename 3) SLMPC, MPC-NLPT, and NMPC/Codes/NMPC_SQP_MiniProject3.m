%% Mini-Project 3 - Part 2.4: Nonlinear MPC using SQP
% =========================================================================
% Custom SQP implementation — Multiple-shooting (direct transcription)
%
% Same NLP as Part 2.3 (Eq. 9-14), solved with a genuine SQP algorithm.
%
%   Decision variables: w = [X_1; ...; X_Np; U_1; ...; U_Nc]
%
%   min_w   F(w) = sum stage costs + terminal cost
%   s.t.    G(w) = 0   (dynamics gap-closing, Eq. 10)
%           w_lb <= w <= w_ub  (input bounds, Eq. 13)
%
% SQP Algorithm (PDF Section 2.4, Eq. 15):
%   At each SQP iteration, solve QP subproblem:
%     min_d  (1/2) d' B d + grad_F' d
%     s.t.   A_eq d + G(w) = 0      (linearized dynamics)
%            w_lb - w <= d <= w_ub - w  (bound constraints)
%   where B = BFGS approx of Hessian of Lagrangian
%
% Features:
%   - Gauss-Newton Hessian (initial) + BFGS updates
%   - Backtracking line search with L1 merit function
%   - Warm-starting (primal + dual + Hessian carried across MPC steps)
%   - Limited SQP iterations for real-time constraints
%   - QP subproblem solved by MATLAB's quadprog
%
% Derivatives: Symbolic MATLAB Jacobians + linearize_bicopter_fast
%              (pure MATLAB — NO CasADi dependency)
% Plant simulation: ode45 with bicopterEOM (high-fidelity)
% Prediction model: Pure MATLAB RK4 integrator
%
% Runs for multiple prediction horizons: Np = [2, 10, 20, 30, 50]
% Nc = 5 fixed.
%
% Uses external: bicopterEOM.m, linearize_bicopter_fast.m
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

% SQP settings
max_sqp_iter = 5;       % limited iterations for real-time
line_search_beta = 0.5; % backtracking factor
line_search_gamma = 1e-4; % sufficient decrease parameter
merit_penalty = 100;    % L1 merit penalty on constraint violation

%% ========================================================================
%                      BUILD SYMBOLIC JACOBIANS 
% =========================================================================
fprintf('Building symbolic Jacobians...\n'); tic;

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
%                    REFERENCE (computed once)
% =========================================================================
X_ref_full = zeros(nx, N_sim+1);
for kk = 1:N_sim+1, X_ref_full(:,kk) = get_reference(t_vec(kk), Traj); end

%% ========================================================================
%                    STORAGE FOR ALL HORIZONS
% =========================================================================
n_runs = length(Np_list);
Results = struct();
qp_opts = optimoptions('quadprog', 'Display', 'off', ...
    'Algorithm', 'interior-point-convex', 'MaxIterations', 500);

%% ========================================================================
%                    LOOP OVER PREDICTION HORIZONS
% =========================================================================
for run_idx = 1:n_runs
    Np = Np_list(run_idx);
    Nc_use = min(Nc, Np);

    fprintf('\n====================================================\n');
    fprintf('  NMPC-SQP (Custom): Np = %d, Nc = %d\n', Np, Nc_use);
    fprintf('====================================================\n');

    % Dimensions of decision variable w = [X_1;...;X_Np; U_1;...;U_Nc]
    n_x_vars = Np * nx;
    n_u_vars = Nc_use * nu;
    n_w = n_x_vars + n_u_vars;
    n_g = Np * nx;  % equality constraints (dynamics gaps)

    % Index helpers
    idx_X = @(i) ((i-1)*nx+1 : i*nx);           % state block i (1..Np)
    idx_U = @(j) (n_x_vars + (j-1)*nu+1 : n_x_vars + j*nu);  % input block j (1..Nc)

    % Bounds on w: states unbounded, inputs bounded
    w_lb = [-inf(n_x_vars, 1); repmat(U_MIN, Nc_use, 1)];
    w_ub = [ inf(n_x_vars, 1); repmat(U_MAX, Nc_use, 1)];

    % Gauss-Newton Hessian (initial): blkdiag(Q,...,Q+Qf, R,...,R)
    B_gn = zeros(n_w);
    for i = 1:Np
        if i < Np
            B_gn(idx_X(i), idx_X(i)) = 2*Q;
        else
            B_gn(idx_X(i), idx_X(i)) = 2*(Q + Q_terminal);
        end
    end
    for j = 1:Nc_use
        B_gn(idx_U(j), idx_U(j)) = 2*R;
    end

    % =================================================================
    % SIMULATION LOOP
    % =================================================================
    x0_init = zeros(nx,1);
    x0_init(1:3) = [Traj.c_pn; Traj.c_pe; Traj.c_pd];
    x_state = x0_init;

    X_log = zeros(nx, N_sim+1);  U_log = zeros(nu, N_sim);
    X_log(:,1) = x_state;        comp_time = zeros(N_sim,1);
    sqp_iters_log = zeros(N_sim, 1);

    % Initialize warm start: propagate from x0 with hover (pure MATLAB RK4)
    w_warm = zeros(n_w, 1);
    x_prop = x_state;
    for i = 1:Np
        x_prop = rk4_step(x_prop, u_hover, f_func, Ts);
        w_warm(idx_X(i)) = x_prop;
    end
    for j = 1:Nc_use
        w_warm(idx_U(j)) = u_hover;
    end

    % Initialize multipliers and BFGS Hessian
    lam_warm = zeros(n_g, 1);  % Lagrange multipliers for dynamics
    B_warm = B_gn;             % Start with Gauss-Newton Hessian

    for k = 1:N_sim
        t_now = (k-1)*Ts;
        tic_k = tic;

        % Current state (parameter, not decision variable)
        x0_k = x_state;

        % Reference over horizon
        x_ref_horizon = zeros(nx, Np);
        for j = 1:Np
            x_ref_horizon(:,j) = get_reference(t_now + j*Ts, Traj);
        end

        % =============================================================
        % SQP LOOP (limited iterations)
        % =============================================================
        w_cur = w_warm;
        lam_cur = lam_warm;
        B_cur = B_warm;

        for sqp_iter = 1:max_sqp_iter

            % ---------------------------------------------------------
            % Step (a): Evaluate objective, gradient, constraints, Jacobian
            % ---------------------------------------------------------

            % Objective F(w) and gradient grad_F(w)
            F_val = 0;
            grad_F = zeros(n_w, 1);

            for i = 1:Np
                xi = w_cur(idx_X(i));
                ei = xi - x_ref_horizon(:,i);
                if i < Np
                    F_val = F_val + ei'*Q*ei;
                    grad_F(idx_X(i)) = 2*Q*ei;
                else
                    F_val = F_val + ei'*(Q + Q_terminal)*ei;
                    grad_F(idx_X(i)) = 2*(Q + Q_terminal)*ei;
                end
            end
            for j = 1:Nc_use
                uj = w_cur(idx_U(j));
                duj = uj - u_hover;
                F_val = F_val + duj'*R*duj;
                grad_F(idx_U(j)) = 2*R*duj;
            end

            % Equality constraints G(w) = 0 and Jacobian A_eq = dG/dw
            G_val = zeros(n_g, 1);
            A_eq = zeros(n_g, n_w);  % sparse would be better but dense is simpler

            for i = 0:Np-1
                % x_i (previous state)
                if i == 0
                    xi = x0_k;
                else
                    xi = w_cur(idx_X(i));
                end

                % u_i (control input)
                u_idx = min(i+1, Nc_use);
                ui = w_cur(idx_U(u_idx));

                % Predicted next state (MATLAB RK4)
                xi_next_pred = rk4_step(xi, ui, f_func, Ts);

                % Constraint: X_{i+1} - F(x_i, u_i) = 0
                row_idx = (i*nx+1 : (i+1)*nx);
                G_val(row_idx) = w_cur(idx_X(i+1)) - xi_next_pred;

                % Jacobian: dG/dX_{i+1} = I
                A_eq(row_idx, idx_X(i+1)) = eye(nx);

                % Discrete Jacobians via linearize_bicopter_fast
                [Ai, Bi] = linearize_bicopter_fast(P, xi, ui, A_func, B_func, f_func);
                if i > 0
                    A_eq(row_idx, idx_X(i)) = -Ai;
                end
                A_eq(row_idx, idx_U(u_idx)) = A_eq(row_idx, idx_U(u_idx)) - Bi;
            end

            % Check convergence: KKT residual
            kkt_grad = norm(grad_F + A_eq'*lam_cur, inf);
            kkt_feas = norm(G_val, inf);
            if kkt_grad < 1e-4 && kkt_feas < 1e-4
                break;  % converged
            end

            % ---------------------------------------------------------
            % Step (b): Form and solve QP subproblem (Eq. 15)
            %   min_d  (1/2) d' B d + grad_F' d
            %   s.t.   A_eq * d + G_val = 0  =>  A_eq * d = -G_val
            %          w_lb - w_cur <= d <= w_ub - w_cur
            % ---------------------------------------------------------

            % Ensure B is symmetric positive definite for quadprog
            B_sym = (B_cur + B_cur') / 2;
            B_sym = B_sym + 1e-6*eye(n_w);  % small regularization

            d_lb = w_lb - w_cur;
            d_ub = w_ub - w_cur;

            [d_opt, ~, qp_flag, ~, qp_lam] = quadprog(...
                B_sym, grad_F, [], [], A_eq, -G_val, d_lb, d_ub, [], qp_opts);

            if qp_flag <= 0 || isempty(d_opt)
                % QP failed — keep current iterate
                break;
            end

            % Extract QP multipliers for equality constraints
            lam_qp = qp_lam.eqlin;

            % ---------------------------------------------------------
            % Step (c): Backtracking line search (L1 merit function)
            %   phi(w) = F(w) + rho * ||G(w)||_1
            % ---------------------------------------------------------
            merit_cur = F_val + merit_penalty * norm(G_val, 1);
            directional_deriv = grad_F' * d_opt - merit_penalty * norm(G_val, 1);

            alpha = 1.0;
            for ls = 1:10
                w_trial = w_cur + alpha * d_opt;

                % Evaluate F and G at trial point
                F_trial = 0;
                for i = 1:Np
                    xi = w_trial(idx_X(i));
                    ei = xi - x_ref_horizon(:,i);
                    if i < Np
                        F_trial = F_trial + ei'*Q*ei;
                    else
                        F_trial = F_trial + ei'*(Q + Q_terminal)*ei;
                    end
                end
                for j = 1:Nc_use
                    uj = w_trial(idx_U(j));
                    duj = uj - u_hover;
                    F_trial = F_trial + duj'*R*duj;
                end

                G_trial = zeros(n_g, 1);
                for i = 0:Np-1
                    if i == 0, xi = x0_k; else, xi = w_trial(idx_X(i)); end
                    u_idx = min(i+1, Nc_use);
                    ui = w_trial(idx_U(u_idx));
                    xi_next_pred = rk4_step(xi, ui, f_func, Ts);
                    row_idx = (i*nx+1 : (i+1)*nx);
                    G_trial(row_idx) = w_trial(idx_X(i+1)) - xi_next_pred;
                end

                merit_trial = F_trial + merit_penalty * norm(G_trial, 1);

                if merit_trial <= merit_cur + line_search_gamma * alpha * directional_deriv
                    break;
                end
                alpha = alpha * line_search_beta;
            end

            % ---------------------------------------------------------
            % Step (d): Update iterate
            % ---------------------------------------------------------
            s_step = alpha * d_opt;
            w_new = w_cur + s_step;

            % ---------------------------------------------------------
            % Step (e): BFGS update of Hessian approximation
            %   s = w_new - w_cur
            %   y = grad_L(w_new, lam_new) - grad_L(w_cur, lam_new)
            %   where grad_L = grad_F + A_eq' * lam
            % ---------------------------------------------------------
            % Compute gradient at new point
            grad_F_new = zeros(n_w, 1);
            for i = 1:Np
                xi = w_new(idx_X(i));
                ei = xi - x_ref_horizon(:,i);
                if i < Np
                    grad_F_new(idx_X(i)) = 2*Q*ei;
                else
                    grad_F_new(idx_X(i)) = 2*(Q + Q_terminal)*ei;
                end
            end
            for j = 1:Nc_use
                uj = w_new(idx_U(j));
                duj = uj - u_hover;
                grad_F_new(idx_U(j)) = 2*R*duj;
            end

            % Recompute Jacobian at new point for grad_L
            A_eq_new = zeros(n_g, n_w);
            for i = 0:Np-1
                if i == 0, xi = x0_k; else, xi = w_new(idx_X(i)); end
                u_idx = min(i+1, Nc_use);
                ui = w_new(idx_U(u_idx));
                row_idx = (i*nx+1 : (i+1)*nx);
                A_eq_new(row_idx, idx_X(i+1)) = eye(nx);
                [Ai, Bi] = linearize_bicopter_fast(P, xi, ui, A_func, B_func, f_func);
                if i > 0
                    A_eq_new(row_idx, idx_X(i)) = -Ai;
                end
                A_eq_new(row_idx, idx_U(u_idx)) = A_eq_new(row_idx, idx_U(u_idx)) - Bi;
            end

            lam_new = lam_qp;
            grad_L_new = grad_F_new + A_eq_new' * lam_new;
            grad_L_cur = grad_F     + A_eq'     * lam_new;

            y_bfgs = grad_L_new - grad_L_cur;
            s_bfgs = s_step;

            % Damped BFGS update (Powell's modification for positive definiteness)
            sBs = s_bfgs' * B_cur * s_bfgs;
            sy  = s_bfgs' * y_bfgs;

            if sy >= 0.2 * sBs
                theta_damp = 1.0;
            else
                theta_damp = (0.8 * sBs) / (sBs - sy);
            end
            r_bfgs = theta_damp * y_bfgs + (1 - theta_damp) * (B_cur * s_bfgs);
            sr = s_bfgs' * r_bfgs;

            if abs(sBs) > 1e-12 && abs(sr) > 1e-12
                B_new = B_cur - (B_cur*(s_bfgs*s_bfgs')*B_cur)/sBs + (r_bfgs*r_bfgs')/sr;
            else
                B_new = B_cur;  % skip update if ill-conditioned
            end

            % Update for next SQP iteration
            w_cur = w_new;
            lam_cur = lam_new;
            B_cur = B_new;
        end  % end SQP loop

        sqp_iters_log(k) = sqp_iter;

        % =============================================================
        % Apply first control input (even if SQP didn't fully converge)
        % =============================================================
        u_apply = w_cur(idx_U(1));
        u_apply = min(max(u_apply, U_MIN), U_MAX);  % saturate
        U_log(:,k) = u_apply;
        comp_time(k) = toc(tic_k);

        % Propagate plant with ode45 (high-fidelity)
        x_state = simulate_plant(x_state, u_apply, P, Ts);
        X_log(:,k+1) = x_state;

        % =============================================================
        % Warm start for next MPC step: shift solution
        % =============================================================
        w_new_warm = zeros(n_w, 1);
        % Shift states: X_i^{new} = X_{i+1}^{old}
        for i = 1:Np-1
            w_new_warm(idx_X(i)) = w_cur(idx_X(i+1));
        end
        % Last state: extrapolate (pure MATLAB RK4)
        x_last = w_cur(idx_X(Np));
        u_last = w_cur(idx_U(Nc_use));
        w_new_warm(idx_X(Np)) = rk4_step(x_last, u_last, f_func, Ts);

        % Shift inputs: U_j^{new} = U_{j+1}^{old}
        for j = 1:Nc_use-1
            w_new_warm(idx_U(j)) = w_cur(idx_U(j+1));
        end
        w_new_warm(idx_U(Nc_use)) = w_cur(idx_U(Nc_use));  % hold last

        w_warm = w_new_warm;

        % Shift multipliers
        lam_new_warm = zeros(n_g, 1);
        for i = 1:Np-1
            lam_new_warm((i-1)*nx+1:i*nx) = lam_cur(i*nx+1:(i+1)*nx);
        end
        lam_warm = lam_new_warm;

        % Carry BFGS Hessian to next step (warm-start Hessian)
        B_warm = B_cur;

        if mod(k,200)==0 || k==1
            ref_k = get_reference(t_now+Ts, Traj);
            fprintf('  k=%4d/%d t=%5.1fs pos_err=%.4fm comp=%.3fs sqp_iters=%d\n', ...
                k, N_sim, t_now+Ts, norm(x_state(1:3)-ref_k(1:3)), comp_time(k), ...
                sqp_iters_log(k));
        end
    end

    % Metrics
    pos_err_vec = X_log(1:3,:) - X_ref_full(1:3,:);
    pos_err_norm = sqrt(sum(pos_err_vec.^2,1));
    IAE = sum(pos_err_norm)*Ts;
    max_dev = max(pos_err_norm);
    ctrl_eff = 0;
    for kk=1:N_sim, ctrl_eff = ctrl_eff + U_log(:,kk)'*R*U_log(:,kk)*Ts; end

    fprintf('  IAE=%.4f  MaxDev=%.4f  CtrlEff=%.6f  AvgComp=%.4fs  AvgSQPiters=%.1f\n', ...
        IAE, max_dev, ctrl_eff, mean(comp_time), mean(sqp_iters_log));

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
    Results(run_idx).sqp_iters = sqp_iters_log;
end

%% ========================================================================
%                    SUMMARY TABLE
% =========================================================================
fprintf('\n\n============================================================\n');
fprintf('  NMPC-SQP SUMMARY: Effect of Prediction Horizon\n');
fprintf('============================================================\n');
fprintf('  Np   Nc    IAE (m*s)   MaxDev (m)   CtrlEff      AvgComp (ms)  AvgSQPiter\n');
fprintf('  ---  ---   ---------   ----------   ----------   -----------   ----------\n');
for r = 1:n_runs
    fprintf('  %3d  %3d   %9.4f   %10.4f   %10.6f   %11.2f   %10.1f\n', ...
        Results(r).Np, Results(r).Nc, Results(r).IAE, Results(r).max_dev, ...
        Results(r).ctrl_eff, mean(Results(r).comp_time)*1000, mean(Results(r).sqp_iters));
end
fprintf('============================================================\n');

%% ======================== COMPARISON PLOTS =============================
colors = lines(n_runs);
leg_str = arrayfun(@(r) sprintf('Np=%d', Results(r).Np), 1:n_runs, 'UniformOutput', false);

%% Figure 1: Position states comparison
pos_labels = {'$p_n$ (m)','$p_e$ (m)','$p_d$ (m)'};
figure('Position',[50 50 1400 500],'Name','NMPC-SQP Position Comparison');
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
sgtitle('NMPC-SQP: Position Tracking vs Prediction Horizon','FontSize',16,'FontWeight','bold');

%% Figure 2: Position error norm comparison
figure('Position',[50 50 1000 500],'Name','NMPC-SQP Error Comparison');
hold on; grid on;
for r = 1:n_runs
    plot(t_vec, Results(r).pos_err_norm, 'Color', colors(r,:), 'LineWidth', 1.5, ...
        'DisplayName', leg_str{r});
end
ylabel('$\|e_{pos}\|$ (m)','Interpreter','latex','FontSize',13);
xlabel('t (s)','FontSize',12);
legend('Location','best','FontSize',10);
title('NMPC-SQP: Position Error Norm vs Prediction Horizon','FontSize',15,'FontWeight','bold');

%% Figure 3: Bar chart of metrics
figure('Position',[50 50 1400 400],'Name','NMPC-SQP Metrics');
Np_vals = [Results.Np];
IAE_vals = [Results.IAE];
MaxDev_vals = [Results.max_dev];
AvgComp_vals = arrayfun(@(r) mean(Results(r).comp_time)*1000, 1:n_runs);
AvgIter_vals = arrayfun(@(r) mean(Results(r).sqp_iters), 1:n_runs);

subplot(1,4,1); bar(categorical(Np_vals), IAE_vals, 'FaceColor', [0.6 0.3 0.7]);
ylabel('IAE (m$\cdot$s)','Interpreter','latex','FontSize',12); xlabel('Np');
title('IAE','FontSize',13); grid on;

subplot(1,4,2); bar(categorical(Np_vals), MaxDev_vals, 'FaceColor', [0.8 0.4 0.5]);
ylabel('Max Dev (m)','FontSize',12); xlabel('Np');
title('Max Deviation','FontSize',13); grid on;

subplot(1,4,3); bar(categorical(Np_vals), AvgComp_vals, 'FaceColor', [0.4 0.6 0.8]);
ylabel('Avg Comp (ms)','FontSize',12); xlabel('Np');
title('Avg Computation Time','FontSize',13); grid on;

subplot(1,4,4); bar(categorical(Np_vals), AvgIter_vals, 'FaceColor', [0.4 0.8 0.5]);
ylabel('Avg SQP Iterations','FontSize',12); xlabel('Np');
title('Avg SQP Iterations','FontSize',13); grid on;

sgtitle('NMPC-SQP: Performance Metrics vs Prediction Horizon','FontSize',15,'FontWeight','bold');

%% Figure 4: 3D trajectory comparison
figure('Position',[50 50 900 700],'Name','NMPC-SQP 3D Comparison');
plot3(X_ref_full(1,:),X_ref_full(2,:),-X_ref_full(3,:),'k--','LineWidth',2,'DisplayName','Ref');
hold on; grid on;
for r = 1:n_runs
    plot3(Results(r).X_log(1,:), Results(r).X_log(2,:), -Results(r).X_log(3,:), ...
        'Color', colors(r,:), 'LineWidth', 1.2, 'DisplayName', leg_str{r});
end
xlabel('$p_n$','Interpreter','latex'); ylabel('$p_e$','Interpreter','latex');
zlabel('$-p_d$','Interpreter','latex');
title('NMPC-SQP: 3D Trajectory vs Prediction Horizon','FontSize',15,'FontWeight','bold');
legend('Location','best','FontSize',10); view(45,30);

%% Figure 5: SQP iterations over time
figure('Position',[50 50 1200 400],'Name','NMPC-SQP Iterations Over Time');
for r = 1:n_runs
    subplot(1, n_runs, r); hold on; grid on;
    plot(t_vec(1:end-1), Results(r).sqp_iters, 'Color', colors(r,:), 'LineWidth', 0.5);
    if N_sim > 100
        ma = movmean(Results(r).sqp_iters, 50);
        plot(t_vec(1:end-1), ma, 'k-', 'LineWidth', 2);
    end
    xlabel('t (s)'); ylabel('SQP iterations');
    title(sprintf('Np=%d (avg=%.1f)', Results(r).Np, mean(Results(r).sqp_iters)), 'FontSize',11);
    ylim([0, max(Results(r).sqp_iters)+1]);
end
sgtitle('NMPC-SQP: SQP Iterations per MPC Step','FontSize',15,'FontWeight','bold');

fprintf('\nAll plots generated.\n');

%% ========================================================================
%                       LOCAL FUNCTIONS
% =========================================================================

function x_next = rk4_step(x, u, f_func, Ts)
% Pure MATLAB RK4 integrator step: x_next = F(x, u)
    k1 = f_func(x, u);
    k2 = f_func(x + Ts/2*k1, u);
    k3 = f_func(x + Ts/2*k2, u);
    k4 = f_func(x + Ts*k3, u);
    x_next = x + (Ts/6)*(k1 + 2*k2 + 2*k3 + k4);
end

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
