%% --------------------------------------------------------------------
%  Local Function to Solve MPC Optimization Problem using CVX
%  --------------------------------------------------------------------
function [u_apply, status] = solve_mpc_cvx(x0, N, A, B, Q, R, P, ...
                                           Hx, hx, Hu, hu, alpha_Vf)
    [n, m] = size(B);

    has_state_constraints  = ~isempty(Hx);
    has_input_constraints  = ~isempty(Hu);
    has_terminal_constraint = (alpha_Vf < inf);

    cvx_begin quiet
        variable x(n, N+1)
        variable u(m, N)

        % Objective
        objective = 0;
        for k = 1:N
            objective = objective + 0.5*quad_form(x(:,k), Q) + ...
                                   0.5*quad_form(u(:,k), R);
        end
        objective = objective + 0.5*quad_form(x(:,N+1), P);

        minimize(objective)

        subject to
            % Initial condition
            x(:,1) == x0;

            for k = 1:N

                % System dynamics
                x(:,k+1) == A*x(:,k) + B*u(:,k);

                % State constraints (ONLY IF PROVIDED)
                if has_state_constraints
                    Hx * x(:,k) <= hx;
                end

                % Input constraints (ONLY IF PROVIDED)
                if has_input_constraints
                    Hu * u(:,k) <= hu;
                end
            end

            % Final state constraint
            if has_state_constraints
                Hx * x(:,N+1) <= hx;
            end

            % Terminal set constraint
            if has_terminal_constraint
                0.5 * quad_form(x(:,N+1), P) <= alpha_Vf;
            end
    cvx_end

    % Return first input
    if strcmp(cvx_status,'Solved')
        u_apply = u(:,1);
    else
        u_apply = zeros(m,1);
    end
    status = cvx_status;
end