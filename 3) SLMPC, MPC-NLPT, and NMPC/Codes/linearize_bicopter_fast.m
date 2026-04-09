function [Ad, Bd, Cd, Ac, Bc, f0] = linearize_bicopter_fast(P, x_op, u_op, A_func, B_func, f_func)
% Fast linearization & discretization of bicopter around (x_op, u_op)
%
% Uses pre-computed matlabFunction handles instead of re-doing symbolic
% math every call (same math as linearize_bicopter.m, but ~1000x faster).
%
% Following MPC handout page 42:
%   Continuous:  x_dot = f(x0,u0) + A*(x-x0) + B*(u-u0)
%                      = A*x + B*du + c
%                where  c = f(x0,u0) - A*x0,  du = u - u0
%
%   Discrete (ZOH):  x(k+1) = Ad*x(k) + Bd*du(k) + Cd
%
% Inputs:
%   P      - parameter struct (needs P.Ts)
%   x_op   - operating point state  (12x1)
%   u_op   - operating point input  (4x1)
%   A_func - function handle for df/dx (from matlabFunction)
%   B_func - function handle for df/du (from matlabFunction)
%   f_func - function handle for f(x,u) (from matlabFunction)
%
% Outputs:
%   Ad - 12x12 discrete-time state matrix
%   Bd - 12x4  discrete-time input matrix (maps du = u - u0)
%   Cd - 12x1  discrete-time constant (affine term)
%   Ac - 12x12 continuous-time A (optional)
%   Bc - 12x4  continuous-time B (optional)
%   f0 - 12x1  f(x0, u0)        (optional)

nx = 12;
nu = 4;
dt = P.Ts;

%% Evaluate continuous-time Jacobians and f(x0,u0)
Ac = A_func(x_op, u_op);
Bc = B_func(x_op, u_op);
f0 = f_func(x_op, u_op);

% Sanitize NaN/Inf (can happen at singularities like theta=±90°)
Ac(~isfinite(Ac)) = 0;
Bc(~isfinite(Bc)) = 0;
f0(~isfinite(f0)) = 0;

%% Discretize using matrix exponential (ZOH-equivalent)
%  expm([Ac Bc; 0 0]*dt) = [Ad Bd; 0 I]
%  This is mathematically identical to c2d(...,'zoh') but more robust
M_exp = expm([Ac*dt, Bc*dt; zeros(nu, nx+nu)]);
Ad = M_exp(1:nx, 1:nx);
Bd = M_exp(1:nx, nx+1:end);

% Fallback if expm produces NaN/Inf
if any(~isfinite(Ad(:))) || any(~isfinite(Bd(:)))
    % Use 4th order Padé approximation as fallback
    Ad = eye(nx) + Ac*dt + (Ac*dt)^2/2 + (Ac*dt)^3/6;
    Bd = (eye(nx)*dt + Ac*dt^2/2 + (Ac)^2*dt^3/6) * Bc;
    Ad(~isfinite(Ad)) = 0;
    Bd(~isfinite(Bd)) = 0;
end

%% Constant term Cd (handout page 42)
%  Continuous:  c = f(x0,u0) - Ac*x0
%  The discrete equivalent of  x_dot = Ac*x + Bc*du + c  with ZOH is:
%    x(k+1) = Ad*x(k) + Bd*du(k) + Cd
%  where Cd accounts for the constant drift.
%
%  Exact: Cd = integral_0^dt expm(Ac*tau) dtau * c
%       = (Ad - I) * inv(Ac) * c   (when Ac is invertible)
%
%  We compute it by augmenting the expm:
%  expm([Ac c; 0 0]*dt) = [Ad  Cd_approx; 0 1]
c_cont = f0 - Ac * x_op;

M_aug = expm([Ac*dt, c_cont*dt; zeros(1, nx+1)]);
Cd = M_aug(1:nx, nx+1);

if any(~isfinite(Cd))
    Cd = c_cont * dt;  % Euler fallback
    Cd(~isfinite(Cd)) = 0;
end

end
