function [A, B] = linearize_bicopter(P, x_current, u_current)
% Linearize the bicopter model around given state and input
% Inputs:
%   P         - Parameter struct
%   x_current - Current state (12x1)
%   u_current - Current input (4x1)
% Returns:
%   A : 12x12 discrete-time A matrix
%   B : 12x4  discrete-time B matrix

%% ================== SYMBOLIC VARIABLES ==================
pn    = sym('pn','real');
pe    = sym('pe','real');
pd    = sym('pd','real');

u_sym = sym('u','real');  % FIXED: renamed from u_current to avoid conflict
v     = sym('v','real');
w     = sym('w','real');

phi   = sym('phi','real');
theta = sym('theta','real');
psi   = sym('psi','real');

p     = sym('p','real');
q     = sym('q','real');
r     = sym('r','real');

Omega1 = sym('Omega1','real');
Omega2 = sym('Omega2','real');
delta1 = sym('delta1','real');
delta2 = sym('delta2','real');

% Parameters 
m   = P.m;
g   = P.g;
a   = P.a;
h   = P.h;
S   = P.S;
CD  = P.CD;
rho = P.rho;
b = P.b;
d = P.d;
Ixx = P.Ixx;
Iyy = P.Iyy;
Izz = P.Izz;
Ixz = P.Ixz;
Ts = P.Ts;

% State and input vectors (symbolic)
x = [pn; pe; pd; u_sym; v; w; phi; theta; psi; p; q; r];
uin = [Omega1; Omega2; delta1; delta2];

%% ================== THRUSTS ==================
T1 = b*Omega1^2;
T2 = b*Omega2^2;

%% ================== 1) POSITION KINEMATICS ==================
pndot =  (cos(theta)*cos(psi)) * u_sym ...
       + (sin(phi)*sin(theta)*cos(psi) - cos(phi)*sin(psi)) * v ...
       + (cos(phi)*sin(theta)*cos(psi) + sin(phi)*sin(psi)) * w;

pedot =  (cos(theta)*sin(psi)) * u_sym ...
       + (sin(phi)*sin(theta)*sin(psi) + cos(phi)*cos(psi)) * v ...
       + (cos(phi)*sin(theta)*sin(psi) - sin(phi)*cos(psi)) * w;

pddot = -(sin(theta))*u_sym ...
       + (sin(phi)*cos(theta))*v ...
       + (cos(phi)*cos(theta))*w;

%% ================== 2) EULER KINEMATICS ==================
E = [ 1,  sin(phi)*tan(theta),  cos(phi)*tan(theta);
      0,  cos(phi),           -sin(phi);
      0,  sin(phi)/cos(theta), cos(phi)/cos(theta) ];

angdot = E*[p; q; r];
phidot   = angdot(1);
thetadot = angdot(2);
psidot   = angdot(3);

%% ================== 3) FORCES ==================
fg = [ -m*g*sin(theta);
        m*g*cos(theta)*sin(phi);
        m*g*cos(theta)*cos(phi) ];

% Aerodynamic drag with conditional handling
V = sqrt(u_sym^2 + v^2 + w^2+1e-10);

% For symbolic linearization, we'll use the full drag expression
fd = -0.5 * rho * S * CD * [u_sym; v; w] * V;

ft = [ T1*sin(delta1) + T2*sin(delta2);
       0;
      -(T1*cos(delta1) + T2*cos(delta2)) ];

fB = fg + fd + ft;

omegaB = [p; q; r];
vB = [u_sym; v; w];

v_dot = (1/m)*fB - cross(omegaB, vB);
udot = v_dot(1);
vdot = v_dot(2);
wdot = v_dot(3);

%% ================== 4) MOMENTS ==================
m_thrust = [ a*(T1*cos(delta1) - T2*cos(delta2));
            -h*(T1*sin(delta1) + T2*sin(delta2));
             a*(T1*sin(delta1) - T2*sin(delta2)) ];

m_drag = [ -d*(Omega1^2*sin(delta1) - Omega2^2*sin(delta2));
            0;
            d*(Omega1^2*cos(delta1) - Omega2^2*cos(delta2)) ];

mB = m_thrust + m_drag;

IB = [ Ixx, 0,   -Ixz;
       0,   Iyy, 0;
      -Ixz, 0,   Izz ];

omega_dot = IB \ ( mB - cross(omegaB, IB*omegaB) );
pdot = omega_dot(1);
qdot = omega_dot(2);
rdot = omega_dot(3);

%% ================== FULL NONLINEAR f(x,u) ==================
f = [pndot; pedot; pddot;
     udot; vdot; wdot;
     phidot; thetadot; psidot;
     pdot; qdot; rdot];

%% ================== JACOBIANS ==================
A_sym = jacobian(f, x);
B_sym = jacobian(f, uin);

%% ================== SUBSTITUTE CURRENT STATE/INPUT ==================
A_cont = double(subs(A_sym, ...
    [pn, pe, pd, u_sym, v, w, phi, theta, psi, p, q, r, Omega1, Omega2, delta1, delta2], ...
    [x_current(1), x_current(2), x_current(3), x_current(4), x_current(5), x_current(6), ...
     x_current(7), x_current(8), x_current(9), x_current(10), x_current(11), x_current(12), ...
     u_current(1), u_current(2), u_current(3), u_current(4)]));

B_cont = double(subs(B_sym, ...
    [pn, pe, pd, u_sym, v, w, phi, theta, psi, p, q, r, Omega1, Omega2, delta1, delta2], ...
    [x_current(1), x_current(2), x_current(3), x_current(4), x_current(5), x_current(6), ...
     x_current(7), x_current(8), x_current(9), x_current(10), x_current(11), x_current(12), ...
     u_current(1), u_current(2), u_current(3), u_current(4)]));

%% ================== DISCRETIZE ==================
sys_c = ss(A_cont, B_cont, eye(12), zeros(12,4));
sys_d = c2d(sys_c, Ts, 'zoh');
A = sys_d.A;
B = sys_d.B;
end