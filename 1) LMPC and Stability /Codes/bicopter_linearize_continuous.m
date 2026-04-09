function [A_cont, B_cont] = bicopter_linearize_continuous(P)
% Linearize the new-paper bicopter model around hover trim
% Returns:
%   A_cont : 12x12 continuous-time A matrix
%   B_cont : 12x4  continuous-time B matrix


%% ================== SYMBOLIC VARIABLES ==================
pn    = sym('pn','real');
pe    = sym('pe','real');
pd    = sym('pd','real');

u     = sym('u','real');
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

x = [pn; pe; pd; u; v; w; phi; theta; psi; p; q; r];
uin = [Omega1; Omega2; delta1; delta2];

%% ================== THRUSTS ==================
T1 = b*Omega1^2;
T2 = b*Omega2^2;

%% ================== 1) POSITION KINEMATICS ==================
pndot =  (cos(theta)*cos(psi)) * u ...
       + (sin(phi)*sin(theta)*cos(psi) - cos(phi)*sin(psi)) * v ...
       + (cos(phi)*sin(theta)*cos(psi) + sin(phi)*sin(psi)) * w;

pedot =  (cos(theta)*sin(psi)) * u ...
       + (sin(phi)*sin(theta)*sin(psi) + cos(phi)*cos(psi)) * v ...
       + (cos(phi)*sin(theta)*sin(psi) - sin(phi)*cos(psi)) * w;

pddot = -(sin(theta))*u ...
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

% Drag ignored for linearization
fd = [0;0;0];

ft = [ T1*sin(delta1) + T2*sin(delta2);
       0;
      -(T1*cos(delta1) + T2*cos(delta2)) ];

fB = fg + fd + ft;

omegaB = [p; q; r];
vB = [u; v; w];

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

%% ================== HOVER TRIM POINT ==================
Omega_h = sqrt((m*g)/(2*b));   % hover speed

%% ================== SUBSTITUTE AND CONVERT ==================
A_cont = double(subs(A_sym,[pn, pe, pd, u, v, w, phi, theta, psi, p, q, r, Omega1, Omega2, delta1, delta2], [0,0,0, 0,0,0, 0,0,0, 0,0,0, Omega_h,Omega_h, 0,0]));

B_cont = double(subs(B_sym,[pn, pe, pd, u, v, w, phi, theta, psi, p, q, r, Omega1, Omega2, delta1, delta2], [0,0,0, 0,0,0, 0,0,0, 0,0,0, Omega_h,Omega_h, 0,0]));

end