function xdot = bicopterEOM(t,x,P,u_fun)
% =========================================================
% Bicopter full 6-DOF dynamics with input saturation
% =========================================================

%% ======================= INPUTS =======================
u_in = u_fun(t);

Omega1 = u_in(1);
Omega2 = u_in(2);
delta1 = u_in(3);
delta2 = u_in(4);

%% ======================= INPUT SATURATION =======================
Omega_min = 0;
Omega_h = sqrt((P.m * P.g) / (2 * P.b));   % rad/s
Omega_max = Omega_h * 1.3;
delta_max = 15 * pi/180;      % rad
delta_min = -delta_max;

Omega1 = min(max(Omega1,Omega_min), Omega_max);
Omega2 = min(max(Omega2,Omega_min), Omega_max);

delta1 = min(max(delta1,delta_min), delta_max);
delta2 = min(max(delta2,delta_min), delta_max);

%% ======================= STATES =======================
pn = x(1);  %#ok<NASGU>
pe = x(2);  %#ok<NASGU>
pd = x(3);  %#ok<NASGU>

u = x(4);
v = x(5);
w = x(6);

phi   = x(7);
theta = x(8);
psi   = x(9);

p = x(10);
q = x(11);
r = x(12);

%% ======================= PARAMETERS =======================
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

%% ======================= THRUST =======================
T1 = b * Omega1^2;
T2 = b * Omega2^2;

%% ======================= 1) POSITION KINEMATICS =======================
pndot =  cos(theta)*cos(psi)*u ...
       + (sin(phi)*sin(theta)*cos(psi) - cos(phi)*sin(psi))*v ...
       + (cos(phi)*sin(theta)*cos(psi) + sin(phi)*sin(psi))*w;

pedot =  cos(theta)*sin(psi)*u ...
       + (sin(phi)*sin(theta)*sin(psi) + cos(phi)*cos(psi))*v ...
       + (cos(phi)*sin(theta)*sin(psi) - sin(phi)*cos(psi))*w;

pddot = -sin(theta)*u ...
       + sin(phi)*cos(theta)*v ...
       + cos(phi)*cos(theta)*w;

%% ======================= 2) EULER KINEMATICS =======================
E = [1,  sin(phi)*tan(theta),  cos(phi)*tan(theta);
     0,  cos(phi),            -sin(phi);
     0,  sin(phi)/cos(theta),  cos(phi)/cos(theta)];

ang = E * [p; q; r];

phidot   = ang(1);
thetadot = ang(2);
psidot   = ang(3);

%% ======================= 3) FORCES =======================
% Gravity (body frame)
fg = [ -m*g*sin(theta);
        m*g*cos(theta)*sin(phi);
        m*g*cos(theta)*cos(phi) ];

% Aerodynamic drag
V  = sqrt(u^2 + v^2 + w^2);
fd = -0.5 * rho * S * CD * [u; v; w] * V;

% Rotor thrust
ft = [ T1*sin(delta1) + T2*sin(delta2);
       0;
      -(T1*cos(delta1) + T2*cos(delta2)) ];

fB = fg + fd + ft;

% External disturbance force (for robustness analysis)
if isfield(P, 'f_dist') && any(P.f_dist ~= 0)
    fB = fB + P.f_dist;
end

omega = [p; q; r];
vB    = [u; v; w];

v_dot = (1/m)*fB - cross(omega, vB);

udot = v_dot(1);
vdot = v_dot(2);
wdot = v_dot(3);

%% ======================= 4) MOMENTS =======================
m_thrust = [  a*(T1*cos(delta1) - T2*cos(delta2));
             -h*(T1*sin(delta1) + T2*sin(delta2));
              a*(T1*sin(delta1) - T2*sin(delta2)) ];

m_drag = [ -d*(Omega1^2*sin(delta1) - Omega2^2*sin(delta2));
            0;
            d*(Omega1^2*cos(delta1) - Omega2^2*cos(delta2)) ];

mB = m_thrust + m_drag;

%% ======================= ROTATIONAL DYNAMICS =======================
IB = [ Ixx,   0,   -Ixz;
        0,  Iyy,    0;
      -Ixz,  0,   Izz ];

omega_dot = IB \ (mB - cross(omega, IB*omega));

pdot = omega_dot(1);
qdot = omega_dot(2);
rdot = omega_dot(3);

%% ======================= OUTPUT =======================
xdot = [pndot;
        pedot;
        pddot;
        udot;
        vdot;
        wdot;
        phidot;
        thetadot;
        psidot;
        pdot;
        qdot;
        rdot];
end