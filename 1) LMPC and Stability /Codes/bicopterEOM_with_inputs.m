function xdot = bicopterEOM_with_inputs(t,x,P,u_fun)
u_in = u_fun(t); 
Omega1 = u_in(1);
Omega2 = u_in(2);
delta1 = u_in(3);
delta2 = u_in(4);

xdot = bicopterEOM(t,x,P,Omega1,Omega2,delta1,delta2);
end