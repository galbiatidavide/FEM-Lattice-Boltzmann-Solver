
from firedrake import *


""" def initialization_problem_forms(f, eta, f_eq, f_eq_old, f_old, e, dt, tau):
    # Operator coefficients
    theta = 0.6
    A = (1.0/dt) + theta/tau
    conv_theta = theta

    # RHS coefficients
    B = (1.0/dt) - (1.0 - theta)/tau   # <-- corrected sign here
    G = (1.0 - theta)
    Ceq_n1 = theta/tau
    Ceq_n  = (1.0 - theta)/tau

    f_eq_new = [2*f_eq[i] - f_eq_old[i] for i in range(9)]

    Q = as_vector([
        conv_theta*dot(as_vector([e[i,0], e[i,1]]), grad(f[i])) + A*f[i]
        for i in range(9)
    ])
    QT = as_vector([
        conv_theta*dot(as_vector([e[i,0], e[i,1]]), grad(eta[i])) + A*eta[i]
        for i in range(9)
    ])
    pe = as_vector([
        B*f_old[i]
        - G*dot(as_vector([e[i,0], e[i,1]]), grad(f_old[i]))
        + Ceq_n1*f_eq_new[i] + Ceq_n*f_eq[i]
        for i in range(9)
    ])

    K = inner(Q, QT) * dx
    Pe = inner(QT, pe) * dx
    return K, Pe """




def initialization_problem_forms(f, eta, f_eq, f_eq_old, f_old, e, dt, tau):
    # Operator coefficients
    theta = 0.6
    A = (1.0/dt) + theta/tau
    conv_theta = theta

    # RHS coefficients
    B = (1.0/dt) - (1.0 - theta)/tau   # <-- corrected sign here
    G = (1.0 - theta)
    Ceq_n1 = theta/tau
    Ceq_n  = (1.0 - theta)/tau

    f_eq_new = [2*f_eq[i] - f_eq_old[i] for i in range(9)]

    Q = as_vector([
        conv_theta*dot(as_vector([e[i,0], e[i,1]]), grad(f[i])) + A*f[i]
        for i in range(9)
    ])
    QT = as_vector([
        conv_theta*dot(as_vector([e[i,0], e[i,1]]), grad(eta[i])) + A*eta[i]
        for i in range(9)
    ])
    pe = as_vector([
        B*f_old[i]
        - G*dot(as_vector([e[i,0], e[i,1]]), grad(f_old[i]))
        + Ceq_n1*f_eq_new[i] + Ceq_n*f_eq[i]
        for i in range(9)
    ])

    K = inner(Q, QT) * dx
    Pe = inner(QT, pe) * dx
    return K, Pe