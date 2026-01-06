from fenics import *
import matplotlib.pyplot as plt
import numpy as np
import time

def solve_navier_stokes_fenics(Re=100, mesh_density=32):
    """
    Solve 2D lid-driven cavity (steady-state) using FEniCS with IPCS method
    
    Parameters:
    -----------
    Re : float
        Reynolds number
    mesh_density : int
        Number of cells per side
    """
    
    # Create mesh
    mesh = UnitSquareMesh(mesh_density, mesh_density)
    
    # Define function spaces (P2-P1 Taylor-Hood elements)
    V = VectorFunctionSpace(mesh, 'P', 2)  # Velocity
    Q = FunctionSpace(mesh, 'P', 1)         # Pressure
    
    # Define boundaries
    def lid(x, on_boundary):
        return on_boundary and near(x[1], 1.0)
    
    def walls(x, on_boundary):
        return on_boundary and (near(x[0], 0.0) or near(x[0], 1.0) or near(x[1], 0.0))
    
    # Boundary conditions for velocity
    u_lid = Constant((1.0, 0.0))
    u_walls = Constant((0.0, 0.0))
    bc_lid = DirichletBC(V, u_lid, lid)
    bc_walls = DirichletBC(V, u_walls, walls)
    bcs_u = [bc_lid, bc_walls]
    
    # Pressure boundary condition (fix pressure at one point to remove null space)
    def corner(x, on_boundary):
        return near(x[0], 0.0) and near(x[1], 0.0)
    bc_p = DirichletBC(Q, Constant(0.0), corner, method='pointwise')
    
    # Define trial and test functions
    u = TrialFunction(V)
    v = TestFunction(V)
    p = TrialFunction(Q)
    q = TestFunction(Q)
    
    # Define functions for solution
    u_n = Function(V)   # Velocity at previous iteration
    u_s = Function(V)   # Tentative velocity (star)
    u_new = Function(V) # Corrected velocity
    p_n = Function(Q)   # Pressure at previous iteration
    p_new = Function(Q) # New pressure
    
    # Kinematic viscosity
    nu = Constant(1.0/Re)
    
    # Time step (pseudo time-stepping for steady state)
    dt = 0.01
    k = Constant(dt)
    
    # Step 1: Tentative velocity (semi-implicit)
    # Solve: (u* - u_n)/dt + (u_n · ∇)u* = -∇p_n + ν∇²u*
    F1 = (1.0/k)*inner(u - u_n, v)*dx \
         + inner(dot(u_n, nabla_grad(u)), v)*dx \
         + nu*inner(grad(u), grad(v))*dx \
         + inner(grad(p_n), v)*dx
    a1 = lhs(F1)
    L1 = rhs(F1)
    
    # Step 2: Pressure correction
    # Solve: ∇²(p - p_n) = (1/dt)∇·u*
    a2 = inner(grad(p), grad(q))*dx
    L2 = inner(grad(p_n), grad(q))*dx - (1.0/k)*div(u_s)*q*dx
    
    # Step 3: Velocity correction
    # u = u* - dt*∇(p - p_n)
    a3 = inner(u, v)*dx
    L3 = inner(u_s, v)*dx - k*inner(grad(p_new - p_n), v)*dx
    
    # Assemble matrices (for efficiency)
    A1 = assemble(a1)
    A2 = assemble(a2)
    A3 = assemble(a3)
    
    # Solve iteratively until steady state
    max_iter = 20000
    tol = 1e-6
    
    print("Solving Navier-Stokes equations with FEniCS (IPCS method)...")
    print(f"Reynolds number: {Re}")
    print(f"Mesh cells: {mesh.num_cells()}")
    print("-" * 50)
    
    for n in range(max_iter):
        # Step 1: Tentative velocity
        b1 = assemble(L1)
        [bc.apply(A1, b1) for bc in bcs_u]
        solve(A1, u_s.vector(), b1)
        
        # Step 2: Pressure correction
        b2 = assemble(L2)
        bc_p.apply(A2, b2)
        solve(A2, p_new.vector(), b2)
        
        # Step 3: Velocity correction
        b3 = assemble(L3)
        [bc.apply(A3, b3) for bc in bcs_u]
        solve(A3, u_new.vector(), b3)
        
        # Check convergence
        diff = np.sqrt(assemble(inner(u_new - u_n, u_new - u_n)*dx))
        
        if n % 50 == 0:
            print(f"Iteration {n}, Residual: {diff:.6e}")
        
        if diff < tol:
            print(f"\nConverged at iteration {n}")
            break
        
        # Update previous solution
        u_n.assign(u_new)
        p_n.assign(p_new)
    else:
        print(f"\nDid not converge after {max_iter} iterations")
        print(f"Final residual: {diff:.6e}")
    
    return mesh, u_new, p_new

def plot_fenics_solution(mesh, u, p, num_samples=100):
    """Plot FEniCS solution with contour plots"""
    from matplotlib.gridspec import GridSpec
    
    # Create grid for evaluation
    x = np.linspace(0, 1, num_samples)
    y = np.linspace(0, 1, num_samples)
    X, Y = np.meshgrid(x, y)
    
    # Evaluate velocity and pressure on grid
    u_vals = np.zeros_like(X)
    v_vals = np.zeros_like(X)
    p_vals = np.zeros_like(X)
    
    for i in range(num_samples):
        for j in range(num_samples):
            point = Point(X[i, j], Y[i, j])
            try:
                u_vals[i, j] = u(point)[0]
                v_vals[i, j] = u(point)[1]
                p_vals[i, j] = p(point)
            except:
                u_vals[i, j] = np.nan
                v_vals[i, j] = np.nan
                p_vals[i, j] = np.nan
    
    # Compute velocity magnitude
    vel_mag = np.sqrt(u_vals**2 + v_vals**2)
    
    # Helper function for contour plots
    def contour(ax, x, y, z, title):
        cf = ax.contourf(x, y, z, levels=50, cmap='jet')
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        plt.colorbar(cf, ax=ax)
    
    # Plot results
    fig = plt.figure(figsize=(10, 8))
    gs = GridSpec(2, 2)
    
    ax1 = fig.add_subplot(gs[0, 0])
    contour(ax1, X, Y, vel_mag, '|u| (velocity magnitude)')
    
    ax2 = fig.add_subplot(gs[0, 1])
    contour(ax2, X, Y, p_vals, 'p (pressure)')
    
    ax3 = fig.add_subplot(gs[1, 0])
    contour(ax3, X, Y, u_vals, 'u (x-velocity)')
    
    ax4 = fig.add_subplot(gs[1, 1])
    contour(ax4, X, Y, v_vals, 'v (y-velocity)')
    
    plt.tight_layout()
    fig.savefig('cavity_flow_pinn.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    u0 = 1.0
    L = 1.0
    nu = 0.01
    rho = 1.0

    Re = rho * u0 * L / nu
    mesh_density = 100
    
    start_time = time.time()
    mesh, u, p = solve_navier_stokes_fenics(Re=Re, mesh_density=mesh_density)
    end_time = time.time()
    print(f"Simulation time: {end_time - start_time:.4f} seconds")
    plot_fenics_solution(mesh, u, p)