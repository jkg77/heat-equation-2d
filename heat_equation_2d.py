#!/usr/bin/env python3
"""
2D Heat Equation Simulation using Finite Difference Method

This script simulates heat diffusion on a 1x1 square plate using the explicit
finite difference method. The simulation shows how heat spreads from a hot
center region to the cooler boundaries over time.

Physical parameters:
- Plate size: 1x1 units
- Grid: 50x50 points
- Thermal diffusivity (alpha): 0.01
- Boundary conditions: T = 0 on all edges
- Initial conditions: T = 100 in center 10x10 region, T = 0 elsewhere
- Time steps: 1000 with dt = 0.0001
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap

def initialize_temperature_field(nx, ny):
    """
    Initialize the temperature field with boundary and initial conditions.
    
    Args:
        nx, ny: Grid dimensions
    
    Returns:
        T: Initial temperature field
    """
    T = np.zeros((nx, ny))
    
    # Set initial hot region in the center (10x10 grid)
    center_x, center_y = nx // 2, ny // 2
    hot_size = 5  # Half-width of hot region (10x10 total)
    
    T[center_x - hot_size:center_x + hot_size, 
      center_y - hot_size:center_y + hot_size] = 100.0
    
    # Boundary conditions are already satisfied (T = 0 on edges)
    return T

def check_stability(alpha, dx, dy, dt):
    """
    Check numerical stability criterion for explicit finite difference method.
    For stability: dt <= dx²dy²/(2α(dx² + dy²))
    
    Args:
        alpha: Thermal diffusivity
        dx, dy: Spatial step sizes
        dt: Time step size
    
    Returns:
        bool: True if stable, False otherwise
    """
    stability_limit = (dx**2 * dy**2) / (2 * alpha * (dx**2 + dy**2))
    is_stable = dt <= stability_limit
    
    print(f"Stability check:")
    print(f"  Time step dt = {dt}")
    print(f"  Stability limit = {stability_limit:.6f}")
    print(f"  Stable: {is_stable}")
    
    return is_stable

def heat_equation_step(T, alpha, dx, dy, dt):
    """
    Perform one time step of the 2D heat equation using explicit finite differences.
    
    The 2D heat equation: ∂T/∂t = α(∂²T/∂x² + ∂²T/∂y²)
    
    Discretized form:
    T[i,j]^(n+1) = T[i,j]^n + α*dt*((T[i+1,j] - 2*T[i,j] + T[i-1,j])/dx² + 
                                    (T[i,j+1] - 2*T[i,j] + T[i,j-1])/dy²)
    
    Args:
        T: Current temperature field
        alpha: Thermal diffusivity
        dx, dy: Spatial step sizes
        dt: Time step size
    
    Returns:
        T_new: Updated temperature field
    """
    T_new = T.copy()
    
    # Apply finite difference scheme to interior points
    T_new[1:-1, 1:-1] = (T[1:-1, 1:-1] + 
                         alpha * dt * (
                             (T[2:, 1:-1] - 2*T[1:-1, 1:-1] + T[:-2, 1:-1]) / dx**2 +
                             (T[1:-1, 2:] - 2*T[1:-1, 1:-1] + T[1:-1, :-2]) / dy**2
                         ))
    
    # Enforce boundary conditions (T = 0 on all edges)
    T_new[0, :] = 0    # Top edge
    T_new[-1, :] = 0   # Bottom edge
    T_new[:, 0] = 0    # Left edge
    T_new[:, -1] = 0   # Right edge
    
    return T_new

def main():
    """Main simulation function."""
    
    # Physical and numerical parameters
    Lx, Ly = 1.0, 1.0          # Physical domain size
    nx, ny = 50, 50            # Grid points
    alpha = 0.01               # Thermal diffusivity
    dt = 0.0001                # Time step
    n_steps = 10000            # Number of time steps
    
    # Calculate spatial step sizes
    dx = Lx / (nx - 1)
    dy = Ly / (ny - 1)
    
    print(f"2D Heat Equation Simulation Parameters:")
    print(f"  Domain: {Lx}x{Ly}")
    print(f"  Grid: {nx}x{ny}")
    print(f"  Spatial resolution: dx = {dx:.4f}, dy = {dy:.4f}")
    print(f"  Thermal diffusivity: α = {alpha}")
    print(f"  Time step: dt = {dt}")
    print(f"  Total time steps: {n_steps}")
    print(f"  Total simulation time: {n_steps * dt:.4f}")
    
    # Check numerical stability
    if not check_stability(alpha, dx, dy, dt):
        print("Warning: Simulation may be numerically unstable!")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    # Initialize temperature field
    T = initialize_temperature_field(nx, ny)
    
    # Store temperature fields for animation (every 100 steps to save memory)
    animation_interval = 100
    T_history = []
    time_points = []
    
    print("\nRunning simulation...")
    
    # Time-stepping loop
    for step in range(n_steps + 1):
        # Store data for animation
        if step % animation_interval == 0:
            T_history.append(T.copy())
            time_points.append(step * dt)
            
            # Print progress
            if step % 1000 == 0:
                max_temp = np.max(T)
                print(f"  Step {step:4d}/{n_steps}, t = {step*dt:.4f}, Max T = {max_temp:.2f}")
        
        # Perform time step (skip for last iteration)
        if step < n_steps:
            T = heat_equation_step(T, alpha, dx, dy, dt)
    
    print("Simulation complete!")
    
    # Create animation
    print("Creating animation...")
    
    # Set up the figure and axis
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create custom colormap (blue to red)
    colors = ['blue', 'cyan', 'yellow', 'red']
    n_bins = 256
    cmap = LinearSegmentedColormap.from_list('heat', colors, N=n_bins)
    
    # Create coordinate grids for plotting
    x = np.linspace(0, Lx, nx)
    y = np.linspace(0, Ly, ny)
    X, Y = np.meshgrid(x, y)
    
    # Initialize the plot
    vmin, vmax = 0, 100
    im = ax.contourf(X, Y, T_history[0], levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax, label='Temperature')
    
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('2D Heat Diffusion Simulation')
    ax.set_aspect('equal')
    
    # Animation function
    def animate(frame):
        ax.clear()
        
        # Plot temperature field
        im = ax.contourf(X, Y, T_history[frame], levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
        
        # Update title with current time
        ax.set_title(f'2D Heat Diffusion - Time: {time_points[frame]:.4f}s')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        
        return [im]
    
    # Create animation
    anim = animation.FuncAnimation(fig, animate, frames=len(T_history), 
                                 interval=100, blit=False, repeat=True)
    
    # Try to save as GIF
    try:
        print("Saving animation as heat_diffusion.gif...")
        anim.save('heat_diffusion.gif', writer='pillow', fps=10)
        print("Animation saved successfully!")
    except Exception as e:
        print(f"Could not save GIF: {e}")
        print("Displaying animation instead...")
    
    # Display the animation
    plt.tight_layout()
    plt.show()
    
    # Create a final comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Initial condition
    im1 = ax1.contourf(X, Y, T_history[0], levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
    ax1.set_title('Initial Temperature Distribution')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_aspect('equal')
    plt.colorbar(im1, ax=ax1, label='Temperature')
    
    # Final condition
    im2 = ax2.contourf(X, Y, T_history[-1], levels=50, cmap=cmap, vmin=vmin, vmax=vmax)
    ax2.set_title(f'Final Temperature Distribution (t = {time_points[-1]:.4f}s)')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_aspect('equal')
    plt.colorbar(im2, ax=ax2, label='Temperature')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()