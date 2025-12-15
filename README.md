# 2D Heat Equation Simulation

This Python script simulates the 2D heat equation using the finite difference method to model heat diffusion on a square plate.

## Features

- **Physical Model**: 1×1 square plate with thermal diffusivity α = 0.01
- **Numerical Method**: Explicit finite difference scheme on a 50×50 grid
- **Boundary Conditions**: Fixed temperature T = 0 on all edges
- **Initial Conditions**: Hot center region (10×10 grid) at T = 100°C
- **Animation**: Real-time visualization of temperature evolution
- **Stability Check**: Automatic verification of numerical stability

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install numpy matplotlib pillow
```

## Usage

Run the simulation:

```bash
python heat_equation_2d.py
```

The script will:

1. Check numerical stability
2. Run the simulation for 10,000 time steps
3. Create an animated visualization
4. Attempt to save the animation as `heat_diffusion.gif`
5. Display comparison plots of initial vs final temperature distributions

## Parameters

- **Grid size**: 50×50 points
- **Time steps**: 10,000 steps with dt = 0.0001
- **Total simulation time**: 1.0 second
- **Thermal diffusivity**: α = 0.01

## Output

- `heat_diffusion.gif`: Animated visualization (if successfully saved)
- Interactive matplotlib windows showing the temperature evolution
- Console output with simulation progress and stability information
