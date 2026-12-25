"""Cart-pole swing-up with differentiable PyTorch dynamics.

The same `dynamics` and `reward` functions are used by the environment and by MPC,
so the planner's model matches the environment exactly.

State s = [x, theta, x_dot, theta_dot], theta = 0 is upright, theta = pi is hanging down.
Action a in [-1, 1] is scaled to a horizontal force a * MAX_FORCE on the cart.
"""

from __future__ import annotations

import numpy as np
import torch

GRAVITY = 9.8
MASS_CART = 1.0
MASS_POLE = 0.1
POLE_HALF_LENGTH = 0.5  # hinge-to-center of mass
MAX_FORCE = 10.0
DT = 0.05  # seconds per env step
MAX_STEPS = 200  # 10 s episodes
X_LIMIT = 2.5  # episode ends when the cart leaves |x| <= X_LIMIT (view spans [-3, 3])

def parse_state_value(value: str) -> float:
    if value in ("pi", "np.pi"):
        return float(np.pi)
    if value in ("-pi", "-np.pi"):
        return -float(np.pi)
    return float(value)

def dynamics(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """One semi-implicit Euler step. state (..., 4), action (..., 1) -> next state (..., 4)."""
    x, theta, x_dot, theta_dot = state.unbind(-1)
    force = MAX_FORCE * action.clamp(-1.0, 1.0)[..., 0]
    total_mass = MASS_CART + MASS_POLE
    sin, cos = torch.sin(theta), torch.cos(theta)

    # Standard cart-pole equations of motion (Barto et al., 1983).
    temp = (force + MASS_POLE * POLE_HALF_LENGTH * theta_dot**2 * sin) / total_mass
    theta_acc = (GRAVITY * sin - cos * temp) / (
        POLE_HALF_LENGTH * (4.0 / 3.0 - MASS_POLE * cos**2 / total_mass)
    )
    x_acc = temp - MASS_POLE * POLE_HALF_LENGTH * theta_acc * cos / total_mass

    x_dot = x_dot + DT * x_acc
    theta_dot = theta_dot + DT * theta_acc
    x = x + DT * x_dot
    theta = theta + DT * theta_dot
    return torch.stack([x, theta, x_dot, theta_dot], dim=-1)


def reward(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Upright bonus in [0, 1] minus small penalties on cart position, spin, and force."""
    x, theta, _, theta_dot = state.unbind(-1)
    upright = (1.0 + torch.cos(theta)) / 2.0
    # x_penalty = (torch.relu(torch.abs(x) - 1.5))**2  # quadratic penalty outside [-1.5, 1.5], doesn't make evident change.. 
    return upright - 0.01 * x**2 - 0.001 * theta_dot**2 - 0.001 * action[..., 0] ** 2 


class CartPoleSwingUp:
    """Minimal gym-like env. Observations and actions are torch tensors."""

    def __init__(self, image_size: int = 84):
        self.image_size = image_size
        self.state = None
        self.t = 0

    def reset(self, seed: int | None = None, initial_state=None, random_init: bool = False) -> torch.Tensor:
        g = torch.Generator()
        g.manual_seed(seed) if seed is not None else g.seed()
        if random_init:
            low = torch.tensor([-1.0, 0.0, -0.5, -1.0])
            high = torch.tensor([1.0, 2 * np.pi, 0.5, 1.0])
            self.state = low + (high - low) * torch.rand(4, generator=g)
            print(f"Random initial state: {self.state.numpy()}", flush=True)
        else:
            if initial_state is None:
                initial_state = [0.0,np.pi, 0.0,0.0]
            noise = 0.05 * torch.randn(4, generator=g)
            self.state = torch.tensor(initial_state) + noise
        self.t = 0
        return self.state.clone()

    def step(self, action) -> tuple[torch.Tensor, float, bool]:
        action = torch.as_tensor(action, dtype=torch.float32).reshape(1)
        with torch.no_grad():
            r = reward(self.state, action)
            self.state = dynamics(self.state, action)
        self.t += 1
        done = self.t >= MAX_STEPS or abs(float(self.state[0])) > X_LIMIT
        return self.state.clone(), float(r), done

    def render(self) -> np.ndarray:
        """Grayscale-on-white RGB image (H, W, 3) uint8 of the current state."""
        n = self.image_size
        img = np.full((n, n, 3), 255, dtype=np.uint8)
        scale = n / 6.0  # view spans x in [-3, 3] m
        x, theta = float(self.state[0]), float(self.state[1])
        cx, cy = n / 2 + x * scale, n / 2  # cart center in pixels

        # Cart: filled rectangle.
        w, h = int(0.4 * scale), int(0.2 * scale)
        r0, c0 = int(cy - h), int(cx - w)
        img[max(r0, 0):max(int(cy + h), 0), max(c0, 0):max(int(cx + w), 0)] = (80, 80, 80)

        # Pole: sample points from hinge to tip (length 2 * half length), k px thick.
        k = max(1, n // 128)
        for s in np.linspace(0.0, 2 * POLE_HALF_LENGTH, 4 * n):
            c = int(cx + s * np.sin(theta) * scale)
            r = int(cy - s * np.cos(theta) * scale)
            if 0 <= r < n and 0 <= c < n:
                img[max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1] = (200, 60, 60)
        return img
