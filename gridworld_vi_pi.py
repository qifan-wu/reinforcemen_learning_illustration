import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

class GridWorld:
    """
    A simple GridWorld environment representing an MDP:
    - States: Each cell in the grid (16 states total)
    - Actions: Up, Down, Left, Right
    - Transition: Deterministic (action takes you to next cell, unless hitting wall)
    - Rewards: +10 at goal, -5 at obstacles, -0.1 elsewhere step cost
    """
    def __init__(self):
        self.size = 8
        self.start = (0, 0)
        self.goal = (7, 7)
        self.obstacles = [
            (1, 2), (2, 2), (3, 2),  # Vertical wall
            (5, 1), (5, 2), (5, 3), (5, 4), (5, 5),  # Long vertical wall
            (1, 5), (2, 5), (3, 5),  # Another vertical wall
            (6, 4),  # Isolated obstacle
            (1,1), (4,3), (3,4), (6,6)
        ]

        # Define actions
        self.actions = ['U', 'D', 'L', 'R']
        self.action_effects = {
            'U': (-1, 0),  # Up: row - 1
            'D': (1, 0),   # Down: row + 1
            'L': (0, -1),  # Left: col - 1
            'R': (0, 1)    # Right: col + 1
        }

    def get_next_state(self, state, action):
        """
        Transition function T(s' | s, a)
        Returns the next state given current state and action
        """
        if self.is_terminal(state):
            return state  # Terminal states stay terminal

        # Calculate next position
        dr, dc = self.action_effects[action]
        next_state = (state[0] + dr, state[1] + dc)

        # Check if next state is within boundaries
        if (0 <= next_state[0] < self.size and
            0 <= next_state[1] < self.size):
            return next_state
        else:
            return state  # Hit wall, stay in current state

    def get_reward(self, state):
        """Reward function R(s) - more varied rewards"""
        if state == self.goal:
            return 10.0  # High reward for goal
        elif state in self.obstacles:
            return -5.0  # Penalty for obstacles
        # Distance-based small penalty to encourage efficient paths
        else:
            return -0.1

    def is_terminal(self, state):
        """Check if state is terminal (goal or obstacle)"""
        return state == self.goal or state in self.obstacles

    def get_all_states(self):
        """Return all states in the grid"""
        return [(i, j) for i in range(self.size) for j in range(self.size)]

    def visualize(self):
        """Visualize the basic gridworld layout"""
        fig, ax = plt.subplots(figsize=(6, 6))

        for i in range(self.size):
            for j in range(self.size):
                # Color code the cells
                if (i, j) == self.goal:
                    color = 'green'
                    label = 'G'
                elif (i, j) in self.obstacles:
                    color = 'red'
                    label = 'X'
                elif (i, j) == self.start:
                    color = 'lightblue'
                    label = 'S'
                else:
                    color = 'white'
                    label = ''

                rect = Rectangle((j, self.size-1-i), 1, 1,
                                facecolor=color, edgecolor='black', linewidth=2)
                ax.add_patch(rect)

                # Add labels
                if label:
                    ax.text(j+0.5, self.size-1-i+0.5, label,
                           ha='center', va='center', fontsize=20, weight='bold')
        ax.set_xlim(0, self.size)
        ax.set_ylim(0, self.size)
        ax.set_aspect('equal')
        ax.axis('off')
        plt.title('GridWorld MDP\nS=Start, G=Goal(+10), X=Obstacle(-5)', fontsize=14)
        plt.tight_layout()
        plt.show()


def value_iteration(env, gamma=0.9, delta=0.001, max_iterations=1000):
    """
    Value Iteration Algorithm

    Args:
        env: GridWorld environment
        gamma: Discount factor
        delta: Convergence threshold
        max_iterations: Maximum number of iterations

    Returns:
        V: Optimal value function
        policy: Optimal policy
        iterations: Number of iterations taken
    """
    states = env.get_all_states()

    # Step 1: Initialize V'(s) = 0 for all states
    V_prime = {s: 0.0 for s in states}

    # Terminal states should have value 0
    for s in states:
        if env.is_terminal(s):
            V_prime[s] = 0.0

    iteration = 0

    # Step 2: Repeat until convergence
    while iteration < max_iterations:
        # Step 3: V <- V'
        V = V_prime.copy()

        max_diff = 0.0

        # Step 4-6: Update value for each state
        for s in states:
            if env.is_terminal(s):
                V_prime[s] = 0.0
                continue

            # Step 5: V'(s) = max_a [R(s,a) + γV(T(s,a))]
            max_value = float('-inf')
            for a in env.actions:
                next_state = env.get_next_state(s, a)
                # Reward is based on transitioning FROM s TO next_state
                # If we hit an obstacle, we get the obstacle penalty
                if next_state in env.obstacles:
                    reward = env.get_reward(next_state)  # Get obstacle penalty
                elif next_state == env.goal:
                    reward = env.get_reward(next_state)  # Get goal reward
                else:
                    reward = -0.1  # Step cost
                value = reward + gamma * V[next_state]
                max_value = max(max_value, value)

            V_prime[s] = max_value

            # Track maximum change
            max_diff = max(max_diff, abs(V[s] - V_prime[s]))

        iteration += 1

        # visualize_value_function(env, V_prime, f'{iteration}th iteration')

        # Step 7: Check convergence
        if max_diff <= delta:
            break

    # Step 8: Extract optimal policy
    policy = {}
    for s in states:
        if env.is_terminal(s):
            policy[s] = None
            continue

        best_action = None
        best_value = float('-inf')

        for a in env.actions:
            next_state = env.get_next_state(s, a)
            # Reward for transition to next_state
            if next_state in env.obstacles:
                reward = env.get_reward(next_state)
            elif next_state == env.goal:
                reward = env.get_reward(next_state)
            else:
                reward = -0.1
            value = reward + gamma * V_prime[next_state]

            if value > best_value:
                best_value = value
                best_action = a

        policy[s] = best_action

    return V_prime, policy, iteration


def policy_evaluation(env, policy, gamma=0.9, delta=0.001, max_iterations=1000):
    """
    Policy Evaluation: Compute V^π for a given policy

    Args:
        env: GridWorld environment
        policy: Current policy
        gamma: Discount factor
        delta: Convergence threshold

    Returns:
        V: Value function for the given policy
    """
    states = env.get_all_states()
    V_prime = {s: 0.0 for s in states}

    iteration = 0
    while iteration < max_iterations:
        V = V_prime.copy()
        max_diff = 0.0

        for s in states:
            if env.is_terminal(s):
                V_prime[s] = 0.0
                continue

            # Get action from policy
            action = policy[s]
            if action is None:
                continue

            # V^π(s) = R(s, π(s)) + γV^π(T(s, π(s)))
            next_state = env.get_next_state(s, action)
            # Reward for transition
            if next_state in env.obstacles:
                reward = env.get_reward(next_state)
            elif next_state == env.goal:
                reward = env.get_reward(next_state)
            else:
                reward = -0.1
            V_prime[s] = reward + gamma * V[next_state]

            max_diff = max(max_diff, abs(V[s] - V_prime[s]))

        iteration += 1

        if max_diff <= delta:
            break

    return V_prime


def policy_iteration(env, gamma=0.9, delta=0.001, max_iterations=1000):
    """
    Policy Iteration Algorithm

    Args:
        env: GridWorld environment
        gamma: Discount factor
        delta: Convergence threshold
        max_iterations: Maximum number of iterations

    Returns:
        V: Optimal value function
        policy: Optimal policy
        iterations: Number of iterations taken
    """
    states = env.get_all_states()

    # Step 1: Initialize policy and value function arbitrarily
    policy_prime = {}
    for s in states:
        if env.is_terminal(s):
            policy_prime[s] = None
        else:
            policy_prime[s] = np.random.choice(env.actions)

    v_prime = {s: 0.0 for s in states}

    iteration = 0

    # Step 2: Repeat until convergence
    while iteration < max_iterations:
        # Step 3-4: Save old policy and value
        v = v_prime.copy()
        policy = policy_prime.copy()

        # Step 5: Policy Evaluation - compute V^π
        v_prime = policy_evaluation(env, policy_prime, gamma, delta)

        # Step 6-8: Policy Improvement
        policy_stable = True

        for s in states:
            if env.is_terminal(s):
                policy_prime[s] = None
                continue

            old_action = policy[s]

            # Step 7: π'(s) = arg max_a [R(s,a) + γV^π(T(s,a))]
            best_action = None
            best_value = float('-inf')

            for a in env.actions:
                next_state = env.get_next_state(s, a)
                # Reward for transition to next_state
                if next_state in env.obstacles:
                    reward = env.get_reward(next_state)
                elif next_state == env.goal:
                    reward = env.get_reward(next_state)
                else:
                    reward = -0.1
                value = reward + gamma * v_prime[next_state]

                if value > best_value:
                    best_value = value
                    best_action = a

            policy_prime[s] = best_action

            if old_action != best_action:
                policy_stable = False

        iteration += 1

        # visualize_results(env, v_prime, policy_prime, f'{iteration}th iteration')

        # Step 9: Check convergence based on value function change
        max_diff = max(abs(v[s] - v_prime[s]) for s in states)

        if policy_stable or max_diff <= delta:
            break

    return v_prime, policy_prime, iteration


def visualize_value_function(env, V, title):
    """Visualize the value function"""

    # Create value grid
    value_grid = np.zeros((env.size, env.size))
    for i in range(env.size):
        for j in range(env.size):
            value_grid[i, j] = V[(i, j)]

    # Plot value function
    im1 = plt.imshow(value_grid, cmap='coolwarm', interpolation='nearest')

    # Add value text (smaller font for larger grid)
    for i in range(env.size):
        for j in range(env.size):
            text = plt.text(j, i, f'{value_grid[i, j]:.1f}',
                          ha="center", va="center", color="black", fontsize=8)


def visualize_results(env, V, policy, title):
    """Visualize the value function and policy"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Create value grid
    value_grid = np.zeros((env.size, env.size))
    for i in range(env.size):
        for j in range(env.size):
            value_grid[i, j] = V[(i, j)]

    # Plot value function
    im1 = ax1.imshow(value_grid, cmap='coolwarm', interpolation='nearest')
    ax1.set_title(f'{title}\nValue Function', fontsize=14, weight='bold')
    ax1.set_xticks(range(env.size))
    ax1.set_yticks(range(env.size))
    ax1.grid(True, alpha=0.3)

    # Add value text (smaller font for larger grid)
    for i in range(env.size):
        for j in range(env.size):
            text = ax1.text(j, i, f'{value_grid[i, j]:.1f}',
                          ha="center", va="center", color="black", fontsize=8)

    plt.colorbar(im1, ax=ax1)

    # Plot policy
    ax2.imshow(np.zeros((env.size, env.size)), cmap='gray', vmin=0, vmax=1, alpha=0.3)
    ax2.set_title(f'{title}\nOptimal Policy', fontsize=14, weight='bold')
    ax2.set_xticks(range(env.size))
    ax2.set_yticks(range(env.size))
    ax2.grid(True, alpha=0.3)

    # Arrow mapping
    arrow_map = {
        'U': '↑', 'D': '↓', 'L': '←', 'R': '→'
    }

    for i in range(env.size):
        for j in range(env.size):
            state = (i, j)
            if state == env.goal:
                ax2.text(j, i, 'G', ha="center", va="center",
                        fontsize=16, color="green", weight='bold')
            elif state in env.obstacles:
                ax2.add_patch(plt.Rectangle((j-0.4, i-0.4), 0.8, 0.8,
                            fill=True, color='red', alpha=0.7))
                ax2.text(j, i, 'X', ha="center", va="center",
                        fontsize=14, color="white", weight='bold')
            elif state == env.start:
                ax2.add_patch(plt.Circle((j, i), 0.3,
                            fill=True, color='blue', alpha=0.3))
                if policy[state] is not None:
                    ax2.text(j, i, arrow_map[policy[state]], ha="center", va="center",
                            fontsize=14, color="blue", weight='bold')
            elif policy[state] is not None:
                ax2.text(j, i, arrow_map[policy[state]], ha="center", va="center",
                        fontsize=14, color="blue")

    plt.tight_layout()
    return fig


# Main execution
if __name__ == "__main__":
    # Create environment
    env = GridWorld()

    print("="*60)
    print("GRIDWORLD MDP - VALUE ITERATION vs POLICY ITERATION")
    print("="*60)
    print(f"Grid Size: {env.size}x{env.size}")
    print(f"Start: {env.start}, Goal: {env.goal}")
    print(f"Obstacles: {len(env.obstacles)} obstacles creating maze-like structure")
    # env.visualize()
    print()

    # Run Value Iteration
    print("Running Value Iteration...")
    import time
    start_time = time.time()
    V_vi, policy_vi, iters_vi = value_iteration(env, gamma=0.9, delta=0.01)
    time_vi = time.time() - start_time
    print(f"✓ Converged in {iters_vi} iterations ({time_vi:.3f} seconds)")
    print()

    # Run Policy Iteration
    print("Running Policy Iteration...")
    start_time = time.time()
    V_pi, policy_pi, iters_pi = policy_iteration(env, gamma=0.9, delta=0.01)
    time_pi = time.time() - start_time
    print(f"✓ Converged in {iters_pi} iterations ({time_pi:.3f} seconds)")
    print()

    # Display sample values
    print("Sample State Values (Value Iteration):")
    sample_states = [(0, 0), (0, 3), (4, 0), (7, 7)]
    for s in sample_states:
        print(f"  V({s}) = {V_vi[s]:.4f}, π({s}) = {policy_vi[s]}")
    print()

    print("="*60)
    print("ALGORITHM COMPARISON:")
    print("="*60)
    print(f"  Value Iteration:  {iters_vi:3d} iterations, {time_vi:.3f}s")
    print(f"  Policy Iteration: {iters_pi:3d} iterations, {time_pi:.3f}s")
    print()
    print("Key Insights:")
    print(f"  - Value Iteration typically needs MORE iterations ({iters_vi})")
    print(f"    but each iteration is FASTER (simple value updates)")
    print(f"  - Policy Iteration needs FEWER iterations ({iters_pi})")
    print(f"    but each is SLOWER (full policy evaluation)")
    print(f"  - Speed ratio: {time_vi/time_pi:.2f}x")
    print("="*60)

    # Visualize results
    fig1 = visualize_results(env, V_vi, policy_vi, "Value Iteration")
    fig2 = visualize_results(env, V_pi, policy_pi, "Policy Iteration")
    plt.show()