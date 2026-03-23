"""
QuantumBoost Optimizer – Quantum-Inspired Optimization for ML Hyperparameters
Implements tunneling and probabilistic jumps to escape local minima.
"""
import numpy as np
import random


class QuantumBoostOptimizer:
    """
    Quantum-Inspired Optimizer using:
    - Quantum Tunneling: probabilistic escape from local optima
    - Superposition Sampling: simultaneous exploration of multiple parameter sets
    - Wave Collapse: convergence to optimal configuration
    """

    def __init__(self, n_iterations=30, tunneling_prob=0.3, decay=0.95, seed=42, verbose=False):
        self.n_iterations = n_iterations
        self.tunneling_prob = tunneling_prob
        self.decay = decay
        self.seed = seed
        self.verbose = verbose
        self.best_params_ = None
        self.best_score_ = -np.inf
        self.history_ = []
        np.random.seed(seed)
        random.seed(seed)

    def _quantum_tunnel(self, current_val, low, high, temperature):
        """Apply quantum tunneling to escape local minima."""
        if np.random.random() < self.tunneling_prob * temperature:
            # Probabilistic jump (tunneling effect)
            return np.random.uniform(low, high)
        else:
            # Local perturbation
            delta = (high - low) * 0.1 * temperature
            new_val = current_val + np.random.uniform(-delta, delta)
            return np.clip(new_val, low, high)

    def _superposition_sample(self, param_grid, n_samples=5):
        """Sample multiple parameter configurations simultaneously (superposition)."""
        samples = []
        for _ in range(n_samples):
            sample = {}
            for param, options in param_grid.items():
                if isinstance(options, list):
                    sample[param] = random.choice(options)
                elif isinstance(options, tuple) and len(options) == 3:
                    low, high, dtype = options
                    val = np.random.uniform(low, high)
                    sample[param] = int(val) if dtype == int else round(float(val), 4)
            samples.append(sample)
        return samples

    def optimize(self, estimator, param_grid, X_train, y_train, cv_func, verbose=True):
        """
        Main optimization loop using quantum-inspired search.
        
        Args:
            estimator: sklearn-compatible estimator
            param_grid: dict of param_name -> list or (low, high, dtype)
            X_train, y_train: training data
            cv_func: callable(estimator, params, X, y) -> score
            verbose: print progress
        """
        temperature = 1.0
        current_params = self._superposition_sample(param_grid, n_samples=1)[0]

        for iteration in range(self.n_iterations):
            # Superposition: generate candidate configurations
            candidates = self._superposition_sample(param_grid, n_samples=3)
            candidates.append(current_params)

            # Evaluate all candidates (wave function collapse)
            for params in candidates:
                try:
                    score = cv_func(estimator, params, X_train, y_train)
                    self.history_.append({
                        'iteration': iteration,
                        'score': score,
                        'params': params.copy(),
                        'temperature': round(temperature, 3)
                    })
                    if score > self.best_score_:
                        self.best_score_ = score
                        self.best_params_ = params.copy()
                except Exception:
                    continue

            # Quantum tunneling update
            if self.best_params_:
                tunneled = {}
                for param, options in param_grid.items():
                    curr = self.best_params_.get(param)
                    if isinstance(options, list):
                        if np.random.random() < self.tunneling_prob * temperature:
                            tunneled[param] = random.choice(options)
                        else:
                            tunneled[param] = curr
                    elif isinstance(options, tuple):
                        low, high, dtype = options
                        tunneled[param] = self._quantum_tunnel(
                            float(curr), low, high, temperature
                        )
                        if dtype == int:
                            tunneled[param] = int(tunneled[param])
                current_params = tunneled

            # Temperature decay (annealing)
            temperature *= self.decay

            if verbose and iteration % 5 == 0:
                print(f"  [QuantumBoost] Iter {iteration+1}/{self.n_iterations} | "
                      f"Best Score: {self.best_score_:.4f} | Temp: {temperature:.3f}")

        return self.best_params_, self.best_score_

    def get_summary(self):
        return {
            'best_params': self.best_params_,
            'best_score': round(self.best_score_, 4),
            'total_evaluations': len(self.history_),
            'iterations': self.n_iterations,
            'tunneling_probability': self.tunneling_prob,
        }
